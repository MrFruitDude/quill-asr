//! The slow, obviously right version. Plain loops, no tricks; the other backends are tested against it.

#![allow(clippy::needless_range_loop)]

use super::*;

pub static BACKEND: Backend = Backend {
    name: "scalar",
    exact: true,
    layout: "scalar-2",
    byte_len,
    pack_f32,
    pack_quantized,
    unpack_row,
    matmul,
    gemm_f32,
    depthwise_9,
    weighted_sum_9,
    silu,
    swiglu,
    joins: |_, _| false,
    feed_forward: None,
    glu,
    softmax_rows,
    rms_norm,
    add_scaled,
    rotate,
    exp,
    log,
    f32_to_f16,
    f16_to_f32,
    attention_len: portable::len,
    attention_pack: portable::pack,
    attention: |packed, t, head, q, stride, n, seen, s| portable::run(&BACKEND, packed, t, head, q, stride, n, seen, s),
};

// Layout. F32: the weights, row-major, native endian.
// Q8 and Q4: rows x cols bytes, then rows x groups i16, then rows f32.

fn byte_len(rows: usize, cols: usize, format: Format) -> usize {
    match format {
        Format::F32 => rows * cols * 4,
        Format::Q8 | Format::Q4 => rows * cols + rows * cols.div_ceil(w_group(format)) * 2 + rows * 4,
    }
}

fn pack_f32(w: &[f32], _rows: usize, _cols: usize, out: &mut [u8]) {
    for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(w) {
        *o = v.to_ne_bytes();
    }
}

fn pack_quantized(q: &Quantized, out: &mut [u8]) {
    let (w, rest) = out.split_at_mut(q.w.len());
    let (sw, base) = rest.split_at_mut(q.sw.len() * 2);
    for (o, v) in w.iter_mut().zip(&q.w) {
        *o = *v as u8;
    }
    for (o, v) in sw.as_chunks_mut::<2>().0.iter_mut().zip(&q.sw) {
        *o = v.to_ne_bytes();
    }
    for (o, v) in base.as_chunks_mut::<4>().0.iter_mut().zip(&q.base) {
        *o = v.to_ne_bytes();
    }
}

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_ne_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())
}

/// Quantizes one block of at most [`X_BLOCK`] inputs and returns its scale.
/// All zero or below 1e-30: zeros with scale 0. A NaN or infinity: zeros with scale NaN, so the damage shows.
pub fn quantize_x_block(x: &[f32], q: &mut [i8]) -> f32 {
    let mut m = 0.0f32;
    let mut finite = true;
    for v in x {
        finite &= v.is_finite();
        m = m.max(v.abs());
    }
    if !finite || m < 1e-30 {
        q.fill(0);
        return if finite { 0.0 } else { f32::NAN };
    }
    let inv = 127.0 / m;
    for (q, v) in q.iter_mut().zip(x) {
        *q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    m / 127.0
}

fn unpack_row(w: &Packed, row: usize, out: &mut [f32]) {
    let (rows, cols, data) = (w.rows, w.cols, w.data.as_slice());
    if w.format == Format::F32 {
        for (j, o) in out.iter_mut().enumerate() {
            *o = f32_at(data, row * cols + j);
        }
        return;
    }
    let groups = cols.div_ceil(w_group(w.format));
    let (wq, rest) = data.split_at(rows * cols);
    let (sw, base) = rest.split_at(rows * groups * 2);
    for (j, o) in out.iter_mut().enumerate() {
        let at = (row * groups + j / w_group(w.format)) * 2;
        let sw = i16::from_ne_bytes([sw[at], sw[at + 1]]);
        *o = (wq[row * cols + j] as i8) as f32 * (sw as f32 * f32_at(base, row));
    }
}

fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], _s: &mut Scratch) {
    let (rows, cols) = (w.rows, w.cols);
    let data = w.data.as_slice();
    let bias = |o: usize| bias.map_or(0.0, |b| b[o]);
    for i in 0..n {
        let x = &x[i * cols..][..cols];
        let y = &mut y[i * rows..][..rows];
        if w.format == Format::F32 {
            for o in 0..rows {
                let mut t = 0.0f32;
                for j in 0..cols {
                    t = x[j].mul_add(f32_at(data, o * cols + j), t);
                }
                y[o] = t + bias(o);
            }
            continue;
        }
        let groups = cols.div_ceil(w_group(w.format));
        let (wq, rest) = data.split_at(rows * cols);
        let (sw, base) = rest.split_at(rows * groups * 2);
        let mut q = vec![0i8; cols];
        let xs: Vec<f32> = x
            .chunks(X_BLOCK)
            .zip(q.chunks_mut(X_BLOCK))
            .map(|(x, q)| quantize_x_block(x, q))
            .collect();
        for o in 0..rows {
            let mut t = 0.0f32;
            for (b, xs) in xs.iter().enumerate() {
                let mut sum = 0i64;
                for j in b * X_BLOCK..((b + 1) * X_BLOCK).min(cols) {
                    let at = (o * groups + j / w_group(w.format)) * 2;
                    let sw = i16::from_ne_bytes([sw[at], sw[at + 1]]);
                    sum += q[j] as i64 * wq[o * cols + j] as i8 as i64 * sw as i64;
                }
                let sum = i32::try_from(sum).expect("the limits in the module text rule this out");
                t = (sum as f32).mul_add(*xs, t);
            }
            y[o] = t.mul_add(f32_at(base, o), bias(o));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Weight quantization
// ---------------------------------------------------------------------------------------------------------------------------

/// Largest sum of same-signed weights in any Q8 window of one group (at most 32 weights).
pub fn q8_window_peak(group: &[i8]) -> i32 {
    let mut pos = [0i32; 8];
    let mut neg = [0i32; 8];
    for (j, w) in group.iter().enumerate() {
        let window = j / 8 * 2 + j % 4 / 2;
        pos[window] += (*w as i32).max(0);
        neg[window] += (-(*w as i32)).max(0);
    }
    pos.into_iter().chain(neg).max().unwrap()
}

/// Rounds `w / step` into `q`; returns the squared error.
fn round_group(w: &[f32], step: f32, lo: f32, hi: f32, q: &mut [i8]) -> f32 {
    if step == 0.0 {
        q.fill(0);
        return w.iter().map(|v| v * v).sum();
    }
    let inv = 1.0 / step;
    let mut err = 0.0;
    for (q, w) in q.iter_mut().zip(w) {
        let r = (w * inv).round_ties_even().clamp(lo, hi);
        *q = r as i8;
        err += (w - r * step) * (w - r * step);
    }
    err
}

/// The step (signed for Q4, because -8 has no positive partner) with the least squared error for one group.
fn best_step(w: &[f32], format: Format, q: &mut [i8]) -> f32 {
    let peak = w.iter().fold(0.0f32, |m, v| if v.abs() > m.abs() { *v } else { m });
    if peak.abs() < 1e-30 {
        return 0.0;
    }
    if format == Format::Q8 {
        let mut step = peak.abs() / 127.0;
        loop {
            round_group(w, step, -127.0, 127.0, q);
            let m = q8_window_peak(q);
            if m <= Q8_WINDOW_MAX {
                return step;
            }
            step *= (m as f32 / Q8_WINDOW_MAX as f32).max(1.002);
        }
    }
    let mut best = (f32::INFINITY, 0.0);
    for i in 0..=20 {
        // Clipping the largest weight a little often pays for itself in finer steps.
        let step = peak / (-7.0 - i as f32 * 0.15);
        for step in [step, -step] {
            let err = round_group(w, step, -8.0, 7.0, q);
            if err < best.0 {
                best = (err, step);
            }
        }
    }
    best.1
}

fn limits(format: Format) -> (f32, f32, f32) {
    match format {
        Format::Q4 => (-8.0, 7.0, Q4_SW_MAX as f32),
        Format::Q8 => (-127.0, 127.0, Q8_SW_MAX as f32),
        Format::F32 => panic!("F32 is not a quantized format"),
    }
}

/// Rounds one group with a step near `step` that is a whole multiple of `base`, and returns that multiple.
fn settle(w: &[f32], step: f32, base: f32, format: Format, q: &mut [i8]) -> i16 {
    let (lo, hi, sw_max) = limits(format);
    // Rounding the step up in magnitude keeps the Q8 window rule almost always; the loop catches the rest.
    let mut s = (step.abs() / base).ceil().min(sw_max);
    loop {
        round_group(w, s * base * step.signum(), lo, hi, q);
        if format == Format::Q4 || q8_window_peak(q) <= Q8_WINDOW_MAX {
            break;
        }
        if s >= sw_max {
            // The step cannot grow any more, so shave the largest weights.
            while q8_window_peak(q) > Q8_WINDOW_MAX {
                let largest = q.iter_mut().max_by_key(|v| (**v as i32).abs()).unwrap();
                *largest -= largest.signum();
            }
            break;
        }
        s += 1.0;
    }
    (s * step.signum()) as i16
}

pub fn quantize(w: &[f32], rows: usize, cols: usize, format: Format) -> Quantized {
    assert_eq!(w.len(), rows * cols, "weights are not rows x cols");
    assert!(w.iter().all(|v| v.is_finite()), "weights contain NaN or infinity");
    let mut out = Quantized::zeros(rows, cols, format);
    if w.is_empty() {
        return out;
    }
    let groups = out.groups();
    // The search takes minutes for a whole model, and every row is on its own. Small matrices are not worth a thread.
    let threads = match w.len() < 1 << 18 {
        true => 1,
        false => std::thread::available_parallelism().map_or(1, |n| n.get()),
    };
    let share = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        let parts = w
            .chunks(share * cols)
            .zip(out.w.chunks_mut(share * cols))
            .zip(out.sw.chunks_mut(share * groups))
            .zip(out.base.chunks_mut(share));
        for (((w, q), sw), base) in parts {
            let part = move || {
                let rows = w.chunks(cols).zip(q.chunks_mut(cols));
                for (((w, q), sw), base) in rows.zip(sw.chunks_mut(groups)).zip(base) {
                    *base = quantize_row(w, format, q, sw);
                }
            };
            if threads == 1 {
                part();
            } else {
                scope.spawn(part);
            }
        }
    });
    out
}

/// Fills in the whole numbers and the scales of one row, and returns its `base`.
fn quantize_row(row: &[f32], format: Format, q: &mut [i8], sw: &mut [i16]) -> f32 {
    let steps: Vec<f32> = row
        .chunks(w_group(format))
        .zip(q.chunks_mut(w_group(format)))
        .map(|(w, q)| best_step(w, format, q))
        .collect();
    let base = steps.iter().fold(0.0f32, |m, s| m.max(s.abs())) / limits(format).2;
    if base == 0.0 {
        q.fill(0);
        return base;
    }
    let groups = row.chunks(w_group(format)).zip(q.chunks_mut(w_group(format)));
    for (((w, q), sw), step) in groups.zip(sw).zip(steps) {
        *sw = settle(w, step, base, format, q);
    }
    base
}

/// See [`Quantized::from_scaled`].
pub fn from_scaled(codes: &[i8], scales: &[f32], group: usize, rows: usize, cols: usize, format: Format) -> Quantized {
    assert_eq!(codes.len(), rows * cols, "codes are not rows x cols");
    assert!(
        group > 0 && (group == cols || group.is_multiple_of(w_group(format))),
        "{format:?} cannot take groups of {group}"
    );
    let per_row = cols.div_ceil(group);
    assert_eq!(scales.len(), rows * per_row, "scales are not one per group");
    assert!(scales.iter().all(|v| v.is_finite()), "scales contain NaN or infinity");
    let mut out = Quantized::zeros(rows, cols, format);
    out.w.copy_from_slice(codes);
    let groups = out.groups();
    for r in 0..rows {
        let q = &mut out.w[r * cols..][..cols];
        // Groups that break the Q8 window rule are rounded again, from their own values, with a larger step.
        let mut again: Vec<Option<Vec<f32>>> = vec![None; groups];
        let mut steps: Vec<f32> = (0..groups)
            .map(|g| scales[r * per_row + g * w_group(format) / group])
            .collect();
        for (g, q) in q.chunks_mut(w_group(format)).enumerate() {
            if format == Format::Q8 && q8_window_peak(q) > Q8_WINDOW_MAX {
                let w: Vec<f32> = q.iter().map(|v| *v as f32 * steps[g]).collect();
                steps[g] = best_step(&w, format, q);
                again[g] = Some(w);
            }
        }
        let base = steps.iter().fold(0.0f32, |m, s| m.max(s.abs())) / limits(format).2;
        out.base[r] = base;
        if base == 0.0 {
            q.fill(0);
            continue;
        }
        for (g, q) in q.chunks_mut(w_group(format)).enumerate() {
            out.sw[r * groups + g] = match &again[g] {
                Some(w) if steps[g] != 0.0 => settle(w, steps[g], base, format, q),
                _ => (steps[g] / base).round() as i16,
            };
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------------
// f32
// ---------------------------------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    c_stride: usize,
    _s: &mut Scratch,
) {
    for i in 0..m {
        for j in 0..n {
            let mut t = 0.0f32;
            for l in 0..k {
                t = a[i * a_stride + l].mul_add(b[l * b_stride + j], t);
            }
            c[i * c_stride + j] = t;
        }
    }
}

fn depthwise_9(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    for i in 0..t {
        for c in 0..channels {
            let mut s = bias[c];
            for j in 0..9 {
                if i + j >= 4 && i + j - 4 < t {
                    s = x[(i + j - 4) * channels + c].mul_add(kernel[j * channels + c], s);
                }
            }
            y[i * channels + c] = s;
        }
    }
}

fn weighted_sum_9(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    let channels = y.len();
    for c in 0..channels {
        y[c] = (0..9).fold(bias[c], |s, i| rows[i][c].mul_add(kernel[i * channels + c], s));
    }
}

fn sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-x as f64).exp())
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v = (*v as f64 * sigmoid(*v)) as f32;
    }
}

fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    for ((g, u), y) in gate.iter().zip(up).zip(y) {
        *y = (*g as f64 * sigmoid(*g) * *u as f64) as f32;
    }
}

fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    for ((x, g), y) in x.iter().zip(gate).zip(y) {
        *y = (*x as f64 * sigmoid(*g)) as f32;
    }
}

fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_mut(cols) {
        let m = row.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
        let sum: f64 = row.iter().map(|v| (*v as f64 - m).exp()).sum();
        for v in row {
            *v = ((*v as f64 - m).exp() / sum) as f32;
        }
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    let d = weight.len();
    for (x, y) in x.chunks(d).zip(y.chunks_mut(d)) {
        let mean = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / d as f64;
        let f = 1.0 / (mean + eps as f64).sqrt();
        for ((y, x), w) in y.iter_mut().zip(x).zip(weight) {
            *y = (*x as f64 * f * *w as f64) as f32;
        }
    }
}

fn add_scaled(y: &mut [f32], x: &[f32], a: f32) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = x.mul_add(a, *y);
    }
}

fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (a, b) = x.split_at_mut(cos.len());
    for (((a, b), c), s) in a.iter_mut().zip(b).zip(cos).zip(sin) {
        (*a, *b) = (a.mul_add(*c, -(*b * s)), b.mul_add(*c, *a * s));
    }
}

fn exp(x: &mut [f32]) {
    for v in x {
        *v = v.exp();
    }
}

fn log(x: &mut [f32]) {
    for v in x {
        *v = v.ln();
    }
}

fn f32_to_f16(from: &[f32], to: &mut [u16]) {
    for (v, h) in from.iter().zip(to) {
        let sign = (v.to_bits() >> 16) as u16 & 0x8000;
        let size = v.abs() as f64;
        *h = sign
            | if v.is_nan() {
                0x7e00
            } else if size >= 65520.0 {
                0x7c00
            } else if size < 2f64.powi(-14) {
                // Whole multiples of the smallest step. 1024 of them are the smallest normal number, with the right bits.
                (size * 2f64.powi(24)).round_ties_even() as u16
            } else {
                let exponent = (v.abs().to_bits() >> 23) as i32 - 127;
                let steps = (size * 2f64.powi(10 - exponent)).round_ties_even() as u16;
                // Rounding up to 2048 steps carries into the exponent, as it should.
                (((exponent + 15) as u16) << 10) + (steps - 1024)
            };
    }
}

fn f16_to_f32(from: &[u16], to: &mut [f32]) {
    for (h, v) in from.iter().zip(to) {
        let (exponent, steps) = (*h >> 10 & 31, (*h & 1023) as f32);
        let size = match exponent {
            0 => steps * 2f32.powi(-24),
            31 if steps == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024.0 + steps) * 2f32.powi(exponent as i32 - 25),
        };
        *v = if *h & 0x8000 != 0 { -size } else { size };
    }
}

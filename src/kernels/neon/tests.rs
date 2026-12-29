//! What the shared tests in `kernels/tests.rs` cannot reach: the version without the dot product, every tile and group size,
//! and the edges of `exp` and `log`. The benchmark at the end runs with
//! `cargo test --release -- --ignored --nocapture neon_speed`.
use super::*;
use crate::kernels::scalar::quantize_x_block;
use std::hint::black_box;
use std::time::Instant;

/// Packed weights start on a cache line, as in the real thing.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.
    }
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.value()).collect()
    }
}

const NASTY: usize = 6;

/// Inputs that break careless kernels.
fn nasty(kind: usize, n: usize, random: &mut Random) -> Vec<f32> {
    let mut x = random.values(n);
    match kind {
        1 => x.fill(0.),
        // One outlier per 300 values, so that some blocks have one and some do not.
        2 => x.iter_mut().step_by(300).for_each(|x| *x = 5000.),
        // Every input at the end of the range, with the sign that adds up.
        3 => x.fill(-7.5),
        4 => x.iter_mut().for_each(|x| *x *= 1e-36),
        5 => x
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = if i % 2 == 0 { 3. } else { -3. }),
        _ => {}
    }
    x
}

/// Any whole numbers the formats allow. `extreme`: all at the end of the range, so that the sums are as large as they get.
fn weights(shape: Shape, extreme: bool, random: &mut Random) -> Quantized {
    let Shape { rows, cols, format, .. } = shape;
    // 8 bits: every window of 4 weights sums to at most 128, as the format demands.
    let (low, high, top) = if format == Format::Q4 {
        (-8i32, 7, 16384)
    } else {
        (-32, 32, 2048)
    };
    let mut pick = |low: i32, high: i32| {
        if extreme {
            low
        } else {
            low + random.below((high - low + 1) as usize) as i32
        }
    };
    Quantized {
        rows,
        cols,
        format,
        w: (0..rows * cols).map(|_| pick(low, high) as i8).collect(),
        sw: (0..rows * shape.groups()).map(|_| pick(-top, top) as i16).collect(),
        base: (0..rows).map(|r| 1e-6 * (r as f32 - 2.5)).collect(),
    }
}

/// The formula in the module text, for any group size.
fn slow_matmul(shape: Shape, w: &Quantized, x: &[f32], n: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let Shape { rows, cols, group, .. } = shape;
    let mut y = Vec::new();
    for x in x.chunks(cols).take(n) {
        let mut q = vec![0i8; cols];
        let scales: Vec<f32> = x
            .chunks(X_BLOCK)
            .zip(q.chunks_mut(X_BLOCK))
            .map(|(x, q)| quantize_x_block(x, q))
            .collect();
        for r in 0..rows {
            let mut total = 0f32;
            for (b, scale) in scales.iter().enumerate() {
                let sum: i64 = (b * X_BLOCK..((b + 1) * X_BLOCK).min(cols))
                    .map(|c| q[c] as i64 * w.w[r * cols + c] as i64 * w.sw[r * shape.groups() + c / group] as i64)
                    .sum();
                total = (i32::try_from(sum).unwrap() as f32).mul_add(*scale, total);
            }
            y.push(total.mul_add(w.base[r], bias.map_or(0., |b| b[r])));
        }
    }
    y
}

fn packed(shape: Shape, w: &Quantized) -> Vec<Line> {
    let mut lines = vec![Line([0; 64]); shape.byte_len().div_ceil(64)];
    pack(shape, w, &mut bytes_mut(&mut lines)[..shape.byte_len()]);
    lines
}

fn bytes_mut(lines: &mut [Line]) -> &mut [u8] {
    // SAFETY: a line is 64 plain bytes without padding.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * 64) }
}

fn bytes(lines: &[Line]) -> &[u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * 64) }
}

#[test]
fn neon_matmul_in_every_variant() {
    let mut random = Random(0x1234_5678_9abc_def1);
    let mut buffers = Buffers::default();
    let mut shapes = vec![
        (1, 1, 1),
        (8, 128, 0),
        (0, 5, 3),
        (9, 129, 105),
        (16, 768, 9),
        (17, 1024, 1),
        (3, 131, 104),
    ];
    for _ in 0..200 {
        shapes.push((1 + random.below(40), 1 + random.below(420), random.below(30)));
    }
    for (case, &(rows, cols, n)) in shapes.iter().enumerate() {
        for format in [Format::Q8, Format::Q4] {
            let group = if format == Format::Q4 {
                X_BLOCK
            } else {
                [16, 32, 64, 128][case % 4]
            };
            let kind = case % NASTY;
            let x = nasty(kind, n * cols, &mut random);
            let bias = (case % 3 > 0).then(|| random.values(rows));
            for step in [4, 8] {
                let shape = Shape {
                    rows,
                    cols,
                    format,
                    group,
                    step,
                };
                let w = weights(shape, kind == 3, &mut random);
                let data = packed(shape, &w);
                let data = &bytes(&data)[..shape.byte_len()];
                let want = slow_matmul(shape, &w, &x, n, bias.as_deref());
                for choice in choices(step) {
                    let mut y = vec![f32::NAN; n * rows];
                    matmul_as(shape, data, &x, n, bias.as_deref(), &mut y, &mut buffers, choice);
                    if let Some(i) = (0..y.len()).find(|&i| y[i].to_bits() != want[i].to_bits()) {
                        panic!(
                            "{shape:?} x{n} kind {kind} {choice:?}: value {i} is {}, not {}",
                            y[i], want[i]
                        );
                    }
                }
            }
        }
    }
}

/// Every variant this CPU can run on weights in steps of `step` inputs.
fn choices(step: usize) -> Vec<Choice> {
    let mut all = Vec::new();
    for kind in [Kind::Plain, Kind::Dot, Kind::Matrix] {
        if kind.supported() && kind.step() == step {
            for tile in 1..=TILE {
                all.push(Choice { kind, tile });
            }
        }
    }
    all
}

/// The shorter way to a sigmoid and to the weights of the attention gives the bits of the plain one.
#[test]
fn neon_exponentials_keep_their_bits() {
    let four = |x: float32x4_t| -> [u32; 4] {
        let mut y = [0f32; 4];
        // SAFETY: NEON is part of every 64-bit ARM target, and `y` has 4 values.
        unsafe { vst1q_f32(y.as_mut_ptr(), x) };
        y.map(f32::to_bits)
    };
    let plain_sigmoid = |x: float32x4_t| {
        // SAFETY: NEON is part of every 64-bit ARM target.
        unsafe {
            let (one, end) = (vdupq_n_f32(1.), vdupq_n_f32(SIGMOID_END));
            let (n, e) = split_exp(vnegq_f32(vmaxq_f32(vminq_f32(x, end), vnegq_f32(end))));
            vdivq_f32(one, vfmaq_f32(one, e, power(n)))
        }
    };
    let mut random = Random(5);
    for i in 0..3_000_000u32 {
        // Every size from tiny to far outside, and a fine walk through the middle.
        let x = match i % 3 {
            0 => random.value() * 100.,
            1 => random.value() * 8.,
            _ => f32::from_bits((random.next() >> 32) as u32),
        };
        if x.is_nan() {
            continue;
        }
        // SAFETY: NEON is part of every 64-bit ARM target.
        unsafe {
            let all = vdupq_n_f32(x);
            assert_eq!(four(sigmoid4(all)), four(plain_sigmoid(all)), "sigmoid of {x}");
            let low = vmaxq_f32(all, vdupq_n_f32(-SIGMOID_END));
            assert_eq!(
                four(silu4(all)),
                four(vmulq_f32(low, plain_sigmoid(all))),
                "silu of {x}"
            );
            if (EXP_LOW..=0.).contains(&x) {
                assert_eq!(four(exp4_or_tiny(all)), four(exp4_below_zero(all)), "e^{x}");
            }
        }
    }
}

/// q = softmax(q * k^T) * v for one row, in f64.
fn slow_attention(q: &[f32], k: &[f32], v: &[f32], stride: usize, t: usize) -> (Vec<f64>, Vec<f64>) {
    let row = |x: &[f32], i: usize| x[i * stride..][..q.len()].to_vec();
    let scores: Vec<f64> = (0..t)
        .map(|i| row(k, i).iter().zip(q).map(|(k, q)| *k as f64 * *q as f64).sum())
        .collect();
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = scores.iter().map(|s| (s - max).exp()).sum();
    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp() / sum).collect();
    let mut y = vec![0f64; q.len()];
    for i in 0..t {
        y.iter_mut()
            .zip(row(v, i))
            .for_each(|(y, v)| *y += weights[i] * v as f64);
    }
    (y, weights)
}

#[test]
fn neon_attention() {
    let mut random = Random(2024);
    let mut buffers = Buffers::default();
    let mut shapes = vec![
        (0, 96, 3),
        (5, 96, 0),
        (1, 16, 1),
        (438, 96, 33),
        (161, 96, 24),
        (300, 128, 1),
        (17, 128, 6),
    ];
    for _ in 0..120 {
        shapes.push((
            1 + random.below(90),
            [16, 32, 96, 128, 5, 20][random.below(6)],
            random.below(60),
        ));
    }
    for (t, head, n) in shapes {
        let stride = head + random.below(9);
        let mut rows =
            |n: usize, size: f32| -> Vec<f32> { random.values(n * stride).iter().map(|x| x * size).collect() };
        // Scores of up to about 20, as in the model.
        let (q, k, v) = (rows(n, 1.), rows(t, 60. / head as f32), rows(t, 3.));
        for half in [false, true] {
            if half && !(head % 16 == 0 && is_aarch64_feature_detected!("fp16")) {
                continue;
            }
            let mut packed = vec![f32::NAN; attention_len_as(t, head, half)];
            if half {
                pack_half(&k, stride, &v, stride, 0..t, t, head, &mut packed);
            } else {
                pack_full(&k, stride, &v, stride, 0..t, t, head, &mut packed);
            }
            let (mut all, mut seen) = (q.clone(), vec![1f32; t]);
            attention_as(
                &packed,
                t,
                head,
                &mut all,
                stride,
                n,
                Some(&mut seen),
                &mut buffers,
                half,
            );

            let tolerance = if half { 0.1 } else { 3e-5 };
            let mut last = vec![0f64; t];
            for r in 0..n {
                let (want, weights) = slow_attention(&q[r * stride..][..head], &k, &v, stride, t);
                for (got, want) in all[r * stride..][..head].iter().zip(&want) {
                    assert!(
                        (*got as f64 - want).abs() <= tolerance,
                        "t {t} head {head} n {n} half {half}: {got}, not {want}"
                    );
                }
                assert!(
                    all[r * stride + head..(r + 1) * stride] == q[r * stride + head..(r + 1) * stride],
                    "wrote beside"
                );
                last = weights;
            }
            for (got, want) in seen.iter().zip(&last) {
                assert!(
                    (*got as f64 - 1. - want).abs() <= tolerance,
                    "seen {got}, not 1 + {want}"
                );
            }

            // Any part of the rows gives the same bits.
            let mut parts = q.clone();
            let mut at = 0;
            while at < n {
                let m = (1 + random.below(30)).min(n - at);
                attention_as(
                    &packed,
                    t,
                    head,
                    &mut parts[at * stride..],
                    stride,
                    m,
                    None,
                    &mut buffers,
                    half,
                );
                at += m;
            }
            assert!(
                parts.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()),
                "t {t} head {head} n {n} half {half}"
            );
        }
    }
}

/// The way the engine did it with `gemm_f32`: turn the keys, then blocks of 32 queries.
fn attention_before(
    k: &[f32],
    v: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    stride: usize,
    n: usize,
    turned: &mut [f32],
    scores: &mut [f32],
    buffers: &mut Buffers,
) {
    for (n, row) in k.chunks_exact(stride).enumerate() {
        for (d, &x) in row[..head].iter().enumerate() {
            turned[d * t + n] = x;
        }
    }
    for first in (0..n).step_by(32) {
        let m = 32.min(n - first);
        let (q, scores) = (&mut q[first * stride..], &mut scores[..m * t]);
        gemm_f32(m, t, head, q, stride, turned, t, scores, t, buffers);
        softmax_rows(scores, t);
        gemm_f32(m, head, t, scores, t, v, stride, q, stride, buffers);
    }
}

fn attention_speed(random: &mut Random, buffers: &mut Buffers) {
    println!("-- attention of one head, everything included; multiply-adds of the two products");
    for (what, t, head, stride, n) in [
        ("encoder", 125, 96, 768, 125),
        ("encoder", 317, 96, 768, 317),
        ("encoder", 438, 96, 768, 438),
        ("live", 161, 96, 768, 24),
        ("cross", 317, 128, 1024, 1),
        ("cross", 317, 128, 1024, 6),
    ] {
        let (k, v, start) = (
            random.values(t * stride),
            random.values(t * stride),
            random.values(n * stride),
        );
        let work = (2 * t * head * n) as f64;
        let name = format!("{what} t {t} head {head} n {n}");
        let mut q = start.clone();
        let (mut turned, mut scores) = (vec![0.; t * head], vec![0.; 32 * t]);
        report(&format!("{name}: gemm_f32"), work, 0., || {
            q.copy_from_slice(&start);
            attention_before(
                &k,
                &v,
                t,
                head,
                black_box(&mut q),
                stride,
                n,
                &mut turned,
                &mut scores,
                buffers,
            );
        });
        for half in [false, true] {
            let mut packed = vec![0.; attention_len_as(t, head, half)];
            let kind = if half { "halves" } else { "f32" };
            // For the decoder the clip is prepared once and used for every token, so preparing is not counted there.
            let once = what == "cross";
            let prepare = |packed: &mut [f32]| match half {
                true => pack_half(&k, stride, &v, stride, 0..t, t, head, packed),
                false => pack_full(&k, stride, &v, stride, 0..t, t, head, packed),
            };
            prepare(&mut packed);
            report(&format!("{name}: {kind}"), work, 0., || {
                if !once {
                    prepare(black_box(&mut packed));
                }
                q.copy_from_slice(&start);
                attention_as(&packed, t, head, black_box(&mut q), stride, n, None, buffers, half);
            });
        }
    }
}

#[test]
fn neon_exp_and_log() {
    let mut x: Vec<f32> = (-900_000..900_000).map(|i| i as f32 * 1e-4).collect();
    x.extend([
        f32::NEG_INFINITY,
        f32::INFINITY,
        -200.,
        200.,
        0.,
        -0.,
        88.7228,
        -87.3365,
    ]);
    let mut y = x.clone();
    exp(&mut y);
    for (x, y) in x.iter().zip(&y) {
        let want = (*x as f64).exp();
        if want > f32::MAX as f64 {
            assert_eq!(*y, f32::INFINITY, "e^{x}");
        } else if want < f32::MIN_POSITIVE as f64 {
            assert!(*y >= 0. && *y <= 1.2e-38, "e^{x} is {y}");
        } else {
            assert!((*y as f64 - want).abs() <= 3e-7 * want, "e^{x} is {y}, not {want}");
        }
    }
    let mut bad = [f32::NAN, 1.];
    exp(&mut bad);
    assert!(bad[0].is_nan() && bad[1].is_finite());

    let mut x: Vec<f32> = (1..0x7f80_0000u32).step_by(1021).map(f32::from_bits).collect();
    x.extend((0..200_000).map(|i| 0.9 + i as f32 * 1e-6));
    let mut y = x.clone();
    log(&mut y);
    for (x, y) in x.iter().zip(&y) {
        let want = (*x as f64).ln();
        assert!(
            (*y as f64 - want).abs() <= 3e-7 * want.abs() + 1e-12,
            "ln {x} is {y}, not {want}"
        );
    }
    let mut edges = [0., f32::INFINITY, -1., f32::NAN, 1.];
    log(&mut edges);
    assert!(edges[0] == f32::NEG_INFINITY && edges[1] == f32::INFINITY && edges[2].is_nan() && edges[3].is_nan());
    assert_eq!(edges[4], 0.);
}

// ---------------------------------------------------------------------------------------------------------------------

/// Clock rate right now, from a chain of additions that each wait for the last: one cycle each on every ARM core.
///
/// Never inlined: the compiler does not see that `.rept` repeats a line. With many copies of this in the long benchmark below, a
/// jump of its own did not reach any more, and the tests did not compile without `--release`.
#[inline(never)]
fn cycles_per_second() -> f64 {
    let rounds = 200_000u64;
    let start = Instant::now();
    // SAFETY: only counts in registers.
    unsafe {
        std::arch::asm!(
            "2:",
            ".rept 100",
            "add {a}, {a}, {b}",
            ".endr",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            a = inout(reg) 1u64 => _,
            b = in(reg) 3u64,
            n = inout(reg) rounds => _,
        );
    }
    rounds as f64 * 100. / start.elapsed().as_secs_f64()
}

/// Swap in use in MB, and how many pages this Mac has moved to or from it since it started.
fn swap_now() -> (f64, u64) {
    let run = |program: &str, args: &[&str]| {
        let out = std::process::Command::new(program).args(args).output();
        out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    };
    let used = run("sysctl", &["-n", "vm.swapusage"]);
    let used = used
        .split("used = ")
        .nth(1)
        .and_then(|t| t.split('M').next()?.parse().ok())
        .unwrap_or(0.);
    let pages = run("vm_stat", &[]);
    let pages = pages
        .lines()
        .filter(|l| l.starts_with("Swapins") || l.starts_with("Swapouts"));
    (
        used,
        pages
            .filter_map(|l| l.rsplit(' ').next()?.trim_end_matches('.').parse::<u64>().ok())
            .sum(),
    )
}

/// Best of nine runs of about 30 ms each, with the clock measured beside each run. When the machine swapped meanwhile, the
/// whole measurement is taken again, up to four times, and the line says if it never got a quiet moment. Out of line like the clock.
#[inline(never)]
fn report(name: &str, work: f64, limit: f64, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    f();
    let times = (0.03 / start.elapsed().as_secs_f64().max(1e-9)).ceil().max(1.);
    for attempt in 1..=4 {
        let (_, before) = swap_now();
        let (mut rate, mut per_cycle) = (0f64, 0f64);
        for _ in 0..9 {
            let clock = cycles_per_second();
            let start = Instant::now();
            for _ in 0..times as usize {
                f();
            }
            let now = work * times / start.elapsed().as_secs_f64();
            let clock = clock.max(cycles_per_second());
            if now > rate {
                (rate, per_cycle) = (now, now / clock);
            }
        }
        let (used, after) = swap_now();
        let moved = after.saturating_sub(before);
        if moved > 0 && attempt < 4 {
            continue;
        }
        let share = if limit > 0. {
            format!("{:5.1}% of {limit}", 100. * per_cycle / limit)
        } else {
            String::new()
        };
        println!(
            "{name:<66} {:8.2} G/s {per_cycle:7.2} per cycle {share:<14} swap {used:.0} MB, {moved} pages moved, try {attempt}",
            rate / 1e9
        );
        return;
    }
}

/// Times one instruction (`\\r` is the running sum) that does `$work` multiply-adds.
macro_rules! peak {
    ($name:literal, $line:literal, $work:expr, $limit:expr) => {
        report($name, 200_000. * 24. * $work, $limit, || {
            // SAFETY: only computes in registers, and the CPU has the instruction: every Mac has the first ones, and the
            // caller asked for the others.
            unsafe {
                std::arch::asm!(
                    ".arch_extension dotprod",
                    "movi v30.16b, #0",
                    "movi v31.16b, #0",
                    "2:",
                    ".irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23",
                    $line,
                    ".endr",
                    "subs {n:w}, {n:w}, #1",
                    "b.ne 2b",
                    n = inout(reg) 200_000u64 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                    out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                    out("v21") _, out("v22") _, out("v23") _, out("v30") _, out("v31") _,
                );
            }
        });
    };
}

#[test]
#[ignore = "a benchmark"]
fn neon_speed() {
    // Four 128-bit units on the Apple cores. A Graviton 3 has four as well, a Graviton 2, Ampere Altra or A76 has two.
    let units: f64 = std::env::var("NEON_UNITS")
        .ok()
        .and_then(|u| u.parse().ok())
        .unwrap_or(4.);
    let (int8, single, half) = (16. * units, 4. * units, 8. * units);
    let mut random = Random(42);
    let mut buffers = Buffers::default();
    println!("clock {:.2} GHz, multiply-adds:", cycles_per_second() / 1e9);
    println!("-- what the CPU can do: 24 independent sums, no memory");
    peak!("sdot by element", "sdot v\\r\\().4s, v30.16b, v31.4b[1]", 16., int8);
    peak!("sdot by vector", "sdot v\\r\\().4s, v30.16b, v31.16b", 16., int8);
    if matrix_supported() {
        peak!(
            "smmla",
            ".arch_extension i8mm\nsmmla v\\r\\().4s, v30.16b, v31.16b",
            32.,
            2. * int8
        );
    }
    peak!("fmla f32 by element", "fmla v\\r\\().4s, v30.4s, v31.s[1]", 4., single);
    peak!(
        "fmla f16 by vector",
        ".arch_extension fp16\nfmla v\\r\\().8h, v30.8h, v31.8h",
        8.,
        half
    );
    peak!("mla i32", "mla v\\r\\().4s, v30.4s, v31.4s", 4., single);
    if std::env::var("NEON_ONLY_ATTENTION").is_ok() {
        attention_speed(&mut random, &mut buffers);
        let (start, mut x) = (random.values(24 * 317), vec![0.; 24 * 317]);
        report("softmax_rows 24 x 317, values", (24 * 317) as f64, 0., || {
            x.copy_from_slice(&start);
            softmax_rows(black_box(&mut x), 317);
        });
        let (gate, up, mut y) = (random.values(2304), random.values(2304), vec![0.; 2304]);
        report("swiglu 2304, values", 2304., 0., || {
            swiglu(black_box(&gate), &up, &mut y);
            black_box(&mut y);
        });
        return;
    }
    if std::env::var("NEON_ONLY_PEAK").is_ok() {
        return;
    }

    let mut integer = |rows: usize, cols: usize, n: usize, format, group, choice: Choice, copies: usize| {
        let shape = Shape {
            rows,
            cols,
            format,
            group,
            step: choice.kind.step(),
        };
        let w = weights(shape, false, &mut random);
        let data = vec![packed(shape, &w); copies];
        let x = random.values(n * cols);
        let mut y = vec![0.; n * rows];
        let bias = vec![0.5; rows];
        let Choice { kind, tile } = choice;
        let label = format!(
            "{cols}->{rows} x{n} {format:?}/{group} {kind:?} tile {tile}{}",
            if copies > 1 { " from memory" } else { "" },
        );
        let limit = if kind == Kind::Matrix { 2. * int8 } else { int8 };
        report(&label, (rows * cols * n * copies) as f64, limit, || {
            for data in &data {
                let data = &bytes(data)[..shape.byte_len()];
                matmul_as(shape, data, black_box(&x), n, Some(&bias), &mut y, &mut buffers, choice);
                black_box(&mut y);
            }
        });
    };
    let both = [Format::Q8, Format::Q4];
    // NEON_STEP=8 times only the matrix product.
    let only: Option<usize> = std::env::var("NEON_STEP").ok().and_then(|s| s.parse().ok());
    for step in [4, 8] {
        let best = |format| Choice::best(step, format);
        let kind = best(Format::Q8).kind;
        if !kind.supported() || only.is_some_and(|only| only != step) {
            continue;
        }
        println!("-- {kind:?}: the variants, 768->2304 x125");
        for format in both {
            for tile in 1..=8 {
                integer(
                    2304,
                    768,
                    125,
                    format,
                    w_group(format),
                    Choice { tile, ..best(format) },
                    1,
                );
            }
        }
        for group in [16, 64, 128] {
            integer(2304, 768, 125, Format::Q8, group, best(Format::Q8), 1);
        }
        println!("-- {kind:?}: the big products");
        for format in both {
            for (cols, rows) in [(768, 2304), (2304, 768), (768, 768), (768, 1536)] {
                for n in [12, 125, 437] {
                    integer(rows, cols, n, format, w_group(format), best(format), 1);
                }
            }
        }
        println!("-- {kind:?}: live blocks, first from the cache, then with 64 MB of weights or more");
        for n in [6, 8, 9, 12, 16, 20, 25] {
            for copies in [1, 36] {
                integer(2304, 768, n, Format::Q8, w_group(Format::Q8), best(Format::Q8), copies);
            }
            for copies in [1, 72] {
                integer(2304, 768, n, Format::Q4, w_group(Format::Q4), best(Format::Q4), copies);
            }
        }
        println!("-- {kind:?}: one row from the cache");
        for format in both {
            integer(64, 1024, 1, format, w_group(format), best(format), 1);
        }
        println!("-- {kind:?}: one row with more weights than any cache holds");
        let big = vec![1u64; 12 << 20];
        report("reading 96 MB, bytes", 96. * 1048576., 0., || {
            // SAFETY: NEON is part of every 64-bit ARM target, and each part holds the 64 bytes that are read.
            let all = black_box(&big[..]).as_chunks::<8>().0.iter().fold(
                [unsafe { vdupq_n_u64(0) }; 4],
                |mut all, x| unsafe {
                    for i in 0..4 {
                        all[i] = veorq_u64(all[i], vld1q_u64(x.as_ptr().add(i * 2)));
                    }
                    all
                },
            );
            black_box(all);
        });
        drop(big);
        for (format, more) in [(Format::Q8, 1), (Format::Q4, 2)] {
            for (cols, rows, copies) in [(1024, 3072, 24), (3072, 1024, 24), (1024, 1024, 72), (1024, 16384, 4)] {
                integer(rows, cols, 1, format, w_group(format), best(format), copies * more);
            }
        }
    }
    if std::env::var("NEON_ONLY_INTEGER").is_ok() {
        return;
    }

    println!("-- f32 products");
    let mut random = Random(43);
    let mut buffers = Buffers::default();
    for t in [12, 125, 437] {
        for (what, m, n, k) in [("scores", t, t, 96), ("values", t, 96, t)] {
            let (a, b, mut c) = (random.values(m * k), random.values(k * n), vec![0.; m * n]);
            report(
                &format!("gemm_f32 {what} {m} x {k} x {n}"),
                (m * n * k) as f64,
                single,
                || {
                    gemm_f32(m, n, k, black_box(&a), k, &b, n, &mut c, n, &mut buffers);
                    black_box(&mut c);
                },
            );
        }
    }
    let (w, x, mut y) = (
        random.values(2304 * 768),
        random.values(125 * 768),
        vec![0.; 125 * 2304],
    );
    let packed = Packed::from_f32_with(&BACKEND, &w, 2304, 768, Format::F32);
    let mut scratch = crate::kernels::Scratch::new();
    report("matmul f32 768->2304 x125", (2304 * 768 * 125) as f64, single, || {
        crate::kernels::matmul(&packed, black_box(&x), 125, None, &mut y, &mut scratch);
        black_box(&mut y);
    });
    report("matmul f32 768->2304 x1", (2304 * 768) as f64, single, || {
        crate::kernels::matmul(&packed, black_box(&x[..768]), 1, None, &mut y[..2304], &mut scratch);
        black_box(&mut y);
    });
    let (w, x9, offset) = (random.values(256 * 9), random.values(64 * 9), random.values(256));
    let packed = Packed::from_f32_with(&BACKEND, &w, 256, 9, Format::F32);
    let mut y = vec![0.; 64 * 256];
    report("matmul f32 9->256 x64 with bias", (256 * 9 * 64) as f64, single, || {
        crate::kernels::matmul(&packed, black_box(&x9), 64, Some(&offset), &mut y, &mut scratch);
        black_box(&mut y);
    });
    // One query over 60 tokens, as in the decoder: scores, then sums.
    let (a, b, mut c) = (random.values(128), random.values(128 * 128), vec![0.; 128]);
    report(
        "gemm_f32 1 x 128 x 60 and 1 x 60 x 128",
        (2 * 128 * 60) as f64,
        single,
        || {
            gemm_f32(1, 60, 128, black_box(&a), 128, &b, 64, &mut c, 60, &mut buffers);
            gemm_f32(1, 128, 60, black_box(&a), 60, &b, 128, &mut c, 128, &mut buffers);
            black_box(&mut c);
        },
    );
    let (kernel, bias) = (random.values(9 * 768), random.values(768));
    let mut y = vec![0.; 125 * 768];
    report("depthwise_9 125 x 768", (125 * 768 * 9) as f64, single, || {
        depthwise_9(black_box(&x), 125, 768, &kernel, &bias, &mut y);
        black_box(&mut y);
    });

    attention_speed(&mut random, &mut buffers);
    println!("-- values, not multiply-adds");
    let (row, mut half, mut back) = (random.values(768), vec![0u16; 768], vec![0f32; 768]);
    report("f32_to_f16 768", 768., 0., || {
        f32_to_f16(black_box(&row), black_box(&mut half))
    });
    report("f16_to_f32 768", 768., 0., || {
        f16_to_f32(black_box(&half), black_box(&mut back))
    });
    let (gate, up, mut y) = (random.values(2304), random.values(2304), vec![0.; 2304]);
    report("swiglu 2304", 2304., 0., || {
        swiglu(black_box(&gate), &up, &mut y);
        black_box(&mut y);
    });
    report("silu 2304", 2304., 0., || {
        y.copy_from_slice(&gate);
        silu(black_box(&mut y));
    });
    report("log 2304", 2304., 0., || {
        y.iter_mut().zip(&gate).for_each(|(y, g)| *y = g + 2.);
        log(black_box(&mut y));
    });
    report("rms_norm 2304", 2304., 0., || {
        rms_norm(black_box(&gate), &up, 1e-10, &mut y);
        black_box(&mut y);
    });
    report("softmax_rows 8 x 288", 2304., 0., || {
        y.copy_from_slice(&gate);
        softmax_rows(black_box(&mut y), 288);
    });
}

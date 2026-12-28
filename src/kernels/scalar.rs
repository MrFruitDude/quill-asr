//! The slow, obviously right versions.
//!
//! STUB: from the first commit on this file belongs to `kernels-x86`.

pub fn matmul_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    for (x, y) in x.chunks_exact(cols).zip(y.chunks_exact_mut(rows)) {
        for (r, (w, y)) in w.chunks_exact(cols).zip(y).enumerate() {
            *y = dot(w, x) + bias.map_or(0., |b| b[r]);
        }
    }
}

/// Eight running sums, so that a compiler can use whatever vectors it has.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    for (a, b) in a8.iter().zip(b8) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    c_stride: usize,
) {
    for i in 0..m {
        let c = &mut c[i * c_stride..][..n];
        c.fill(0.);
        for p in 0..k {
            add_scaled(c, &b[p * b_stride..][..n], a[i * a_stride + p]);
        }
    }
}

pub fn depthwise_9(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), t * channels);
    assert_eq!(y.len(), t * channels);
    assert_eq!(kernel.len(), 9 * channels);
    for (i, y) in y.chunks_exact_mut(channels).enumerate() {
        y.copy_from_slice(bias);
        for (tap, kernel) in kernel.chunks_exact(channels).enumerate() {
            // Output frame i sees input frames i - 4 to i + 4. Frames outside the clip count as zero.
            if i + tap >= 4 && i + tap - 4 < t {
                let x = &x[(i + tap - 4) * channels..][..channels];
                for ((y, x), k) in y.iter_mut().zip(x).zip(kernel) {
                    *y += x * k;
                }
            }
        }
    }
}

pub fn weighted_sum_9(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    let channels = y.len();
    assert_eq!(kernel.len(), 9 * channels);
    y.copy_from_slice(bias);
    for (x, kernel) in rows.iter().zip(kernel.chunks_exact(channels)) {
        for ((y, x), k) in y.iter_mut().zip(*x).zip(kernel) {
            *y += x * k;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub fn silu(x: &mut [f32]) {
    for x in x {
        *x *= sigmoid(*x);
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    assert!(gate.len() == y.len() && up.len() == y.len());
    for ((g, u), y) in gate.iter().zip(up).zip(y) {
        *y = g * sigmoid(*g) * u;
    }
}

pub fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    assert!(gate.len() == y.len() && x.len() == y.len());
    for ((x, g), y) in x.iter().zip(gate).zip(y) {
        *y = x * sigmoid(*g);
    }
}

pub fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_exact_mut(cols) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.;
        for x in row.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        for x in row {
            *x /= sum;
        }
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    let width = weight.len();
    for (x, y) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        let scale = 1. / (dot(x, x) / width as f32 + eps).sqrt();
        for ((x, w), y) in x.iter().zip(weight).zip(y) {
            *y = x * scale * w;
        }
    }
}

pub fn add_scaled(y: &mut [f32], x: &[f32], scale: f32) {
    assert_eq!(x.len(), y.len());
    for (y, x) in y.iter_mut().zip(x) {
        *y += scale * x;
    }
}

pub fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (a, b) = x.split_at_mut(cos.len());
    assert_eq!(a.len(), b.len());
    for (((a, b), c), s) in a.iter_mut().zip(b).zip(cos).zip(sin) {
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

pub fn exp(x: &mut [f32]) {
    for x in x {
        *x = x.exp();
    }
}

pub fn log(x: &mut [f32]) {
    for x in x {
        *x = x.ln();
    }
}

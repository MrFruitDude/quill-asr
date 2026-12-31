//! Small functions of the Zipformer, written once for all CPUs: loops over fixed-size pieces that the compiler turns into vector code.
//! x86-64 gets a second copy for AVX2, chosen when it runs. Every product is fused with its sum, so both copies give the same bits.
use std::f32::consts::{LN_2, LOG2_E};

/// Values that are worked on side by side.
const LANES: usize = 16;

#[cfg(target_arch = "x86_64")]
fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

macro_rules! for_every_cpu {
    ($($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $type:ty),* $(,)?) $body:block)*) => {$(
        $(#[$doc])*
        pub fn $name($($arg: $type),*) {
            #[inline(always)]
            fn plain($($arg: $type),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn wide($($arg: $type),*) {
                    plain($($arg),*)
                }
                if supported() {
                    // SAFETY: this CPU has what `wide` was compiled for.
                    return unsafe { wide($($arg),*) };
                }
            }
            plain($($arg),*)
        }
    )*};
}

/// e^x within 4 ulp, for x between -87.33 and 88.37. Beyond that it stays at the value of the nearer end.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.33, 88.37);
    // Adding 1.5 * 2^23 rounds to a whole number n and leaves it in the lowest bits.
    let shifted = x.mul_add(LOG2_E, 12_582_912.0);
    let n = shifted - 12_582_912.0;
    let r = (-n).mul_add(LN_2, x);
    let mut p = 8.290_272e-3f32;
    for k in [4.189_816e-2, 0.166_676_39, 0.499_991_48, 0.999_999_7, 1.0f32] {
        p = r.mul_add(p, k);
    }
    // Times 2^n: n goes straight into the exponent.
    f32::from_bits(p.to_bits().wrapping_add(shifted.to_bits() << 23))
}

/// ln(x) for positive, normal x.
#[inline(always)]
fn ln(x: f32) -> f32 {
    // x = m * 2^e with m between sqrt(1/2) and sqrt(2).
    let shifted = x.to_bits().wrapping_sub(0x3f35_04f3) as i32;
    let e = (shifted >> 23) as f32;
    let f = f32::from_bits((shifted as u32 & 0x007f_ffff) + 0x3f35_04f3) - 1.0;
    let z = f * f;
    let mut p = 7.037_683_6e-2f32;
    for k in [
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_7e-1,
        2.000_071_4e-1,
        -2.499_999_4e-1,
        0.333_333_3f32,
    ] {
        p = p.mul_add(f, k);
    }
    let y = e.mul_add(-2.121_944_4e-4, p * f * z);
    let y = (-0.5f32).mul_add(z, y);
    e.mul_add(0.693_359_4, f + y)
}

/// ln(1 + e^(x - shift)) - 0.08 x - down
#[inline(always)]
fn swoosh(x: f32, shift: f32, down: f32) -> f32 {
    let u = x - shift;
    // Beyond the reach of `exp` the logarithm is u itself.
    let soft = ln(1.0 + exp(u)).max(u);
    x.mul_add(-0.08, soft) - down
}

for_every_cpu! {
    /// SwooshL, in place: ln(1 + e^(x - 4)) - 0.08 x - 0.035
    pub fn swoosh_l(x: &mut [f32]) {
        x.iter_mut().for_each(|x| *x = swoosh(*x, 4.0, 0.035));
    }

    /// SwooshR, in place: ln(1 + e^(x - 1)) - 0.08 x - 0.313261687
    pub fn swoosh_r(x: &mut [f32]) {
        x.iter_mut().for_each(|x| *x = swoosh(*x, 1.0, 0.313_261_7));
    }

    /// y = v * tanh(s)
    pub fn times_tanh(v: &[f32], s: &[f32], y: &mut [f32]) {
        assert!(v.len() == y.len() && s.len() == y.len());
        for ((y, v), s) in y.iter_mut().zip(v).zip(s) {
            // tanh(s) = 1 - 2 / (1 + e^2s)
            *y = v * (1.0 - 2.0 / (1.0 + exp(2.0 * s)));
        }
    }

    /// y = tanh(a + b)
    pub fn tanh_sum(a: &[f32], b: &[f32], y: &mut [f32]) {
        assert!(a.len() == y.len() && b.len() == y.len());
        for ((y, a), b) in y.iter_mut().zip(a).zip(b) {
            *y = 1.0 - 2.0 / (1.0 + exp(2.0 * (a + b)));
        }
    }

    /// x *= y
    pub fn times(x: &mut [f32], y: &[f32]) {
        assert_eq!(x.len(), y.len());
        x.iter_mut().zip(y).for_each(|(x, y)| *x *= y);
    }

    /// For every row of x: x * scale / sqrt(mean((x - bias)^2))
    pub fn bias_norm(x: &mut [f32], bias: &[f32], scale: f32) {
        let width = bias.len();
        assert!(width > 0 && x.len().is_multiple_of(width));
        for x in x.chunks_exact_mut(width) {
            let mut sums = [0f32; LANES];
            let ((xs, x_rest), (bs, b_rest)) = (x.as_chunks::<LANES>(), bias.as_chunks::<LANES>());
            for (x, b) in xs.iter().zip(bs) {
                for i in 0..LANES {
                    let d = x[i] - b[i];
                    sums[i] = d.mul_add(d, sums[i]);
                }
            }
            let rest = x_rest.iter().zip(b_rest).map(|(x, b)| (x - b) * (x - b));
            let sum = sums.iter().sum::<f32>() + rest.sum::<f32>();
            let by = scale / (sum / width as f32).sqrt();
            x.iter_mut().for_each(|x| *x *= by);
        }
    }

    /// For every row: y = from + (y - from) * scale
    pub fn bypass(y: &mut [f32], from: &[f32], scale: &[f32]) {
        let width = scale.len();
        assert!(width > 0 && y.len() == from.len() && y.len().is_multiple_of(width));
        for (y, from) in y.chunks_exact_mut(width).zip(from.chunks_exact(width)) {
            for ((y, from), scale) in y.iter_mut().zip(from).zip(scale) {
                *y = (*y - from).mul_add(*scale, *from);
            }
        }
    }

    /// y[i] += the sum over j of by[j] * rows[j][i]
    pub fn add_four(y: &mut [f32], rows: [&[f32]; 4], by: [f32; 4]) {
        let n = y.len();
        let [a, b, c, d] = rows.map(|r| &r[..n]);
        for i in 0..n {
            let s = by[0].mul_add(a[i], y[i]);
            let s = by[1].mul_add(b[i], s);
            let s = by[2].mul_add(c[i], s);
            y[i] = by[3].mul_add(d[i], s);
        }
    }

    /// y[c] += the sum over i of x[i][c] * weights[i][c], where x and `weights` have rows as long as y: a part of a depthwise convolution.
    pub fn add_taps(y: &mut [f32], x: &[f32], weights: &[f32]) {
        let width = y.len();
        assert!(width > 0 && x.len() == weights.len() && x.len().is_multiple_of(width));
        const WIDE: usize = 2 * LANES;
        let (whole, rest) = y.as_chunks_mut::<WIDE>();
        for (i, y) in whole.iter_mut().enumerate() {
            let from = i * WIDE;
            let mut sums = *y;
            for (x, w) in x.chunks_exact(width).zip(weights.chunks_exact(width)) {
                let (x, w) = (&x[from..from + WIDE], &w[from..from + WIDE]);
                for c in 0..WIDE {
                    sums[c] = x[c].mul_add(w[c], sums[c]);
                }
            }
            *y = sums;
        }
        let from = width - rest.len();
        for (c, y) in (from..).zip(rest) {
            let taps = x.chunks_exact(width).zip(weights.chunks_exact(width));
            *y = taps.fold(*y, |s, (x, w)| x[c].mul_add(w[c], s));
        }
    }

    /// Columns `from..from + width` of `x`, whose rows have `stride` values, become the rows of `y`. y has `width` x n values.
    pub fn turn(x: &[f32], stride: usize, from: usize, width: usize, y: &mut [f32]) {
        let n = y.len() / width;
        assert!(y.len() == n * width && from + width <= stride && x.len() >= n * stride);
        const ROWS: usize = 8;
        for first in (0..n).step_by(ROWS) {
            let rows = first..(first + ROWS).min(n);
            for (c, y) in y.chunks_exact_mut(n).enumerate() {
                for r in rows.clone() {
                    y[r] = x[r * stride + from + c];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(count: usize, most: f32) -> Vec<f32> {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 23) as f32 - 1.) * most
        };
        (0..count).map(|_| next()).collect()
    }

    fn close(got: &[f32], want: impl Iterator<Item = f64>, what: &str) {
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            let error = (f64::from(*got) - want).abs();
            assert!(error <= 3e-6 * want.abs().max(1.), "{what} {i}: {got}, not {want}");
        }
    }

    #[test]
    fn curves_are_those_of_the_paper() {
        for most in [3., 30., 300.] {
            let x = numbers(1003, most);
            let wide = || x.iter().map(|&x| f64::from(x));
            let soft = |u: f64| u.max(0.) + (-u.abs()).exp().ln_1p();
            let (mut l, mut r) = (x.clone(), x.clone());
            swoosh_l(&mut l);
            swoosh_r(&mut r);
            close(&l, wide().map(|x| soft(x - 4.) - 0.08 * x - 0.035), "SwooshL");
            close(&r, wide().map(|x| soft(x - 1.) - 0.08 * x - 0.313_261_687), "SwooshR");
            let (v, mut y) = (numbers(1003, 2.), vec![0.; 1003]);
            times_tanh(&v, &x, &mut y);
            let want = |f: fn(f64, f64) -> f64| v.iter().zip(&x).map(move |(&v, &x)| f(v.into(), x.into()));
            close(&y, want(|v, x| v * x.tanh()), "v tanh(x)");
            tanh_sum(&v, &x, &mut y);
            close(&y, want(|v, x| (v + x).tanh()), "tanh(v + x)");
        }
    }

    #[test]
    fn sums_are_those_of_simple_loops() {
        for width in [5, 48, 192, 211] {
            let x = numbers(3 * width, 2.);
            let (from, bias) = (numbers(4 * width, 1.), numbers(width, 0.5));
            let mut y = x.clone();
            bias_norm(&mut y, &bias, 1.7);
            let want = |i: usize| {
                let row = &x[i / width * width..][..width];
                let squares = row
                    .iter()
                    .zip(&bias)
                    .map(|(&x, &b)| (f64::from(x) - f64::from(b)).powi(2));
                f64::from(x[i]) * 1.7 / (squares.sum::<f64>() / width as f64).sqrt()
            };
            close(&y, (0..3 * width).map(want), "BiasNorm");
            y.copy_from_slice(&x);
            bypass(&mut y, &from[..3 * width], &bias);
            let want = |i: usize| f64::from(from[i]) + f64::from(x[i] - from[i]) * f64::from(bias[i % width]);
            close(&y, (0..3 * width).map(want), "bypass");
            let y = &mut y[..width];
            y.copy_from_slice(&bias);
            add_taps(y, &x, &from[..3 * width]);
            let want = |c: usize| {
                (0..3)
                    .map(|i| f64::from(x[i * width + c]) * f64::from(from[i * width + c]))
                    .sum::<f64>()
            };
            close(y, (0..width).map(|c| want(c) + f64::from(bias[c])), "three taps");
            y.copy_from_slice(&bias);
            let by = [0.3, -1., 0.7, 2.];
            let four: [&[f32]; 4] = std::array::from_fn(|i| &from[i * width..][..width]);
            add_four(y, four, by);
            let want = |c: usize| (0..4).map(|i| f64::from(by[i]) * f64::from(four[i][c])).sum::<f64>();
            close(y, (0..width).map(|c| want(c) + f64::from(bias[c])), "four rows");
            let mut turned = vec![0.; 3 * (width - 2)];
            turn(&x, width, 1, width - 2, &mut turned);
            for (i, &v) in turned.iter().enumerate() {
                assert_eq!(v, x[i % 3 * width + 1 + i / 3]);
            }
        }
    }
}

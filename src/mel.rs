//! Sound to log-mel features: 128 bands every 10 ms, each band with mean 0 and deviation 1 over the clip.
use crate::kernels;
use std::f64::consts::TAU;

const HOP: usize = 160;
const WINDOW: usize = 400;
/// Complex points. The 512 real samples of a frame are transformed as 256 complex ones.
const HALF: usize = 256;
const BINS: usize = HALF + 1;
const STAGES: usize = 4;

pub struct Mel {
    window: Vec<f32>,
    twiddles: [Vec<[f32; 6]>; STAGES],
    unpack: Vec<[f32; 2]>,
    /// First bin of every band, and its weights from there on. Most bands cover only a few bins.
    bands: Vec<(usize, Vec<f32>)>,
}

/// Feature frames in a chunk of `samples`.
pub fn frames(samples: usize) -> usize {
    samples / HOP
}

impl Mel {
    pub fn new(bands: usize) -> Mel {
        let twiddle = |k: usize, n: usize| {
            let (sin, cos) = (-TAU * k as f64 / n as f64).sin_cos();
            [cos as f32, sin as f32]
        };
        Mel {
            // Symmetric: the last value equals the first.
            window: (0..WINDOW)
                .map(|i| (0.5 - 0.5 * (TAU * i as f64 / (WINDOW - 1) as f64).cos()) as f32)
                .collect(),
            twiddles: std::array::from_fn(|stage| {
                let n = HALF >> (2 * stage);
                (0..n / 4)
                    .map(|p| {
                        let [a, b, c] = [twiddle(p, n), twiddle(2 * p, n), twiddle(3 * p, n)];
                        [a[0], a[1], b[0], b[1], c[0], c[1]]
                    })
                    .collect()
            }),
            unpack: (0..=HALF / 2).map(|k| twiddle(k, 2 * HALF)).collect(),
            bands: filters(bands),
        }
    }

    /// Writes `frames(samples.len())` rows. `samples` is used as working space.
    pub fn run(&self, samples: &mut [f32], out: &mut [f32]) {
        let bands = self.bands.len();
        let n = frames(samples.len());
        assert_eq!(out.len(), n * bands);
        // Pre-emphasis, from the end so that it can be done in place.
        for i in (1..samples.len()).rev() {
            samples[i] -= 0.97 * samples[i - 1];
        }
        let (mut frame, mut power) = ([0.; 2 * HALF], [0.; BINS]);
        for (t, out) in out.chunks_exact_mut(bands).enumerate() {
            // Frame t is centred on sample 160 t. Its place inside the 512 points only changes the phase.
            let start = (t * HOP) as isize - (WINDOW / 2) as isize;
            let first = start.max(0) as usize;
            let last = ((start + WINDOW as isize) as usize).min(samples.len());
            frame.fill(0.);
            let skip = (first as isize - start) as usize;
            let part = &samples[first..last];
            for ((y, x), w) in frame[skip..].iter_mut().zip(part).zip(&self.window[skip..]) {
                *y = x * w;
            }
            self.power(&frame, &mut power);
            for (y, (first, weights)) in out.iter_mut().zip(&self.bands) {
                let sum: f32 = weights.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum();
                *y = sum + 2f32.powi(-24);
            }
            kernels::log(out);
        }
        normalize(out, bands);
    }

    fn power(&self, frame: &[f32; 2 * HALF], power: &mut [f32; BINS]) {
        let (mut re, mut im) = ([0.; HALF], [0.; HALF]);
        for (i, pair) in frame.as_chunks::<2>().0.iter().enumerate() {
            (re[i], im[i]) = (pair[0], pair[1]);
        }
        let (mut re2, mut im2) = ([0.; HALF], [0.; HALF]);
        // Stockham's order: every stage reads one buffer and writes the other, and the result comes out sorted.
        let mut stride = 1;
        for pair in self.twiddles.chunks_exact(2) {
            stage(&pair[0], stride, (&re, &im), (&mut re2, &mut im2));
            stage(&pair[1], stride * 4, (&re2, &im2), (&mut re, &mut im));
            stride *= 16;
        }
        // The spectrum of 512 real samples, from that of 256 pairs.
        power[0] = (re[0] + im[0]).powi(2);
        power[HALF] = (re[0] - im[0]).powi(2);
        for k in 1..=HALF / 2 {
            let j = HALF - k;
            let (er, ei) = (0.5 * (re[k] + re[j]), 0.5 * (im[k] - im[j]));
            let (or, oi) = (0.5 * (im[k] + im[j]), 0.5 * (re[j] - re[k]));
            let [wr, wi] = self.unpack[k];
            let (tr, ti) = (or * wr - oi * wi, or * wi + oi * wr);
            power[k] = (er + tr).powi(2) + (ei + ti).powi(2);
            power[j] = (er - tr).powi(2) + (ei - ti).powi(2);
        }
    }
}

type Complex<'a> = (&'a [f32; HALF], &'a [f32; HALF]);
type ComplexMut<'a> = (&'a mut [f32; HALF], &'a mut [f32; HALF]);

fn stage(twiddles: &[[f32; 6]], s: usize, x: Complex, y: ComplexMut) {
    for (p, w) in twiddles.iter().enumerate() {
        let part = |x: &'_ [f32; HALF], i: usize| -> [f32; HALF / 4] {
            // A fixed-size copy keeps the loop below free of bounds checks.
            let mut out = [0.; HALF / 4];
            out[..s].copy_from_slice(&x[s * p + i * HALF / 4..][..s]);
            out
        };
        let (ar, br, cr, dr) = (part(x.0, 0), part(x.0, 1), part(x.0, 2), part(x.0, 3));
        let (ai, bi, ci, di) = (part(x.1, 0), part(x.1, 1), part(x.1, 2), part(x.1, 3));
        let re = y.0[4 * s * p..][..4 * s].split_at_mut(2 * s);
        let im = y.1[4 * s * p..][..4 * s].split_at_mut(2 * s);
        let ((r0, r1), (r2, r3)) = (re.0.split_at_mut(s), re.1.split_at_mut(s));
        let ((i0, i1), (i2, i3)) = (im.0.split_at_mut(s), im.1.split_at_mut(s));
        for q in 0..s {
            let (acr, aci) = (ar[q] + cr[q], ai[q] + ci[q]);
            let (dcr, dci) = (ar[q] - cr[q], ai[q] - ci[q]);
            let (bdr, bdi) = (br[q] + dr[q], bi[q] + di[q]);
            // i * (b - d)
            let (jr, ji) = (di[q] - bi[q], br[q] - dr[q]);
            (r0[q], i0[q]) = (acr + bdr, aci + bdi);
            let (u, v) = (dcr - jr, dci - ji);
            (r1[q], i1[q]) = (u * w[0] - v * w[1], u * w[1] + v * w[0]);
            let (u, v) = (acr - bdr, aci - bdi);
            (r2[q], i2[q]) = (u * w[2] - v * w[3], u * w[3] + v * w[2]);
            let (u, v) = (dcr + jr, dci + ji);
            (r3[q], i3[q]) = (u * w[4] - v * w[5], u * w[5] + v * w[4]);
        }
    }
}

fn normalize(x: &mut [f32], bands: usize) {
    let n = x.len() / bands;
    let mut mean = vec![0f64; bands];
    for row in x.chunks_exact(bands) {
        for (m, &x) in mean.iter_mut().zip(row) {
            *m += f64::from(x);
        }
    }
    mean.iter_mut().for_each(|m| *m /= n as f64);
    let mut square = vec![0f64; bands];
    for row in x.chunks_exact(bands) {
        for ((s, &x), m) in square.iter_mut().zip(row).zip(&mean) {
            *s += (f64::from(x) - m).powi(2);
        }
    }
    let scale: Vec<f32> = square
        .iter()
        .map(|s| (1. / ((s / (n as f64 - 1.)).sqrt() + 1e-5)) as f32)
        .collect();
    let mean: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
    for row in x.chunks_exact_mut(bands) {
        for ((x, m), s) in row.iter_mut().zip(&mean).zip(&scale) {
            *x = (*x - m) * s;
        }
    }
}

/// Slaney's mel scale with filters of equal area, 0 to 8000 Hz.
fn filters(bands: usize) -> Vec<(usize, Vec<f32>)> {
    let step = 6.4f64.ln() / 27.;
    let mel = |f: f64| {
        if f < 1000. {
            f * 3. / 200.
        } else {
            15. + (f / 1000.).ln() / step
        }
    };
    let hertz = |m: f64| {
        if m < 15. {
            m * 200. / 3.
        } else {
            1000. * ((m - 15.) * step).exp()
        }
    };
    let edges: Vec<f64> = (0..bands + 2)
        .map(|i| hertz(mel(8000.) * i as f64 / (bands + 1) as f64))
        .collect();
    edges
        .windows(3)
        .map(|e| {
            let weight = |k: usize| {
                let f = k as f64 * 8000. / HALF as f64;
                let slope = ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1]));
                (slope.max(0.) * 2. / (e[2] - e[0])) as f32
            };
            let first = (0..BINS).find(|&k| weight(k) > 0.).unwrap_or(0);
            let weights = (first..BINS).map(weight).take_while(|&w| w > 0.).collect();
            (first, weights)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_matches_a_direct_transform() {
        let mut seed = 1u32;
        let frame: [f32; 512] = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 32768. - 1.
        });
        let mut power = [0.; BINS];
        Mel::new(128).power(&frame, &mut power);
        for (k, got) in power.into_iter().enumerate() {
            let (mut re, mut im) = (0., 0.);
            for (i, &x) in frame.iter().enumerate() {
                let (sin, cos) = (TAU * ((i * k) % 512) as f64 / 512.).sin_cos();
                re += f64::from(x) * cos;
                im += f64::from(x) * sin;
            }
            let want = (re * re + im * im) as f32;
            assert!((got - want).abs() < 1e-3 * (1. + want), "bin {k}: {got}, not {want}");
        }
    }
}

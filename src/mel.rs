//! Sound to log-mel features: 128 bands every 10 ms, each band with mean 0 and deviation 1 over the clip.
use crate::kernels;
use std::f64::consts::TAU;
use std::ops::Range;

pub const HOP: usize = 160;
const WINDOW: usize = 400;
/// A frame looks at this many samples before and after its place.
pub const REACH: usize = WINDOW / 2;
/// Complex points. The 512 real samples of a frame are transformed as 256 complex ones.
const HALF: usize = 256;
const BINS: usize = HALF + 1;
const STAGES: usize = 4;
/// Bins 1 to 128. Each has a partner, 256 minus itself, that comes out of the same numbers.
const PAIRS: usize = HALF / 2;

pub struct Mel {
    window: Vec<f32>,
    twiddles: [Vec<[f32; 6]>; STAGES],
    /// Cosines and sines for bins 1 to 128.
    unpack: [[f32; PAIRS]; 2],
    bands: usize,
    filters: Vec<Filters>,
}

/// Bands that are added up side by side.
pub(crate) const LANES: usize = 8;

/// The weights of eight neighbouring bands. Most bands cover only a few bins.
pub(crate) struct Filters {
    /// First bin of every band.
    first: [usize; LANES],
    /// One row per bin from there on, filled up with zeros to the widest of the eight.
    weights: Vec<[f32; LANES]>,
}

/// The energy per bin. The places after the last bin stay zero, for the bands that were filled up.
pub(crate) type Power = [f32; 2 * HALF];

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
            unpack: std::array::from_fn(|part| std::array::from_fn(|k| twiddle(k + 1, 2 * HALF)[part])),
            bands,
            filters: filters(bands).chunks(LANES).map(Filters::new).collect(),
        }
    }

    /// Features of a finished clip: `frames(samples.len())` rows. `samples` is used as working space.
    pub fn run(&self, samples: &mut [f32], out: &mut [f32]) {
        let n = frames(samples.len());
        emphasize(samples, None);
        self.log_energy(samples, 0, 0..n, out);
        let mut level = Level::new(self.bands);
        level.add(out);
        level.apply(out);
    }

    /// The logarithm of the energy in every band for frames `range`, one row per frame. `samples` are emphasized and start at
    /// sample `start` of the recording. Frame `t` looks at the 400 samples around sample `160 t`. What is not there counts
    /// as silence.
    pub fn log_energy(&self, samples: &[f32], start: usize, range: Range<usize>, out: &mut [f32]) {
        let bands = self.bands;
        assert_eq!(out.len(), range.len() * bands);
        let (mut frame, mut power) = ([0.; 2 * HALF], [0.; 2 * HALF]);
        for (t, out) in range.zip(out.chunks_exact_mut(bands)) {
            // Where the window lies inside the 512 points only changes the phase, so it sits at their start.
            let from = (t * HOP) as isize - (WINDOW / 2 + start) as isize;
            let first = from.clamp(0, samples.len() as isize) as usize;
            let last = (from + WINDOW as isize).clamp(first as isize, samples.len() as isize) as usize;
            let skip = (first as isize - from).clamp(0, WINDOW as isize) as usize;
            frame.fill(0.);
            for ((y, x), w) in frame[skip..]
                .iter_mut()
                .zip(&samples[first..last])
                .zip(&self.window[skip..])
            {
                *y = x * w;
            }
            self.power(&frame, &mut power);
            for (out, filters) in out.chunks_mut(LANES).zip(&self.filters) {
                for (y, sum) in out.iter_mut().zip(filters.sums(&power)) {
                    *y = sum + 2f32.powi(-24);
                }
            }
            kernels::log(out);
        }
    }

    #[inline(always)]
    pub(crate) fn power(&self, frame: &[f32; 2 * HALF], power: &mut Power) {
        let (mut re, mut im) = ([0.; HALF], [0.; HALF]);
        for (i, pair) in frame.as_chunks::<2>().0.iter().enumerate() {
            (re[i], im[i]) = (pair[0], pair[1]);
        }
        let (mut re2, mut im2) = ([0.; HALF], [0.; HALF]);
        // Stockham's order: every stage reads one buffer and writes the other, and the result comes out sorted.
        let [first, second, third, fourth] = &self.twiddles;
        stage::<1>(first, (&re, &im), (&mut re2, &mut im2));
        stage::<4>(second, (&re2, &im2), (&mut re, &mut im));
        stage::<16>(third, (&re, &im), (&mut re2, &mut im2));
        stage::<64>(fourth, (&re2, &im2), (&mut re, &mut im));
        // The spectrum of 512 real samples, from that of 256 pairs.
        power[0] = (re[0] + im[0]).powi(2);
        power[HALF] = (re[0] - im[0]).powi(2);
        // Everything forwards and in arrays of its own, so that the loop works on several bins at a time.
        let up = |x: &[f32; HALF]| -> [f32; PAIRS] { std::array::from_fn(|k| x[k + 1]) };
        let down = |x: &[f32; HALF]| -> [f32; PAIRS] { std::array::from_fn(|k| x[HALF - 1 - k]) };
        let (re_up, im_up, re_down, im_down) = (up(&re), up(&im), down(&re), down(&im));
        let [cos, sin] = &self.unpack;
        let (mut low, mut high) = ([0.; PAIRS], [0.; PAIRS]);
        for k in 0..PAIRS {
            let (er, ei) = (0.5 * (re_up[k] + re_down[k]), 0.5 * (im_up[k] - im_down[k]));
            let (or, oi) = (0.5 * (im_up[k] + im_down[k]), 0.5 * (re_down[k] - re_up[k]));
            let (tr, ti) = (or * cos[k] - oi * sin[k], or * sin[k] + oi * cos[k]);
            low[k] = (er + tr).powi(2) + (ei + ti).powi(2);
            high[k] = (er - tr).powi(2) + (ei - ti).powi(2);
        }
        power[1..=PAIRS].copy_from_slice(&low);
        // Bin 128 is its own partner, and this value of the two counts.
        for (power, high) in power[PAIRS..HALF].iter_mut().rev().zip(high) {
            *power = high;
        }
    }
}

impl Filters {
    /// From the first bin and the weights of up to eight bands.
    pub(crate) fn new(bands: &[(usize, Vec<f32>)]) -> Filters {
        let widest = bands.iter().map(|(_, weights)| weights.len()).max().unwrap_or(0);
        let weight = |bin: usize, band: usize| bands.get(band).and_then(|b| b.1.get(bin)).copied().unwrap_or(0.);
        Filters {
            first: std::array::from_fn(|band| bands.get(band).map_or(0, |b| b.0)),
            weights: (0..widest)
                .map(|bin| std::array::from_fn(|band| weight(bin, band)))
                .collect(),
        }
    }

    /// Bin after bin, as if every band were added up alone. A zero at the end changes nothing.
    #[inline(always)]
    pub(crate) fn sums(&self, power: &Power) -> [f32; LANES] {
        let mut sums = [0.; LANES];
        for (bin, weights) in self.weights.iter().enumerate() {
            // The mask changes no index that counts. It only tells the compiler that all of them are inside.
            let power: [f32; LANES] = std::array::from_fn(|i| power[(self.first[i] + bin) % (2 * HALF)]);
            for i in 0..LANES {
                sums[i] += weights[i] * power[i];
            }
        }
        sums
    }
}

type Complex<'a> = (&'a [f32; HALF], &'a [f32; HALF]);
type ComplexMut<'a> = (&'a mut [f32; HALF], &'a mut [f32; HALF]);

/// `S` transforms side by side. As a constant it lets the compiler keep a group of values in registers.
#[inline(always)]
fn stage<const S: usize>(twiddles: &[[f32; 6]], x: Complex, y: ComplexMut) {
    for (p, w) in twiddles.iter().enumerate() {
        let part = |x: &[f32; HALF], i: usize| -> [f32; S] {
            *x[S * p + i * HALF / 4..].first_chunk().expect("inside its quarter")
        };
        let (ar, br, cr, dr) = (part(x.0, 0), part(x.0, 1), part(x.0, 2), part(x.0, 3));
        let (ai, bi, ci, di) = (part(x.1, 0), part(x.1, 1), part(x.1, 2), part(x.1, 3));
        let (mut re, mut im) = ([[0.; S]; 4], [[0.; S]; 4]);
        for q in 0..S {
            let (acr, aci) = (ar[q] + cr[q], ai[q] + ci[q]);
            let (dcr, dci) = (ar[q] - cr[q], ai[q] - ci[q]);
            let (bdr, bdi) = (br[q] + dr[q], bi[q] + di[q]);
            // i * (b - d)
            let (jr, ji) = (di[q] - bi[q], br[q] - dr[q]);
            (re[0][q], im[0][q]) = (acr + bdr, aci + bdi);
            let (u, v) = (dcr - jr, dci - ji);
            (re[1][q], im[1][q]) = (u * w[0] - v * w[1], u * w[1] + v * w[0]);
            let (u, v) = (acr - bdr, aci - bdi);
            (re[2][q], im[2][q]) = (u * w[2] - v * w[3], u * w[3] + v * w[2]);
            let (u, v) = (dcr + jr, dci + ji);
            (re[3][q], im[3][q]) = (u * w[4] - v * w[5], u * w[5] + v * w[4]);
        }
        y.0[4 * S * p..][..4 * S].copy_from_slice(re.as_flattened());
        y.1[4 * S * p..][..4 * S].copy_from_slice(im.as_flattened());
    }
}

/// Makes high tones louder: every sample minus 0.97 times the one before it, which is `before` for the first one.
pub fn emphasize(samples: &mut [f32], before: Option<f32>) {
    // From the end, so that it can be done in place.
    for i in (1..samples.len()).rev() {
        samples[i] -= 0.97 * samples[i - 1];
    }
    if let (Some(x), Some(before)) = (samples.first_mut(), before) {
        *x -= 0.97 * before;
    }
}

/// Mean and deviation of every band over all frames so far.
pub struct Level {
    frames: usize,
    sum: Vec<f64>,
    square: Vec<f64>,
}

impl Level {
    pub fn new(bands: usize) -> Level {
        Level {
            frames: 0,
            sum: vec![0.; bands],
            square: vec![0.; bands],
        }
    }

    pub fn add(&mut self, rows: &[f32]) {
        for row in rows.chunks_exact(self.sum.len()) {
            self.frames += 1;
            for ((sum, square), &x) in self.sum.iter_mut().zip(&mut self.square).zip(row) {
                let x = f64::from(x);
                *sum += x;
                *square += x * x;
            }
        }
    }

    /// Brings every band to mean 0 and deviation 1.
    pub fn apply(&self, rows: &mut [f32]) {
        let n = self.frames as f64;
        let scale = |(sum, square): (&f64, &f64)| {
            let variance = (square - sum * sum / n).max(0.) / (n - 1.);
            ((sum / n) as f32, (1. / (variance.sqrt() + 1e-5)) as f32)
        };
        let scales: Vec<(f32, f32)> = self.sum.iter().zip(&self.square).map(scale).collect();
        for row in rows.chunks_exact_mut(scales.len()) {
            for (x, (mean, scale)) in row.iter_mut().zip(&scales) {
                *x = (*x - mean) * scale;
            }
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
        let mut power = [0.; 2 * HALF];
        Mel::new(128).power(&frame, &mut power);
        for (k, got) in power.into_iter().take(BINS).enumerate() {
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

    #[test]
    fn pieces_give_the_same_features() {
        let whole: Vec<f32> = (0..8000).map(|i| ((i * i) as f32 * 1e-4).sin() * 0.3).collect();
        let mel = Mel::new(128);
        let n = frames(whole.len());
        let mut want = vec![0.; n * 128];
        mel.run(&mut whole.clone(), &mut want);

        let mut got = vec![0.; n * 128];
        let mut level = Level::new(128);
        for t in 0..n {
            // Just the samples one frame needs, with the one before them.
            let (from, to) = ((t * 160).saturating_sub(200), (t * 160 + 200).min(whole.len()));
            let mut part = whole[from..to].to_vec();
            emphasize(&mut part, from.checked_sub(1).map(|i| whole[i]));
            let row = &mut got[t * 128..][..128];
            mel.log_energy(&part, from, t..t + 1, row);
            level.add(row);
        }
        level.apply(&mut got);
        assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}

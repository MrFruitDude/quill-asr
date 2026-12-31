//! Sound to log-mel features as Kaldi makes them: 80 bands every 10 ms, not normalized. The mirrored sound stands in for what is missing
//! at both ends.
use crate::kernels;
use crate::mel::{Filters, HOP, LANES, Mel};
use std::f64::consts::TAU;
use std::ops::Range;

const WINDOW: usize = 400;
/// Points of the transform.
const POINTS: usize = 512;
/// The energy of silence, the smallest step of f32 from 1.
const LEAST: f32 = f32::EPSILON;

pub struct Features {
    bands: usize,
    transform: Mel,
    window: Vec<f32>,
    filters: Vec<Filters>,
}

/// Feature frames for a number of samples.
pub fn frames(samples: usize) -> usize {
    (samples + HOP / 2) / HOP
}

impl Features {
    pub fn new(bands: usize) -> Features {
        let window = |i: usize| (0.5 - 0.5 * (TAU * i as f64 / (WINDOW - 1) as f64).cos()).powf(0.85) as f32;
        Features {
            bands,
            transform: Mel::new(bands),
            window: (0..WINDOW).map(window).collect(),
            filters: triangles(bands).chunks(LANES).map(Filters::new).collect(),
        }
    }

    /// The frames in `range` of a recording of `samples`, which has more than half a window of them.
    pub fn run(&self, samples: &[f32], range: Range<usize>, out: &mut [f32]) {
        let (mut frame, mut power) = ([0.; POINTS], [0.; POINTS]);
        let len = samples.len();
        for (t, out) in range.zip(out.chunks_exact_mut(self.bands)) {
            let from = (t * HOP + HOP / 2).checked_sub(WINDOW / 2);
            let sound = &mut frame[..WINDOW];
            match from.and_then(|from| samples.get(from..from + WINDOW)) {
                Some(part) => sound.copy_from_slice(part),
                None => {
                    for (i, x) in sound.iter_mut().enumerate() {
                        let at = (t * HOP + HOP / 2 + i).checked_sub(WINDOW / 2);
                        // Before the start: -1 is sample 0, and so on.
                        let at = at.unwrap_or_else(|| WINDOW / 2 - 1 - (t * HOP + HOP / 2 + i));
                        *x = samples[if at < len { at } else { 2 * len - 1 - at }];
                    }
                }
            }
            let mean = sound.iter().sum::<f32>() / WINDOW as f32;
            sound.iter_mut().for_each(|x| *x -= mean);
            for i in (1..WINDOW).rev() {
                sound[i] -= 0.97 * sound[i - 1];
            }
            sound[0] -= 0.97 * sound[0];
            sound.iter_mut().zip(&self.window).for_each(|(x, w)| *x *= w);
            self.transform.power(&frame, &mut power);
            for (out, filters) in out.chunks_mut(LANES).zip(&self.filters) {
                for (y, sum) in out.iter_mut().zip(filters.sums(&power)) {
                    *y = sum.max(LEAST);
                }
            }
            kernels::log(out);
        }
    }
}

/// First bin and weights of every band: triangles on Kaldi's mel scale, from 20 to 7600 Hz.
fn triangles(bands: usize) -> Vec<(usize, Vec<f32>)> {
    let mel = |f: f64| 1127. * (1. + f / 700.).ln();
    let (low, high) = (mel(20.), mel(7600.));
    let step = (high - low) / (bands + 1) as f64;
    let band = |b: usize| {
        let [left, center, right] = [b, b + 1, b + 2].map(|e| low + e as f64 * step);
        let weight = |bin: usize| {
            let m = mel(bin as f64 * 16_000. / POINTS as f64);
            ((m - left) / (center - left)).min((right - m) / (right - center))
        };
        // The last bin of the transform, 8000 Hz, is not used.
        let bins = 0..POINTS / 2;
        let first = bins.clone().find(|&b| weight(b) > 0.).unwrap_or(0);
        let weights = (first..bins.end).map(weight).take_while(|&w| w > 0.);
        (first, weights.map(|w| w as f32).collect())
    };
    (0..bands).map(band).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_is_loudest_in_its_band() {
        let features = Features::new(80);
        for hertz in [300., 1000., 5000.] {
            let tone: Vec<f32> = (0..16_000)
                .map(|i| (TAU * hertz * f64::from(i) / 16_000.).sin() as f32 * 0.5)
                .collect();
            let count = frames(tone.len());
            assert_eq!(count, 100);
            let mut out = vec![0.; count * 80];
            features.run(&tone, 0..count, &mut out);
            let mel = |f: f64| 1127. * (1. + f / 700.).ln();
            let band = (mel(hertz) - mel(20.)) / (mel(7600.) - mel(20.)) * 81. - 1.;
            for row in out.as_chunks::<80>().0 {
                let loudest = (0..80).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                assert!((loudest as f64 - band).abs() <= 1., "{hertz} Hz: {loudest}, not {band}");
            }
            // In parts the same as at once.
            let mut again = vec![0.; count * 80];
            for (t, row) in again.as_chunks_mut::<80>().0.iter_mut().enumerate() {
                features.run(&tone, t..t + 1, row);
            }
            assert!(out == again);
        }
    }

    #[test]
    fn silence_is_the_smallest_value() {
        let mut out = vec![0.; 80 * 100];
        Features::new(80).run(&[0.; 16_000], 0..100, &mut out);
        assert!(out.iter().all(|x| (x - f32::EPSILON.ln()).abs() < 1e-5));
    }
}

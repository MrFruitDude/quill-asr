//! Features to the first frames of 20 ms: three convolutions, one block of a ConvNeXt and a matrix.
//!
//! The maps of the third convolution would take 15 MB for half a minute. Only as many of their rows as the next step looks at exist.
use crate::Result;
use crate::kernels::{Bytes, plain};
use crate::weights::{Linear, Tensors};
use crate::worker::{Part, Worker, blocks, room};
use std::ops::Range;

/// Outputs of the three convolutions, and the hidden values of the ConvNeXt block for each of the last ones.
const CHANNELS: [usize; 3] = [8, 32, 128];
const WIDER: usize = 3;
/// Places in time and frequency that a convolution looks at, and the depthwise one.
const TAPS: usize = 3;
const WIDE_TAPS: usize = 7;
const REACH: usize = WIDE_TAPS / 2;
/// Frames that are worked on together, so that their maps stay in the cache.
const BLOCK: usize = 16;
/// The same for the ConvNeXt block, whose hidden values are the widest of all.
const FEW: usize = 4;
/// Values that go into one product of the first convolutions: 24 KB.
const PATCHES: usize = 6 << 10;

pub struct Subsampling {
    bands: usize,
    conv: [Linear; 3],
    depth: Bytes,
    depth_bias: Bytes,
    point: [Linear; 2],
    out: Linear,
    norm: Bytes,
    norm_scale: Bytes,
}

/// Places in frequency after the second and the third convolution.
fn places(bands: usize) -> [usize; 2] {
    let second = (bands - 1) / 2;
    [second, (second - 1) / 2]
}

impl Subsampling {
    /// Frames for a number of feature frames. The convolutions do not reach beyond the ends.
    pub fn frames(features: usize) -> usize {
        features.saturating_sub(7) / 2
    }

    pub fn load(source: &impl Tensors, bands: usize, width: usize) -> Result<Subsampling> {
        let last = CHANNELS[2];
        let conv = |i: usize| {
            let inputs = if i == 0 { 1 } else { CHANNELS[i - 1] };
            source.linear_with_bias(&format!("sub.conv{}", i + 1), CHANNELS[i], TAPS * TAPS * inputs)
        };
        Ok(Subsampling {
            bands,
            conv: [conv(0)?, conv(1)?, conv(2)?],
            depth: source.vector("sub.depth", WIDE_TAPS * WIDE_TAPS * last)?,
            depth_bias: source.vector("sub.depth.bias", last)?,
            point: [
                source.linear_with_bias("sub.point1", WIDER * last, last)?,
                source.linear_with_bias("sub.point2", last, WIDER * last)?,
            ],
            out: source.linear_with_bias("sub.out", width, places(bands)[1] * last)?,
            norm: source.vector("sub.norm", width)?,
            norm_scale: source.vector("sub.norm.scale", 1)?,
        })
    }

    /// Gives the pages of its weights back to the system, if they lie in a mapped file.
    pub fn release(&self) {
        if let Some(all) = self.conv[0].weight.bytes().reach(&self.norm_scale) {
            all.release();
        }
    }

    /// Writes the frames of `range` to `x`, whose rows have `stride` values. What the frames do not fill becomes zero.
    pub fn run(&self, mel: &[f32], range: Range<usize>, x: &mut [f32], stride: usize, w: &mut Worker) {
        let t = Subsampling::frames(mel.len() / self.bands);
        let row = self.out.weight.cols();
        let width = self.out.weight.rows();
        // Rows of the third map: those of a block, and as many as the depthwise convolution reaches to both sides.
        let mut maps = vec![0.; (BLOCK + BLOCK / 4 + 2 * REACH) * row];
        let mut held = 0..0;
        let mut rest = x;
        for b in blocks(range, BLOCK) {
            let need = b.start.saturating_sub(REACH)..(b.end + REACH).min(t);
            let kept = need.start.max(held.start)..held.end.max(need.start);
            if !kept.is_empty() {
                maps.copy_within((kept.start - held.start) * row..(kept.end - held.start) * row, 0);
            }
            let new = if kept.is_empty() {
                need.clone()
            } else {
                kept.end..need.end
            };
            self.maps(
                mel,
                new.clone(),
                &mut maps[(new.start - need.start) * row..][..new.len() * row],
                w,
            );
            held = need;
            let out = rest.split_off_mut(..b.len() * stride).expect("too small");
            let few = FEW * row;
            let mut space = std::mem::take(&mut w.space);
            let all = room(&mut space, (1 + WIDER) * few + b.len() * (row + width));
            let (h, all) = all.split_at_mut(few);
            let (wide, all) = all.split_at_mut(WIDER * few);
            let (y, frames) = all.split_at_mut(b.len() * row);
            let held_maps = &maps[..held.len() * row];
            for (i, y) in y.chunks_mut(few).enumerate() {
                let start = b.start + i * FEW;
                let (h, wide) = (&mut h[..y.len()], &mut wide[..WIDER * y.len()]);
                self.depthwise(held_maps, held.start, start..start + y.len() / row, h);
                self.point[0].run(h, wide, &mut w.scratch);
                plain::swoosh_l(wide);
                self.point[1].run(wide, y, &mut w.scratch);
                crate::kernels::add_scaled(y, &held_maps[(start - held.start) * row..][..y.len()], 1.);
            }
            self.out.run(y, frames, &mut w.scratch);
            plain::bias_norm(frames, self.norm.as_f32(), self.norm_scale.as_f32()[0]);
            for (out, frame) in out.chunks_exact_mut(stride).zip(frames.chunks_exact(width)) {
                out[..width].copy_from_slice(frame);
                out[width..].fill(0.);
            }
            if let Some(trace) = &mut w.trace {
                trace.put("sub.out", width, b.start, frames);
            }
            w.space = space;
            w.lap(Part::Subsampling);
        }
    }

    /// The rows `range` of the third map.
    fn maps(&self, mel: &[f32], range: Range<usize>, out: &mut [f32], w: &mut Worker) {
        if range.is_empty() {
            return;
        }
        let [second, third] = places(self.bands);
        let [one, two, _] = CHANNELS;
        // What the next convolution needs, from the last one back to the features.
        let twos = range.start..range.end + TAPS - 1;
        let ones = 2 * twos.start..2 * (twos.end - 1) + TAPS;
        let mut first = vec![0.; ones.len() * self.bands * one];
        let mel = &mel[ones.start * self.bands..(ones.end + TAPS - 1) * self.bands];
        self.convolve(0, mel, [1, self.bands], [1, 1], true, &mut first, w);
        let mut middle = vec![0.; twos.len() * second * two];
        self.convolve(1, &first, [one, self.bands], [2, 2], false, &mut middle, w);
        debug_assert_eq!(out.len(), range.len() * third * CHANNELS[2]);
        self.convolve(2, &middle, [two, second], [1, 2], false, out, w);
    }

    /// Convolution `i` over all of `x`, which has so many channels and places in frequency. With `around`, zeros are added at both ends of
    /// the frequencies.
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        i: usize,
        x: &[f32],
        [channels, places]: [usize; 2],
        [down, across]: [usize; 2],
        around: bool,
        y: &mut [f32],
        w: &mut Worker,
    ) {
        let (conv, row) = (&self.conv[i], places * channels);
        let (inputs, outputs) = (conv.weight.cols(), conv.weight.rows());
        let part = TAPS * channels;
        let count = (places + if around { 2 } else { 0 } - TAPS) / across + 1;
        // The product reads its inputs several times, so only as many rows go in at once as the cache of any CPU holds.
        let rows = (PATCHES / (count * inputs)).max(1);
        for (part_of_y, y) in y.chunks_mut(rows * count * outputs).enumerate() {
            let patches = room(&mut w.space, y.len() / outputs * inputs);
            for (t, patches) in (part_of_y * rows..).zip(patches.chunks_exact_mut(count * inputs)) {
                for (tap, x) in x[t * down * row..][..TAPS * row].chunks_exact(row).enumerate() {
                    for (f, patch) in patches.chunks_exact_mut(inputs).enumerate() {
                        let patch = &mut patch[tap * part..][..part];
                        if !around {
                            patch.copy_from_slice(&x[f * across * channels..][..part]);
                            continue;
                        }
                        for (c, patch) in patch.chunks_exact_mut(channels).enumerate() {
                            match (f * across + c)
                                .checked_sub(1)
                                .and_then(|f| x.chunks_exact(channels).nth(f))
                            {
                                Some(x) => patch.copy_from_slice(x),
                                None => patch.fill(0.),
                            }
                        }
                    }
                }
            }
            conv.run(patches, y, &mut w.scratch);
            plain::swoosh_r(y);
        }
    }

    /// The 7 x 7 convolution of every channel alone, for the frames `b`. `maps` holds the rows from `start` on. What lies outside counts
    /// as zero.
    fn depthwise(&self, maps: &[f32], start: usize, b: Range<usize>, out: &mut [f32]) {
        let last = CHANNELS[2];
        let (row, places) = (self.out.weight.cols(), self.out.weight.cols() / last);
        let (depth, bias) = (self.depth.as_f32(), self.depth_bias.as_f32());
        let held = maps.len() / row;
        for (t, out) in b.zip(out.chunks_exact_mut(row)) {
            for (f, y) in out.chunks_exact_mut(last).enumerate() {
                y.copy_from_slice(bias);
                // The places in frequency that exist lie next to each other, in the maps and in the weights.
                let first = REACH.saturating_sub(f);
                let taps = first..WIDE_TAPS.min(places + REACH - f);
                let from = f + first - REACH;
                for (dt, weights) in depth.chunks_exact(WIDE_TAPS * last).enumerate() {
                    let Some(at) = (t + dt).checked_sub(REACH + start).filter(|&at| at < held) else {
                        continue;
                    };
                    let x = &maps[at * row + from * last..][..taps.len() * last];
                    plain::add_taps(y, x, &weights[taps.start * last..taps.end * last]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(places(80), [39, 19]);
        for (features, want) in [(100, 46), (101, 47), (9, 1), (902, 447), (2858, 1425)] {
            assert_eq!(Subsampling::frames(features), want);
        }
    }
}

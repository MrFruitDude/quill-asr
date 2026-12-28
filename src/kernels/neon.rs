//! ARM kernels: NEON, with the dot product (`sdot`) and half precision (`fp16`) when the CPU has them, and a second
//! backend for the matrix product (`smmla`, the `i8mm` feature).
//!
//! Packed 8-bit and 4-bit weights:
//!
//! - Outputs go in panels of 8. The last panel is filled up with zeros.
//! - A panel starts with the 8 `base` values (f32). Then come its groups of inputs: 8 `sw` (i16), then the weights.
//! - Weights go in steps of 4 inputs, as `sdot` wants them: 4 weights of output 0, 4 of output 1, up to output 7.
//!   8 bits: 32 bytes a step. 4 bits: 16 bytes a step, outputs 0 to 3 in the low halves and 4 to 7 in the high halves.
//!   For `smmla` a step is 8 inputs, and everything else is the same.
//!
//! So one product reads a panel from front to back, once, which is what a memory-bound decoder step needs.
//! A 4-bit weight is used as 16 times its value (one shift or one mask, no sign to repair), and the sum of a group is
//! shifted back. Everything inside a block of inputs is integer, as the module text asks, so results equal `scalar`'s.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use super::{Backend, Format, Packed, Quantized, W_GROUP, X_BLOCK};
use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;

/// Outputs per panel.
const PANEL: usize = 8;
/// Most rows of `x` that one kernel call works on.
const TILE: usize = 8;
/// Rows of `x` that are quantized at a time. The panels are read again for every such batch, so it is large, but its
/// quantized inputs still fit a server core's own cache.
const BATCH: usize = 96;
/// Largest input of a block that counts as silence. Its inverse still has to be a finite number.
const TINY: f32 = 1e-30;

const fn layout(step: usize) -> &'static str {
    match (step, W_GROUP) {
        (4, 32) => "neon-8x4-g32-1",
        (4, 64) => "neon-8x4-g64-1",
        (4, 128) => "neon-8x4-g128-1",
        (8, 32) => "neon-8x8-g32-1",
        (8, 64) => "neon-8x8-g64-1",
        (8, 128) => "neon-8x8-g128-1",
        _ => panic!("name the layout for this group size"),
    }
}

/// For every 64-bit ARM CPU, and the fastest one on Apple's: `smmla` does twice the work of `sdot`, but runs at half its rate.
pub static BACKEND: Backend = backend::<4>("neon");
/// For a CPU with the matrix product, see [`matrix_supported`]. Its packed weights are in another order. It may win where
/// `smmla` runs at full rate, perhaps on servers. Time it there before making it the first choice.
pub static MATRIX_BACKEND: Backend = backend::<8>("neon-i8mm");

pub fn matrix_supported() -> bool {
    is_aarch64_feature_detected!("i8mm") && is_aarch64_feature_detected!("dotprod")
}

const fn backend<const STEP: usize>(name: &'static str) -> Backend {
    Backend {
        name,
        exact: true,
        layout: layout(STEP),
        byte_len: |rows, cols, format| match format {
            Format::F32 => rows.next_multiple_of(PANEL) * cols * 4,
            Format::Q8 | Format::Q4 => Shape::new(rows, cols, format, STEP).byte_len(),
        },
        pack_f32,
        pack_quantized: |q, out| pack(Shape::new(q.rows, q.cols, q.format, STEP), q, out),
        unpack_row: unpack_row::<STEP>,
        matmul: |w, x, n, bias, y, s| match w.format {
            Format::F32 => panels_f32(w.data.as_f32(), n, w.rows, w.cols, x, w.cols, bias, y, w.rows),
            Format::Q8 | Format::Q4 => {
                let shape = Shape::new(w.rows, w.cols, w.format, STEP);
                let choice = Choice::best(STEP);
                matmul_as(shape, w.data.as_slice(), x, n, bias, y, &mut s.neon, choice);
            }
        },
        gemm_f32: |m, n, k, a, a_stride, b, b_stride, c, c_stride, s| {
            gemm_f32(m, n, k, a, a_stride, b, b_stride, c, c_stride, &mut s.neon);
        },
        depthwise_9,
        weighted_sum_9,
        silu,
        swiglu,
        glu,
        softmax_rows,
        rms_norm,
        add_scaled,
        rotate,
        exp,
        log,
    }
}

/// Buffers that grow to the largest size asked for and stay.
#[derive(Default)]
pub struct Buffers {
    inputs: Vec<i8>,
    scales: Vec<f32>,
    panel: Vec<Line>,
    b: Vec<f32>,
    a_half: Vec<u16>,
    b_half: Vec<u16>,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// Which of the variants with equal results to use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Choice {
    kind: Kind,
    /// Rows of `x` per kernel call.
    tile: usize,
    /// Up to this many rows, 4-bit weights are unpacked inside the kernel, again for every tile. With more rows it is
    /// cheaper to unpack a panel once, into memory.
    halves: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Every 64-bit ARM CPU.
    Plain,
    /// `sdot`: 4 outputs, 4 inputs each, for one row.
    Dot,
    /// `smmla`: 2 outputs, 8 inputs each, for two rows.
    Matrix,
}

impl Kind {
    fn supported(self) -> bool {
        match self {
            Kind::Plain => true,
            Kind::Dot => is_aarch64_feature_detected!("dotprod"),
            Kind::Matrix => matrix_supported(),
        }
    }

    /// Inputs per step in the packed weights.
    fn step(self) -> usize {
        if self == Kind::Matrix { 8 } else { 4 }
    }
}

impl Choice {
    fn best(step: usize) -> Choice {
        Choice {
            kind: match step {
                8 => Kind::Matrix,
                _ if Kind::Dot.supported() => Kind::Dot,
                _ => Kind::Plain,
            },
            tile: 4,
            halves: 12,
        }
    }

    /// How many of the `left` rows the next tile takes. Small tiles are slow, so what is left over a whole tile is shared
    /// out over two: 9 rows become 5 and 4. The matrix product works on pairs of rows, so there it counts pairs.
    fn next_tile(self, left: usize) -> usize {
        if self.kind == Kind::Matrix && self.tile > 1 {
            (2 * share(left.div_ceil(2), self.tile.div_ceil(2), 2)).min(left)
        } else {
            share(left, self.tile, 4)
        }
    }

    /// Rows that a tile of `m` takes up in the quantized inputs: whole pairs for the matrix product, but a row on its own
    /// goes through `sdot` and has no partner.
    fn slots(self, m: usize) -> usize {
        if self.kind == Kind::Matrix && m > 1 {
            m.next_multiple_of(2)
        } else {
            m
        }
    }
}

/// Copies the first values of a panel's results. Nearly always that is all of them, and a fixed length is much faster.
#[inline(always)]
fn put<const N: usize>(to: &mut [f32], from: &[f32; N]) {
    if let Ok(to) = <&mut [f32; N]>::try_from(&mut *to) {
        *to = *from;
    } else {
        to.copy_from_slice(&from[..to.len()]);
    }
}

fn share(left: usize, tile: usize, small: usize) -> usize {
    if left > tile && left < tile + small {
        left.div_ceil(2)
    } else {
        left.min(tile)
    }
}

/// Shape of a packed matrix.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    cols: usize,
    /// `Q8` or `Q4`.
    format: Format,
    /// Inputs that share an `sw`: a multiple of 16 that divides [`X_BLOCK`].
    group: usize,
    /// Inputs per step: 4 or 8.
    step: usize,
}

impl Shape {
    fn new(rows: usize, cols: usize, format: Format, step: usize) -> Shape {
        Shape {
            rows,
            cols,
            format,
            group: W_GROUP,
            step,
        }
    }

    fn check(&self) {
        assert!(self.group > 0 && self.group.is_multiple_of(16) && X_BLOCK.is_multiple_of(self.group));
        assert!(self.step == 4 || self.step == 8);
    }

    fn steps(&self) -> usize {
        self.cols.div_ceil(self.step)
    }

    fn groups(&self) -> usize {
        self.cols.div_ceil(self.group)
    }

    fn step_bytes(&self) -> usize {
        if self.format == Format::Q4 {
            PANEL * self.step / 2
        } else {
            PANEL * self.step
        }
    }

    fn panel_bytes(&self) -> usize {
        PANEL * 4 + self.groups() * PANEL * 2 + self.steps() * self.step_bytes()
    }

    /// The same panel with one byte per weight.
    fn wide_bytes(&self) -> usize {
        PANEL * 4 + self.groups() * PANEL * 2 + self.steps() * PANEL * self.step
    }

    fn byte_len(&self) -> usize {
        self.rows.div_ceil(PANEL) * self.panel_bytes()
    }
}

fn pack_f32(w: &[f32], rows: usize, cols: usize, out: &mut [u8]) {
    let mut out = out.as_chunks_mut::<4>().0.iter_mut();
    for first in (0..rows).step_by(PANEL) {
        for c in 0..cols {
            for r in first..first + PANEL {
                let value = if r < rows { w[r * cols + c] } else { 0. };
                *out.next().expect("byte_len counted these") = value.to_le_bytes();
            }
        }
    }
}

fn pack(shape: Shape, q: &Quantized, out: &mut [u8]) {
    shape.check();
    let Shape {
        rows,
        cols,
        format,
        group,
        step,
    } = shape;
    let groups = shape.groups();
    assert_eq!(out.len(), shape.byte_len());
    assert!(q.w.len() == rows * cols && q.sw.len() == rows * groups && q.base.len() == rows);
    let code = |r: usize, c: usize| {
        if r < rows && c < cols {
            q.w[r * cols + c] as u8
        } else {
            0
        }
    };
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        out[at..][..bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
    };
    for first in (0..rows).step_by(PANEL) {
        let panel = first..first + PANEL;
        panel
            .clone()
            .for_each(|r| put(&q.base.get(r).unwrap_or(&0.).to_le_bytes()));
        for g in 0..groups {
            panel
                .clone()
                .for_each(|r| put(&if r < rows { q.sw[r * groups + g] } else { 0 }.to_le_bytes()));
            for c in (g * group..((g + 1) * group).min(cols)).step_by(step) {
                if format == Format::Q4 {
                    for r in first..first + PANEL / 2 {
                        (c..c + step).for_each(|c| put(&[(code(r, c) & 15) | (code(r + PANEL / 2, c) << 4)]));
                    }
                } else {
                    panel
                        .clone()
                        .for_each(|r| (c..c + step).for_each(|c| put(&[code(r, c)])));
                }
            }
        }
    }
}

fn unpack_row<const STEP: usize>(w: &Packed, row: usize, out: &mut [f32]) {
    let (panel, lane) = (row / PANEL, row % PANEL);
    if w.format == Format::F32 {
        let panel = &w.data.as_f32()[panel * PANEL * w.cols..][..PANEL * w.cols];
        out.iter_mut()
            .zip(panel.as_chunks::<PANEL>().0)
            .for_each(|(out, w)| *out = w[lane]);
        return;
    }
    let shape = Shape::new(w.rows, w.cols, w.format, STEP);
    let data = &w.data.as_slice()[panel * shape.panel_bytes()..][..shape.panel_bytes()];
    let base = f32::from_le_bytes(std::array::from_fn(|i| data[lane * 4 + i]));
    let group_bytes = PANEL * 2 + shape.group / STEP * shape.step_bytes();
    for (out, data) in out.chunks_mut(shape.group).zip(data[PANEL * 4..].chunks(group_bytes)) {
        let sw = i16::from_le_bytes([data[lane * 2], data[lane * 2 + 1]]);
        for (c, out) in out.iter_mut().enumerate() {
            let step = &data[PANEL * 2 + c / STEP * shape.step_bytes()..];
            let code = if w.format == Format::Q8 {
                step[lane * STEP + c % STEP] as i8
            } else {
                let both = step[lane % 4 * STEP + c % STEP];
                (if lane < 4 { both << 4 } else { both }) as i8 >> 4
            };
            *out = code as f32 * (sw as f32 * base);
        }
    }
}

fn grown<T: Copy>(buffer: &mut Vec<T>, len: usize, zero: T) -> &mut [T] {
    if buffer.len() < len {
        buffer.resize(len, zero);
    }
    &mut buffer[..len]
}

/// y = x * W^T + bias for 8-bit and 4-bit weights. `choice` is open for tests and benchmarks.
fn matmul_as(
    shape: Shape,
    data: &[u8],
    x: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    y: &mut [f32],
    buffers: &mut Buffers,
    choice: Choice,
) {
    let Shape {
        rows,
        cols,
        format,
        step,
        ..
    } = shape;
    shape.check();
    // What the unsafe code below relies on.
    assert_eq!(data.len(), shape.byte_len());
    assert_eq!(x.len(), n * cols);
    assert_eq!(y.len(), n * rows);
    assert!((1..=TILE).contains(&choice.tile));
    assert!(choice.kind.supported() && choice.kind.step() == step);
    let four = format == Format::Q4;
    let width = cols.next_multiple_of(16);
    let blocks = cols.div_ceil(X_BLOCK);
    let panel_bytes = shape.panel_bytes();
    let wide_bytes = shape.wide_bytes();

    let mut sums = [[0f32; PANEL]; TILE];
    let mut done = 0;
    while done < n {
        let batch = if n - done <= BATCH + TILE { n - done } else { BATCH };
        // Only the last two tiles can be odd, so two spare rows are enough. An odd tile's partner row keeps whatever an
        // earlier call left there: any bytes are valid, and what comes out of them is not used.
        let spare = batch + if choice.tile % 2 == 0 { 2 } else { batch };
        let q = grown(&mut buffers.inputs, spare * width, 0);
        let scales = grown(&mut buffers.scales, spare * blocks, 0.);
        let (mut row, mut slot) = (0, 0);
        while row < batch {
            let m = choice.next_tile(batch - row);
            let slots = choice.slots(m);
            for r in 0..m {
                let x = &x[(done + row + r) * cols..][..cols];
                let scales = &mut scales[slot * blocks..][..slots * blocks];
                quantize(
                    x,
                    &mut q[slot * width..][..slots * width],
                    scales,
                    slots,
                    r,
                    step == 8 && m > 1,
                );
            }
            (row, slot) = (row + m, slot + slots);
        }

        for p in 0..rows.div_ceil(PANEL) {
            let first = p * PANEL;
            let used = PANEL.min(rows - first);
            let mut panel = &data[p * panel_bytes..][..panel_bytes];
            let halves = four && batch <= choice.halves.max(1);
            if four && !halves {
                let wide = grown(&mut buffers.panel, wide_bytes.div_ceil(64), Line([0; 64]));
                // SAFETY: a line is 64 plain bytes without padding, and `wide` holds at least `wide_bytes` of them.
                let wide = unsafe { std::slice::from_raw_parts_mut(wide.as_mut_ptr().cast::<u8>(), wide_bytes) };
                unpack(shape, panel, wide);
                panel = wide;
            }
            let mut offset = [0f32; PANEL];
            if let Some(bias) = bias {
                offset[..used].copy_from_slice(&bias[first..][..used]);
            }
            let (mut row, mut slot) = (0, 0);
            while row < batch {
                let m = choice.next_tile(batch - row);
                let args = Args {
                    panel: panel.as_ptr(),
                    x: q[slot * width..].as_ptr(),
                    x_scales: scales[slot * blocks..].as_ptr(),
                    steps: shape.steps(),
                    group_steps: shape.group / step,
                    offset: &offset,
                };
                // SAFETY: `panel` holds every group of this shape, `x` and `x_scales` hold a tile of `m` rows, written by
                // `quantize` above, and the CPU's features and the step size were checked at the top.
                unsafe {
                    match (four, halves) {
                        (false, _) => any::<false, false>(choice, args, m, &mut sums),
                        (true, false) => any::<true, false>(choice, args, m, &mut sums),
                        (true, true) => any::<true, true>(choice, args, m, &mut sums),
                    }
                }
                for r in 0..m {
                    put(&mut y[(done + row + r) * rows + first..][..used], &sums[r]);
                }
                (row, slot) = (row + m, slot + choice.slots(m));
            }
        }
        done += batch;
    }
}

/// `FOUR`: the weights are 16 times their value. `HALVES`: they are still two to a byte.
unsafe fn any<const FOUR: bool, const HALVES: bool>(
    choice: Choice,
    args: Args,
    m: usize,
    out: &mut [[f32; PANEL]; TILE],
) {
    // SAFETY: the same promises as the caller's.
    unsafe {
        match choice.kind {
            Kind::Plain => plain_any::<FOUR, HALVES>(args, m, out),
            Kind::Dot => dot_any::<FOUR, HALVES>(args, m, out),
            Kind::Matrix => match m {
                1 => matrix_row::<FOUR, HALVES>(args, &mut out[0]),
                2 => matrix_tile::<1, FOUR, HALVES>(args, out),
                3 | 4 => matrix_tile::<2, FOUR, HALVES>(args, out),
                5 | 6 => matrix_tile::<3, FOUR, HALVES>(args, out),
                _ => matrix_tile::<4, FOUR, HALVES>(args, out),
            },
        }
    }
}

/// Quantizes row `r` of a tile of `m` rows. The tile holds 16 inputs of row 0, 16 of row 1 and so on, then the next 16 of
/// row 0. With `pairs` it holds 8 inputs of row 0, 8 of row 1 and so on, then the next 8 of row 0, as `smmla` wants them.
/// Scales go the same way: one block of every row, then the next block.
fn quantize(x: &[f32], q: &mut [i8], scales: &mut [f32], m: usize, r: usize, pairs: bool) {
    for (b, block) in x.chunks(X_BLOCK).enumerate() {
        let mut padded = [0f32; X_BLOCK];
        let block = if block.len() == X_BLOCK {
            block
        } else {
            padded[..block.len()].copy_from_slice(block);
            &padded[..block.len().next_multiple_of(16)]
        };
        // SAFETY: NEON is part of every 64-bit ARM target. `block` is a multiple of 16 long, and slices check the writes.
        unsafe {
            let mut max = vdupq_n_f32(0.);
            for x in block.as_chunks::<8>().0 {
                let (lo, hi) = (vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4)));
                max = vmaxq_f32(max, vmaxq_f32(vabsq_f32(lo), vabsq_f32(hi)));
            }
            let max = vmaxvq_f32(max);
            // Not a number and infinity are neither below nor hidden: they make the whole result not a number.
            let silent = max < TINY;
            scales[b * m + r] = if silent { 0. } else { max / 127. };
            let inverse = if silent { 0. } else { 127. / max };
            for (c, x) in block.as_chunks::<16>().0.iter().enumerate() {
                let part = |i: usize| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(i)), inverse));
                let lo = vqmovn_s16(vcombine_s16(vqmovn_s32(part(0)), vqmovn_s32(part(4))));
                let hi = vqmovn_s16(vcombine_s16(vqmovn_s32(part(8)), vqmovn_s32(part(12))));
                let to = &mut q[(b * (X_BLOCK / 16) + c) * m * 16..][..m * 16];
                if pairs {
                    vst1_s8(to[r * 8..][..8].as_mut_ptr(), lo);
                    vst1_s8(to[(m + r) * 8..][..8].as_mut_ptr(), hi);
                } else {
                    vst1q_s8(to[r * 16..][..16].as_mut_ptr(), vcombine_s8(lo, hi));
                }
            }
        }
    }
}

/// A 4-bit panel as an 8-bit one, with every weight 16 times its value.
fn unpack(shape: Shape, from: &[u8], to: &mut [u8]) {
    let (step, group_steps) = (shape.step, shape.group / shape.step);
    let (base, mut from) = from.split_at(PANEL * 4);
    let (to_base, mut to) = to.split_at_mut(PANEL * 4);
    to_base.copy_from_slice(base);
    let mut left = shape.steps();
    while left > 0 {
        let here = left.min(group_steps);
        let (sw, rest) = from.split_at(PANEL * 2);
        let (weights, rest) = rest.split_at(here * step * 4);
        from = rest;
        let (to_sw, to_rest) = to.split_at_mut(PANEL * 2);
        let (to_weights, to_rest) = to_rest.split_at_mut(here * step * 8);
        to = to_rest;
        to_sw.copy_from_slice(sw);
        for (w, to) in weights
            .chunks_exact(step * 4)
            .zip(to_weights.chunks_exact_mut(step * 8))
        {
            // Outputs 0 to 3, then 4 to 7.
            let (low, high) = to.split_at_mut(step * 4);
            let to = low.as_chunks_mut::<16>().0.iter_mut().zip(high.as_chunks_mut::<16>().0);
            for (w, (low, high)) in w.as_chunks::<16>().0.iter().zip(to) {
                // SAFETY: NEON is part of every 64-bit ARM target, and all three arrays hold 16 bytes.
                unsafe {
                    let w = vld1q_u8(w.as_ptr());
                    vst1q_u8(low.as_mut_ptr(), vshlq_n_u8::<4>(w));
                    vst1q_u8(high.as_mut_ptr(), vandq_u8(w, vdupq_n_u8(0xf0)));
                }
            }
        }
        left -= here;
    }
}

#[derive(Clone, Copy)]
struct Args<'a> {
    panel: *const u8,
    x: *const i8,
    x_scales: *const f32,
    steps: usize,
    group_steps: usize,
    offset: &'a [f32; PANEL],
}

/// The next 32 weights in memory order, as two vectors, from 32 bytes or (`HALVES`) 16.
#[inline(always)]
unsafe fn next_weights<const HALVES: bool>(panel: &mut *const u8) -> [int8x16_t; 2] {
    // SAFETY: the caller has that many bytes left at `panel`. NEON is part of every 64-bit ARM target.
    unsafe {
        let w = vld1q_u8(*panel);
        if HALVES {
            *panel = panel.add(16);
            [
                vreinterpretq_s8_u8(vshlq_n_u8::<4>(w)),
                vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(0xf0))),
            ]
        } else {
            let both = [vreinterpretq_s8_u8(w), vld1q_s8(panel.add(16).cast())];
            *panel = panel.add(32);
            both
        }
    }
}

/// The 8 scales of a group.
#[inline(always)]
unsafe fn next_scales(panel: &mut *const u8) -> [int32x4_t; 2] {
    // SAFETY: the caller has 16 bytes left at `panel`. NEON is part of every 64-bit ARM target.
    unsafe {
        let sw = vld1q_s16(panel.cast());
        *panel = panel.add(16);
        [vmovl_s16(vget_low_s16(sw)), vmovl_high_s16(sw)]
    }
}

/// A sum of products as it is, or with weights 16 times too large, shifted back.
#[inline(always)]
fn settle<const FOUR: bool>(sum: int32x4_t) -> int32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    if FOUR { unsafe { vshrq_n_s32::<4>(sum) } } else { sum }
}

/// Adds, for each of 4 outputs, 4 weights times the 4 inputs in one quarter of `x`.
macro_rules! sdot {
    ($sum:expr, $w:expr, $x:expr, $lane:literal) => {
        vdotq_laneq_s32::<$lane>($sum, $w, $x)
    };
}

/// The same without the dot product. Two products of at most 128 * 127 fit 16 bits.
macro_rules! sdot_plain {
    ($sum:expr, $w:expr, $x:expr, $lane:literal) => {{
        let x = vreinterpretq_s8_s32(vdupq_laneq_s32::<$lane>(vreinterpretq_s32_s8($x)));
        let w = $w;
        let pairs = vpaddq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(x)), vmull_high_s8(w, x));
        vpadalq_s16($sum, pairs)
    }};
}

macro_rules! integer_kernels {
    ($any:ident, $tile:ident, $features:literal, $dot:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $any<const FOUR: bool, const HALVES: bool>(args: Args, m: usize, out: &mut [[f32; PANEL]; TILE]) {
            // SAFETY: the same promises as the caller's.
            unsafe {
                match m {
                    1 => $tile::<1, FOUR, HALVES>(args, out),
                    2 => $tile::<2, FOUR, HALVES>(args, out),
                    3 => $tile::<3, FOUR, HALVES>(args, out),
                    4 => $tile::<4, FOUR, HALVES>(args, out),
                    5 => $tile::<5, FOUR, HALVES>(args, out),
                    6 => $tile::<6, FOUR, HALVES>(args, out),
                    7 => $tile::<7, FOUR, HALVES>(args, out),
                    _ => $tile::<8, FOUR, HALVES>(args, out),
                }
            }
        }

        /// `M` rows times one panel.
        #[target_feature(enable = $features)]
        unsafe fn $tile<const M: usize, const FOUR: bool, const HALVES: bool>(
            args: Args,
            out: &mut [[f32; PANEL]; TILE],
        ) {
            let Args {
                mut panel,
                mut x,
                mut x_scales,
                steps,
                group_steps,
                offset,
                ..
            } = args;
            // SAFETY: the caller hands over a whole panel and a whole tile of `M` rows. Both are read front to back, 32
            // (`HALVES`: 16) bytes a step and 16 bytes a row for every 4 steps, and never past `steps`.
            unsafe {
                let base = [vld1q_f32(panel.cast()), vld1q_f32(panel.cast::<f32>().add(4))];
                panel = panel.add(32);
                let mut total = [[vdupq_n_f32(0.); 2]; M];
                let mut step = 0;
                while step < steps {
                    let block_end = steps.min(step + X_BLOCK / 4);
                    let mut block = [[vdupq_n_s32(0); 2]; M];
                    while step < block_end {
                        let here = group_steps.min(block_end - step);
                        let sw = next_scales(&mut panel);
                        let mut sum = [[vdupq_n_s32(0); 2]; M];
                        macro_rules! step {
                            ($xs:ident, $lane:literal) => {
                                let w = next_weights::<HALVES>(&mut panel);
                                for r in 0..M {
                                    sum[r][0] = $dot!(sum[r][0], w[0], $xs[r], $lane);
                                    sum[r][1] = $dot!(sum[r][1], w[1], $xs[r], $lane);
                                }
                            };
                        }
                        for _ in 0..here / 4 {
                            let xs: [int8x16_t; M] = std::array::from_fn(|r| vld1q_s8(x.add(r * 16)));
                            x = x.add(M * 16);
                            step!(xs, 0);
                            step!(xs, 1);
                            step!(xs, 2);
                            step!(xs, 3);
                        }
                        if here % 4 > 0 {
                            let xs: [int8x16_t; M] = std::array::from_fn(|r| vld1q_s8(x.add(r * 16)));
                            x = x.add(M * 16);
                            match here % 4 {
                                1 => {
                                    step!(xs, 0);
                                }
                                2 => {
                                    step!(xs, 0);
                                    step!(xs, 1);
                                }
                                _ => {
                                    step!(xs, 0);
                                    step!(xs, 1);
                                    step!(xs, 2);
                                }
                            }
                        }
                        for r in 0..M {
                            for h in 0..2 {
                                block[r][h] = vmlaq_s32(block[r][h], settle::<FOUR>(sum[r][h]), sw[h]);
                            }
                        }
                        step += here;
                    }
                    step = block_end;
                    for r in 0..M {
                        let scale = *x_scales.add(r);
                        for h in 0..2 {
                            total[r][h] = vfmaq_n_f32(total[r][h], vcvtq_f32_s32(block[r][h]), scale);
                        }
                    }
                    x_scales = x_scales.add(M);
                }
                let offset = [vld1q_f32(offset.as_ptr()), vld1q_f32(offset.as_ptr().add(4))];
                for r in 0..M {
                    for h in 0..2 {
                        vst1q_f32(
                            out[r].as_mut_ptr().add(h * 4),
                            vfmaq_f32(offset[h], total[r][h], base[h]),
                        );
                    }
                }
            }
        }
    };
}

integer_kernels!(dot_any, dot_tile, "neon,dotprod", sdot);
integer_kernels!(plain_any, plain_tile, "neon", sdot_plain);

/// Adds the products of 2 rows and 2 outputs over 8 inputs. Stable Rust has no intrinsic for it yet.
macro_rules! smmla {
    ($sum:expr, $x:expr, $w:expr) => {
        std::arch::asm!(
            "smmla {sum:v}.4s, {x:v}.16b, {w:v}.16b",
            sum = inout(vreg) $sum,
            x = in(vreg) $x,
            w = in(vreg) $w,
            options(pure, nomem, nostack, preserves_flags)
        )
    };
}

/// One step of 8 inputs for 8 outputs: outputs 0 and 1, 2 and 3, 4 and 5, 6 and 7.
#[inline(always)]
unsafe fn next_pairs<const HALVES: bool>(panel: &mut *const u8) -> [int8x16_t; 4] {
    // SAFETY: the caller has a whole step left at `panel`.
    unsafe {
        let a = next_weights::<HALVES>(panel);
        let b = next_weights::<HALVES>(panel);
        // Two to a byte, outputs 4 to 7 sit in the high halves of 0 to 3.
        if HALVES {
            [a[0], b[0], a[1], b[1]]
        } else {
            [a[0], a[1], b[0], b[1]]
        }
    }
}

/// `P` pairs of rows times one panel in steps of 8 inputs. A running sum holds row 0 output 0, row 0 output 1, row 1
/// output 0, row 1 output 1, and stays in that order until the end.
#[target_feature(enable = "neon,dotprod,i8mm")]
unsafe fn matrix_tile<const P: usize, const FOUR: bool, const HALVES: bool>(
    args: Args,
    out: &mut [[f32; PANEL]; TILE],
) {
    let Args {
        mut panel,
        mut x,
        mut x_scales,
        steps,
        group_steps,
        offset,
        ..
    } = args;
    // SAFETY: the caller hands over a whole panel and a whole tile of `P` pairs of rows. Both are read front to back, 64
    // (`HALVES`: 32) bytes and 16 bytes a pair for every step, and never past `steps`.
    unsafe {
        let base = [vld1q_f32(panel.cast()), vld1q_f32(panel.cast::<f32>().add(4))];
        panel = panel.add(32);
        let mut total = [[vdupq_n_f32(0.); 4]; P];
        let mut step = 0;
        while step < steps {
            let block_end = steps.min(step + X_BLOCK / 8);
            let mut block = [[vdupq_n_s32(0); 4]; P];
            while step < block_end {
                let here = group_steps.min(block_end - step);
                let sw = next_scales(&mut panel).map(|sw| vreinterpretq_s64_s32(sw));
                let sw = [
                    vdupq_laneq_s64::<0>(sw[0]),
                    vdupq_laneq_s64::<1>(sw[0]),
                    vdupq_laneq_s64::<0>(sw[1]),
                    vdupq_laneq_s64::<1>(sw[1]),
                ];
                let mut sum = [[vdupq_n_s32(0); 4]; P];
                for _ in 0..here {
                    let w = next_pairs::<HALVES>(&mut panel);
                    for p in 0..P {
                        let x = vld1q_s8(x.add(p * 16));
                        for o in 0..4 {
                            smmla!(sum[p][o], x, w[o]);
                        }
                    }
                    x = x.add(P * 16);
                }
                for p in 0..P {
                    for o in 0..4 {
                        block[p][o] = vmlaq_s32(block[p][o], settle::<FOUR>(sum[p][o]), vreinterpretq_s32_s64(sw[o]));
                    }
                }
                step += here;
            }
            step = block_end;
            for p in 0..P {
                let pair = vld1_f32(x_scales.add(p * 2));
                let pair = vcombine_f32(vdup_lane_f32::<0>(pair), vdup_lane_f32::<1>(pair));
                for o in 0..4 {
                    total[p][o] = vfmaq_f32(total[p][o], vcvtq_f32_s32(block[p][o]), pair);
                }
            }
            x_scales = x_scales.add(P * 2);
        }
        // An odd step count leaves half of the last 16 inputs unread, but nothing follows them.
        let offset = [vld1q_f32(offset.as_ptr()), vld1q_f32(offset.as_ptr().add(4))];
        for p in 0..P {
            let total = total[p].map(|t| vreinterpretq_f64_f32(t));
            for h in 0..2 {
                let first = vreinterpretq_f32_f64(vzip1q_f64(total[h * 2], total[h * 2 + 1]));
                let second = vreinterpretq_f32_f64(vzip2q_f64(total[h * 2], total[h * 2 + 1]));
                vst1q_f32(out[p * 2].as_mut_ptr().add(h * 4), vfmaq_f32(offset[h], first, base[h]));
                vst1q_f32(
                    out[p * 2 + 1].as_mut_ptr().add(h * 4),
                    vfmaq_f32(offset[h], second, base[h]),
                );
            }
        }
    }
}

/// One row times one panel in steps of 8 inputs. The matrix product would waste half its work on a second row, so this uses
/// `sdot`, which leaves two sums per output to add up.
#[target_feature(enable = "neon,dotprod,i8mm")]
unsafe fn matrix_row<const FOUR: bool, const HALVES: bool>(args: Args, out: &mut [f32; PANEL]) {
    let Args {
        mut panel,
        mut x,
        mut x_scales,
        steps,
        group_steps,
        offset,
    } = args;
    // SAFETY: as above, with one row whose inputs lie in their own order.
    unsafe {
        let base = [vld1q_f32(panel.cast()), vld1q_f32(panel.cast::<f32>().add(4))];
        panel = panel.add(32);
        let mut total = [vdupq_n_f32(0.); 2];
        let mut step = 0;
        while step < steps {
            let block_end = steps.min(step + X_BLOCK / 8);
            let mut block = [vdupq_n_s32(0); 2];
            while step < block_end {
                let here = group_steps.min(block_end - step);
                let sw = next_scales(&mut panel);
                let mut sum = [vdupq_n_s32(0); 4];
                for _ in 0..here {
                    let xs = vreinterpretq_s8_s64(vld1q_dup_s64(x.cast()));
                    x = x.add(8);
                    let w = next_pairs::<HALVES>(&mut panel);
                    for o in 0..4 {
                        sum[o] = vdotq_s32(sum[o], w[o], xs);
                    }
                }
                for h in 0..2 {
                    let sum = vpaddq_s32(sum[h * 2], sum[h * 2 + 1]);
                    block[h] = vmlaq_s32(block[h], settle::<FOUR>(sum), sw[h]);
                }
                step += here;
            }
            for h in 0..2 {
                total[h] = vfmaq_n_f32(total[h], vcvtq_f32_s32(block[h]), *x_scales);
            }
            x_scales = x_scales.add(1);
        }
        for h in 0..2 {
            let offset = vld1q_f32(offset.as_ptr().add(h * 4));
            vst1q_f32(out.as_mut_ptr().add(h * 4), vfmaq_f32(offset, total[h], base[h]));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// f32 products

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
    buffers: &mut Buffers,
) {
    let packed = grown(&mut buffers.b, n.next_multiple_of(PANEL) * k, 0.);
    if k > 0 {
        for (p, panel) in packed.chunks_exact_mut(k * PANEL).enumerate() {
            let first = p * PANEL;
            let used = PANEL.min(n - first);
            for (i, to) in panel.as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
                let from = &b[i * b_stride + first..][..used];
                if let Ok(from) = <&[f32; PANEL]>::try_from(from) {
                    *to = *from;
                } else {
                    *to = [0.; PANEL];
                    to[..used].copy_from_slice(from);
                }
            }
        }
    }
    panels_f32(packed, m, n, k, a, a_stride, None, c, c_stride);
}

/// C = A * B + bias, B in panels of 8 columns.
fn panels_f32(
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    bias: Option<&[f32]>,
    c: &mut [f32],
    c_stride: usize,
) {
    assert_eq!(b.len(), n.next_multiple_of(PANEL) * k);
    if m == 0 || n == 0 {
        return;
    }
    if m == 1 && k > 0 {
        return row_f32(b, n, &a[..k], bias, c);
    }
    assert!(k == 0 || a.len() >= (m - 1) * a_stride + k);
    assert!(m == 1 || (a_stride >= k && c_stride >= n));
    let mut sums = [[0f32; PANEL]; TILE];
    for p in 0..n.div_ceil(PANEL) {
        let first = p * PANEL;
        let used = PANEL.min(n - first);
        let panel = &b[first * k..][..k * PANEL];
        let mut row = 0;
        while row < m {
            let tile = share(m - row, TILE, 4);
            let a = a[if k == 0 { 0 } else { row * a_stride }..].as_ptr();
            // SAFETY: `panel` holds k * 8 values, and the check above covers k values in each of the `tile` rows from `a`.
            unsafe {
                match tile {
                    1 => f32_tile::<1>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    2 => f32_tile::<2>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    3 => f32_tile::<3>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    4 => f32_tile::<4>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    5 => f32_tile::<5>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    6 => f32_tile::<6>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    7 => f32_tile::<7>(panel.as_ptr(), a, a_stride, k, &mut sums),
                    _ => f32_tile::<8>(panel.as_ptr(), a, a_stride, k, &mut sums),
                }
            }
            for r in 0..tile {
                let c = &mut c[(row + r) * c_stride + first..][..used];
                put(c, &sums[r]);
                if let Some(bias) = bias {
                    c.iter_mut().zip(&bias[first..]).for_each(|(c, b)| *c += b);
                }
            }
            row += tile;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn f32_tile<const M: usize>(
    mut b: *const f32,
    a: *const f32,
    a_stride: usize,
    k: usize,
    out: &mut [[f32; PANEL]; TILE],
) {
    // SAFETY: the caller hands over k * 8 values at `b` and k values at each of `M` rows from `a`.
    unsafe {
        let rows: [*const f32; M] = std::array::from_fn(|r| a.add(r * a_stride));
        let mut sum = [[vdupq_n_f32(0.); 2]; M];
        macro_rules! one {
            ($xs:ident, $lane:literal) => {
                let (b0, b1) = (vld1q_f32(b), vld1q_f32(b.add(4)));
                b = b.add(8);
                for r in 0..M {
                    sum[r][0] = vfmaq_laneq_f32::<$lane>(sum[r][0], b0, $xs[r]);
                    sum[r][1] = vfmaq_laneq_f32::<$lane>(sum[r][1], b1, $xs[r]);
                }
            };
        }
        for i in 0..k / 4 {
            let xs: [float32x4_t; M] = std::array::from_fn(|r| vld1q_f32(rows[r].add(i * 4)));
            one!(xs, 0);
            one!(xs, 1);
            one!(xs, 2);
            one!(xs, 3);
        }
        for i in k / 4 * 4..k {
            let xs: [float32x4_t; M] = std::array::from_fn(|r| vdupq_n_f32(*rows[r].add(i)));
            one!(xs, 0);
        }
        for r in 0..M {
            vst1q_f32(out[r].as_mut_ptr(), sum[r][0]);
            vst1q_f32(out[r].as_mut_ptr().add(4), sum[r][1]);
        }
    }
}

/// One row. A multiply-add takes several cycles, so four panels run side by side to keep the CPU busy, each in order of k.
fn row_f32(b: &[f32], n: usize, a: &[f32], bias: Option<&[f32]>, c: &mut [f32]) {
    let k = a.len();
    for (q, panels) in b.chunks(4 * PANEL * k).enumerate() {
        let first = q * 4 * PANEL;
        let mut sums = [[0f32; PANEL]; 4];
        if panels.len() == 4 * PANEL * k {
            // SAFETY: NEON is part of every 64-bit ARM target. There are four panels of k * 8 values, and i < k.
            unsafe {
                let mut sum = [[vdupq_n_f32(0.); 2]; 4];
                for i in 0..k {
                    let x = vdupq_n_f32(a[i]);
                    for p in 0..4 {
                        let b = panels.as_ptr().add((p * k + i) * PANEL);
                        sum[p][0] = vfmaq_f32(sum[p][0], x, vld1q_f32(b));
                        sum[p][1] = vfmaq_f32(sum[p][1], x, vld1q_f32(b.add(4)));
                    }
                }
                for p in 0..4 {
                    vst1q_f32(sums[p].as_mut_ptr(), sum[p][0]);
                    vst1q_f32(sums[p].as_mut_ptr().add(4), sum[p][1]);
                }
            }
        } else {
            for (panel, sums) in panels.chunks_exact(PANEL * k).zip(&mut sums) {
                let mut out = [[0f32; PANEL]; TILE];
                // SAFETY: NEON is part of every 64-bit ARM target. The panel holds k * 8 values and `a` holds k.
                unsafe { f32_tile::<1>(panel.as_ptr(), a.as_ptr(), k, k, &mut out) };
                *sums = out[0];
            }
        }
        let used = (4 * PANEL).min(n - first);
        c[first..][..used].copy_from_slice(&sums.as_flattened()[..used]);
        if let Some(bias) = bias {
            c[first..][..used]
                .iter_mut()
                .zip(&bias[first..])
                .for_each(|(c, b)| *c += b);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Half precision inside

/// `gemm_f32`, computed in half precision where that is safe: about twice as fast, with a relative error near 1e-3 of the
/// largest terms. Falls back to f32 on a CPU without fp16, and when a sum could leave the range of a half.
pub fn gemm_half(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    c_stride: usize,
    buffers: &mut Buffers,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(m == 1 || (a_stride >= k && c_stride >= n));
    assert!(k <= 1 || b_stride >= n);
    let largest = |x: &[f32], rows: usize, stride: usize, cols: usize| {
        (0..rows)
            .map(|r| max_abs(&x[r * stride..][..cols]))
            .fold(0f32, |a, b| if b.is_nan() { b } else { a.max(b) })
    };
    let safe = k > 0 && is_aarch64_feature_detected!("fp16") && {
        let (a, b) = (largest(a, m, a_stride, k), largest(b, k, b_stride, n));
        // Written so that not-a-number says no.
        a < 6e4 && b < 6e4 && a * b * (k as f32) < 6e4
    };
    if !safe {
        return gemm_f32(m, n, k, a, a_stride, b, b_stride, c, c_stride, buffers);
    }
    const WIDE: usize = 2 * PANEL;
    let deep = k.next_multiple_of(8);
    let halves = grown(&mut buffers.b_half, n.next_multiple_of(WIDE) * deep, 0);
    for (p, panel) in halves.chunks_exact_mut(deep * WIDE).enumerate() {
        let first = p * WIDE;
        let used = WIDE.min(n - first);
        for (i, to) in panel.as_chunks_mut::<WIDE>().0.iter_mut().enumerate() {
            to_half(if i < k { &b[i * b_stride + first..][..used] } else { &[] }, to);
        }
    }
    let rows = grown(&mut buffers.a_half, TILE * deep, 0);
    let mut sums = [[0f32; WIDE]; TILE];
    let mut row = 0;
    while row < m {
        let tile = share(m - row, TILE, 4);
        for r in 0..tile {
            let from = &a[(row + r) * a_stride..][..k];
            for (i, from) in from.chunks(8).enumerate() {
                to_half(from, &mut rows[(i * tile + r) * 8..][..8]);
            }
        }
        for (p, panel) in halves.chunks_exact(deep * WIDE).enumerate() {
            let first = p * WIDE;
            let used = WIDE.min(n - first);
            // SAFETY: fp16 was checked. `panel` holds deep * 16 values and `rows` a tile of `tile` rows with `deep` values.
            unsafe {
                match tile {
                    1 => half_tile::<1>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    2 => half_tile::<2>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    3 => half_tile::<3>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    4 => half_tile::<4>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    5 => half_tile::<5>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    6 => half_tile::<6>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    7 => half_tile::<7>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                    _ => half_tile::<8>(panel.as_ptr(), rows.as_ptr(), deep, &mut sums),
                }
            }
            for r in 0..tile {
                put(&mut c[(row + r) * c_stride + first..][..used], &sums[r]);
            }
        }
        row += tile;
    }
}

fn max_abs(x: &[f32]) -> f32 {
    let (parts, rest) = x.as_chunks::<16>();
    // SAFETY: NEON is part of every 64-bit ARM target, and each part has the 16 values that are read.
    let max = unsafe {
        let mut max = [vdupq_n_f32(0.); 4];
        for x in parts {
            for i in 0..4 {
                max[i] = vmaxq_f32(max[i], vabsq_f32(vld1q_f32(x.as_ptr().add(i * 4))));
            }
        }
        vmaxvq_f32(vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3])))
    };
    rest.iter().fold(max, |a, b| {
        if b.is_nan() || a.is_nan() {
            f32::NAN
        } else {
            a.max(b.abs())
        }
    })
}

/// Converts to halves and fills up with zeros. `to` is a multiple of 8 long.
fn to_half(from: &[f32], to: &mut [u16]) {
    for (i, to) in to.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let from = from.get(i * 8..).unwrap_or(&[]);
        let mut padded = [0f32; 8];
        let from = from.first_chunk::<8>().unwrap_or_else(|| {
            padded[..from.len()].copy_from_slice(from);
            &padded
        });
        // SAFETY: NEON, with this conversion, is part of every 64-bit ARM target. Both arrays hold 8 values.
        unsafe {
            let lo = vcvt_f16_f32(vld1q_f32(from.as_ptr()));
            let hi = vcvt_f16_f32(vld1q_f32(from.as_ptr().add(4)));
            vst1q_u16(
                to.as_mut_ptr(),
                vcombine_u16(vreinterpret_u16_f16(lo), vreinterpret_u16_f16(hi)),
            );
        }
    }
}

/// `M` rows times a panel of 16 columns. `k` is a multiple of 8.
#[target_feature(enable = "neon,fp16")]
unsafe fn half_tile<const M: usize>(
    mut b: *const u16,
    mut a: *const u16,
    k: usize,
    out: &mut [[f32; 2 * PANEL]; TILE],
) {
    // SAFETY: the caller hands over k * 16 values at `b` and k * M at `a`. Both are read front to back.
    unsafe {
        let load = |p: *const u16| vreinterpretq_f16_u16(vld1q_u16(p));
        let mut sum = [[vreinterpretq_f16_u16(vdupq_n_u16(0)); 2]; M];
        macro_rules! one {
            ($xs:ident, $($lane:literal)*) => {$(
                let (b0, b1) = (load(b), load(b.add(8)));
                b = b.add(16);
                for r in 0..M {
                    sum[r][0] = vfmaq_laneq_f16::<$lane>(sum[r][0], b0, $xs[r]);
                    sum[r][1] = vfmaq_laneq_f16::<$lane>(sum[r][1], b1, $xs[r]);
                }
            )*};
        }
        for _ in 0..k / 8 {
            let xs: [float16x8_t; M] = std::array::from_fn(|r| load(a.add(r * 8)));
            a = a.add(M * 8);
            one!(xs, 0 1 2 3 4 5 6 7);
        }
        for r in 0..M {
            for h in 0..2 {
                let to = out[r].as_mut_ptr().add(h * 8);
                vst1q_f32(to, vcvt_f32_f16(vget_low_f16(sum[r][h])));
                vst1q_f32(to.add(4), vcvt_high_f32_f16(sum[r][h]));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolution over time

/// Frames `at - 4` to `at + 4` of one channel group are nine loads. Four output frames at a time share most of them, and
/// the kernel stays in registers.
fn depthwise_9(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), t * channels);
    assert_eq!(y.len(), t * channels);
    assert_eq!(kernel.len(), 9 * channels);
    assert_eq!(bias.len(), channels);
    if channels == 0 {
        return;
    }
    let mut at = 0;
    while at < t {
        if at >= 4 && at + 8 <= t {
            // Output frames at .. at + 4 see input frames at - 4 .. at + 8, all inside the clip.
            let window = &x[(at - 4) * channels..][..12 * channels];
            let out = &mut y[at * channels..][..4 * channels];
            let whole = channels / 4 * 4;
            for c in (0..whole).step_by(4) {
                // SAFETY: NEON is part of every 64-bit ARM target. c + 4 <= channels, and the slices above hold 12 and 4
                // frames, `kernel` 9 and `bias` 1.
                unsafe {
                    let taps: [float32x4_t; 9] =
                        std::array::from_fn(|i| vld1q_f32(kernel.as_ptr().add(i * channels + c)));
                    let xs: [float32x4_t; 12] =
                        std::array::from_fn(|i| vld1q_f32(window.as_ptr().add(i * channels + c)));
                    let mut sum = [vld1q_f32(bias.as_ptr().add(c)); 4];
                    for i in 0..9 {
                        for f in 0..4 {
                            sum[f] = vfmaq_f32(sum[f], xs[i + f], taps[i]);
                        }
                    }
                    for f in 0..4 {
                        vst1q_f32(out.as_mut_ptr().add(f * channels + c), sum[f]);
                    }
                }
            }
            for c in whole..channels {
                for f in 0..4 {
                    out[f * channels + c] = (0..9).fold(bias[c], |sum, i| {
                        window[(i + f) * channels + c].mul_add(kernel[i * channels + c], sum)
                    });
                }
            }
            at += 4;
        } else {
            let out = &mut y[at * channels..][..channels];
            out.copy_from_slice(bias);
            for (tap, kernel) in kernel.chunks_exact(channels).enumerate() {
                if at + tap >= 4 && at + tap - 4 < t {
                    multiply_add(out, &x[(at + tap - 4) * channels..][..channels], kernel);
                }
            }
            at += 1;
        }
    }
}

fn weighted_sum_9(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    let channels = y.len();
    assert_eq!(kernel.len(), 9 * channels);
    assert_eq!(bias.len(), channels);
    assert!(rows.iter().all(|r| r.len() == channels));
    let whole = channels / 4 * 4;
    for c in (0..whole).step_by(4) {
        // SAFETY: NEON is part of every 64-bit ARM target, and c + 4 <= channels, which all lengths were checked against.
        unsafe {
            let mut sum = vld1q_f32(bias.as_ptr().add(c));
            for i in 0..9 {
                sum = vfmaq_f32(
                    sum,
                    vld1q_f32(rows[i].as_ptr().add(c)),
                    vld1q_f32(kernel.as_ptr().add(i * channels + c)),
                );
            }
            vst1q_f32(y.as_mut_ptr().add(c), sum);
        }
    }
    for c in whole..channels {
        y[c] = (0..9).fold(bias[c], |sum, i| rows[i][c].mul_add(kernel[i * channels + c], sum));
    }
}

/// y += a * b
fn multiply_add(y: &mut [f32], a: &[f32], b: &[f32]) {
    map3(y, a, b, |y, a, b| {
        // SAFETY: NEON is part of every 64-bit ARM target.
        unsafe { vfmaq_f32(y, a, b) }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Vector helpers

/// y = f(y), four values at a time. The last few go through the same arithmetic, so a value never depends on its place.
#[inline(always)]
fn map1(y: &mut [f32], f: impl Fn(float32x4_t) -> float32x4_t) {
    let (parts, rest) = y.as_chunks_mut::<4>();
    // SAFETY: NEON is part of every 64-bit ARM target, and every array read or written holds four values.
    unsafe {
        for y in parts {
            vst1q_f32(y.as_mut_ptr(), f(vld1q_f32(y.as_ptr())));
        }
        if !rest.is_empty() {
            let mut last = [0f32; 4];
            last[..rest.len()].copy_from_slice(rest);
            vst1q_f32(last.as_mut_ptr(), f(vld1q_f32(last.as_ptr())));
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }
}

/// y = f(y, a, b), in the same way.
#[inline(always)]
fn map3(y: &mut [f32], a: &[f32], b: &[f32], f: impl Fn(float32x4_t, float32x4_t, float32x4_t) -> float32x4_t) {
    assert!(a.len() == y.len() && b.len() == y.len());
    let (parts, rest) = y.as_chunks_mut::<4>();
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    // SAFETY: NEON is part of every 64-bit ARM target, and every array read or written holds four values.
    unsafe {
        for ((y, a), b) in parts.iter_mut().zip(a).zip(b) {
            vst1q_f32(
                y.as_mut_ptr(),
                f(vld1q_f32(y.as_ptr()), vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr())),
            );
        }
        if !rest.is_empty() {
            let load = |x: &[f32]| {
                let mut last = [0f32; 4];
                last[..x.len()].copy_from_slice(x);
                vld1q_f32(last.as_ptr())
            };
            let mut last = [0f32; 4];
            vst1q_f32(last.as_mut_ptr(), f(load(rest), load(a_rest), load(b_rest)));
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }
}

/// Below this the result is so small that it counts as zero.
const EXP_LOW: f32 = -87.336_54;
/// Above this the result is infinite.
const EXP_HIGH: f32 = 88.722_84;

/// 2^n and e^r with e^x = 2^n * e^r. r is within half a doubling of zero, and e^r comes from its Taylor series.
#[inline(always)]
fn split_exp(x: float32x4_t) -> (int32x4_t, float32x4_t) {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        // ln 2 in two parts, so that n * ln 2 loses nothing.
        let r = vfmsq_n_f32(x, n, 0.693_359_4);
        let r = vfmsq_n_f32(r, n, -2.121_944_4e-4);
        let mut e = vdupq_n_f32(1. / 5040.);
        for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
            e = vfmaq_f32(vdupq_n_f32(c), e, r);
        }
        (vcvtq_s32_f32(n), e)
    }
}

/// 2^n for n from -126 to 127.
#[inline(always)]
fn power(n: int32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe { vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n, vdupq_n_s32(127)))) }
}

#[inline(always)]
fn exp4(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let (n, e) = split_exp(vminq_f32(vmaxq_f32(x, vdupq_n_f32(EXP_LOW)), vdupq_n_f32(EXP_HIGH)));
        // 2^n in two factors, because 2^128 alone does not fit.
        let half = vshrq_n_s32::<1>(n);
        let e = vmulq_f32(vmulq_f32(e, power(half)), power(vsubq_s32(n, half)));
        let e = vbslq_f32(vcltq_f32(x, vdupq_n_f32(EXP_LOW)), vdupq_n_f32(0.), e);
        vbslq_f32(vcgtq_f32(x, vdupq_n_f32(EXP_HIGH)), vdupq_n_f32(f32::INFINITY), e)
    }
}

/// e^x for x up to 0, where one factor is enough.
#[inline(always)]
fn exp4_below_zero(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let (n, e) = split_exp(vmaxq_f32(x, vdupq_n_f32(EXP_LOW)));
        let e = vmulq_f32(e, power(n));
        vbslq_f32(vcltq_f32(x, vdupq_n_f32(EXP_LOW)), vdupq_n_f32(0.), e)
    }
}

/// Beyond this a sigmoid is as good as 0 or 1, and e^x still is an ordinary number.
const SIGMOID_END: f32 = 87.;

#[inline(always)]
fn sigmoid4(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let one = vdupq_n_f32(1.);
        let end = vdupq_n_f32(SIGMOID_END);
        let (n, e) = split_exp(vnegq_f32(vmaxq_f32(vminq_f32(x, end), vnegq_f32(end))));
        vdivq_f32(one, vfmaq_f32(one, e, power(n)))
    }
}

/// x * sigmoid(x). Far below zero x stops at the same end, or the largest inputs would outgrow the tiny sigmoid.
#[inline(always)]
fn silu4(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe { vmulq_f32(vmaxq_f32(x, vdupq_n_f32(-SIGMOID_END)), sigmoid4(x)) }
}

fn silu(x: &mut [f32]) {
    map1(x, |x| silu4(x));
}

fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    // SAFETY: NEON is part of every 64-bit ARM target.
    map3(y, gate, up, |_, g, u| unsafe { vmulq_f32(silu4(g), u) });
}

fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    // SAFETY: NEON is part of every 64-bit ARM target.
    map3(y, x, gate, |_, x, g| unsafe { vmulq_f32(x, sigmoid4(g)) });
}

fn exp(x: &mut [f32]) {
    map1(x, |x| exp4(x));
}

/// ln x = e * ln 2 + ln m, with m between sqrt(1/2) and sqrt(2), and ln m = 2 artanh((m - 1) / (m + 1)).
fn log(x: &mut [f32]) {
    map1(x, |x| {
        // SAFETY: NEON is part of every 64-bit ARM target.
        unsafe {
            // Numbers below the normal range are made normal first.
            let small = vcltq_f32(x, vdupq_n_f32(f32::MIN_POSITIVE));
            let normal = vbslq_f32(small, vmulq_n_f32(x, 8_388_608.), x);
            let shift = vbslq_f32(small, vdupq_n_f32(-23.), vdupq_n_f32(0.));
            let bits = vreinterpretq_s32_f32(normal);
            let e = vshrq_n_s32::<23>(vsubq_s32(bits, vdupq_n_s32(0x3f35_04f3)));
            let m = vreinterpretq_f32_s32(vsubq_s32(bits, vshlq_n_s32::<23>(e)));
            let e = vaddq_f32(vcvtq_f32_s32(e), shift);
            let one = vdupq_n_f32(1.);
            let f = vsubq_f32(m, one);
            let s = vdivq_f32(f, vaddq_f32(m, one));
            let z = vmulq_f32(s, s);
            let mut p = vdupq_n_f32(2. / 9.);
            for c in [2. / 7., 2. / 5., 2. / 3.] {
                p = vfmaq_f32(vdupq_n_f32(c), p, z);
            }
            // 2 s = f - s f, which keeps the digits that 2 s alone would lose near one.
            let tail = vmulq_f32(s, vsubq_f32(vmulq_f32(p, z), f));
            let tail = vfmaq_n_f32(tail, e, -2.121_944_4e-4);
            let y = vfmaq_n_f32(vaddq_f32(f, tail), e, 0.693_359_4);
            let y = vbslq_f32(vceqq_f32(x, vdupq_n_f32(f32::INFINITY)), x, y);
            let y = vbslq_f32(vceqq_f32(x, vdupq_n_f32(0.)), vdupq_n_f32(f32::NEG_INFINITY), y);
            // Below zero, and not a number: not a number.
            vbslq_f32(vcgeq_f32(x, vdupq_n_f32(0.)), y, vdupq_n_f32(f32::NAN))
        }
    });
}

fn softmax_rows(x: &mut [f32], cols: usize) {
    if cols == 0 {
        return;
    }
    for row in x.chunks_exact_mut(cols) {
        // SAFETY: NEON is part of every 64-bit ARM target, and every array read holds four values.
        unsafe {
            let (parts, rest) = row.as_chunks::<4>();
            let max = parts.iter().fold(vdupq_n_f32(f32::NEG_INFINITY), |max, x| {
                vmaxq_f32(max, vld1q_f32(x.as_ptr()))
            });
            let max = rest.iter().copied().fold(vmaxvq_f32(max), f32::max);
            map1(row, |x| exp4_below_zero(vsubq_f32(x, vdupq_n_f32(max))));
            let (parts, rest) = row.as_chunks::<4>();
            let sum = parts
                .iter()
                .fold(vdupq_n_f32(0.), |sum, x| vaddq_f32(sum, vld1q_f32(x.as_ptr())));
            let scale = 1. / (vaddvq_f32(sum) + rest.iter().sum::<f32>());
            map1(row, |x| vmulq_n_f32(x, scale));
        }
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    let width = weight.len();
    if width == 0 {
        return;
    }
    for (x, y) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        let (parts, rest) = x.as_chunks::<16>();
        // SAFETY: NEON is part of every 64-bit ARM target, and each part holds the 16 values that are read.
        let sum = unsafe {
            let mut sum = [vdupq_n_f32(0.); 4];
            for x in parts {
                for i in 0..4 {
                    let x = vld1q_f32(x.as_ptr().add(i * 4));
                    sum[i] = vfmaq_f32(sum[i], x, x);
                }
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])))
        };
        let sum = rest.iter().fold(sum, |sum, x| x.mul_add(*x, sum));
        let scale = 1. / (sum / width as f32 + eps).sqrt();
        // SAFETY: NEON is part of every 64-bit ARM target.
        map3(y, x, weight, |_, x, w| unsafe { vmulq_f32(vmulq_n_f32(x, scale), w) });
    }
}

fn add_scaled(y: &mut [f32], x: &[f32], scale: f32) {
    // SAFETY: NEON is part of every 64-bit ARM target.
    map3(y, x, x, |y, x, _| unsafe { vfmaq_n_f32(y, x, scale) });
}

fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    assert!(x.len() == 2 * half && sin.len() == half);
    let (a, b) = x.split_at_mut(half);
    let whole = half / 4 * 4;
    for i in (0..whole).step_by(4) {
        // SAFETY: NEON is part of every 64-bit ARM target, and i + 4 <= half, the length of all four slices.
        unsafe {
            let (c, s) = (vld1q_f32(cos.as_ptr().add(i)), vld1q_f32(sin.as_ptr().add(i)));
            let (p, q) = (vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
            vst1q_f32(a.as_mut_ptr().add(i), vfmaq_f32(vnegq_f32(vmulq_f32(q, s)), p, c));
            vst1q_f32(b.as_mut_ptr().add(i), vfmaq_f32(vmulq_f32(p, s), q, c));
        }
    }
    for i in whole..half {
        let (p, q) = (a[i], b[i]);
        a[i] = p.mul_add(cos[i], -(q * sin[i]));
        b[i] = q.mul_add(cos[i], p * sin[i]);
    }
}

#[cfg(test)]
mod tests;

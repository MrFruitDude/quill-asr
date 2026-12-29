//! ARM kernels: NEON, with the dot product (`sdot`) when the CPU has it, and a second backend for the matrix product
//! (`smmla`, the `i8mm` feature).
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
//!
//! A 4-bit pair is the byte `16 * high + low + 8`. As it is, it works as an 8-bit weight, and with one mask it gives
//! `low + 8`. From the two sums of a block, A for the byte and B for the masked one, and the sum X of its inputs:
//! `low = B - 8 X` and `high = (A - B) / 16`, both exact. That takes one instruction per 32 weights instead of two.
//!
//! Everything inside a block of inputs is integer, as the module text asks, so results equal `scalar`'s.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use super::{Backend, Format, PACK_FRAMES, Packed, Quantized, Scratch, X_BLOCK, last_rows, w_group};
use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;
use std::ops::Range;
use std::sync::OnceLock;

mod four;

/// Outputs per panel.
const PANEL: usize = 8;
/// Most rows of `x` that one kernel call works on.
const TILE: usize = 8;
/// Rows of `x` that are quantized at a time. The panels are read again for every such batch, so it is large, but its
/// quantized inputs still fit a server core's own cache.
const BATCH: usize = 96;
/// Largest input of a block that counts as silence. Its inverse still has to be a finite number.
const TINY: f32 = 1e-30;

/// Raise the number at the end whenever the packed bytes change.
const fn layout(step: usize) -> &'static str {
    assert!(
        w_group(Format::Q8) == 32 && w_group(Format::Q4) == X_BLOCK,
        "the names below say 32 and 128"
    );
    match step {
        4 => "neon-8x4-g32-g128-2",
        8 => "neon-8x8-g32-g128-2",
        _ => panic!("steps are 4 or 8 inputs"),
    }
}

/// For every 64-bit ARM CPU.
pub static BACKEND: Backend = backend::<4>("neon");
/// For a CPU with the matrix product, see [`matrix_supported`]. Its packed weights are in another order.
pub static MATRIX_BACKEND: Backend = backend::<8>("neon-i8mm");

pub fn matrix_supported() -> bool {
    is_aarch64_feature_detected!("i8mm") && is_aarch64_feature_detected!("dotprod")
}

/// Whether the matrix product is also the faster one. `smmla` does twice the work of `sdot`. ARM's own cores run both at the
/// same rate, Apple's run it at half the rate, under Linux and in virtual machines too.
pub fn matrix_first() -> bool {
    let apple = || {
        // The upper byte of the lower half names the maker. A file that is not there or not readable says nothing.
        let id = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1");
        let id = id
            .ok()
            .and_then(|id| u64::from_str_radix(id.trim().trim_start_matches("0x"), 16).ok());
        id.is_some_and(|id| (id >> 24) & 0xff == 0x61)
    };
    matrix_supported() && !cfg!(target_vendor = "apple") && !apple()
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
            Format::F32 => {
                let steps = [w.cols * PANEL, PANEL];
                panels_f32(w.data.as_f32(), steps, n, w.rows, w.cols, x, w.cols, bias, y, w.rows);
            }
            _ if STEP == 4 && four::fits(w, n) => four::matmul(w, x, n, bias, y, &mut s.neon.four),
            Format::Q8 | Format::Q4 => {
                let shape = Shape::new(w.rows, w.cols, w.format, STEP);
                let choice = Choice::best(STEP, w.format);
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
        attention_len,
        attention_pack,
        attention,
    }
}

/// Buffers that grow to the largest size asked for and stay.
#[derive(Default)]
pub struct Buffers {
    inputs: Vec<i8>,
    scales: Vec<f32>,
    /// 8 times the sum of the quantized inputs, for every block.
    offsets: Vec<i32>,
    pairs: PairBuffers,
    b: Vec<f32>,
    scores: Vec<f32>,
    /// For attention in half precision: the left side of a product, scores, and sums.
    a_half: Vec<u16>,
    scores_half: Vec<u16>,
    sums_half: Vec<u16>,
    /// Which groups of 8 frames got any weight.
    used: Vec<u16>,
    eights: Vec<usize>,
    four: four::Buffers,
}

/// Which of the variants with equal results to use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Choice {
    kind: Kind,
    /// Rows of `x` per kernel call.
    tile: usize,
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
    fn best(step: usize, format: Format) -> Choice {
        Choice {
            kind: match step {
                8 => Kind::Matrix,
                _ if Kind::Dot.supported() => Kind::Dot,
                _ => Kind::Plain,
            },
            // 8 bits need a second set of sums, for the groups inside a block. With 4 rows all of them fit in registers.
            tile: if format == Format::Q4 { 8 } else { 4 },
        }
    }

    /// How many of the `left` rows the next tile takes. The matrix product works on pairs of rows, so there it counts pairs.
    fn next_tile(self, left: usize) -> usize {
        if self.kind == Kind::Matrix && self.tile > 1 {
            (2 * share(left.div_ceil(2), self.tile.div_ceil(2))).min(left)
        } else {
            share(left, self.tile)
        }
    }

    /// Rows that a tile of `m` takes up in the quantized inputs: whole pairs for the matrix product. A row on its own has its
    /// inputs twice there, see [`double`].
    fn slots(self, m: usize) -> usize {
        if self.kind == Kind::Matrix {
            m.next_multiple_of(2)
        } else {
            m
        }
    }
}

/// Copies the first values of a panel's results. Nearly always that is all of them. Written with slices, the compiler joins both
/// cases to one call of memcpy, eight times for every tile, and that took longer than a short product.
#[inline(always)]
fn put<const N: usize>(to: &mut [f32], from: &[f32; N]) {
    const { assert!(N.is_multiple_of(4)) };
    if to.len() == N {
        for (to, from) in to.as_chunks_mut::<4>().0.iter_mut().zip(from.as_chunks::<4>().0) {
            // SAFETY: NEON is part of every 64-bit ARM target, and both arrays hold 4 values.
            unsafe { vst1q_f32(to.as_mut_ptr(), vld1q_f32(from.as_ptr())) };
        }
    } else {
        put_some(to, from);
    }
}

#[cold]
#[inline(never)]
fn put_some(to: &mut [f32], from: &[f32]) {
    to.copy_from_slice(&from[..to.len()]);
}

/// Shares `left` rows out evenly over as few tiles as they need, because small tiles are slow: 9 rows are 5 and 4, not 8 and 1.
fn share(left: usize, tile: usize) -> usize {
    left.div_ceil(left.div_ceil(tile))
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
            group: w_group(format),
            step,
        }
    }

    fn check(&self) {
        assert!(self.group > 0 && self.group.is_multiple_of(16) && X_BLOCK.is_multiple_of(self.group));
        assert!(self.step == 4 || self.step == 8);
        assert!(
            self.format == Format::Q8 || self.group == X_BLOCK,
            "4 bits come in whole blocks"
        );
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
                        (c..c + step)
                            .for_each(|c| put(&[(code(r + PANEL / 2, c) << 4) | (code(r, c).wrapping_add(8) & 15)]));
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
                if lane < 4 {
                    (both & 15) as i8 - 8
                } else {
                    both as i8 >> 4
                }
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

    let mut sums = [[0f32; PANEL]; TILE];
    let mut done = 0;
    while done < n {
        let batch = if n - done <= BATCH + TILE { n - done } else { BATCH };
        // Only the last two tiles can be odd, so two spare rows are enough. An odd tile's partner row keeps whatever an
        // earlier call left there: any bytes are valid, and what comes out of them is not used.
        let spare = batch + if choice.tile.is_multiple_of(2) { 2 } else { batch };
        let q = grown(&mut buffers.inputs, spare * width, 0);
        let scales = grown(&mut buffers.scales, spare * blocks, 0.);
        let offsets = grown(&mut buffers.offsets, spare * blocks, 0);
        let (mut row, mut slot) = (0, 0);
        while row < batch {
            let m = choice.next_tile(batch - row);
            let slots = choice.slots(m);
            let together = if m == 1 { 1 } else { slots };
            for r in 0..m {
                let x = &x[(done + row + r) * cols..][..cols];
                let scales = &mut scales[slot * blocks..][..together * blocks];
                let offsets = &mut offsets[slot * blocks..][..together * blocks];
                quantize(
                    x,
                    &mut q[slot * width..][..together * width],
                    scales,
                    offsets,
                    together,
                    r,
                    step == 8 && m > 1,
                );
            }
            if slots > m && m == 1 {
                double(&mut q[slot * width..][..2 * width]);
            }
            (row, slot) = (row + m, slot + slots);
        }

        let by_pairs = four && choice.kind == Kind::Matrix;
        if by_pairs {
            buffers.pairs.start(offsets, shape);
        }
        for p in 0..rows.div_ceil(PANEL) {
            let first = p * PANEL;
            let used = PANEL.min(rows - first);
            let panel = &data[p * panel_bytes..][..panel_bytes];
            if by_pairs {
                buffers.pairs.factors(panel, shape);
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
                    x_offsets: offsets[slot * blocks..].as_ptr(),
                    steps: shape.steps(),
                    group_steps: shape.group / step,
                    offset: &offset,
                };
                // SAFETY: `panel` holds every group of this shape, `x`, `x_scales` and `x_offsets` hold a tile of `m` rows, written by
                // `quantize` above, and the CPU's features and the step size were checked at the top.
                unsafe {
                    if by_pairs && m > 1 {
                        buffers.pairs.tile(args, slot * blocks, m, row == 0, &mut sums);
                    } else if four {
                        any::<true>(choice, args, m, &mut sums);
                    } else {
                        any::<false>(choice, args, m, &mut sums);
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

/// Writes every 8 inputs of the first half of `q` twice, for [`matrix_row`]. Loading and doubling them there would take a vector
/// instruction for every step of every panel.
fn double(q: &mut [i8]) {
    for i in (0..q.len() / 16).rev() {
        let eight: [i8; 8] = *q[i * 8..].first_chunk().expect("inside the first half");
        q[i * 16..][..16].copy_from_slice([eight; 2].as_flattened());
    }
}

/// `FOUR`: 4-bit weights, two to a byte.
unsafe fn any<const FOUR: bool>(choice: Choice, args: Args, m: usize, out: &mut [[f32; PANEL]; TILE]) {
    // SAFETY: the same promises as the caller's.
    unsafe {
        match choice.kind {
            Kind::Plain => plain_any::<FOUR>(args, m, out),
            Kind::Dot => dot_any::<FOUR>(args, m, out),
            Kind::Matrix => match m {
                1 => matrix_row::<FOUR>(args, &mut out[0]),
                2 => matrix_tile::<1, FOUR>(args, out),
                3 | 4 => matrix_tile::<2, FOUR>(args, out),
                5 | 6 => matrix_tile::<3, FOUR>(args, out),
                _ => matrix_tile::<4, FOUR>(args, out),
            },
        }
    }
}

/// Quantizes row `r` of a tile of `m` rows. The tile holds 16 inputs of row 0, 16 of row 1 and so on, then the next 16 of
/// row 0. With `pairs` it holds 8 inputs of row 0, 8 of row 1 and so on, then the next 8 of row 0, as `smmla` wants them.
/// Scales and offsets go the same way: one block of every row, then the next block.
fn quantize(x: &[f32], q: &mut [i8], scales: &mut [f32], offsets: &mut [i32], m: usize, r: usize, pairs: bool) {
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
            let mut sum = vdupq_n_s32(0);
            for (c, x) in block.as_chunks::<16>().0.iter().enumerate() {
                let part = |i: usize| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(i)), inverse));
                let lo = vqmovn_s16(vcombine_s16(vqmovn_s32(part(0)), vqmovn_s32(part(4))));
                let hi = vqmovn_s16(vcombine_s16(vqmovn_s32(part(8)), vqmovn_s32(part(12))));
                sum = vpadalq_s16(sum, vaddl_s8(lo, hi));
                let to = &mut q[(b * (X_BLOCK / 16) + c) * m * 16..][..m * 16];
                if pairs {
                    vst1_s8(to[r * 8..][..8].as_mut_ptr(), lo);
                    vst1_s8(to[(m + r) * 8..][..8].as_mut_ptr(), hi);
                } else {
                    vst1q_s8(to[r * 16..][..16].as_mut_ptr(), vcombine_s8(lo, hi));
                }
            }
            offsets[b * m + r] = 8 * vaddvq_s32(sum);
        }
    }
}

#[derive(Clone, Copy)]
struct Args<'a> {
    panel: *const u8,
    x: *const i8,
    x_scales: *const f32,
    x_offsets: *const i32,
    steps: usize,
    group_steps: usize,
    offset: &'a [f32; PANEL],
}

/// The next 32 weights in memory order, as two vectors, from 32 bytes or (`FOUR`) 16. With 4 bits these are the masked low
/// halves and the whole bytes.
#[inline(always)]
unsafe fn next_weights<const FOUR: bool>(panel: &mut *const u8) -> [int8x16_t; 2] {
    // SAFETY: the caller has that many bytes left at `panel`. NEON is part of every 64-bit ARM target.
    unsafe {
        let w = vld1q_u8(*panel);
        if FOUR {
            *panel = panel.add(16);
            [vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(15))), vreinterpretq_s8_u8(w)]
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

/// The sums of the low and of the high halves, from those of the masked and of the whole bytes. See the top of this file.
#[inline(always)]
fn split_halves(masked: int32x4_t, whole: int32x4_t, offset: int32x4_t) -> [int32x4_t; 2] {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe { [vsubq_s32(masked, offset), vshrq_n_s32::<4>(vsubq_s32(whole, masked))] }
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
    ($any:ident, $tile:ident, $row:ident, $features:literal, $dot:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $any<const FOUR: bool>(args: Args, m: usize, out: &mut [[f32; PANEL]; TILE]) {
            // SAFETY: the same promises as the caller's.
            unsafe {
                match m {
                    1 if FOUR => $row(args, &mut out[0]),
                    1 => $tile::<1, FOUR>(args, out),
                    2 => $tile::<2, FOUR>(args, out),
                    3 => $tile::<3, FOUR>(args, out),
                    4 => $tile::<4, FOUR>(args, out),
                    5 => $tile::<5, FOUR>(args, out),
                    6 => $tile::<6, FOUR>(args, out),
                    7 => $tile::<7, FOUR>(args, out),
                    _ => $tile::<8, FOUR>(args, out),
                }
            }
        }

        /// `M` rows times one panel. 4 bits have one group in a block, 8 bits have several.
        #[target_feature(enable = $features)]
        unsafe fn $tile<const M: usize, const FOUR: bool>(args: Args, out: &mut [[f32; PANEL]; TILE]) {
            let Args {
                mut panel,
                mut x,
                mut x_scales,
                mut x_offsets,
                steps,
                group_steps,
                offset,
            } = args;
            // SAFETY: the caller hands over a whole panel and a whole tile of `M` rows. Both are read front to back, 32
            // (`FOUR`: 16) bytes a step and 16 bytes a row for every 4 steps, and never past `steps`.
            unsafe {
                let base = [vld1q_f32(panel.cast()), vld1q_f32(panel.cast::<f32>().add(4))];
                panel = panel.add(32);
                let mut total = [[vdupq_n_f32(0.); 2]; M];
                let mut step = 0;
                while step < steps {
                    let block_end = steps.min(step + X_BLOCK / 4);
                    let mut block = [[vdupq_n_s32(0); 2]; M];
                    while step < block_end {
                        let here = if FOUR {
                            block_end - step
                        } else {
                            group_steps.min(block_end - step)
                        };
                        let sw = next_scales(&mut panel);
                        let mut sum = [[vdupq_n_s32(0); 2]; M];
                        macro_rules! step {
                            ($xs:ident, $lane:literal) => {
                                let w = next_weights::<FOUR>(&mut panel);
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
                        if FOUR {
                            for r in 0..M {
                                let offset = vdupq_n_s32(*x_offsets.add(r));
                                let halves = split_halves(sum[r][0], sum[r][1], offset);
                                block[r] = [vmulq_s32(halves[0], sw[0]), vmulq_s32(halves[1], sw[1])];
                            }
                            break;
                        }
                        for r in 0..M {
                            for h in 0..2 {
                                block[r][h] = vmlaq_s32(block[r][h], sum[r][h], sw[h]);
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
                    x_offsets = x_offsets.add(M);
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

        /// One row times one panel of 4-bit weights. A dot product takes several cycles, and one row has only two running sums,
        /// so each of 4 steps in turn gets its own pair. They are added up at the end of a block. 8 pairs were slower: that is a
        /// tenth more instructions, and none of them multiplies.
        #[target_feature(enable = $features)]
        unsafe fn $row(args: Args, out: &mut [f32; PANEL]) {
            let Args {
                mut panel,
                mut x,
                mut x_scales,
                mut x_offsets,
                steps,
                offset,
                ..
            } = args;
            // SAFETY: as above, with one row.
            unsafe {
                let base = [vld1q_f32(panel.cast()), vld1q_f32(panel.cast::<f32>().add(4))];
                panel = panel.add(32);
                let mut total = [vdupq_n_f32(0.); 2];
                let mut step = 0;
                while step < steps {
                    let here = (steps - step).min(X_BLOCK / 4);
                    let sw = next_scales(&mut panel);
                    let mut sum = [[vdupq_n_s32(0); 2]; 4];
                    macro_rules! step {
                        ($x:ident, $lane:literal) => {
                            let w = next_weights::<true>(&mut panel);
                            sum[$lane][0] = $dot!(sum[$lane][0], w[0], $x, $lane);
                            sum[$lane][1] = $dot!(sum[$lane][1], w[1], $x, $lane);
                        };
                    }
                    for _ in 0..here / 8 {
                        let (x0, x1) = (vld1q_s8(x), vld1q_s8(x.add(16)));
                        x = x.add(32);
                        step!(x0, 0);
                        step!(x0, 1);
                        step!(x0, 2);
                        step!(x0, 3);
                        step!(x1, 0);
                        step!(x1, 1);
                        step!(x1, 2);
                        step!(x1, 3);
                    }
                    // Only the last block can be short, so nothing is read after these.
                    if here % 8 > 0 {
                        let x0 = vld1q_s8(x);
                        step!(x0, 0);
                        if here % 8 > 1 {
                            step!(x0, 1);
                        }
                        if here % 8 > 2 {
                            step!(x0, 2);
                        }
                        if here % 8 > 3 {
                            step!(x0, 3);
                        }
                        if here % 8 > 4 {
                            let x1 = vld1q_s8(x.add(16));
                            step!(x1, 0);
                            if here % 8 > 5 {
                                step!(x1, 1);
                            }
                            if here % 8 > 6 {
                                step!(x1, 2);
                            }
                        }
                    }
                    let [masked, whole] = std::array::from_fn(|h| {
                        vaddq_s32(vaddq_s32(sum[0][h], sum[1][h]), vaddq_s32(sum[2][h], sum[3][h]))
                    });
                    let halves = split_halves(masked, whole, vdupq_n_s32(*x_offsets));
                    for h in 0..2 {
                        total[h] = vfmaq_n_f32(total[h], vcvtq_f32_s32(vmulq_s32(halves[h], sw[h])), *x_scales);
                    }
                    x_scales = x_scales.add(1);
                    x_offsets = x_offsets.add(1);
                    step += here;
                }
                for h in 0..2 {
                    let offset = vld1q_f32(offset.as_ptr().add(h * 4));
                    vst1q_f32(out.as_mut_ptr().add(h * 4), vfmaq_f32(offset, total[h], base[h]));
                }
            }
        }
    };
}

integer_kernels!(dot_any, dot_tile, dot_row, "neon,dotprod", sdot);
integer_kernels!(plain_any, plain_tile, plain_row, "neon", sdot_plain);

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
unsafe fn next_pairs<const FOUR: bool>(panel: &mut *const u8) -> [int8x16_t; 4] {
    // SAFETY: the caller has a whole step left at `panel`.
    unsafe {
        let a = next_weights::<FOUR>(panel);
        let b = next_weights::<FOUR>(panel);
        // Two to a byte, outputs 4 to 7 sit in the high halves of 0 to 3.
        if FOUR {
            [a[0], b[0], a[1], b[1]]
        } else {
            [a[0], a[1], b[0], b[1]]
        }
    }
}

/// `P` pairs of rows times one panel in steps of 8 inputs. A running sum holds row 0 output 0, row 0 output 1, row 1
/// output 0, row 1 output 1, and stays in that order until the end.
#[target_feature(enable = "neon,dotprod,i8mm")]
unsafe fn matrix_tile<const P: usize, const FOUR: bool>(args: Args, out: &mut [[f32; PANEL]; TILE]) {
    let Args {
        mut panel,
        mut x,
        mut x_scales,
        mut x_offsets,
        steps,
        group_steps,
        offset,
    } = args;
    // SAFETY: the caller hands over a whole panel and a whole tile of `P` pairs of rows. Both are read front to back, 64
    // (`FOUR`: 32) bytes and 16 bytes a pair for every step, and never past `steps`.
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
                    let w = next_pairs::<FOUR>(&mut panel);
                    for p in 0..P {
                        let x = vld1q_s8(x.add(p * 16));
                        for o in 0..4 {
                            smmla!(sum[p][o], x, w[o]);
                        }
                    }
                    x = x.add(P * 16);
                }
                for p in 0..P {
                    if FOUR {
                        let pair = vld1_s32(x_offsets.add(p * 2));
                        let pair = vcombine_s32(vdup_lane_s32::<0>(pair), vdup_lane_s32::<1>(pair));
                        for o in 0..2 {
                            [sum[p][o], sum[p][o + 2]] = split_halves(sum[p][o], sum[p][o + 2], pair);
                        }
                    }
                    for o in 0..4 {
                        block[p][o] = vmlaq_s32(block[p][o], sum[p][o], vreinterpretq_s32_s64(sw[o]));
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
            x_offsets = x_offsets.add(P * 2);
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

/// 1.5 * 2^23. An f32 of about this size counts in ones, so whole numbers can be added to its bits.
const M: f32 = 12_582_912.;

/// What [`pair_tile`] needs beside the packed weights. It works for 4 bits what [`matrix_tile`] does for both formats, to the same
/// bits, with fewer instructions around each `smmla`:
///
/// - Only the first tile of rows masks the weights. The others find them in the nearest cache.
/// - The sums start at the bits of [`M`], less 8 X (see the top of this file), so in the end their bits *are* the number
///   M + low. For the high halves the difference of the two sums is M + 16 high. One fused multiply-add then gives
///   `(M + low) * sw - M * sw`. M * sw is exact, so it rounds once, just like the integer product when it is converted.
#[derive(Default)]
struct PairBuffers {
    /// For every block and every pair of rows: where the sums of the masked and of the whole weights start.
    starts: Vec<[int32x4_t; 2]>,
    /// For every block of the panel: sw of outputs 0 and 1, 2 and 3, then sw / 16 of 4 and 5, 6 and 7. Then all times -M.
    factors: Vec<[[float32x4_t; 4]; 2]>,
    masked: Vec<int8x16_t>,
}

impl PairBuffers {
    /// Once for a batch. `offsets` has a block of every row of a tile, then the next block.
    fn start(&mut self, offsets: &[i32], shape: Shape) {
        // SAFETY: NEON is part of every 64-bit ARM target.
        unsafe {
            let one = M.to_bits() as i32;
            self.starts.clear();
            self.starts.extend(offsets.as_chunks::<2>().0.iter().map(|pair| {
                let pair = vcombine_s32(vdup_n_s32(pair[0]), vdup_n_s32(pair[1]));
                [
                    vsubq_s32(vdupq_n_s32(one), pair),
                    vsubq_s32(vdupq_n_s32(one.wrapping_mul(2)), pair),
                ]
            }));
            self.masked
                .resize(self.masked.len().max(2 * shape.steps()), vdupq_n_s8(0));
        }
    }

    /// Once for a panel.
    fn factors(&mut self, panel: &[u8], shape: Shape) {
        let block_bytes = PANEL * 2 + X_BLOCK / shape.step * shape.step_bytes();
        self.factors.clear();
        self.factors.extend(panel[PANEL * 4..].chunks(block_bytes).map(|block| {
            let sw: &[u8; PANEL * 2] = block.first_chunk().expect("a block starts with its scales");
            // SAFETY: NEON is part of every 64-bit ARM target, and these are 8 numbers of 16 bits.
            unsafe {
                let sw = vld1q_s16(sw.as_ptr().cast());
                let low = vreinterpretq_f64_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sw))));
                let high = vreinterpretq_f64_f32(vcvtq_n_f32_s32::<4>(vmovl_high_s16(sw)));
                let all = [
                    vdupq_laneq_f64::<0>(low),
                    vdupq_laneq_f64::<1>(low),
                    vdupq_laneq_f64::<0>(high),
                    vdupq_laneq_f64::<1>(high),
                ]
                .map(|sw| vreinterpretq_f32_f64(sw));
                [all, all.map(|sw| vmulq_n_f32(sw, -M))]
            }
        }));
    }

    /// Up to four pairs of rows times the panel. `first`: the first tile of the batch. `at`: its first block among all blocks.
    ///
    /// # Safety
    /// As for [`matrix_tile`]. `start` and `factors` were called for this batch and this panel, and the tile with `first` came
    /// before the others.
    unsafe fn tile(&mut self, args: Args, at: usize, m: usize, first: bool, out: &mut [[f32; PANEL]; TILE]) {
        let blocks = args.steps.div_ceil(X_BLOCK / 8);
        let pairs = m.div_ceil(2);
        assert!(at.is_multiple_of(2) && pairs * 2 <= TILE);
        assert!(self.factors.len() == blocks && self.masked.len() >= 2 * args.steps);
        let starts = self.starts[at / 2..][..pairs * blocks].as_ptr();
        let (factors, masked) = (self.factors.as_ptr(), self.masked.as_mut_ptr());
        // SAFETY: the caller's promises, and the sizes above.
        unsafe {
            match (pairs, first) {
                (1, true) => pair_tile::<1, true>(args, starts, factors, masked, out),
                (1, false) => pair_tile::<1, false>(args, starts, factors, masked, out),
                (2, true) => pair_tile::<2, true>(args, starts, factors, masked, out),
                (2, false) => pair_tile::<2, false>(args, starts, factors, masked, out),
                (3, true) => pair_tile::<3, true>(args, starts, factors, masked, out),
                (3, false) => pair_tile::<3, false>(args, starts, factors, masked, out),
                (_, true) => pair_tile::<4, true>(args, starts, factors, masked, out),
                (_, false) => pair_tile::<4, false>(args, starts, factors, masked, out),
            }
        }
    }
}

/// `P` pairs of rows times one panel of 4-bit weights, see [`PairBuffers`]. The sums are in the order of [`matrix_tile`].
#[target_feature(enable = "neon,i8mm")]
unsafe fn pair_tile<const P: usize, const FIRST: bool>(
    args: Args,
    mut starts: *const [int32x4_t; 2],
    mut factors: *const [[float32x4_t; 4]; 2],
    mut masked: *mut int8x16_t,
    out: &mut [[f32; PANEL]; TILE],
) {
    let Args {
        panel,
        mut x,
        mut x_scales,
        steps,
        offset,
        ..
    } = args;
    // SAFETY: the caller hands over a whole panel, a whole tile of `P` pairs of rows with their starts and scales, the factors of
    // every block, and room for two masked vectors a step. All are read front to back, and never past `steps`.
    unsafe {
        let mut w = panel.add(PANEL * 4);
        let mut total = [[vdupq_n_f32(0.); 4]; P];
        let mut step = 0;
        while step < steps {
            let here = (steps - step).min(X_BLOCK / 8);
            w = w.add(PANEL * 2);
            let mut sum: [[int32x4_t; 4]; P] = std::array::from_fn(|p| {
                let [low, high] = *starts.add(p);
                [low, low, high, high]
            });
            starts = starts.add(P);
            for _ in 0..here {
                let (a, b) = (vld1q_s8(w.cast()), vld1q_s8(w.add(16).cast()));
                w = w.add(32);
                if FIRST {
                    let mask = vdupq_n_s8(15);
                    *masked = vandq_s8(a, mask);
                    *masked.add(1) = vandq_s8(b, mask);
                }
                let w = [*masked, *masked.add(1), a, b];
                masked = masked.add(2);
                for p in 0..P {
                    let x = vld1q_s8(x.add(p * 16));
                    for o in 0..4 {
                        smmla!(sum[p][o], x, w[o]);
                    }
                }
                x = x.add(P * 16);
            }
            let [scale, less] = *factors;
            factors = factors.add(1);
            for p in 0..P {
                let pair = vld1_f32(x_scales.add(p * 2));
                let pair = vcombine_f32(vdup_lane_f32::<0>(pair), vdup_lane_f32::<1>(pair));
                for o in 0..2 {
                    let high = vsubq_s32(sum[p][o + 2], sum[p][o]);
                    for (o, sum) in [(o, sum[p][o]), (o + 2, high)] {
                        let product = vfmaq_f32(less[o], vreinterpretq_f32_s32(sum), scale[o]);
                        total[p][o] = vfmaq_f32(total[p][o], product, pair);
                    }
                }
            }
            x_scales = x_scales.add(P * 2);
            step += here;
        }
        for h in 0..2 {
            let base = vld1q_f32(panel.cast::<f32>().add(h * 4));
            let offset = vld1q_f32(offset.as_ptr().add(h * 4));
            for p in 0..P {
                let (a, b) = (
                    vreinterpretq_f64_f32(total[p][h * 2]),
                    vreinterpretq_f64_f32(total[p][h * 2 + 1]),
                );
                for (r, both) in [vzip1q_f64(a, b), vzip2q_f64(a, b)].into_iter().enumerate() {
                    let y = vfmaq_f32(offset, vreinterpretq_f32_f64(both), base);
                    vst1q_f32(out[p * 2 + r].as_mut_ptr().add(h * 4), y);
                }
            }
        }
    }
}

/// One row times one panel in steps of 8 inputs. The matrix product would waste half its work on a second row, so this uses
/// `sdot`, which leaves two sums per output to add up. Even and odd steps have sums of their own, or each would wait for the last.
#[target_feature(enable = "neon,dotprod,i8mm")]
unsafe fn matrix_row<const FOUR: bool>(args: Args, out: &mut [f32; PANEL]) {
    let Args {
        mut panel,
        mut x,
        mut x_scales,
        mut x_offsets,
        steps,
        group_steps,
        offset,
    } = args;
    // SAFETY: as above, with one row that has every 8 inputs twice, see `double`.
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
                let mut sums = [[vdupq_n_s32(0); 4]; 2];
                let mut add = |sum: &mut [int32x4_t; 4]| {
                    let xs = vld1q_s8(x);
                    x = x.add(16);
                    let w = next_pairs::<FOUR>(&mut panel);
                    for o in 0..4 {
                        sum[o] = vdotq_s32(sum[o], w[o], xs);
                    }
                };
                for _ in 0..here / 2 {
                    add(&mut sums[0]);
                    add(&mut sums[1]);
                }
                if here % 2 > 0 {
                    add(&mut sums[0]);
                }
                let sum: [int32x4_t; 4] = std::array::from_fn(|o| vaddq_s32(sums[0][o], sums[1][o]));
                let mut sum = [vpaddq_s32(sum[0], sum[1]), vpaddq_s32(sum[2], sum[3])];
                if FOUR {
                    sum = split_halves(sum[0], sum[1], vdupq_n_s32(*x_offsets));
                }
                for h in 0..2 {
                    block[h] = vmlaq_s32(block[h], sum[h], sw[h]);
                }
                step += here;
            }
            for h in 0..2 {
                total[h] = vfmaq_n_f32(total[h], vcvtq_f32_s32(block[h]), *x_scales);
            }
            x_scales = x_scales.add(1);
            x_offsets = x_offsets.add(1);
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
    // Packing pays off when every panel is read several times. A few rows read B where it is, all but a last narrow panel.
    let whole = if m <= TILE { n / PANEL * PANEL } else { 0 };
    panels_f32(b, [PANEL, b_stride], m, whole, k, a, a_stride, None, c, c_stride);
    if whole == n {
        return;
    }
    let packed = grown(&mut buffers.b, (n - whole).next_multiple_of(PANEL) * k, 0.);
    if k > 0 {
        for (p, panel) in packed.chunks_exact_mut(k * PANEL).enumerate() {
            let first = whole + p * PANEL;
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
    let c = &mut c[whole..];
    panels_f32(
        packed,
        [k * PANEL, PANEL],
        m,
        n - whole,
        k,
        a,
        a_stride,
        None,
        c,
        c_stride,
    );
}

/// C = A * B + bias, B in panels of 8 columns. The steps say how far it is in B from one panel to the next, and from one row
/// of a panel to the next.
fn panels_f32(
    b: &[f32],
    [across, down]: [usize; 2],
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    bias: Option<&[f32]>,
    c: &mut [f32],
    c_stride: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let panels = n.div_ceil(PANEL);
    assert!(k == 0 || b.len() >= (panels - 1) * across + (k - 1) * down + PANEL);
    if m == 1 && k > 0 {
        return row_f32(b, [across, down], &a[..k], bias, &mut c[..n]);
    }
    assert!(k == 0 || a.len() >= (m - 1) * a_stride + k);
    assert!(m == 1 || (a_stride >= k && c_stride >= n));
    let mut sums = [[0f32; PANEL]; TILE];
    for p in 0..panels {
        let first = p * PANEL;
        let used = PANEL.min(n - first);
        let panel = b[if k == 0 { 0 } else { p * across }..].as_ptr();
        let mut offset = [0f32; PANEL];
        if let Some(bias) = bias {
            offset[..used].copy_from_slice(&bias[first..][..used]);
        }
        let mut row = 0;
        while row < m {
            let tile = share(m - row, TILE);
            let a = a[if k == 0 { 0 } else { row * a_stride }..].as_ptr();
            // SAFETY: the checks above cover k rows of 8 values, `down` apart, from `panel`, and k values in each of the `tile`
            // rows from `a`.
            unsafe {
                match tile {
                    1 => f32_tile::<1>(panel, down, a, a_stride, k, &mut sums),
                    2 => f32_tile::<2>(panel, down, a, a_stride, k, &mut sums),
                    3 => f32_tile::<3>(panel, down, a, a_stride, k, &mut sums),
                    4 => f32_tile::<4>(panel, down, a, a_stride, k, &mut sums),
                    5 => f32_tile::<5>(panel, down, a, a_stride, k, &mut sums),
                    6 => f32_tile::<6>(panel, down, a, a_stride, k, &mut sums),
                    7 => f32_tile::<7>(panel, down, a, a_stride, k, &mut sums),
                    _ => f32_tile::<8>(panel, down, a, a_stride, k, &mut sums),
                }
            }
            for (r, sums) in sums.iter_mut().enumerate().take(tile) {
                // Eight at once, in registers. Added one by one, the bias took longer than a short product.
                if bias.is_some() {
                    sums.iter_mut().zip(&offset).for_each(|(sum, b)| *sum += b);
                }
                put(&mut c[(row + r) * c_stride + first..][..used], sums);
            }
            row += tile;
        }
    }
}

unsafe fn f32_tile<const M: usize>(
    b: *const f32,
    down: usize,
    a: *const f32,
    a_stride: usize,
    k: usize,
    out: &mut [[f32; PANEL]; TILE],
) {
    // SAFETY: the same promises as the caller's. NEON is part of every 64-bit ARM target.
    unsafe {
        // The usual step gets a loop of its own, where it is a constant.
        if down == PANEL {
            f32_tile_by::<M>(b, PANEL, a, a_stride, k, out);
        } else {
            f32_tile_by::<M>(b, down, a, a_stride, k, out);
        }
    }
}

#[inline(always)]
unsafe fn f32_tile_by<const M: usize>(
    mut b: *const f32,
    down: usize,
    a: *const f32,
    a_stride: usize,
    k: usize,
    out: &mut [[f32; PANEL]; TILE],
) {
    // SAFETY: the caller hands over k times 8 values, `down` apart, at `b` and k values at each of `M` rows from `a`.
    unsafe {
        let rows: [*const f32; M] = std::array::from_fn(|r| a.add(r * a_stride));
        let mut sum = [[vdupq_n_f32(0.); 2]; M];
        macro_rules! one {
            ($xs:ident, $lane:literal) => {
                let (b0, b1) = (vld1q_f32(b), vld1q_f32(b.add(4)));
                // The last step may lead out of B, where nothing is read.
                b = b.wrapping_add(down);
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

/// One row. A multiply-add takes several cycles, so up to eight panels run side by side to keep the CPU busy, each in order
/// of k. `b`, the steps and k = `a.len()` were checked by the caller for as many panels as `c` needs.
fn row_f32(b: &[f32], steps: [usize; 2], a: &[f32], bias: Option<&[f32]>, c: &mut [f32]) {
    let panels = c.len().div_ceil(PANEL);
    assert!(b.len() >= (panels - 1) * steps[0] + (a.len() - 1) * steps[1] + PANEL);
    let mut p = 0;
    while p < panels {
        let mut sums = [[0f32; PANEL]; 8];
        let b = b[p * steps[0]..].as_ptr();
        // SAFETY: the check above covers every panel up to the last one, and `count` never goes past it.
        let count = unsafe {
            match panels - p {
                8.. => row_tile::<8>(b, steps, a, &mut sums),
                4.. => row_tile::<4>(b, steps, a, &mut sums),
                2.. => row_tile::<2>(b, steps, a, &mut sums),
                _ => row_tile::<1>(b, steps, a, &mut sums),
            }
        };
        let first = p * PANEL;
        let used = (count * PANEL).min(c.len() - first);
        c[first..][..used].copy_from_slice(&sums.as_flattened()[..used]);
        if let Some(bias) = bias {
            c[first..][..used]
                .iter_mut()
                .zip(&bias[first..])
                .for_each(|(c, b)| *c += b);
        }
        p += count;
    }
}

/// Returns `P`, the number of panels.
#[target_feature(enable = "neon")]
unsafe fn row_tile<const P: usize>(
    b: *const f32,
    [across, down]: [usize; 2],
    a: &[f32],
    out: &mut [[f32; PANEL]; 8],
) -> usize {
    // SAFETY: the caller hands over `P` panels, `across` apart, of `a.len()` times 8 values, `down` apart.
    unsafe {
        let mut sum = [[vdupq_n_f32(0.); 2]; P];
        for (i, x) in a.iter().enumerate() {
            let x = vdupq_n_f32(*x);
            for p in 0..P {
                let b = b.add(p * across + i * down);
                sum[p][0] = vfmaq_f32(sum[p][0], x, vld1q_f32(b));
                sum[p][1] = vfmaq_f32(sum[p][1], x, vld1q_f32(b.add(4)));
            }
        }
        for p in 0..P {
            vst1q_f32(out[p].as_mut_ptr(), sum[p][0]);
            vst1q_f32(out[p].as_mut_ptr().add(4), sum[p][1]);
        }
    }
    P
}

// ---------------------------------------------------------------------------------------------------------------------
// Attention with keys and values that are prepared once

/// Query rows whose scores are worked out before their sums, in f32. The scores of a block stay in the nearest cache.
const QUERIES: usize = 24;
/// Columns per panel in half precision.
const WIDE: usize = 2 * PANEL;

/// How many panels of halves lie side by side in memory, row by row. The decoder's heads, with 128 values, are asked by one row at
/// a time, and all their keys and values come from memory. Eight panels keep one row busy, and side by side they are one
/// stream instead of eight short ones, which an Apple M1 reads twice as fast. The encoder's heads work on eight rows
/// from the cache, one panel after the other.
fn abreast(head: usize) -> usize {
    if head == 128 { 8 } else { 1 }
}

/// Where the panels of a product with halves are: one entry per group of panels side by side, with the first panel and the number
/// of panels.
fn groups(panels: usize, abreast: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..panels).step_by(abreast).map(move |p| (p, abreast.min(panels - p)))
}

/// Half precision inside, twice as many numbers per instruction, wherever the processor has it. The results differ slightly:
/// on an hour of speech one more word in 9,000 was wrong. `QUILL_ATTENTION=f32` switches it off, for exact comparisons.
pub(super) fn half_attention(head: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    head.is_multiple_of(WIDE)
        && *ON.get_or_init(|| {
            is_aarch64_feature_detected!("fp16") && std::env::var("QUILL_ATTENTION").map_or(true, |v| v != "f32")
        })
}

fn attention_len(t: usize, head: usize) -> usize {
    attention_len_as(t, head, half_attention(head))
}

fn attention_pack(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    if half_attention(head) {
        pack_half(k, k_stride, v, v_stride, part, t, head, packed);
    } else {
        pack_full(k, k_stride, v, v_stride, part, t, head, packed);
    }
}

fn attention(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    seen: Option<&mut [f32]>,
    s: &mut Scratch,
) {
    attention_as(packed, t, head, q, q_stride, n, seen, &mut s.neon, half_attention(head));
}

/// Keys: panels of 8 (halves: 16) frames, one row per dimension. Values: panels of 8 (16) dimensions, one row per frame.
fn attention_len_as(t: usize, head: usize, half: bool) -> usize {
    if half {
        // Two halves per f32. Row counts are filled up to 8, so that half_tile always reads whole vectors.
        (t.next_multiple_of(WIDE) * head + head * t.next_multiple_of(8)) / 2
    } else {
        t.next_multiple_of(PANEL) * head + head.next_multiple_of(PANEL) * t
    }
}

const _: () = assert!(PACK_FRAMES.is_multiple_of(WIDE), "a part has whole panels");

fn pack_full(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    assert_eq!(packed.len(), attention_len_as(t, head, false));
    if part.is_empty() || head == 0 {
        return;
    }
    let (keys, values) = packed.split_at_mut(t.next_multiple_of(PANEL) * head);
    // Frames are counted from the start of the part, as k and v are.
    let n = part.len();
    let panels = keys
        .chunks_exact_mut(PANEL * head)
        .skip(part.start / PANEL)
        .take(n.div_ceil(PANEL));
    for (p, panel) in panels.enumerate() {
        let row = |r: usize| {
            if p * PANEL + r < n {
                Some(&k[(p * PANEL + r) * k_stride..][..head])
            } else {
                None
            }
        };
        let rows: [Option<&[f32]>; PANEL] = std::array::from_fn(row);
        for (c, to) in panel.chunks_mut(4 * PANEL).enumerate() {
            if let Ok(to) = <&mut [f32; 4 * PANEL]>::try_from(&mut *to) {
                for (h, rows) in rows.as_chunks::<4>().0.iter().enumerate() {
                    // SAFETY: NEON is part of every 64-bit ARM target. Every slice has 4 values, and `to` has 4 rows of 8.
                    unsafe {
                        let [a, b, c, d] = rows.map(|row| match row {
                            Some(row) => vld1q_f32(row[c * 4..][..4].as_ptr()),
                            None => vdupq_n_f32(0.),
                        });
                        let (ab, cd) = (vzip1q_f32(a, b), vzip1q_f32(c, d));
                        let (ab2, cd2) = (vzip2q_f32(a, b), vzip2q_f32(c, d));
                        let pair = |x, y| (vreinterpretq_f64_f32(x), vreinterpretq_f64_f32(y));
                        let ((x, y), (x2, y2)) = (pair(ab, cd), pair(ab2, cd2));
                        for (i, turned) in [
                            vzip1q_f64(x, y),
                            vzip2q_f64(x, y),
                            vzip1q_f64(x2, y2),
                            vzip2q_f64(x2, y2),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            vst1q_f32(to.as_mut_ptr().add(i * PANEL + h * 4), vreinterpretq_f32_f64(turned));
                        }
                    }
                }
            } else {
                for (i, to) in to.as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
                    for (to, row) in to.iter_mut().zip(&rows) {
                        *to = row.map_or(0., |row| row[c * 4 + i]);
                    }
                }
            }
        }
    }
    for (i, frame) in part.enumerate() {
        for (p, v) in v[i * v_stride..][..head].chunks(PANEL).enumerate() {
            let to = &mut values[(p * t + frame) * PANEL..][..PANEL];
            if let Ok(v) = <&[f32; PANEL]>::try_from(v) {
                to.copy_from_slice(v);
            } else {
                to.fill(0.);
                to[..v.len()].copy_from_slice(v);
            }
        }
    }
}

/// The same bytes seen as halves.
fn halves(packed: &[f32]) -> &[u16] {
    // SAFETY: two halves lie in one f32, are aligned to less, and every bit pattern is valid.
    unsafe { std::slice::from_raw_parts(packed.as_ptr().cast(), packed.len() * 2) }
}

fn halves_mut(packed: &mut [f32]) -> &mut [u16] {
    // SAFETY: as above. Every bit pattern is a valid f32, too.
    unsafe { std::slice::from_raw_parts_mut(packed.as_mut_ptr().cast(), packed.len() * 2) }
}

fn pack_half(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    assert!(head.is_multiple_of(WIDE));
    assert_eq!(packed.len(), attention_len_as(t, head, true));
    if part.is_empty() || head == 0 {
        return;
    }
    let (keys, values) = halves_mut(packed).split_at_mut(t.next_multiple_of(WIDE) * head);
    // Frames are counted from the start of the part, as k and v are.
    let n = part.len();
    let (panels, side) = (t.div_ceil(WIDE), abreast(head));
    for own in 0..n.div_ceil(WIDE) {
        // The panel's place among those side by side with it, which may belong to other parts.
        let panel = part.start / WIDE + own;
        let first = panel / side * side;
        let count = side.min(panels - first);
        let (group, down) = (&mut keys[first * WIDE * head..][..count * WIDE * head], count * WIDE);
        for c in (0..head).step_by(8) {
            for h in 0..2 {
                let mut rows = [[0u16; 8]; 8];
                for (r, row) in rows.iter_mut().enumerate() {
                    let r = own * WIDE + h * 8 + r;
                    if r < n {
                        to_half(&k[r * k_stride + c..].as_chunks().0[0], row);
                    }
                }
                turn_8x8(&rows, &mut group[c * down + (panel - first) * WIDE + h * 8..], down);
            }
        }
    }
    // The last part fills up the rows after the last frame.
    let deep = t.next_multiple_of(8);
    let place = part.start..part.end.next_multiple_of(8);
    for (first, count) in groups(head / WIDE, side) {
        let wide = count * WIDE;
        let group = &mut values[first * WIDE * deep..][..wide * deep];
        for (i, to) in group[place.start * wide..place.end * wide]
            .chunks_exact_mut(wide)
            .enumerate()
        {
            if i < n {
                f32_to_f16(&v[i * v_stride + first * WIDE..][..wide], to);
            } else {
                to.fill(0);
            }
        }
    }
}

/// Column i of `rows` becomes the start of row i of `to`, whose rows are `down` long.
fn turn_8x8(rows: &[[u16; 8]; 8], to: &mut [u16], down: usize) {
    assert!(to.len() >= 7 * down + 8);
    // SAFETY: NEON is part of every 64-bit ARM target. Every row has 8 values, and the check above covers the writes.
    unsafe {
        let r: [uint16x8_t; 8] = std::array::from_fn(|i| vld1q_u16(rows[i].as_ptr()));
        // Rows i and i + 4 are neighbours after the first round, and so on, until all 8 values of a column are together.
        let zip = |r: [uint16x8_t; 8]| -> [uint16x8_t; 8] {
            std::array::from_fn(|i| {
                if i % 2 == 0 {
                    vzip1q_u16(r[i / 2], r[i / 2 + 4])
                } else {
                    vzip2q_u16(r[i / 2], r[i / 2 + 4])
                }
            })
        };
        for (i, column) in zip(zip(zip(r))).into_iter().enumerate() {
            vst1q_u16(to.as_mut_ptr().add(i * down), column);
        }
    }
}

fn attention_as(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    mut seen: Option<&mut [f32]>,
    buffers: &mut Buffers,
    half: bool,
) {
    assert_eq!(packed.len(), attention_len_as(t, head, half));
    if n == 0 || head == 0 {
        return;
    }
    if t == 0 {
        (0..n).for_each(|r| q[r * q_stride..][..head].fill(0.));
        return;
    }
    if half {
        return attention_half(packed, t, head, q, q_stride, n, seen, buffers);
    }
    let scores = grown(&mut buffers.scores, QUERIES.min(n) * t, 0.);
    let (keys, values) = packed.split_at(t.next_multiple_of(PANEL) * head);
    let mut row = 0;
    while row < n {
        let m = share(n - row, QUERIES);
        let (q, scores) = (&mut q[row * q_stride..], &mut scores[..m * t]);
        panels_f32(keys, [head * PANEL, PANEL], m, t, head, q, q_stride, None, scores, t);
        softmax_rows(scores, t);
        panels_f32(values, [t * PANEL, PANEL], m, head, t, scores, t, None, q, q_stride);
        row += m;
        if let Some(seen) = &mut seen {
            let (to, from) = last_rows(seen.len(), scores.len(), (n - row) * t);
            add_scaled(&mut seen[to], &scores[from], 1.);
        }
    }
}

/// The same with halves, up to eight rows from the queries to the result. Scores never leave half precision, and the weights
/// go straight to where the second product reads them.
fn attention_half(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    mut seen: Option<&mut [f32]>,
    buffers: &mut Buffers,
) {
    assert!(is_aarch64_feature_detected!("fp16") && head.is_multiple_of(WIDE));
    let (wide, deep) = (t.next_multiple_of(WIDE), t.next_multiple_of(8));
    let (keys, values) = halves(packed).split_at(wide * head);
    let inputs = grown(&mut buffers.a_half, TILE * head.max(deep), 0);
    let scores = grown(&mut buffers.scores_half, TILE * wide, 0);
    let sums = grown(&mut buffers.sums_half, TILE * head, 0);
    let weights = grown(&mut buffers.scores, wide, 0.);
    let used = grown(&mut buffers.used, deep / 8, 0);
    let eights = &mut buffers.eights;
    let mut row = 0;
    while row < n {
        let m = share(n - row, TILE);
        for r in 0..m {
            let q = &q[(row + r) * q_stride..][..head];
            for (i, q) in q.as_chunks::<8>().0.iter().enumerate() {
                to_half(q, &mut inputs[(i * m + r) * 8..].as_chunks_mut().0[0]);
            }
        }
        eights.clear();
        eights.extend(0..head / 8);
        product_half(keys, abreast(head), head, inputs, m, eights, scores, wide);
        used.fill(0);
        for (r, scores) in scores.chunks_exact_mut(wide).enumerate().take(m) {
            scores[t..].fill(HALF_LOWEST);
            // SAFETY: fp16 was checked. `scores` and `weights` have `wide` values, a multiple of 16, and `inputs` has room for m
            // rows of `deep` values, eight for every entry of `used`.
            let scale = unsafe { softmax_half(scores, weights, &mut inputs[..m * deep], m, r, used) };
            // `seen` has `t` values for each of the last rows. Today that is always one row.
            if let Some(seen) = &mut seen
                && let Some(place) = (row + r + seen.len() / t).checked_sub(n)
            {
                let seen = &mut seen[place * t..][..t];
                seen.iter_mut().zip(&*weights).for_each(|(s, w)| *s += w * scale);
            }
        }
        // Most weights are so small that a half cannot tell them from zero. Frames that no row looks at add nothing.
        eights.clear();
        eights.extend(used.iter().enumerate().filter(|(_, u)| **u != 0).map(|(i, _)| i));
        product_half(values, abreast(head), deep, inputs, m, eights, sums, head);
        for (r, sums) in sums.chunks_exact(head).enumerate().take(m) {
            f16_to_f32(sums, &mut q[(row + r) * q_stride..][..head]);
        }
        row += m;
    }
}

/// Minus infinity.
const HALF_LOWEST: u16 = 0xfc00;

/// C = A * B. B is in panels of 16 columns and `k` rows, `side` of them [`abreast`]. A holds 8 values of row 0, 8 of row 1 and so
/// on for all `m` rows, then the next 8 of row 0. Only the groups of 8 inputs in `eights` are added up, in that order.
fn product_half(
    b: &[u16],
    side: usize,
    k: usize,
    a: &[u16],
    m: usize,
    eights: &[usize],
    c: &mut [u16],
    c_stride: usize,
) {
    let panels = b.len() / (WIDE * k);
    assert!(is_aarch64_feature_detected!("fp16"));
    assert!(k.is_multiple_of(8) && b.len() == panels * WIDE * k && a.len() >= m * k);
    assert!(c_stride >= panels * WIDE && c.len() >= m * c_stride && eights.iter().all(|i| *i < k / 8));
    for (first, count) in groups(panels, side) {
        let down = count * WIDE;
        let b = b[first * WIDE * k..][..down * k].as_ptr();
        let (a, c) = (a.as_ptr(), c[first * WIDE..].as_mut_ptr());
        // SAFETY: fp16 was checked, and so were all sizes. Panel p of the group starts p * 16 values after the first.
        unsafe {
            if m == 1 {
                match count {
                    8 => half_row::<8>(b, a, eights, c),
                    7 => half_row::<7>(b, a, eights, c),
                    6 => half_row::<6>(b, a, eights, c),
                    5 => half_row::<5>(b, a, eights, c),
                    4 => half_row::<4>(b, a, eights, c),
                    3 => half_row::<3>(b, a, eights, c),
                    2 => half_row::<2>(b, a, eights, c),
                    1 => half_row::<1>(b, a, eights, c),
                    _ => panic!("at most 8 panels abreast"),
                }
                continue;
            }
            for p in 0..count {
                let (b, c) = (b.add(p * WIDE), c.add(p * WIDE));
                match m {
                    2 => half_tile::<2>(b, down, a, eights, c, c_stride),
                    3 => half_tile::<3>(b, down, a, eights, c, c_stride),
                    4 => half_tile::<4>(b, down, a, eights, c, c_stride),
                    5 => half_tile::<5>(b, down, a, eights, c, c_stride),
                    6 => half_tile::<6>(b, down, a, eights, c, c_stride),
                    7 => half_tile::<7>(b, down, a, eights, c, c_stride),
                    8 => half_tile::<8>(b, down, a, eights, c, c_stride),
                    _ => panic!("at most {TILE} rows"),
                }
            }
        }
    }
}

/// `M` rows times one panel of 16 columns, whose rows are `down` apart.
#[target_feature(enable = "neon,fp16")]
unsafe fn half_tile<const M: usize>(
    b: *const u16,
    down: usize,
    a: *const u16,
    eights: &[usize],
    out: *mut u16,
    stride: usize,
) {
    // SAFETY: for every entry of `eights` the caller hands over 8 rows of 16 values at `b` and 8 values of `M` rows at `a`, and
    // `M` rows of 16 values, `stride` apart, at `out`.
    unsafe {
        let load = |p: *const u16| vreinterpretq_f16_u16(vld1q_u16(p));
        let mut sum = [[load([0u16; 8].as_ptr()); 2]; M];
        macro_rules! step {
            ($b:ident, $xs:ident, $($lane:literal)*) => {$(
                let (b0, b1) = (load($b.add($lane * down)), load($b.add($lane * down + 8)));
                for r in 0..M {
                    sum[r][0] = vfmaq_laneq_f16::<$lane>(sum[r][0], b0, $xs[r]);
                    sum[r][1] = vfmaq_laneq_f16::<$lane>(sum[r][1], b1, $xs[r]);
                }
            )*};
        }
        for &i in eights {
            let (b, a) = (b.add(i * 8 * down), a.add(i * 8 * M));
            let xs: [float16x8_t; M] = std::array::from_fn(|r| load(a.add(r * 8)));
            step!(b, xs, 0 1 2 3 4 5 6 7);
        }
        for r in 0..M {
            for h in 0..2 {
                vst1q_u16(out.add(r * stride + h * 8), vreinterpretq_u16_f16(sum[r][h]));
            }
        }
    }
}

/// One row times `P` panels side by side.
#[target_feature(enable = "neon,fp16")]
unsafe fn half_row<const P: usize>(b: *const u16, a: *const u16, eights: &[usize], out: *mut u16) {
    // SAFETY: for every entry of `eights` the caller hands over 8 rows of `P` times 16 values at `b` and 8 values at `a`, and `P`
    // times 16 at `out`.
    unsafe {
        let load = |p: *const u16| vreinterpretq_f16_u16(vld1q_u16(p));
        let mut sum = [[load([0u16; 8].as_ptr()); 2]; P];
        macro_rules! step {
            ($b:ident, $x:ident, $($lane:literal)*) => {$(
                for p in 0..P {
                    let b = $b.add(($lane * P + p) * WIDE);
                    sum[p][0] = vfmaq_laneq_f16::<$lane>(sum[p][0], load(b), $x);
                    sum[p][1] = vfmaq_laneq_f16::<$lane>(sum[p][1], load(b.add(8)), $x);
                }
            )*};
        }
        for &i in eights {
            let (b, x) = (b.add(i * 8 * P * WIDE), load(a.add(i * 8)));
            step!(b, x, 0 1 2 3 4 5 6 7);
        }
        for p in 0..P {
            for h in 0..2 {
                vst1q_u16(out.add(p * WIDE + h * 8), vreinterpretq_u16_f16(sum[p][h]));
            }
        }
    }
}

/// Softmax of one row of scores. The weights go to row `r` of `to`, which holds 8 values of each of `m` rows in turn, and
/// `used` gets a number that is not zero for every eight of them that are not all zero.
///
/// `weights` keeps e^(score - largest) in full precision. The result is what these have to be multiplied by.
#[target_feature(enable = "neon,fp16")]
unsafe fn softmax_half(
    scores: &[u16],
    weights: &mut [f32],
    to: &mut [u16],
    m: usize,
    r: usize,
    used: &mut [u16],
) -> f32 {
    let (scores, weights) = (scores.as_chunks::<16>().0, weights.as_chunks_mut::<16>().0);
    // SAFETY: the features are on, and every array has the values that are read or written. The places in `to` are checked.
    unsafe {
        let load = |p: *const u16| vreinterpretq_f16_u16(vld1q_u16(p));
        let mut max = load([HALF_LOWEST; 8].as_ptr());
        for x in scores {
            max = vmaxq_f16(max, vmaxq_f16(load(x.as_ptr()), load(x.as_ptr().add(8))));
        }
        let max = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(
            vcvt_f32_f16(vget_low_f16(max)),
            vcvt_high_f32_f16(max),
        )));
        // The same four running sums as in `softmax_rows`.
        let mut sum = [vdupq_n_f32(0.); 4];
        for (x, w) in scores.iter().zip(weights.iter_mut()) {
            let (a, b) = (load(x.as_ptr()), load(x.as_ptr().add(8)));
            let x = [
                vcvt_f32_f16(vget_low_f16(a)),
                vcvt_high_f32_f16(a),
                vcvt_f32_f16(vget_low_f16(b)),
                vcvt_high_f32_f16(b),
            ];
            for i in 0..4 {
                let e = exp4_or_tiny(vsubq_f32(x[i], max));
                vst1q_f32(w.as_mut_ptr().add(i * 4), e);
                sum[i] = vaddq_f32(sum[i], e);
            }
        }
        let scale = 1. / vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
        for (i, (w, used)) in weights.as_flattened().as_chunks::<8>().0.iter().zip(used).enumerate() {
            let low = vcvt_f16_f32(vmulq_n_f32(vld1q_f32(w.as_ptr()), scale));
            let both = vcvt_high_f16_f32(low, vmulq_n_f32(vld1q_f32(w.as_ptr().add(4)), scale));
            let both = vreinterpretq_u16_f16(both);
            *used |= vmaxvq_u16(both);
            vst1q_u16(to[(i * m + r) * 8..][..8].as_mut_ptr(), both);
        }
        scale
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Half precision, for storage

/// Rounds to the nearest half, ties to even. Too large becomes infinity.
fn f32_to_f16(from: &[f32], to: &mut [u16]) {
    assert_eq!(from.len(), to.len());
    let ((from, from_rest), (to, to_rest)) = (from.as_chunks::<8>(), to.as_chunks_mut::<8>());
    from.iter().zip(to).for_each(|(from, to)| to_half(from, to));
    if !from_rest.is_empty() {
        let (mut last, mut out) = ([0.; 8], [0; 8]);
        last[..from_rest.len()].copy_from_slice(from_rest);
        to_half(&last, &mut out);
        to_rest.copy_from_slice(&out[..to_rest.len()]);
    }
}

#[inline(always)]
fn to_half(from: &[f32; 8], to: &mut [u16; 8]) {
    // SAFETY: NEON, with this conversion, is part of every 64-bit ARM target. Both arrays hold 8 values.
    unsafe {
        let low = vcvt_f16_f32(vld1q_f32(from.as_ptr()));
        let both = vcvt_high_f16_f32(low, vld1q_f32(from.as_ptr().add(4)));
        vst1q_u16(to.as_mut_ptr(), vreinterpretq_u16_f16(both));
    }
}

fn f16_to_f32(from: &[u16], to: &mut [f32]) {
    assert_eq!(from.len(), to.len());
    let convert = |from: &[u16; 8], to: &mut [f32; 8]| {
        // SAFETY: as above.
        unsafe {
            let both = vreinterpretq_f16_u16(vld1q_u16(from.as_ptr()));
            vst1q_f32(to.as_mut_ptr(), vcvt_f32_f16(vget_low_f16(both)));
            vst1q_f32(to.as_mut_ptr().add(4), vcvt_high_f32_f16(both));
        }
    };
    let ((from, from_rest), (to, to_rest)) = (from.as_chunks::<8>(), to.as_chunks_mut::<8>());
    from.iter().zip(to).for_each(|(from, to)| convert(from, to));
    if !from_rest.is_empty() {
        let (mut last, mut out) = ([0; 8], [0.; 8]);
        last[..from_rest.len()].copy_from_slice(from_rest);
        convert(&last, &mut out);
        to_rest.copy_from_slice(&out[..to_rest.len()]);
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
    // 18 addresses are needed for every step, so a step does as much as it can: 16 channels, then 4.
    let whole = channels / 16 * 16;
    for c in (0..whole).step_by(16) {
        // SAFETY: c + 16 <= channels, which all lengths were checked against.
        unsafe { sum_9_at::<4>(&rows, kernel, bias, y, c) };
    }
    let fours = channels / 4 * 4;
    for c in (whole..fours).step_by(4) {
        // SAFETY: c + 4 <= channels.
        unsafe { sum_9_at::<1>(&rows, kernel, bias, y, c) };
    }
    for c in fours..channels {
        y[c] = (0..9).fold(bias[c], |sum, i| rows[i][c].mul_add(kernel[i * channels + c], sum));
    }
}

/// Channels c to c + 4 `V` of the sum.
#[inline(always)]
unsafe fn sum_9_at<const V: usize>(rows: &[&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32], c: usize) {
    // SAFETY: NEON is part of every 64-bit ARM target. The caller has checked that all slices reach that far.
    unsafe {
        let mut sum: [float32x4_t; V] = std::array::from_fn(|v| vld1q_f32(bias.as_ptr().add(c + v * 4)));
        for i in 0..9 {
            let (row, kernel) = (rows[i].as_ptr().add(c), kernel.as_ptr().add(i * y.len() + c));
            for v in 0..V {
                sum[v] = vfmaq_f32(sum[v], vld1q_f32(row.add(v * 4)), vld1q_f32(kernel.add(v * 4)));
            }
        }
        for v in 0..V {
            vst1q_f32(y.as_mut_ptr().add(c + v * 4), sum[v]);
        }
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

/// 2^n and e^r with e^x = 2^n * e^r. r is within half a doubling of zero, and e^r comes from a
/// polynomial whose largest relative error is as small as five terms allow, 1.5e-7 with rounding.
#[inline(always)]
fn split_exp(x: float32x4_t) -> (int32x4_t, float32x4_t) {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        // ln 2 in two parts, so that n * ln 2 loses nothing.
        let r = vfmsq_n_f32(x, n, 0.693_359_4);
        let r = vfmsq_n_f32(r, n, -2.121_944_4e-4);
        let mut e = vdupq_n_f32(0.008_290_306);
        for c in [0.041_897_975, 0.166_676_37, 0.499_991_5, 0.999_999_7, 1.] {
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

/// Adding this to a small number rounds it to a whole number n and leaves n + 128 in the lowest bits. Shifted to the exponent
/// these make 2^(n + 1). So [`exp_parts`] works with half of e^r. Halving a number is exact, and nothing else changes.
const ROUND: f32 = 12_582_912. + 128.;

/// 2^(n + 1) and e^r / 2, with e^x = 2^n * e^r as in [`split_exp`] and to the same bits. `NEGATED`: the same for e^-x. For x from
/// -87.4 to 87.4.
#[inline(always)]
fn exp_parts<const NEGATED: bool>(x: float32x4_t) -> (float32x4_t, float32x4_t) {
    let sign = if NEGATED { -1. } else { 1. };
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let shifted = vaddq_f32(vmulq_n_f32(x, sign * std::f32::consts::LOG2_E), vdupq_n_f32(ROUND));
        let n = vsubq_f32(shifted, vdupq_n_f32(ROUND));
        let power = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vreinterpretq_s32_f32(shifted)));
        // Negated, this is -r, and the polynomial takes that into account.
        let r = vfmsq_n_f32(x, n, sign * 0.693_359_4);
        let r = vfmsq_n_f32(r, n, sign * -2.121_944_4e-4);
        let mut e = vdupq_n_f32(0.5 * 0.008_290_306);
        for c in [0.041_897_975, 0.166_676_37, 0.499_991_5, 0.999_999_7, 1.] {
            let c = vdupq_n_f32(0.5 * c);
            e = if NEGATED {
                vfmsq_f32(c, e, r)
            } else {
                vfmaq_f32(c, e, r)
            };
        }
        (power, e)
    }
}

/// e^x for x up to 0. Below -87.3 it stays at about 1e-38 instead of becoming zero, which no half can tell apart.
#[inline(always)]
fn exp4_or_tiny(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let (power, e) = exp_parts::<false>(vmaxq_f32(x, vdupq_n_f32(EXP_LOW)));
        vmulq_f32(e, power)
    }
}

/// Beyond this a sigmoid is as good as 0 or 1, and e^x still is an ordinary number.
const SIGMOID_END: f32 = 87.;

/// 1 / (1 + e^-x) for x that is not below -[`SIGMOID_END`].
#[inline(always)]
fn sigmoid4_from_low(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let one = vdupq_n_f32(1.);
        let (power, e) = exp_parts::<true>(vminq_f32(x, vdupq_n_f32(SIGMOID_END)));
        vdivq_f32(one, vfmaq_f32(one, e, power))
    }
}

#[inline(always)]
fn sigmoid4(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe { sigmoid4_from_low(vmaxq_f32(x, vdupq_n_f32(-SIGMOID_END))) }
}

/// x * sigmoid(x). Far below zero x stops at the same end, or the largest inputs would outgrow the tiny sigmoid.
#[inline(always)]
fn silu4(x: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of every 64-bit ARM target.
    unsafe {
        let x = vmaxq_f32(x, vdupq_n_f32(-SIGMOID_END));
        vmulq_f32(x, sigmoid4_from_low(x))
    }
}

fn silu(x: &mut [f32]) {
    map1(x, silu4);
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
    map1(x, exp4);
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
        let (parts, rest) = row.as_chunks_mut::<16>();
        // What does not fill 16 values is filled up with values that count for nothing.
        let mut last = [f32::NEG_INFINITY; 16];
        last[..rest.len()].copy_from_slice(rest);
        // SAFETY: NEON is part of every 64-bit ARM target, and every array has the 16 values that are read or written.
        unsafe {
            let load =
                |x: &[f32; 16]| -> [float32x4_t; 4] { std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(i * 4))) };
            // Four of everything, so that no addition waits for the one before.
            let mut max = load(&last);
            for x in parts.iter() {
                let x = load(x);
                max = std::array::from_fn(|i| vmaxq_f32(max[i], x[i]));
            }
            let max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3])));
            let mut sum = [vdupq_n_f32(0.); 4];
            for x in parts.iter_mut().chain([&mut last]) {
                let e = load(x).map(|x| exp4_below_zero(vsubq_f32(x, vdupq_n_f32(max))));
                for i in 0..4 {
                    vst1q_f32(x.as_mut_ptr().add(i * 4), e[i]);
                    sum[i] = vaddq_f32(sum[i], e[i]);
                }
            }
            let sum = vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
            rest.copy_from_slice(&last[..rest.len()]);
            map1(row, |x| vmulq_n_f32(x, 1. / sum));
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

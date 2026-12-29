//! Products of 4-bit weights with several rows, for CPUs with the dot product. Most of the encoder's time goes here.
//!
//! They read the same packed weights as the general kernels and give the same bits, but take fewer instructions around each
//! `sdot`. For 8 rows, 8 outputs and a block of 128 inputs there are 512 `sdot`, and beside them:
//!
//! - **32 masks, but only for the first tile of rows.** It keeps the masked weights in the first-level cache for the others.
//! - **40 instructions at the end of the block, 5 for each row**, where the plain way takes 9. The sums do not start at zero
//!   but at the bits of the number M = 1.5 * 2^23, less 8 X (see the top of `neon.rs`). An f32 of that size counts in
//!   ones, so the bits of the sum *are* the number M + low, without a conversion. For the high halves the difference of the two
//!   sums is M + 16 high in the same way. Then one fused multiply-add gives `(M + low) * sw - M * sw`: M * sw is exact, so the
//!   only rounding is that of low * sw, the same as when the integer product is converted.
//!
//! The assembly is there because 16 sums, 8 inputs and the weights leave no room for the totals, and the
//! compiler's way of moving them about costs 1 to 4%.
use super::{PANEL, TILE, TINY, share};
use crate::kernels::{Format, Packed, X_BLOCK};
use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;

/// 1.5 * 2^23.
const M: f32 = 12_582_912.;
/// Bytes of a panel for one block of inputs: 8 group scales, then 32 steps of 4 inputs.
const BLOCK_BYTES: usize = PANEL * 2 + X_BLOCK / 4 * 16;
/// Vectors of 16 inputs in a block.
const PARTS: usize = X_BLOCK / 16;
/// Rows that are worked on together. Their quantized inputs stay in a first-level cache of 128 KB, even 2304 of each.
const BATCH: usize = 32;

/// Working memory. It grows to the largest size asked for and stays.
#[derive(Default)]
pub struct Buffers {
    inputs: Rows,
    panel: Panel,
}

/// Quantized rows. A tile of `m` rows holds 16 inputs of its first row, 16 of the second and so on, then the next 16 of the
/// first. Scales and starts go the same way: one block of every row, then the next block.
#[derive(Default)]
struct Rows {
    blocks: usize,
    q: Vec<int8x16_t>,
    /// Where the sums of the masked and of the whole weights start.
    starts: Vec<[int32x4_t; 2]>,
    scales: Vec<f32>,
}

/// What all tiles share of the panel at hand.
#[derive(Default)]
struct Panel {
    masked: Vec<int8x16_t>,
    /// For every block: sw of outputs 0 to 3, sw / 16 of outputs 4 to 7, and both times -M.
    factors: Vec<[float32x4_t; 4]>,
}

/// Part of a batch that goes through a kernel together.
#[derive(Clone, Copy)]
struct Tile {
    first: usize,
    rows: usize,
}

/// `n` rows in tiles. With two rows or more no tile has only one.
fn tiles(n: usize) -> impl Iterator<Item = Tile> {
    let mut first = 0;
    std::iter::from_fn(move || {
        (first < n).then(|| {
            let rows = share(n - first, TILE);
            first += rows;
            Tile {
                first: first - rows,
                rows,
            }
        })
    })
}

/// How many of the `left` rows the next batch takes. A few more are better than a small batch at the end.
fn batch(left: usize) -> usize {
    if left <= BATCH + TILE { left } else { BATCH }
}

pub(super) fn fits(w: &Packed, n: usize) -> bool {
    n > 1 && w.format == Format::Q4 && w.cols.is_multiple_of(X_BLOCK) && is_aarch64_feature_detected!("dotprod")
}

/// y = x * W^T + bias, if [`fits`] says so.
pub(super) fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], buffers: &mut Buffers) {
    assert!(fits(w, n) && x.len() == n * w.cols && y.len() == n * w.rows);
    // SAFETY: `fits` asked the CPU.
    unsafe { matmul_here(w, x, n, bias, y, buffers) }
}

#[target_feature(enable = "neon,dotprod")]
fn matmul_here(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], buffers: &mut Buffers) {
    let (rows, cols) = (w.rows, w.cols);
    let Buffers { inputs, panel } = buffers;
    let mut done = 0;
    while done < n {
        let batch = batch(n - done);
        inputs.fit(batch, cols);
        for tile in tiles(batch) {
            for r in 0..tile.rows {
                inputs.put_row(tile, r, &x[(done + tile.first + r) * cols..][..cols]);
            }
        }
        for (p, data) in w.data.as_slice().chunks_exact(panel_bytes(cols)).enumerate() {
            let first = p * PANEL;
            let used = PANEL.min(rows - first);
            let mut offset = [0f32; PANEL];
            if let Some(bias) = bias {
                offset[..used].copy_from_slice(&bias[first..][..used]);
            }
            let y = &mut y[done * rows..];
            if used == PANEL {
                panel.run(data, inputs, batch, &offset, &mut y[first..], rows);
            } else {
                let mut out = [[0f32; PANEL]; BATCH + TILE];
                panel.run(data, inputs, batch, &offset, out.as_flattened_mut(), PANEL);
                for (out, y) in out.iter().zip(y.chunks_exact_mut(rows)).take(batch) {
                    y[first..].copy_from_slice(&out[..used]);
                }
            }
        }
        done += batch;
    }
}

const fn panel_bytes(cols: usize) -> usize {
    PANEL * 4 + cols / X_BLOCK * BLOCK_BYTES
}

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[f32; PANEL]) -> [float32x4_t; 2] {
    // SAFETY: the array has the 8 values.
    unsafe { [vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4))] }
}

impl Rows {
    #[target_feature(enable = "neon")]
    fn fit(&mut self, n: usize, cols: usize) {
        self.blocks = cols / X_BLOCK;
        let count = n * self.blocks;
        if self.starts.len() < count {
            self.q.resize(count * PARTS, vdupq_n_s8(0));
            self.starts.resize(count, [vdupq_n_s32(0); 2]);
            // The kernels always read 8 scales, also for the last block of a small tile.
            self.scales.resize(count + TILE, 0.);
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    fn put_row(&mut self, tile: Tile, r: usize, x: &[f32]) {
        for (b, x) in x.as_chunks::<X_BLOCK>().0.iter().enumerate() {
            let mut max = [vdupq_n_f32(0.); 4];
            for x in x.as_chunks::<PANEL>().0.as_chunks::<2>().0 {
                let ([a, b], [c, d]) = (load(&x[0]), load(&x[1]));
                for (max, x) in max.iter_mut().zip([a, b, c, d]) {
                    *max = vmaxq_f32(*max, vabsq_f32(x));
                }
            }
            let largest = vmaxvq_f32(vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3])));
            self.put(tile, r, b, x, largest);
        }
    }

    /// Rounds block `b` of row `r` of a tile. `largest` is its largest magnitude.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    fn put(&mut self, tile: Tile, r: usize, b: usize, x: &[f32; X_BLOCK], largest: f32) {
        let m = tile.rows;
        let at = tile.first * self.blocks + b * m;
        // Not a number and infinity are neither below nor hidden: they make the whole result not a number.
        let silent = largest < TINY;
        self.scales[at + r] = if silent { 0. } else { largest / 127. };
        let inverse = if silent { 0. } else { 127. / largest };
        let mut sum = vdupq_n_s32(0);
        let q = &mut self.q[at * PARTS..][..m * PARTS];
        for (q, x) in q.chunks_exact_mut(m).zip(x.as_chunks::<PANEL>().0.as_chunks::<2>().0) {
            // Everything is within -127..=127, so dropping the upper bits is enough.
            let eight = |x: &[f32; PANEL]| {
                let x = load(x).map(|x| vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(x, inverse))));
                vreinterpretq_s8_s16(vuzp1q_s16(x[0], x[1]))
            };
            let all = vuzp1q_s8(eight(&x[0]), eight(&x[1]));
            sum = vdotq_s32(sum, all, vdupq_n_s8(1));
            q[r] = all;
        }
        let offset = vdupq_n_s32(8 * vaddvq_s32(sum));
        let one = M.to_bits() as i32;
        self.starts[at + r] = [
            vsubq_s32(vdupq_n_s32(one), offset),
            vsubq_s32(vdupq_n_s32(one.wrapping_mul(2)), offset),
        ];
    }
}

/// What a tile kernel reads and writes. All of it is read front to back.
struct Pointers {
    /// The panel, from its first group scales.
    w: *const u8,
    masked: *mut int8x16_t,
    factors: *const [float32x4_t; 4],
    q: *const int8x16_t,
    starts: *const [int32x4_t; 2],
    scales: *const f32,
    /// The running totals of every row, zero at first.
    totals: *mut [float32x4_t; 2],
    blocks: usize,
    /// `base` and then `offset` of the 8 outputs: a result is offset + total * base.
    ends: *const [float32x4_t; 2],
    /// Where the 8 results of the first row go, and the bytes from there to the next row's.
    y: *mut f32,
    y_bytes: usize,
}

impl Panel {
    /// Multiplies the first `n` of `rows` by a panel. The results plus `offset` go to `y`, 8 for every `stride` values there.
    #[target_feature(enable = "neon,dotprod")]
    fn run(&mut self, data: &[u8], rows: &Rows, n: usize, offset: &[f32; PANEL], y: &mut [f32], stride: usize) {
        let blocks = rows.blocks;
        // What the unsafe code below relies on.
        assert!(n > 1 && y.len() >= (n - 1) * stride + PANEL);
        assert_eq!(data.len(), panel_bytes(blocks * X_BLOCK));
        assert!(rows.starts.len() >= n * blocks && rows.q.len() >= n * blocks * PARTS);
        assert!(rows.scales.len() >= n * blocks + TILE);
        if self.factors.len() < blocks {
            self.factors.resize(blocks, [vdupq_n_f32(0.); 4]);
            self.masked.resize(blocks * X_BLOCK / 4, vdupq_n_s8(0));
        }
        let (base, data) = data.split_at(PANEL * 4);
        // SAFETY: that is 8 numbers.
        let base = unsafe { [vld1q_f32(base.as_ptr().cast()), vld1q_f32(base.as_ptr().add(16).cast())] };
        for (factors, data) in self.factors.iter_mut().zip(data.as_chunks::<BLOCK_BYTES>().0) {
            // SAFETY: a block starts with 8 scales of 16 bits.
            let sw = unsafe { vld1q_s16(data.as_ptr().cast()) };
            let low = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sw)));
            let high = vcvtq_n_f32_s32::<4>(vmovl_high_s16(sw));
            *factors = [low, high, vmulq_n_f32(low, -M), vmulq_n_f32(high, -M)];
        }
        let ends = [base, load(offset)];
        for tile in tiles(n) {
            let mut totals = [[vdupq_n_f32(0.); 2]; TILE];
            let at = tile.first * blocks;
            // SAFETY: the sizes were checked above, so every pointer has the values of a tile. This function has the CPU features,
            // and the first tile of a panel has left the masked weights for the others.
            unsafe {
                let pointers = Pointers {
                    w: data.as_ptr(),
                    masked: self.masked.as_mut_ptr(),
                    factors: self.factors.as_ptr(),
                    q: rows.q.as_ptr().add(at * PARTS),
                    starts: rows.starts.as_ptr().add(at),
                    scales: rows.scales.as_ptr().add(at),
                    totals: totals.as_mut_ptr(),
                    blocks,
                    ends: ends.as_ptr(),
                    y: y.as_mut_ptr().add(tile.first * stride),
                    y_bytes: stride * 4,
                };
                if tile.first == 0 {
                    any::<true>(tile.rows, pointers);
                } else {
                    any::<false>(tile.rows, pointers);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn any<const FIRST: bool>(rows: usize, p: Pointers) {
    // SAFETY: the same promises as the caller's.
    unsafe {
        match rows {
            2 => tile_2::<FIRST>(p),
            3 => tile_3::<FIRST>(p),
            4 => tile_4::<FIRST>(p),
            5 => tile_5::<FIRST>(p),
            6 => tile_6::<FIRST>(p),
            7 => tile_7::<FIRST>(p),
            8 => tile_8::<FIRST>(p),
            _ => unreachable!("tiles have 2 to 8 rows"),
        }
    }
}

/// The next vector of weights: masked in v24, whole in v25.
macro_rules! weights {
    () => {
        "ldr q25, [{w}], #16
        .if {first}
        and v24.16b, v25.16b, v30.16b
        str q24, [{masked}], #16
        .else
        ldr q24, [{masked}], #16
        .endif
        "
    };
}

/// A panel times a number of rows. For each row: the registers of its masked sum, whole sum and inputs, where its next
/// inputs are, where its starts and totals are, and its scale.
///
/// Single loads, each just before it is needed, are a little faster on an Apple M1 than pairs at the top. A block has no loop
/// inside for the same reason.
///
/// The eight steps of a block are written out here and not repeated by the assembler's `.rept`: the compiler counts the lines of
/// `asm!` to know how far its own jumps have to reach, and does not see that `.rept` makes more of them.
macro_rules! tile {
    ($name:ident, $rows:literal, $($masked:literal $whole:literal $x:literal $x_at:literal $at:literal $scale:literal),*) => {
        #[target_feature(enable = "neon,dotprod")]
        unsafe fn $name<const FIRST: bool>(p: Pointers) {
            /// 4 inputs times a vector of weights, for all rows.
            macro_rules! step {
                ($lane:literal) => {
                    concat!($(
                        "sdot v", $masked, ".4s, v24.16b, v", $x, ".4b[", $lane, "]\n",
                        "sdot v", $whole, ".4s, v25.16b, v", $x, ".4b[", $lane, "]\n",
                    )*)
                };
            }
            /// 16 inputs times their weights, for all rows.
            macro_rules! sixteen {
                () => {
                    concat!(
                        weights!(),
                        $(
                            "ldr q", $x, ", [{q}, #", $x_at, "]\n",
                            "sdot v", $masked, ".4s, v24.16b, v", $x, ".4b[0]\n",
                            "sdot v", $whole, ".4s, v25.16b, v", $x, ".4b[0]\n",
                        )*
                        weights!(),
                        step!(1),
                        weights!(),
                        step!(2),
                        weights!(),
                        step!(3),
                        "add {q}, {q}, {q_bytes}"
                    )
                };
            }
            // SAFETY: the caller hands over a whole panel and a whole tile, with room for its masked weights, totals and results.
            unsafe {
                std::arch::asm!(
                    "movi v30.16b, #15",
                    "2:",
                    $(concat!("ldp q", $masked, ", q", $whole, ", [{starts}, #", $at, "]"),)*
                    "add {starts}, {starts}, {starts_bytes}",
                    "add {w}, {w}, #16",
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    sixteen!(),
                    "ldp q24, q25, [{factors}]",
                    "ldp q28, q29, [{scales}]",
                    "add {scales}, {scales}, {scales_bytes}",
                    $(concat!(
                        "sub v", $whole, ".4s, v", $whole, ".4s, v", $masked, ".4s\n",
                        "ldp q16, q17, [{factors}, #32]\n",
                        "ldp q18, q19, [{totals}, #", $at, "]\n",
                        "fmla v16.4s, v", $masked, ".4s, v24.4s\n",
                        "fmla v17.4s, v", $whole, ".4s, v25.4s\n",
                        "fmla v18.4s, v16.4s, ", $scale, "\n",
                        "fmla v19.4s, v17.4s, ", $scale, "\n",
                        "stp q18, q19, [{totals}, #", $at, "]",
                    ),)*
                    "add {factors}, {factors}, #64",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    "ldp q24, q25, [{ends}]",
                    $(concat!(
                        "ldp q18, q19, [{totals}, #", $at, "]\n",
                        "ldp q16, q17, [{ends}, #32]\n",
                        "fmla v16.4s, v18.4s, v24.4s\n",
                        "fmla v17.4s, v19.4s, v25.4s\n",
                        "stp q16, q17, [{y}]\n",
                        "add {y}, {y}, {y_bytes}",
                    ),)*
                    first = const FIRST as usize,
                    starts_bytes = const $rows * 32,
                    q_bytes = const $rows * 16,
                    scales_bytes = const $rows * 4,
                    w = inout(reg) p.w => _,
                    masked = inout(reg) p.masked => _,
                    factors = inout(reg) p.factors => _,
                    q = inout(reg) p.q => _,
                    starts = inout(reg) p.starts => _,
                    scales = inout(reg) p.scales => _,
                    blocks = inout(reg) p.blocks => _,
                    y = inout(reg) p.y => _,
                    totals = in(reg) p.totals,
                    ends = in(reg) p.ends,
                    y_bytes = in(reg) p.y_bytes,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
                    out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                    out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v28") _, out("v29") _, out("v30") _,
                    options(nostack),
                );
            }
        }
    };
}

tile!(tile_2, 2,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]");
tile!(tile_3, 3,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]");
tile!(tile_4, 4,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]",
    3 11 19 48 96 "v28.s[3]");
tile!(tile_5, 5,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]",
    3 11 19 48 96 "v28.s[3]", 4 12 20 64 128 "v29.s[0]");
tile!(tile_6, 6,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]",
    3 11 19 48 96 "v28.s[3]", 4 12 20 64 128 "v29.s[0]", 5 13 21 80 160 "v29.s[1]");
tile!(tile_7, 7,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]",
    3 11 19 48 96 "v28.s[3]", 4 12 20 64 128 "v29.s[0]", 5 13 21 80 160 "v29.s[1]",
    6 14 22 96 192 "v29.s[2]");
tile!(tile_8, 8,
    0 8 16 0 0 "v28.s[0]", 1 9 17 16 32 "v28.s[1]", 2 10 18 32 64 "v28.s[2]",
    3 11 19 48 96 "v28.s[3]", 4 12 20 64 128 "v29.s[0]", 5 13 21 80 160 "v29.s[1]",
    6 14 22 96 192 "v29.s[2]", 7 15 23 112 224 "v29.s[3]");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::neon::{BACKEND, Choice, Shape, matmul_as};

    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.
            })
            .collect()
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        let equal = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        a.len() == b.len() && a.iter().zip(b).all(equal)
    }

    /// Inputs with silence, outliers, values beyond the range, and in the last row one that is not a number.
    fn inputs(n: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut x = random(n * cols, seed);
        x[..cols.min(200)].fill(0.);
        x.iter_mut().skip(cols).step_by(301).for_each(|x| *x = 5000.);
        x[(n - 1) * cols + cols / 2] = [1., f32::NAN, f32::INFINITY][seed as usize % 3];
        x
    }

    #[test]
    fn products_equal_the_general_kernel() {
        if !is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let (mut old, mut new) = (crate::kernels::neon::Buffers::default(), Buffers::default());
        for (rows, cols) in [(1, 128), (8, 256), (21, 768), (16, 2304)] {
            let w = Packed::from_f32_with(&BACKEND, &random(rows * cols, 5), rows, cols, Format::Q4);
            let bias = random(rows, 6);
            for n in (2..=18).chain([31, 32, 33, 40, 41, 75]) {
                let x = inputs(n, cols, n as u64);
                let (mut want, mut got) = (vec![0.; n * rows], vec![f32::NAN; n * rows]);
                let bias = (n % 2 == 0).then_some(&bias[..]);
                let shape = Shape::new(rows, cols, Format::Q4, 4);
                let choice = Choice::best(4, Format::Q4);
                matmul_as(shape, w.as_bytes(), &x, n, bias, &mut want, &mut old, choice);
                matmul(&w, &x, n, bias, &mut got, &mut new);
                assert!(same(&got, &want), "{rows} x {cols}, {n} rows");
            }
        }
    }
}

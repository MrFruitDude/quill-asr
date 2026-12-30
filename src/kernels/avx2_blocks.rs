//! Q4 products on AVX2 for 8 rows and more, and a whole feed-forward step in one pass.
//!
//! # 128 inputs in 16 bits
//!
//! `vpmaddubsw` wants one unsigned operand, so inputs are stored as `q + 128`. With those, 16 bits only hold the products of 32
//! inputs. But additions in 16 bits wrap around, and a sum that wrapped is still right as long as the *final* value fits:
//!
//! ```text
//! sum of (q + 128) * w  -  128 * sum of w  =  sum of q * w        (modulo 65536)
//! ```
//!
//! The right side is at most 127 * (sum of |w|). A lane of 16 bits sees 64 of the 128 weights in a block. If their sizes sum to at
//! most [`LANE_MAX`] = 258, the result fits, whatever the inputs are, and a whole block needs one widening per output instead of
//! four, and no 32-bit sums in memory. Of a model's lanes, a few in ten thousand are larger: 4-bit weights are 2.5 in size on
//! average, which makes 160. Blocks with such a lane take the kernel in `avx2.rs`, which widens every 32 inputs.
//!
//! # Small steps
//!
//! One block of one panel is unpacked (3 KB) and used by all rows before the next one. With 32 rows of inputs (4 KB) and their
//! running sums (3 KB) everything fits the first-level cache several times over. The running sums lie next to each other, not
//! in the result, whose rows can be a multiple of 2 KB apart and then push each other out of the cache.
//!
//! [`feed_forward`] goes further: it makes 24 gates and the 24 values they belong to one after the other, multiplies them at once, and
//! turns them into the bytes that the second matrix reads. The two large buffers in between never exist.

use super::avx2::{
    Ahead, CHUNK, CHUNKS_PER_BLOCK, Inputs, NR, Out, PanelLayout, Prepared, UNPACK_FROM, pair_scales, panel_layout,
    quantize_block, rows, times_sigmoid,
};
use super::*;
use std::arch::asm;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Bytes of one block of one panel: packed, and with every weight as a byte.
const PACKED: usize = X_BLOCK * NR / 2;
const UNPACKED: usize = X_BLOCK * NR;
/// Largest sum of |w| over the 64 weights of one lane for the fast kernel.
const LANE_MAX: i16 = 258;
const _: () = assert!(LANE_MAX as i32 * 127 <= i16::MAX as i32);
// One scale per block and output.
const _: () = assert!(w_group(Format::Q4) == X_BLOCK);

/// From this many rows on [`feed_forward`] is worth it. With 8 rows it was 7% slower than its three parts on a Zen 4, with 12 as fast.
const JOIN_FROM: usize = 12;
const _: () = assert!(JOIN_FROM >= UNPACK_FROM);

/// Hidden units between two roundings in [`feed_forward`]: whole panels and whole blocks.
const UNITS: usize = 384;
const _: () = assert!(UNITS.is_multiple_of(NR) && UNITS.is_multiple_of(X_BLOCK));

/// What is known about a block, see `Packed::marks`. Zero: nobody has looked.
const FITS: u8 = 1;
const TOO_LARGE: u8 = 2;

/// One block of one panel, ready to use. The assembly below relies on the first two offsets.
#[repr(C, align(64))]
struct Block {
    /// -128 times the sum of the weights in each lane, modulo 65536: inputs {0,1} and {2,3} of all steps for every output.
    start: [i16; 2 * NR],
    /// Every scale twice, and all that once per chunk, as the kernels in `avx2.rs` expect it.
    scales: [i16; 2 * NR * CHUNKS_PER_BLOCK],
    /// The start values in 32 bits, with the scales in them, for the same kernels.
    start_32: [i32; NR],
    weights: [i8; UNPACKED],
}

/// Unpacks `chunks` chunks of nibbles. `sw` are the 24 scales of the block.
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack(nibbles: *const u8, chunks: usize, sw: *const i16, to: &mut Block) {
    // SAFETY: the caller provides chunks * 384 bytes and 24 scales. `Block` has room for 4 chunks and is aligned.
    unsafe {
        let zero = _mm256_setzero_si256();
        let (low, eight, ones) = (_mm256_set1_epi8(15), _mm256_set1_epi8(8), _mm256_set1_epi8(1));
        let weights = to.weights.as_mut_ptr().cast::<__m256i>();
        let (mut bytes, mut sums) = ([zero; 3], [zero; 3]);
        for k in 0..chunks * 4 {
            for (v, bytes) in bytes.iter_mut().enumerate() {
                let both = _mm256_loadu_si256(nibbles.add((k * 3 + v) * 32).cast());
                let a = _mm256_sub_epi8(_mm256_and_si256(both, low), eight);
                let b = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(both, 4), low), eight);
                _mm256_store_si256(weights.add(k * 6 + v), a);
                _mm256_store_si256(weights.add(k * 6 + 3 + v), b);
                *bytes = _mm256_add_epi8(*bytes, _mm256_add_epi8(a, b));
            }
            // Sixteen weights from -8 to 7 just fit a byte.
            if k % 8 == 7 || k + 1 == chunks * 4 {
                for (sum, bytes) in sums.iter_mut().zip(&mut bytes) {
                    *sum = _mm256_add_epi16(*sum, _mm256_maddubs_epi16(ones, *bytes));
                    *bytes = zero;
                }
            }
        }
        let start = to.start.as_mut_ptr().cast::<__m256i>();
        let scales = to.scales.as_mut_ptr().cast::<__m256i>();
        let start_32 = to.start_32.as_mut_ptr().cast::<__m256i>();
        for (v, sum) in sums.into_iter().enumerate() {
            let pairs = pair_scales(sw.add(v * 8));
            _mm256_store_si256(start.add(v), _mm256_slli_epi16(_mm256_sub_epi16(zero, sum), 7));
            for g in 0..CHUNKS_PER_BLOCK {
                _mm256_store_si256(scales.add(g * 3 + v), pairs);
            }
            let wide = _mm256_slli_epi32(_mm256_madd_epi16(sum, pairs), 7);
            _mm256_store_si256(start_32.add(v), _mm256_sub_epi32(zero, wide));
        }
    }
}

/// Whether every lane stays within [`LANE_MAX`].
#[target_feature(enable = "avx2,fma")]
fn fits(block: &Block, chunks: usize) -> bool {
    let mut above = _mm256_setzero_si256();
    for v in 0..3 {
        let mut sum = _mm256_setzero_si256();
        for step in block.weights.as_chunks::<96>().0.iter().take(chunks * 8) {
            // SAFETY: a step is three aligned vectors.
            let w = unsafe { _mm256_load_si256(step.as_ptr().add(v * 32).cast()) };
            sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_abs_epi8(w)));
        }
        above = _mm256_or_si256(above, _mm256_cmpgt_epi16(sum, _mm256_set1_epi16(LANE_MAX)));
    }
    _mm256_testz_si256(above, above) == 1
}

macro_rules! step_of_row {
    ($step:literal, $row:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            concat!("vpbroadcastd ymm14, dword ptr [{x} + 128*", $row, " + 4*", $step, "]\n"),
            "vpmaddubsw ymm15, ymm14, ymm12\n",
            concat!("vpaddw ", $a, ", ", $a, ", ymm15\n"),
            "vpmaddubsw ymm15, ymm14, ymm13\n",
            concat!("vpaddw ", $b, ", ", $b, ", ymm15\n"),
            concat!("vpmaddubsw ymm15, ymm14, ymmword ptr [{w} + 96*", $step, " + 64]\n"),
            concat!("vpaddw ", $c, ", ", $c, ", ymm15\n"),
        )
    };
}

macro_rules! step {
    ($step:literal) => {
        concat!(
            concat!("vmovdqa ymm12, ymmword ptr [{w} + 96*", $step, "]\n"),
            concat!("vmovdqa ymm13, ymmword ptr [{w} + 96*", $step, " + 32]\n"),
            step_of_row!($step, "0", "ymm0", "ymm1", "ymm2"),
            step_of_row!($step, "1", "ymm3", "ymm4", "ymm5"),
            step_of_row!($step, "2", "ymm6", "ymm7", "ymm8"),
            step_of_row!($step, "3", "ymm9", "ymm10", "ymm11"),
        )
    };
}

/// t = (sum * scale of the weights) * scale of the inputs + t
macro_rules! finish {
    ($row:literal, $at:literal, $sum:literal) => {
        concat!(
            concat!("vpmaddwd ", $sum, ", ", $sum, ", ymmword ptr [{k} + 96 + ", $at, "]\n"),
            concat!("vcvtdq2ps ", $sum, ", ", $sum, "\n"),
            concat!(
                "vfmadd213ps ",
                $sum,
                ", ymm12, ymmword ptr [{t} + 96*",
                $row,
                " + ",
                $at,
                "]\n"
            ),
            concat!("vmovaps ymmword ptr [{t} + 96*", $row, " + ", $at, "], ", $sum, "\n"),
        )
    };
}

macro_rules! finish_row {
    ($row:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            concat!("vbroadcastss ymm12, dword ptr [{xs} + 4*", $row, "]\n"),
            finish!($row, "0", $a),
            finish!($row, "32", $b),
            finish!($row, "64", $c),
        )
    };
}

/// One block for 4 rows and 24 outputs, from the input bytes to the running f32 sums.
///
/// In assembly because twelve sums, two weights, one input and one product need all 16 registers.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_4x24(x: *const u8, block: &Block, xs: *const f32, chunks: usize, t: *mut f32) {
    // SAFETY: reads chunks * 32 bytes at x + 128 * i for 4 rows, 4 scales at xs, and `block` (aligned); updates 384 bytes at t
    // (32-byte boundary). Registers and flags are declared, the stack is not used.
    unsafe {
        asm!(
            "vmovdqa ymm0, ymmword ptr [{k}]",
            "vmovdqa ymm1, ymmword ptr [{k} + 32]",
            "vmovdqa ymm2, ymmword ptr [{k} + 64]",
            "vmovdqa ymm3, ymm0",
            "vmovdqa ymm4, ymm1",
            "vmovdqa ymm5, ymm2",
            "vmovdqa ymm6, ymm0",
            "vmovdqa ymm7, ymm1",
            "vmovdqa ymm8, ymm2",
            "vmovdqa ymm9, ymm0",
            "vmovdqa ymm10, ymm1",
            "vmovdqa ymm11, ymm2",
            // The loop starts at the start of a cache line, or the rest of the program decides where it lies. In the middle of one it
            // is about 1% slower for a whole clip on an i5-8400, and as much faster on Zen 3.
            ".p2align 6",
            "2:",
            step!("0"),
            step!("1"),
            step!("2"),
            step!("3"),
            step!("4"),
            step!("5"),
            step!("6"),
            step!("7"),
            "add {x}, 32",
            "add {w}, 768",
            "dec {chunks}",
            "jnz 2b",
            finish_row!("0", "ymm0", "ymm1", "ymm2"),
            finish_row!("1", "ymm3", "ymm4", "ymm5"),
            finish_row!("2", "ymm6", "ymm7", "ymm8"),
            finish_row!("3", "ymm9", "ymm10", "ymm11"),
            x = inout(reg) x => _,
            w = inout(reg) block.weights.as_ptr() => _,
            chunks = inout(reg) chunks => _,
            k = in(reg) std::ptr::from_ref(block),
            xs = in(reg) xs,
            t = in(reg) t,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack)
        );
    }
}

/// Quantized inputs, one block after the other: 128 bytes (`q + 128`) and one scale for each of `n` rows.
#[derive(Clone, Copy)]
struct Rows {
    q: *mut u8,
    scales: *mut f32,
    n: usize,
}

impl Rows {
    /// From block `b` on.
    fn at(self, b: usize) -> Rows {
        Rows {
            q: self.q.wrapping_add(b * self.n * X_BLOCK),
            scales: self.scales.wrapping_add(b * self.n),
            n: self.n,
        }
    }

    /// Fills the first blocks with the rows of `x`, `cols` values each.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fill(self, x: &[f32], cols: usize) {
        for (i, row) in x.chunks_exact(cols).enumerate() {
            for (b, x) in row.chunks(X_BLOCK).enumerate() {
                let to = self.at(b);
                // SAFETY: the caller made room for n rows of all blocks, on a 64-byte boundary.
                unsafe {
                    let q = to.q.add(i * X_BLOCK);
                    *to.scales.add(i) = quantize_block(x, q.cast());
                    for g in 0..x.len().div_ceil(CHUNK) {
                        let p = q.add(g * CHUNK).cast::<__m256i>();
                        _mm256_store_si256(p, _mm256_xor_si256(_mm256_load_si256(p), _mm256_set1_epi8(-128)));
                    }
                }
            }
        }
    }
}

/// A packed Q4 matrix.
struct Matrix<'a> {
    data: &'a [u8],
    layout: PanelLayout,
    outputs: usize,
    marks: &'a [AtomicU8],
}

impl Matrix<'_> {
    fn new(w: &Packed) -> Matrix<'_> {
        Matrix {
            data: w.as_bytes(),
            layout: panel_layout(w.cols(), Format::Q4),
            outputs: w.rows(),
            marks: &w.marks,
        }
    }

    fn panels(&self) -> usize {
        self.outputs.div_ceil(NR)
    }

    /// The start of panel `p`. Behind the last one it points to the end.
    fn panel(&self, p: usize) -> *const u8 {
        self.data[(p * self.layout.size).min(self.data.len())..].as_ptr()
    }

    /// Everything panel `p` reads first, for fetching it ahead of time in `calls` calls.
    fn soon(&self, p: usize, calls: usize) -> Ahead {
        let bytes = self.layout.weights + PACKED;
        Ahead::new(self.panel(p), bytes, self.data.as_ptr_range().end, calls)
    }
}

/// Working memory of one product.
#[derive(Clone, Copy)]
struct Space {
    /// n x 24 running sums, on a 32-byte boundary.
    t: *mut f32,
    /// n x 24 results for a last panel that is not full.
    spare: *mut f32,
    block: *mut Block,
}

/// All rows through one panel. While the last block is in use, `next` is fetched.
#[target_feature(enable = "avx2,fma")]
unsafe fn panel(m: &Matrix, p: usize, x: Rows, bias: Option<&[f32]>, s: Space, mut next: Ahead, to: Out) {
    let (l, n) = (&m.layout, x.n);
    let outs = (m.outputs - p * NR).min(NR);
    // SAFETY: the panel lies inside `data` by `byte_len`; x holds n rows of all blocks, s.t n x 24 sums and `to` n rows of 24 values.
    unsafe {
        let from = m.panel(p);
        let block = &mut *s.block;
        std::ptr::write_bytes(s.t, 0, n * NR);
        for b in 0..l.blocks {
            let chunks = (l.chunks - b * CHUNKS_PER_BLOCK).min(CHUNKS_PER_BLOCK);
            let nibbles = from.add(l.weights + b * PACKED);
            unpack(nibbles, chunks, from.cast::<i16>().add(b * NR), block);
            let mark = &m.marks[p * l.blocks + b];
            let fast = match mark.load(Relaxed) {
                0 => {
                    let fits = fits(block, chunks);
                    mark.store(if fits { FITS } else { TOO_LARGE }, Relaxed);
                    fits
                }
                known => known == FITS,
            };
            let mut following = Ahead::new(
                nibbles.wrapping_add(PACKED),
                PACKED,
                m.data.as_ptr_range().end,
                n.div_ceil(4),
            );
            let ahead = if b + 1 == l.blocks { &mut next } else { &mut following };
            let x = x.at(b);
            let mut i = 0;
            while fast && i + 4 <= n {
                block_4x24(x.q.add(i * X_BLOCK), block, x.scales.add(i), chunks, s.t.add(i * NR));
                ahead.fetch();
                i += 4;
            }
            let ready = Prepared {
                w: block.weights.as_ptr(),
                sw: block.scales.as_ptr(),
                start: block.start_32.as_ptr(),
            };
            while i < n {
                let x = Inputs {
                    q: x.q.add(i * X_BLOCK),
                    stride: X_BLOCK,
                    scales: x.scales.add(i),
                    blocks: 1,
                };
                let t = Out {
                    t: s.t.add(i * NR),
                    stride: NR,
                };
                match n - i {
                    1 => rows::<1, 8>(x, &ready, chunks, t, false, None, ahead),
                    2 => rows::<2, 8>(x, &ready, chunks, t, false, None, ahead),
                    3 => rows::<3, 8>(x, &ready, chunks, t, false, None, ahead),
                    _ => rows::<4, 8>(x, &ready, chunks, t, false, None, ahead),
                }
                i += 4;
            }
        }
        let mut last = [0.0f32; NR];
        if let Some(bias) = bias {
            last[..outs].copy_from_slice(&bias[p * NR..][..outs]);
        }
        let base = from.add(l.base).cast::<f32>();
        for v in 0..3 {
            let (base, bias) = (
                _mm256_loadu_ps(base.add(v * 8)),
                _mm256_loadu_ps(last.as_ptr().add(v * 8)),
            );
            for i in 0..n {
                let y = _mm256_fmadd_ps(_mm256_load_ps(s.t.add(i * NR + v * 8)), base, bias);
                _mm256_storeu_ps(to.t.add(i * to.stride + v * 8), y);
            }
        }
    }
}

/// All rows through all panels, into y.
#[target_feature(enable = "avx2,fma")]
unsafe fn product(m: &Matrix, x: Rows, bias: Option<&[f32]>, y: &mut [f32], s: Space) {
    // SAFETY: `kernels::matmul` and `kernels::feed_forward` checked that y holds n x outputs values. A panel that sticks out over
    // the last output goes through `s.spare`.
    unsafe {
        for p in 0..m.panels() {
            let outs = (m.outputs - p * NR).min(NR);
            let y = Out {
                t: y.as_mut_ptr().add(p * NR),
                stride: m.outputs,
            };
            let spare = Out { t: s.spare, stride: NR };
            let next = m.soon(p + 1, x.n.div_ceil(4));
            panel(m, p, x, bias, s, next, if outs == NR { y } else { spare });
            if outs < NR {
                for i in 0..x.n {
                    std::ptr::copy_nonoverlapping(spare.row(i).t, y.row(i).t, outs);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    let m = Matrix::new(w);
    let blocks = m.layout.blocks;
    let t = s.acc.reserve(2 * n * NR * 4).cast::<f32>();
    let rows = Rows {
        q: s.x.reserve(blocks * n * X_BLOCK),
        scales: s.xs.reserve(blocks * n * 4).cast(),
        n,
    };
    let space = Space {
        t,
        spare: t.wrapping_add(n * NR),
        block: s.panel.reserve(size_of::<Block>()).cast(),
    };
    // SAFETY: the buffers were just reserved for these sizes, on 64-byte boundaries; `kernels::matmul` checked x and y.
    unsafe {
        rows.fill(x, w.cols());
        product(&m, rows, bias, y, space);
    }
}

/// See `kernels::joins`.
pub(super) fn joins([input, output]: [&Packed; 2], n: usize) -> bool {
    let q4 = input.format() == Format::Q4 && output.format() == Format::Q4;
    q4 && n >= JOIN_FROM && output.cols().is_multiple_of(UNITS)
}

/// See `kernels::feed_forward`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn feed_forward(
    [input, output]: [&Packed; 2],
    x: &[f32],
    n: usize,
    bias: [Option<&[f32]>; 2],
    y: &mut [f32],
    s: &mut Scratch,
) {
    let inner = output.cols();
    let (first, second) = (Matrix::new(input), Matrix::new(output));
    let (before, blocks) = (first.layout.blocks, first.layout.blocks + second.layout.blocks);
    let into_first = Rows {
        q: s.x.reserve(blocks * n * X_BLOCK),
        scales: s.xs.reserve(blocks * n * 4).cast(),
        n,
    };
    let into_second = into_first.at(before);
    let t = s.acc.reserve((3 * NR + UNITS) * n * 4).cast::<f32>();
    let [gates, ups, units] = [1, 2, 3].map(|k| t.wrapping_add(k * n * NR));
    let space = Space {
        t,
        spare: gates,
        block: s.panel.reserve(size_of::<Block>()).cast(),
    };
    let (half, calls) = (inner / NR, n.div_ceil(4));
    // SAFETY: the buffers were just reserved for these sizes, on 64-byte boundaries, of which every part is a multiple of 32
    // bytes; `kernels::feed_forward` checked x, y, `joins` and that `input` has 2 * inner outputs, so all its panels are full.
    unsafe {
        into_first.fill(x, input.cols());
        for p in 0..half {
            let to = |t| Out { t, stride: NR };
            let next = first.soon(p + half, calls);
            panel(&first, p, into_first, bias[0], space, next, to(gates));
            let next = if p + 1 < half {
                first.soon(p + 1, calls)
            } else {
                second.soon(0, calls)
            };
            panel(&first, p + half, into_first, bias[0], space, next, to(ups));
            let at = p * NR % UNITS;
            for i in 0..n {
                for v in 0..3 {
                    let g = _mm256_load_ps(gates.add(i * NR + v * 8));
                    let u = _mm256_load_ps(ups.add(i * NR + v * 8));
                    let z = _mm256_mul_ps(times_sigmoid(g, g), u);
                    _mm256_store_ps(units.add(i * UNITS + at + v * 8), z);
                }
            }
            if at + NR == UNITS {
                let done = std::slice::from_raw_parts(units, n * UNITS);
                into_second.at(p * NR / UNITS * (UNITS / X_BLOCK)).fill(done, UNITS);
            }
        }
        product(&second, into_second, bias[1], y, space);
    }
}

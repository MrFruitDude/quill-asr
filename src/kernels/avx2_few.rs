//! Products of 4-bit weights with fewer than [`UNPACK_FROM`] rows, as the decoder makes them: one row for every token.
//!
//! So few rows need the weights faster than memory delivers them, and one core has few reads on their way at a time. So the
//! nibbles are used as they are, in exactly the order in which they lie in memory, and every line is asked for once, a fixed
//! distance ahead. That distance runs on over the ends of pages, panels and matrices, where the hardware stops guessing.
//!
//! The weights are the unsigned operand (`w + 8`) and the inputs the signed one, and `surplus` takes back the 8. Without the 8, 32
//! products of an input and a weight are at most 32 * 127 * 8 = 32,512 in size. So the sums of 64 inputs, two places of 32 products
//! each, fit 16 bits. They may wrap on the way: only the end counts.

use super::avx2::{
    CHUNK, CHUNKS_PER_BLOCK, End, NR, Out, PanelLayout, UNPACK_FROM, load_sums, pair_scales, panel_layout,
    quantize_row, store_sums,
};
use super::*;
use std::arch::asm;
use std::arch::x86_64::*;

// The kernel takes one scale per block and output.
const _: () = assert!(w_group(Format::Q4) == X_BLOCK);

/// Bytes of one chunk of one panel.
const CHUNK_BYTES: usize = CHUNK * NR / 2;

/// Chunks that are added up in 16 bits.
const HALF: usize = 2;
const HALVES: usize = CHUNKS_PER_BLOCK / HALF;

/// How far ahead of the multiplication weights are fetched into the first-level cache.
const AHEAD: usize = 1024;
/// Most rows in one call of the kernel: 12 sums, two halves of the weights, their mask and one product fill the registers.
const MOST_ROWS: usize = 4;
/// Blocks of inputs handled before the next rows, if one call does not take all rows: 12 KB of weights.
const BLOCKS: usize = 8;

/// The quantized inputs: rows of whole chunks, one scale per block, and per half block one i32 for each of `n` rows,
/// see [`surplus_of`].
#[derive(Clone, Copy)]
struct Inputs {
    q: *const u8,
    stride: usize,
    scales: *const f32,
    blocks: usize,
    surplus: *const i32,
    n: usize,
}

macro_rules! one_cell {
    ($k:literal, $at:literal, $pairs:literal) => {
        concat!(
            concat!("vmovdqu ymm8, ymmword ptr [{w} + 96*", $k, " + ", $at, "]\n"),
            "vpsrlw ymm9, ymm8, 4\n",
            "vpand ymm8, ymm8, ymm15\n",
            "vpand ymm9, ymm9, ymm15\n",
            "vpmaddubsw ymm8, ymm8, ymm6\n",
            "vpmaddubsw ymm9, ymm9, ymm7\n",
            concat!("vpaddw ", $pairs, ", ", $pairs, ", ymm8\n"),
            concat!("vpaddw ", $pairs, ", ", $pairs, ", ymm9\n"),
        )
    };
}

/// Two steps of 4 inputs, with the 96 bytes of weights that hold both.
macro_rules! one_step {
    ($k:literal) => {
        concat!(
            concat!("vpbroadcastd ymm6, dword ptr [{x} + 8*", $k, "]\n"),
            concat!("vpbroadcastd ymm7, dword ptr [{x} + 8*", $k, " + 4]\n"),
            one_cell!($k, "0", "ymm0"),
            one_cell!($k, "32", "ymm1"),
            one_cell!($k, "64", "ymm2"),
        )
    };
}

/// Four steps, and a request for the six lines that lie as far behind them as [`AHEAD`] says.
macro_rules! one_chunk {
    ($a:literal, $b:literal, $c:literal, $d:literal) => {
        concat!(
            concat!("prefetcht0 byte ptr [{w} + 96*", $a, " + {ahead}]\n"),
            concat!("prefetcht0 byte ptr [{w} + 96*", $a, " + {ahead} + 64]\n"),
            concat!("prefetcht0 byte ptr [{w} + 96*", $a, " + {ahead} + 128]\n"),
            one_step!($a),
            one_step!($b),
            concat!("prefetcht0 byte ptr [{w} + 96*", $c, " + {ahead}]\n"),
            concat!("prefetcht0 byte ptr [{w} + 96*", $c, " + {ahead} + 64]\n"),
            concat!("prefetcht0 byte ptr [{w} + 96*", $c, " + {ahead} + 128]\n"),
            one_step!($c),
            one_step!($d),
        )
    };
}

/// One row through one whole block: the sums of 24 outputs. Always fetches ahead.
///
/// In assembly, so that everything stays in registers and the order of the work does not depend on a compiler.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn one_block(x: *const u8, surplus: *const i32, w: *const u8, scales: [__m256i; 3]) -> [__m256i; 3] {
    // SAFETY: the caller provides a whole block: 128 inputs, 1536 bytes of weights and two values at surplus. Nothing is written, all
    // registers are declared, the stack is not used, and fetching never faults.
    unsafe {
        let (a, b, c);
        asm!(
            "vpbroadcastd ymm0, dword ptr [{surplus}]",
            "vmovdqa ymm1, ymm0",
            "vmovdqa ymm2, ymm0",
            one_chunk!("0", "1", "2", "3"),
            one_chunk!("4", "5", "6", "7"),
            "vpmaddwd ymm3, ymm0, ymm12",
            "vpmaddwd ymm4, ymm1, ymm13",
            "vpmaddwd ymm5, ymm2, ymm14",
            "vpbroadcastd ymm0, dword ptr [{surplus} + 4]",
            "vmovdqa ymm1, ymm0",
            "vmovdqa ymm2, ymm0",
            one_chunk!("8", "9", "10", "11"),
            one_chunk!("12", "13", "14", "15"),
            "vpmaddwd ymm0, ymm0, ymm12",
            "vpmaddwd ymm1, ymm1, ymm13",
            "vpmaddwd ymm2, ymm2, ymm14",
            "vpaddd ymm0, ymm0, ymm3",
            "vpaddd ymm1, ymm1, ymm4",
            "vpaddd ymm2, ymm2, ymm5",
            x = in(reg) x,
            surplus = in(reg) surplus,
            w = in(reg) w,
            ahead = const AHEAD,
            in("ymm12") scales[0],
            in("ymm13") scales[1],
            in("ymm14") scales[2],
            in("ymm15") _mm256_set1_epi8(0x0f),
            out("ymm0") a, out("ymm1") b, out("ymm2") c, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _,
            options(nostack, readonly)
        );
        [a, b, c]
    }
}

/// `R` rows through blocks `from..to` of one panel. `FETCH`: this call asks for the weights that come later.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows<const R: usize, const FETCH: bool>(
    x: Inputs,
    panel: *const u8,
    l: &PanelLayout,
    from: usize,
    to: usize,
    out: Out,
    end: End,
) {
    // SAFETY: `matmul` hands over panels and rows that hold all blocks up to `to`. Fetching never faults, wherever it points.
    unsafe {
        let fetch = |p: *const u8| {
            if FETCH {
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD).cast());
            }
        };
        let low = _mm256_set1_epi8(0x0f);
        let mut t = load_sums::<R>(out, from == 0);
        if from == 0 {
            (0..l.weights).step_by(64).for_each(|at| fetch(panel.wrapping_add(at)));
        }
        for b in from..to {
            let scales: [__m256i; 3] = std::array::from_fn(|v| pair_scales(panel.cast::<i16>().add(b * NR + v * 8)));
            let chunks = b * CHUNKS_PER_BLOCK..((b + 1) * CHUNKS_PER_BLOCK).min(l.chunks);
            let mut sums = [[_mm256_setzero_si256(); 3]; R];
            if R == 1 && FETCH && chunks.len() == CHUNKS_PER_BLOCK {
                let w = panel.add(l.weights + chunks.start * CHUNK_BYTES);
                sums[0] = one_block(x.q.add(b * X_BLOCK), x.surplus.add(b * HALVES), w, scales);
            } else {
                for first in chunks.clone().step_by(HALF) {
                    let surplus = x.surplus.add(first / HALF * x.n);
                    let mut pairs: [[__m256i; 3]; R] = std::array::from_fn(|i| [_mm256_set1_epi32(*surplus.add(i)); 3]);
                    for g in first..(first + HALF).min(chunks.end) {
                        let w = panel.add(l.weights + g * CHUNK_BYTES);
                        for k in 0..4 {
                            // Six lines in four steps.
                            fetch(w.wrapping_add(k * 96 / 64 * 64));
                            if k % 2 == 1 {
                                fetch(w.wrapping_add(k * 96 / 64 * 64 + 64));
                            }
                            for v in 0..3 {
                                let both = _mm256_loadu_si256(w.add(k * 96 + v * 32).cast());
                                let even = _mm256_and_si256(both, low);
                                let odd = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                                for (i, pairs) in pairs.iter_mut().enumerate() {
                                    let x = x.q.add(i * x.stride + g * CHUNK + k * 8).cast::<i32>();
                                    let x0 = _mm256_set1_epi32(x.read_unaligned());
                                    let x1 = _mm256_set1_epi32(x.add(1).read_unaligned());
                                    pairs[v] = _mm256_add_epi16(pairs[v], _mm256_maddubs_epi16(even, x0));
                                    pairs[v] = _mm256_add_epi16(pairs[v], _mm256_maddubs_epi16(odd, x1));
                                }
                            }
                        }
                    }
                    for (sums, pairs) in sums.iter_mut().zip(pairs) {
                        for v in 0..3 {
                            sums[v] = _mm256_add_epi32(sums[v], _mm256_madd_epi16(pairs[v], scales[v]));
                        }
                    }
                }
            }
            for (i, (t, sums)) in t.iter_mut().zip(sums).enumerate() {
                let scale = _mm256_broadcast_ss(&*x.scales.add(i * x.blocks + b));
                for (t, sum) in t.iter_mut().zip(sums) {
                    *t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, *t);
                }
            }
        }
        store_sums(&t, out, end);
    }
}

/// -8 times the sums of up to a half block of inputs over positions {0,1} and {2,3} of its steps, as two i16: what weights that are
/// 8 too large add too much.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn surplus_of(q: *const i8, chunks: usize) -> i32 {
    let mut v = _mm256_setzero_si256();
    for g in 0..chunks {
        // SAFETY: the caller guarantees that many whole chunks.
        let q = unsafe { _mm256_loadu_si256(q.add(g * CHUNK).cast()) };
        v = _mm256_add_epi16(v, _mm256_maddubs_epi16(_mm256_set1_epi8(1), q));
    }
    let v = _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b00_00_00_01));
    _mm_cvtsi128_si32(_mm_sub_epi16(_mm_setzero_si128(), _mm_slli_epi16(v, 3)))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    debug_assert!(n < UNPACK_FROM);
    let (outputs, cols) = (w.rows(), w.cols());
    let l = panel_layout(cols, w.format());
    let stride = l.chunks * CHUNK;
    let data = w.as_bytes().as_ptr();
    // SAFETY: every buffer is reserved for the largest index used; panels lie inside `data` by `byte_len`; y holds n x
    // outputs values, and a panel that sticks out over the last output goes through `spare` instead.
    unsafe {
        let q = s.x.reserve(n * stride);
        let scales = s.xs.reserve(n * (l.blocks + l.chunks) * 4).cast::<f32>();
        let surplus = scales.add(n * l.blocks).cast::<i32>();
        for i in 0..n {
            let q = q.add(i * stride);
            quantize_row(&x[i * cols..][..cols], q.cast(), scales.add(i * l.blocks));
            for first in (0..l.chunks).step_by(HALF) {
                let chunks = (l.chunks - first).min(HALF);
                *surplus.add(first / HALF * n + i) = surplus_of(q.add(first * CHUNK).cast(), chunks);
            }
        }
        let x = Inputs {
            q,
            stride,
            scales,
            blocks: l.blocks,
            surplus,
            n,
        };
        let spare = s.acc.reserve(n * NR * 4).cast::<f32>();
        let at_once = if n <= MOST_ROWS { l.blocks } else { BLOCKS };
        for p in 0..outputs.div_ceil(NR) {
            let panel = data.add(p * l.size);
            let outs = (outputs - p * NR).min(NR);
            let y = Out {
                t: y.as_mut_ptr().add(p * NR),
                stride: outputs,
            };
            let t = if outs == NR { y } else { Out { t: spare, stride: NR } };
            let mut b = [0.0f32; NR];
            if let Some(bias) = bias {
                b[..outs].copy_from_slice(&bias[p * NR..][..outs]);
            }
            let end = (panel.add(l.base).cast::<f32>(), b.as_ptr());
            for from in (0..l.blocks).step_by(at_once) {
                let to = (from + at_once).min(l.blocks);
                let end = (to == l.blocks).then_some(end);
                let mut i = 0;
                while i < n {
                    let out = t.row(i);
                    let x = Inputs {
                        q: q.add(i * stride),
                        scales: scales.add(i * l.blocks),
                        surplus: surplus.add(i),
                        ..x
                    };
                    let r = next_rows(n - i);
                    match (r, i) {
                        (1, 0) => rows::<1, true>(x, panel, &l, from, to, out, end),
                        (2, 0) => rows::<2, true>(x, panel, &l, from, to, out, end),
                        (3, 0) => rows::<3, true>(x, panel, &l, from, to, out, end),
                        (4, 0) => rows::<4, true>(x, panel, &l, from, to, out, end),
                        (2, _) => rows::<2, false>(x, panel, &l, from, to, out, end),
                        _ => rows::<3, false>(x, panel, &l, from, to, out, end),
                    }
                    i += r;
                }
            }
            if outs < NR {
                for i in 0..n {
                    std::ptr::copy_nonoverlapping(spare.add(i * NR), y.row(i).t, outs);
                }
            }
        }
    }
}

/// How many of `left` rows to take next, so that none is left alone: 5 is 3 and 2, 6 is 3 and 3, 7 is 4 and 3.
fn next_rows(left: usize) -> usize {
    if left <= MOST_ROWS { left } else { left.div_ceil(2) }
}

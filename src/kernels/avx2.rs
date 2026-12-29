//! x86-64 with AVX2 and FMA (Haswell, 2013, and later). No VNNI needed.
//!
//! # Why it looks like this
//!
//! `vpmaddubsw` multiplies 32 pairs of bytes but adds neighbours in 16 bits, and widening those sums to 32 bits every time costs
//! as much as the multiplication. So the sums stay in 16 bits for as long as the weights allow:
//!
//! * Q4: a whole chunk (8 steps of 4 inputs) before widening, 17 ALU operations for 256 products. With 8 rows and more even
//!   128 inputs, see `avx2_blocks.rs`.
//! * Q8: two steps, thanks to the window rule in `mod.rs`, 5 ALU operations for 64 products.
//!
//! Three vector ports take these operations, so the ceilings are 45 and 38 multiply-adds per cycle, against 32 for the usual
//! widen-every-time int8 and 16 for f32. The widening multiplies by the group scale instead of by one, so weight
//! scales cost no time, even one for every 32 inputs.
//!
//! Inputs are shifted to 1..=255 (`q + 128`) because the first operand of `vpmaddubsw` is unsigned. The surplus,
//! 128 * sum(sw * w), is known in advance and the sums start from its negative.
//!
//! # Memory layout of the quantized formats
//!
//! Panels of 24 outputs (three vectors). Each panel: group scales (24 x i16 per group), for Q8 the start values
//! (24 x i32 per block), 24 x f32 `base`, then the weights: per step of 4 inputs, 24 outputs x 4 weights. Q4 puts step 2k in the
//! low nibbles and step 2k+1 in the high nibbles, as `w + 8`.

use super::*;
use std::arch::asm;
use std::arch::x86_64::*;

pub mod half;

pub static BACKEND: Backend = TABLE;

/// The same as a constant, so that other backends can take over what they do not do themselves.
pub(super) const TABLE: Backend = Backend {
    name: "avx2",
    exact: true,
    layout: "avx2-2",
    byte_len,
    pack_f32,
    pack_quantized,
    unpack_row,
    matmul: |w, x, n, bias, y, s| {
        // SAFETY: this backend is only handed out when `supported()` is true; `kernels::matmul` checked all sizes.
        unsafe {
            match w.format() {
                Format::F32 => matmul_f32(w, x, n, bias, y, s),
                Format::Q8 | Format::Q4 => matmul_q(w, x, n, bias, y, s),
            }
        }
    },
    gemm_f32: |m, n, k, a, sa, b, sb, c, sc, s| {
        // SAFETY: as above; `Backend::gemm_f32` checked all sizes.
        unsafe { gemm(m, n, k, a, sa, b, sb, c, sc, s) }
    },
    // SAFETY (all below): the backend is only handed out when `supported()` is true, and `Backend`'s methods checked all sizes.
    depthwise_9: |x, t, ch, k, b, y| unsafe { depthwise(x, t, ch, k, b, y) },
    weighted_sum_9: |rows, k, b, y| unsafe { weighted_sum(rows, k, b, y) },
    silu: |x| unsafe { silu(x) },
    swiglu: |g, u, y| unsafe { swiglu(g, u, y) },
    glu: |x, g, y| unsafe { glu(x, g, y) },
    softmax_rows: |x, cols| unsafe { softmax_rows(x, cols) },
    rms_norm: |x, w, eps, y| unsafe { rms_norm(x, w, eps, y) },
    add_scaled: |y, x, a| unsafe { add_scaled(y, x, a) },
    rotate: |x, c, s| unsafe { rotate(x, c, s) },
    joins: avx2_blocks::joins,
    feed_forward: Some(|w, x, n, bias, y, s| unsafe { avx2_blocks::feed_forward(w, x, n, bias, y, s) }),
    exp: |x| unsafe { exp(x) },
    log: |x| unsafe { log(x) },
    // Every AVX2 CPU known has F16C, but it is a feature of its own.
    f32_to_f16: |from, to| {
        if is_x86_feature_detected!("f16c") {
            // SAFETY: F16C was just checked, AVX2 as above.
            unsafe { f32_to_f16(from, to) }
        } else {
            (scalar::BACKEND.f32_to_f16)(from, to)
        }
    },
    f16_to_f32: |from, to| {
        if is_x86_feature_detected!("f16c") {
            // SAFETY: F16C was just checked, AVX2 as above.
            unsafe { f16_to_f32(from, to) }
        } else {
            (scalar::BACKEND.f16_to_f32)(from, to)
        }
    },
    attention_len,
    attention_pack: |k, k_stride, v, v_stride, part, t, head, packed| unsafe {
        attention_pack(k, k_stride, v, v_stride, part, t, head, packed)
    },
    attention: |packed, t, head, q, q_stride, n, seen, s| unsafe {
        attention(packed, t, head, q, q_stride, n, seen, s)
    },
};

pub fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Applies `$f` to 8 values at a time: `y[i] = f(a[i], b[i])`. The last few go through a buffer, so every value gets exactly
/// the same arithmetic wherever it stands. `$fill` pads that buffer.
macro_rules! map8 {
    ($len:expr, $a:expr, $b:expr, $y:expr, $fill:expr, $f:expr) => {{
        let (len, a, b, y): (usize, *const f32, *const f32, *mut f32) = ($len, $a, $b, $y);
        let mut i = 0;
        while i + 8 <= len {
            _mm256_storeu_ps(y.add(i), $f(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))));
            i += 8;
        }
        if i < len {
            let (mut ta, mut tb, mut ty) = ([$fill; 8], [$fill; 8], [0.0f32; 8]);
            std::ptr::copy_nonoverlapping(a.add(i), ta.as_mut_ptr(), len - i);
            std::ptr::copy_nonoverlapping(b.add(i), tb.as_mut_ptr(), len - i);
            _mm256_storeu_ps(
                ty.as_mut_ptr(),
                $f(_mm256_loadu_ps(ta.as_ptr()), _mm256_loadu_ps(tb.as_ptr())),
            );
            std::ptr::copy_nonoverlapping(ty.as_ptr(), y.add(i), len - i);
        }
    }};
}

/// Outputs per panel in the quantized formats.
pub(super) const NR: usize = 24;
/// Outputs per panel for f32.
const NR_F: usize = 16;
/// Inputs that are added up in 16 bits before they are widened, at most. Independent of the scales' groups.
pub(super) const CHUNK: usize = 32;
/// Bytes of one chunk of one panel once every weight is a byte.
const CHUNK_BYTES: usize = CHUNK * NR;
pub(super) const CHUNKS_PER_BLOCK: usize = X_BLOCK / CHUNK;
/// Most blocks of inputs in use at once. It sizes the buffers.
const MOST_BLOCKS: usize = 18;
/// From this many rows on Q4 weights are unpacked to bytes first (`avx2_blocks.rs`). With fewer, that costs more than it saves.
pub(super) const UNPACK_FROM: usize = 8;
/// Most rows in one call of the nibble kernel.
const NIBBLE_ROWS: usize = 6;
/// f32 inputs handled before moving on to the next rows: 256 inputs x 16 outputs = 16 KB.
const KC_F: usize = 256;
/// Up to this many rows of A, `gemm` reads B where it is instead of packing it.
const GEMM_DIRECT_ROWS: usize = 2;

// ---------------------------------------------------------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------------------------------------------------------

/// Byte offsets inside one panel.
pub(super) struct PanelLayout {
    groups: usize,
    pub(super) chunks: usize,
    pub(super) blocks: usize,
    start_values: usize,
    pub(super) base: usize,
    pub(super) weights: usize,
    pub(super) size: usize,
}

pub(super) fn panel_layout(cols: usize, format: Format) -> PanelLayout {
    let groups = cols.div_ceil(w_group(format));
    let chunks = cols.div_ceil(CHUNK);
    let blocks = cols.div_ceil(X_BLOCK);
    let start_values = (groups * NR * 2).next_multiple_of(32);
    let base = start_values + if format == Format::Q8 { blocks * NR * 4 } else { 0 };
    let weights = (base + NR * 4).next_multiple_of(64);
    let bytes = if format == Format::Q8 {
        CHUNK_BYTES
    } else {
        CHUNK_BYTES / 2
    };
    PanelLayout {
        groups,
        chunks,
        blocks,
        start_values,
        base,
        weights,
        size: (weights + chunks * bytes).next_multiple_of(64),
    }
}

fn byte_len(rows: usize, cols: usize, format: Format) -> usize {
    match format {
        Format::F32 => rows.next_multiple_of(NR_F) * cols * 4,
        _ => rows.div_ceil(NR) * panel_layout(cols, format).size,
    }
}

fn pack_f32(w: &[f32], rows: usize, cols: usize, out: &mut [u8]) {
    for r in 0..rows {
        for c in 0..cols {
            let at = (r / NR_F * NR_F * cols + c * NR_F + r % NR_F) * 4;
            out[at..at + 4].copy_from_slice(&w[r * cols + c].to_le_bytes());
        }
    }
}

fn pack_quantized(q: &Quantized, out: &mut [u8]) {
    let l = panel_layout(q.cols, q.format);
    out.fill(0);
    for (p, panel) in out.chunks_exact_mut(l.size).enumerate() {
        if q.format == Format::Q4 {
            panel[l.weights..].fill(0x88); // Zero weights, also for outputs and inputs that only fill up a panel.
        }
        for o in 0..NR.min(q.rows - p * NR) {
            let r = p * NR + o;
            let sw = &q.sw[r * l.groups..][..l.groups];
            for (g, sw) in sw.iter().enumerate() {
                panel[(g * NR + o) * 2..][..2].copy_from_slice(&sw.to_le_bytes());
            }
            panel[l.base + o * 4..][..4].copy_from_slice(&q.base[r].to_le_bytes());
            let w = &q.w[r * q.cols..][..q.cols];
            for (c, w) in w.iter().enumerate() {
                let (step, i) = (c / 4, c % 4);
                if q.format == Format::Q8 {
                    panel[l.weights + step * NR * 4 + o * 4 + i] = *w as u8;
                } else {
                    let at = &mut panel[l.weights + step / 2 * NR * 4 + o * 4 + i];
                    let v = (*w + 8) as u8;
                    *at = if step % 2 == 0 {
                        *at & 0xf0 | v
                    } else {
                        *at & 0x0f | v << 4
                    };
                }
            }
            if q.format == Format::Q8 {
                for b in 0..l.blocks {
                    let mut sum = 0i32;
                    for c in b * X_BLOCK..((b + 1) * X_BLOCK).min(q.cols) {
                        sum += w[c] as i32 * sw[c / w_group(q.format)] as i32;
                    }
                    let start = sum.wrapping_mul(-128);
                    panel[l.start_values + (b * NR + o) * 4..][..4].copy_from_slice(&start.to_le_bytes());
                }
            }
        }
    }
}

fn unpack_row(w: &Packed, row: usize, out: &mut [f32]) {
    let data = w.as_bytes();
    let f32_at = |at: usize| f32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    if w.format() == Format::F32 {
        for (c, v) in out.iter_mut().enumerate() {
            *v = f32_at((row / NR_F * NR_F * w.cols() + c * NR_F + row % NR_F) * 4);
        }
        return;
    }
    let l = panel_layout(w.cols(), w.format());
    let (panel, o) = (row / NR * l.size, row % NR);
    let base = f32_at(panel + l.base + o * 4);
    for (c, v) in out.iter_mut().enumerate() {
        let at = panel + (c / w_group(w.format()) * NR + o) * 2;
        let sw = i16::from_le_bytes([data[at], data[at + 1]]);
        let (step, i) = (c / 4, c % 4);
        let q = if w.format() == Format::Q8 {
            data[panel + l.weights + step * NR * 4 + o * 4 + i] as i8
        } else {
            let both = data[panel + l.weights + step / 2 * NR * 4 + o * 4 + i];
            (both >> (step % 2 * 4) & 15) as i8 - 8
        };
        *v = q as f32 * (sw as f32 * base);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Quantized products
// ---------------------------------------------------------------------------------------------------------------------------

/// Quantizes one row into `q` (whole chunks, filled up with zeros), with one scale per block in `xs`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_row(x: &[f32], q: *mut i8, xs: *mut f32) {
    // SAFETY: the caller provides `cols` rounded up to whole chunks in `q` and one f32 per block in `xs`.
    unsafe {
        for (b, block) in x.chunks(X_BLOCK).enumerate() {
            *xs.add(b) = quantize_block(block, q.add(b * X_BLOCK));
        }
    }
}

/// Quantizes at most [`X_BLOCK`] values into whole chunks and returns their scale.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_block(block: &[f32], q: *mut i8) -> f32 {
    // SAFETY: the caller provides the length of `block`, rounded up to whole chunks, in `q`.
    unsafe {
        let abs = _mm256_set1_epi32(0x7fff_ffff);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut last = [0.0f32; CHUNK];
        let whole = block.len() / CHUNK;
        let rest = &block[whole * CHUNK..];
        last[..rest.len()].copy_from_slice(rest);
        let chunks = block.len().div_ceil(CHUNK);
        let chunk = |g: usize| {
            if g < whole {
                block.as_ptr().add(g * CHUNK)
            } else {
                last.as_ptr()
            }
        };
        // Without their sign, floats order like integers, with infinity and then NaN on top.
        let mut m = [_mm256_setzero_si256(); 4];
        for g in 0..chunks {
            let p = chunk(g);
            for (i, m) in m.iter_mut().enumerate() {
                *m = _mm256_max_epi32(*m, _mm256_and_si256(abs, _mm256_loadu_si256(p.add(i * 8).cast())));
            }
        }
        let m = _mm256_max_epi32(_mm256_max_epi32(m[0], m[1]), _mm256_max_epi32(m[2], m[3]));
        let m = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
        let m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
        let m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0b00_00_00_01));
        let m = f32::from_bits(_mm_cvtsi128_si32(m) as u32);
        if !m.is_finite() || m < 1e-30 {
            std::ptr::write_bytes(q, 0, chunks * CHUNK);
            return if m.is_finite() { 0.0 } else { f32::NAN };
        }
        let inv = _mm256_set1_ps(127.0 / m);
        for g in 0..chunks {
            let p = chunk(g);
            let v = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(i * 8)), inv));
            let (a, b) = (_mm256_packs_epi32(v(0), v(1)), _mm256_packs_epi32(v(2), v(3)));
            let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
            _mm256_storeu_si256(q.add(g * CHUNK).cast(), bytes);
        }
        m / 127.0
    }
}

/// Copies 8 i16 scales into 8 pairs, ready for `vpmaddwd`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn pair_scales(sw: *const i16) -> __m256i {
    // SAFETY: the caller guarantees 8 readable values.
    let v = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(sw.cast())) };
    _mm256_or_si256(v, _mm256_slli_epi32(v, 16))
}

/// Paired scales for some chunks of one Q8 panel, starting at chunk `from`: three vectors per chunk.
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_all(panel: *const u8, from: usize, chunks: usize, to: *mut __m256i) {
    let per_scale = w_group(Format::Q8) / CHUNK;
    for i in 0..chunks * 3 {
        let at = (from + i / 3) / per_scale * NR + i % 3 * 8;
        // SAFETY: a panel starts with 24 scales per group, and the caller sizes `to` for `chunks` chunks.
        unsafe { _mm256_store_si256(to.add(i), pair_scales(panel.cast::<i16>().add(at))) };
    }
}

/// Weights as bytes for some chunks of one panel, with paired scales and start values.
pub(super) struct Prepared {
    pub(super) w: *const i8,
    pub(super) sw: *const i16,
    pub(super) start: *const i32,
}

macro_rules! q4_row {
    ($step:literal, $x:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            "vpbroadcastd ymm14, dword ptr [{",
            $x,
            "} + 4*",
            $step,
            "]\n",
            "vpmaddubsw ymm15, ymm14, ymm12\n",
            "vpaddw ",
            $a,
            ", ",
            $a,
            ", ymm15\n",
            "vpmaddubsw ymm15, ymm14, ymm13\n",
            "vpaddw ",
            $b,
            ", ",
            $b,
            ", ymm15\n",
            "vpmaddubsw ymm15, ymm14, ymmword ptr [{w} + 96*",
            $step,
            " + 64]\n",
            "vpaddw ",
            $c,
            ", ",
            $c,
            ", ymm15\n",
        )
    };
}

macro_rules! q4_step {
    ($step:literal) => {
        concat!(
            "vmovdqa ymm12, ymmword ptr [{w} + 96*",
            $step,
            "]\n",
            "vmovdqa ymm13, ymmword ptr [{w} + 96*",
            $step,
            " + 32]\n",
            q4_row!($step, "x0", "ymm0", "ymm1", "ymm2"),
            q4_row!($step, "x1", "ymm3", "ymm4", "ymm5"),
            q4_row!($step, "x2", "ymm6", "ymm7", "ymm8"),
            q4_row!($step, "x3", "ymm9", "ymm10", "ymm11"),
        )
    };
}

macro_rules! q4_first_row {
    ($x:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            "vpbroadcastd ymm14, dword ptr [{",
            $x,
            "}]\n",
            "vpmaddubsw ",
            $a,
            ", ymm14, ymm12\n",
            "vpmaddubsw ",
            $b,
            ", ymm14, ymm13\n",
            "vpmaddubsw ",
            $c,
            ", ymm14, ymmword ptr [{w} + 64]\n",
        )
    };
}

macro_rules! q4_widen_row {
    ($row:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            "vpmaddwd ",
            $a,
            ", ",
            $a,
            ", ymm12\n",
            "vpmaddwd ",
            $b,
            ", ",
            $b,
            ", ymm13\n",
            "vpmaddwd ",
            $c,
            ", ",
            $c,
            ", ymm14\n",
            "vpaddd ",
            $a,
            ", ",
            $a,
            ", ymmword ptr [{acc} + 96*",
            $row,
            "]\n",
            "vpaddd ",
            $b,
            ", ",
            $b,
            ", ymmword ptr [{acc} + 96*",
            $row,
            " + 32]\n",
            "vpaddd ",
            $c,
            ", ",
            $c,
            ", ymmword ptr [{acc} + 96*",
            $row,
            " + 64]\n",
            "vmovdqa ymmword ptr [{acc} + 96*",
            $row,
            "], ",
            $a,
            "\n",
            "vmovdqa ymmword ptr [{acc} + 96*",
            $row,
            " + 32], ",
            $b,
            "\n",
            "vmovdqa ymmword ptr [{acc} + 96*",
            $row,
            " + 64], ",
            $c,
            "\n",
        )
    };
}

/// One block of up to 4 chunks for 4 rows and 24 outputs. Adds to `acc` (4 x 24 i32).
///
/// In assembly because a compiler does not keep twelve sums, two weights, one input and one product in the 16 registers:
/// with intrinsics this loop is about a fifth slower, and the whole product at 32 rows a seventh.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_block_4x24(x: *const u8, stride: usize, w: *const i8, sw: *const i16, chunks: usize, acc: *mut i32) {
    // SAFETY: reads chunks * 32 bytes at each of the 4 rows of x, chunks * 768 at w and chunks * 96 at sw (both on 32-byte
    // boundaries), and updates 384 bytes at acc (same boundary). Registers and flags are declared, the stack is not used.
    unsafe {
        asm!(
            "2:",
            "vmovdqa ymm12, ymmword ptr [{w}]",
            "vmovdqa ymm13, ymmword ptr [{w} + 32]",
            q4_first_row!("x0", "ymm0", "ymm1", "ymm2"),
            q4_first_row!("x1", "ymm3", "ymm4", "ymm5"),
            q4_first_row!("x2", "ymm6", "ymm7", "ymm8"),
            q4_first_row!("x3", "ymm9", "ymm10", "ymm11"),
            q4_step!("1"),
            q4_step!("2"),
            q4_step!("3"),
            q4_step!("4"),
            q4_step!("5"),
            q4_step!("6"),
            q4_step!("7"),
            "vmovdqa ymm12, ymmword ptr [{sw}]",
            "vmovdqa ymm13, ymmword ptr [{sw} + 32]",
            "vmovdqa ymm14, ymmword ptr [{sw} + 64]",
            q4_widen_row!("0", "ymm0", "ymm1", "ymm2"),
            q4_widen_row!("1", "ymm3", "ymm4", "ymm5"),
            q4_widen_row!("2", "ymm6", "ymm7", "ymm8"),
            q4_widen_row!("3", "ymm9", "ymm10", "ymm11"),
            "add {x0}, 32",
            "add {x1}, 32",
            "add {x2}, 32",
            "add {x3}, 32",
            "add {w}, 768",
            "add {sw}, 96",
            "dec {chunks}",
            "jnz 2b",
            x0 = inout(reg) x => _,
            x1 = inout(reg) x.add(stride) => _,
            x2 = inout(reg) x.add(stride * 2) => _,
            x3 = inout(reg) x.add(stride * 3) => _,
            w = inout(reg) w => _,
            sw = inout(reg) sw => _,
            chunks = inout(reg) chunks => _,
            acc = in(reg) acc,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack)
        );
    }
}

macro_rules! q8_cell {
    ($window:literal, $v:literal, $scale:literal, $acc:literal) => {
        concat!(
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{w} + 192*",
            $window,
            " + ",
            $v,
            "]\n",
            "vpmaddubsw ymm12, ymm10, ymmword ptr [{w} + 192*",
            $window,
            " + 96 + ",
            $v,
            "]\n",
            "vpaddw ymm11, ymm11, ymm12\n",
            "vpmaddwd ymm11, ymm11, ",
            $scale,
            "\n",
            "vpaddd ",
            $acc,
            ", ",
            $acc,
            ", ymm11\n",
        )
    };
}

macro_rules! q8_row {
    ($window:literal, $x:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            "vpbroadcastd ymm9, dword ptr [{",
            $x,
            "} + 8*",
            $window,
            "]\n",
            "vpbroadcastd ymm10, dword ptr [{",
            $x,
            "} + 8*",
            $window,
            " + 4]\n",
            q8_cell!($window, "0", "ymm13", $a),
            q8_cell!($window, "32", "ymm14", $b),
            q8_cell!($window, "64", "ymm15", $c),
        )
    };
}

macro_rules! q8_window {
    ($window:literal) => {
        concat!(
            q8_row!($window, "x0", "ymm0", "ymm1", "ymm2"),
            q8_row!($window, "x1", "ymm3", "ymm4", "ymm5"),
            q8_row!($window, "x2", "ymm6", "ymm7", "ymm8"),
        )
    };
}

/// One block of up to 4 chunks for 3 rows and 24 outputs. Adds to `acc` (3 x 24 i32).
/// In assembly for the same reason: with intrinsics the loop is about an eighth slower.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_block_3x24(x: *const u8, stride: usize, w: *const i8, sw: *const i16, chunks: usize, acc: *mut i32) {
    // SAFETY: reads chunks * 32 bytes at each of the 3 rows of x, chunks * 768 at w (any boundary) and chunks * 96 at sw
    // (32-byte boundary), and updates 288 bytes at acc (same boundary). Registers and flags are declared, no stack.
    unsafe {
        asm!(
            "vmovdqa ymm0, ymmword ptr [{acc}]",
            "vmovdqa ymm1, ymmword ptr [{acc} + 32]",
            "vmovdqa ymm2, ymmword ptr [{acc} + 64]",
            "vmovdqa ymm3, ymmword ptr [{acc} + 96]",
            "vmovdqa ymm4, ymmword ptr [{acc} + 128]",
            "vmovdqa ymm5, ymmword ptr [{acc} + 160]",
            "vmovdqa ymm6, ymmword ptr [{acc} + 192]",
            "vmovdqa ymm7, ymmword ptr [{acc} + 224]",
            "vmovdqa ymm8, ymmword ptr [{acc} + 256]",
            "2:",
            "vmovdqa ymm13, ymmword ptr [{sw}]",
            "vmovdqa ymm14, ymmword ptr [{sw} + 32]",
            "vmovdqa ymm15, ymmword ptr [{sw} + 64]",
            q8_window!("0"),
            q8_window!("1"),
            q8_window!("2"),
            q8_window!("3"),
            "add {x0}, 32",
            "add {x1}, 32",
            "add {x2}, 32",
            "add {w}, 768",
            "add {sw}, 96",
            "dec {chunks}",
            "jnz 2b",
            "vmovdqa ymmword ptr [{acc}], ymm0",
            "vmovdqa ymmword ptr [{acc} + 32], ymm1",
            "vmovdqa ymmword ptr [{acc} + 64], ymm2",
            "vmovdqa ymmword ptr [{acc} + 96], ymm3",
            "vmovdqa ymmword ptr [{acc} + 128], ymm4",
            "vmovdqa ymmword ptr [{acc} + 160], ymm5",
            "vmovdqa ymmword ptr [{acc} + 192], ymm6",
            "vmovdqa ymmword ptr [{acc} + 224], ymm7",
            "vmovdqa ymmword ptr [{acc} + 256], ymm8",
            x0 = inout(reg) x => _,
            x1 = inout(reg) x.add(stride) => _,
            x2 = inout(reg) x.add(stride * 2) => _,
            w = inout(reg) w => _,
            sw = inout(reg) sw => _,
            chunks = inout(reg) chunks => _,
            acc = in(reg) acc,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack)
        );
    }
}

/// The same for the 1 to 3 rows that are left over. `WINDOW` = steps that may be added up in 16 bits: 8 for Q4, 2 for Q8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_rest<const R: usize, const WINDOW: usize>(
    x: *const u8,
    stride: usize,
    w: *const i8,
    sw: *const i16,
    chunks: usize,
    acc: *mut i32,
) {
    // SAFETY: the same ranges as the kernels above, for R rows.
    unsafe {
        let acc = acc.cast::<__m256i>();
        let mut sums: [[__m256i; 3]; R] =
            std::array::from_fn(|i| std::array::from_fn(|v| _mm256_load_si256(acc.add(i * 3 + v))));
        for g in 0..chunks {
            let (x, w, sw) = (
                x.add(g * CHUNK),
                w.add(g * CHUNK_BYTES),
                sw.add(g * NR * 2).cast::<__m256i>(),
            );
            for k in 0..8 / WINDOW {
                let mut pairs = [[_mm256_setzero_si256(); 3]; R];
                for step in k * WINDOW..(k + 1) * WINDOW {
                    for (i, pairs) in pairs.iter_mut().enumerate() {
                        let x = _mm256_set1_epi32(x.add(i * stride + step * 4).cast::<i32>().read_unaligned());
                        for (v, p) in pairs.iter_mut().enumerate() {
                            let w = _mm256_loadu_si256(w.add(step * 96 + v * 32).cast());
                            *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(x, w));
                        }
                    }
                }
                for (sums, pairs) in sums.iter_mut().zip(&pairs) {
                    for (v, p) in pairs.iter().enumerate() {
                        sums[v] = _mm256_add_epi32(sums[v], _mm256_madd_epi16(*p, _mm256_load_si256(sw.add(v))));
                    }
                }
            }
        }
        for (i, sums) in sums.iter().enumerate() {
            for (v, s) in sums.iter().enumerate() {
                _mm256_store_si256(acc.add(i * 3 + v), *s);
            }
        }
    }
}

/// Sums for up to 4 rows x 24 outputs, on a 32-byte boundary.
#[repr(align(64))]
struct Acc([i32; 4 * NR]);

/// Where the running f32 sums of one panel live: `t + i * stride` for row i.
#[derive(Clone, Copy)]
pub(super) struct Out {
    pub(super) t: *mut f32,
    pub(super) stride: usize,
}

impl Out {
    pub(super) fn row(self, i: usize) -> Out {
        Out {
            t: self.t.wrapping_add(i * self.stride),
            stride: self.stride,
        }
    }
}

/// `base` and bias of one panel (24 values each), applied together with the last store.
pub(super) type End = Option<(*const f32, *const f32)>;

/// The f32 sums of `R` rows: from the last call, or zero.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_sums<const R: usize>(out: Out, first: bool) -> [[__m256; 3]; R] {
    std::array::from_fn(|i| {
        std::array::from_fn(|v| {
            if first {
                _mm256_setzero_ps()
            } else {
                // SAFETY: the callers provide 24 values for each of R rows.
                unsafe { _mm256_loadu_ps(out.t.add(i * out.stride + v * 8)) }
            }
        })
    })
}

/// Stores them again, or y = t * base + bias at the end.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn store_sums<const R: usize>(t: &[[__m256; 3]; R], out: Out, end: End) {
    // SAFETY: the callers provide 24 values for each of R rows, and in `end`.
    unsafe {
        for (i, t) in t.iter().enumerate() {
            for (v, t) in t.iter().enumerate() {
                let y = match end {
                    Some((base, bias)) => {
                        _mm256_fmadd_ps(*t, _mm256_loadu_ps(base.add(v * 8)), _mm256_loadu_ps(bias.add(v * 8)))
                    }
                    None => *t,
                };
                _mm256_storeu_ps(out.t.add(i * out.stride + v * 8), y);
            }
        }
    }
}

/// Lines of weights to fetch ahead of time while something else is being multiplied.
pub(super) struct Ahead {
    next: *const u8,
    end: *const u8,
    lines: usize,
}

impl Ahead {
    /// Up to `bytes` bytes from `next` on, spread over `calls` calls of `fetch`.
    pub(super) fn new(next: *const u8, bytes: usize, data_end: *const u8, calls: usize) -> Ahead {
        let lines = bytes.div_ceil(64);
        Ahead {
            next,
            end: next.wrapping_add(lines * 64).min(data_end),
            lines: lines.div_ceil(calls.max(1)),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn fetch(&mut self) {
        for _ in 0..self.lines {
            if self.next >= self.end {
                return;
            }
            _mm_prefetch(self.next.cast(), _MM_HINT_T0);
            self.next = self.next.wrapping_add(64);
        }
    }
}

/// Blocks of inputs to handle before moving on to the next rows. Measured on an i5-8400 (32 KB first-level cache), not derived.
/// Fetching the next inputs early as well brought no gain that could be repeated.
fn blocks_at_once(format: Format, n: usize) -> usize {
    match format {
        // So few rows mostly wait for weights from memory: nothing is worth keeping in the cache.
        Format::Q4 if n <= 4 => MOST_BLOCKS,
        _ => 6,
    }
}

/// The quantized inputs: rows of whole chunks and one scale per block.
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub(super) q: *const u8,
    pub(super) stride: usize,
    pub(super) scales: *const f32,
    pub(super) blocks: usize,
    /// For the nibble kernel only: per chunk one i32 for each of `n` rows, see [`surplus_of`].
    pub(super) surplus: *const i32,
    pub(super) n: usize,
}

impl Inputs {
    /// From row `i` and block `b` on.
    fn at(self, i: usize, b: usize) -> Inputs {
        Inputs {
            q: self.q.wrapping_add(i * self.stride + b * X_BLOCK),
            scales: self.scales.wrapping_add(i * self.blocks + b),
            surplus: self.surplus.wrapping_add(b * CHUNKS_PER_BLOCK * self.n + i),
            ..self
        }
    }
}

/// `R` rows through all prepared blocks.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rows<const R: usize, const WINDOW: usize>(
    x: Inputs,
    p: &Prepared,
    chunks: usize,
    out: Out,
    first: bool,
    end: End,
    ahead: &mut Ahead,
) {
    // SAFETY: `matmul_q` hands over ranges that cover R rows and `chunks` chunks.
    unsafe {
        let mut acc = Acc([0; 4 * NR]);
        let mut t = load_sums::<R>(out, first);
        for b in 0..chunks.div_ceil(CHUNKS_PER_BLOCK) {
            let g = b * CHUNKS_PER_BLOCK;
            let here = (chunks - g).min(CHUNKS_PER_BLOCK);
            let sums = acc.0.as_mut_ptr();
            for v in 0..3 {
                let start = _mm256_loadu_si256(p.start.add(b * NR + v * 8).cast());
                for i in 0..R {
                    _mm256_store_si256(sums.add(i * NR + v * 8).cast(), start);
                }
            }
            let (q, w, sw) = (x.q.add(b * X_BLOCK), p.w.add(g * CHUNK_BYTES), p.sw.add(g * NR * 2));
            match (R, WINDOW) {
                (4, 8) => q4_block_4x24(q, x.stride, w, sw, here, sums),
                (3, 2) => q8_block_3x24(q, x.stride, w, sw, here, sums),
                _ => block_rest::<R, WINDOW>(q, x.stride, w, sw, here, sums),
            }
            for (i, t) in t.iter_mut().enumerate() {
                let scale = _mm256_broadcast_ss(&*x.scales.add(i * x.blocks + b));
                for (v, t) in t.iter_mut().enumerate() {
                    let sum = _mm256_cvtepi32_ps(_mm256_load_si256(sums.add(i * NR + v * 8).cast()));
                    *t = _mm256_fmadd_ps(sum, scale, *t);
                }
            }
            ahead.fetch();
        }
        store_sums(&t, out, end);
    }
}

macro_rules! nibble_cell {
    ($at:literal, $x:literal, $weights:literal, $pairs:literal) => {
        concat!(
            "vpbroadcastd ymm11, dword ptr [",
            $x,
            " + ",
            $at,
            "]\n",
            "vpmaddubsw ymm11, ",
            $weights,
            ", ymm11\n",
            "vpaddw ",
            $pairs,
            ", ",
            $pairs,
            ", ymm11\n",
        )
    };
}

macro_rules! nibble_half {
    ($at:literal, $weights:literal) => {
        concat!(
            nibble_cell!($at, "{x0}", $weights, "ymm0"),
            nibble_cell!($at, "{x0} + {s}", $weights, "ymm1"),
            nibble_cell!($at, "{x0} + 2*{s}", $weights, "ymm2"),
            nibble_cell!($at, "{x3}", $weights, "ymm3"),
            nibble_cell!($at, "{x3} + {s}", $weights, "ymm4"),
            nibble_cell!($at, "{x3} + 2*{s}", $weights, "ymm5"),
        )
    };
}

macro_rules! nibble_steps {
    ($w:literal, $even:literal, $odd:literal) => {
        concat!(
            "vmovdqu ymm12, ymmword ptr [{w} + ",
            $w,
            "]\n",
            "vpsrlw ymm14, ymm12, 4\n",
            "vpand ymm12, ymm12, ymm15\n",
            "vpand ymm14, ymm14, ymm15\n",
            nibble_half!($even, "ymm12"),
            nibble_half!($odd, "ymm14"),
        )
    };
}

macro_rules! nibble_widen {
    ($pairs:literal, $sum:literal) => {
        concat!(
            "vpmaddwd ",
            $pairs,
            ", ",
            $pairs,
            ", ymm13\n",
            "vpaddd ",
            $pairs,
            ", ",
            $pairs,
            ", ymmword ptr [{acc} + ",
            $sum,
            "]\n",
            "vmovdqa ymmword ptr [{acc} + ",
            $sum,
            "], ",
            $pairs,
            "\n",
        )
    };
}

/// One block of up to 4 chunks for 6 rows and 8 outputs, straight from the nibbles. Adds to `acc` (6 x 8 i32).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn nibble_block_6x8(x: Inputs, w: *const u8, scales: __m256i, chunks: usize, acc: *mut __m256i) {
    // SAFETY: reads chunks * 32 bytes at each of 6 rows of x, 32 bytes at w + 96 * k for k below chunks * 4, and 6 values at
    // surplus + n * g for each chunk g; updates 192 bytes at acc on a 32-byte boundary. Registers and flags are declared,
    // the stack is not used.
    unsafe {
        asm!(
            "vpcmpeqw ymm15, ymm15, ymm15",
            "vpsrlw ymm15, ymm15, 12",
            "vpackuswb ymm15, ymm15, ymm15",
            "2:",
            "vpbroadcastd ymm0, dword ptr [{sp}]",
            "vpbroadcastd ymm1, dword ptr [{sp} + 4]",
            "vpbroadcastd ymm2, dword ptr [{sp} + 8]",
            "vpbroadcastd ymm3, dword ptr [{sp} + 12]",
            "vpbroadcastd ymm4, dword ptr [{sp} + 16]",
            "vpbroadcastd ymm5, dword ptr [{sp} + 20]",
            nibble_steps!("0", "0", "4"),
            nibble_steps!("96", "8", "12"),
            nibble_steps!("192", "16", "20"),
            nibble_steps!("288", "24", "28"),
            nibble_widen!("ymm0", "0"),
            nibble_widen!("ymm1", "32"),
            nibble_widen!("ymm2", "64"),
            nibble_widen!("ymm3", "96"),
            nibble_widen!("ymm4", "128"),
            nibble_widen!("ymm5", "160"),
            "add {x0}, 32",
            "add {x3}, 32",
            "add {w}, 384",
            "lea {sp}, [{sp} + 4*{n}]",
            "dec {chunks}",
            "jnz 2b",
            x0 = inout(reg) x.q => _,
            x3 = inout(reg) x.q.add(3 * x.stride) => _,
            s = in(reg) x.stride,
            w = inout(reg) w => _,
            sp = inout(reg) x.surplus => _,
            n = in(reg) x.n,
            chunks = inout(reg) chunks => _,
            acc = in(reg) acc,
            in("ymm13") scales,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm11") _, out("ymm12") _, out("ymm14") _, out("ymm15") _,
            options(nostack)
        );
    }
}

/// The same for `R` rows with intrinsics.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn nibble_block<const R: usize>(x: Inputs, w: *const u8, scales: __m256i, chunks: usize) -> [__m256i; R] {
    // SAFETY: the same ranges as above, for R rows.
    unsafe {
        let low = _mm256_set1_epi8(0x0f);
        let mut sums = [_mm256_setzero_si256(); R];
        for g in 0..chunks {
            let mut pairs: [__m256i; R] = std::array::from_fn(|i| _mm256_set1_epi32(*x.surplus.add(g * x.n + i)));
            for k in 0..4 {
                let both = _mm256_loadu_si256(w.add(g * CHUNK_BYTES / 2 + k * 96).cast());
                let even = _mm256_and_si256(both, low);
                let odd = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                for (i, p) in pairs.iter_mut().enumerate() {
                    let x = x.q.add(i * x.stride + g * CHUNK + k * 8).cast::<i32>();
                    let x0 = _mm256_set1_epi32(x.read_unaligned());
                    let x1 = _mm256_set1_epi32(x.add(1).read_unaligned());
                    *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(even, x0));
                    *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(odd, x1));
                }
            }
            for (sum, p) in sums.iter_mut().zip(pairs) {
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(p, scales));
            }
        }
        sums
    }
}

// The nibble kernels take one scale per block and output.
const _: () = assert!(w_group(Format::Q4) == X_BLOCK);

/// `R` rows through some chunks of one panel, straight from the nibbles.
///
/// The weights are the unsigned operand (`w + 8`) and the inputs the signed one. One vector of 8 outputs at a time, so that all
/// sums stay in registers and every row shares the work of splitting the nibbles.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn nibble_rows<const R: usize>(
    x: Inputs,
    w: *const u8,
    sw: *const i16,
    chunks: usize,
    out: Out,
    first: bool,
    end: End,
    ahead: &mut Ahead,
) {
    // SAFETY: `matmul_q` hands over ranges that cover R rows and `chunks` chunks.
    unsafe {
        let mut t = load_sums::<R>(out, first);
        for b in 0..chunks.div_ceil(CHUNKS_PER_BLOCK) {
            let g = b * CHUNKS_PER_BLOCK;
            let here = (chunks - g).min(CHUNKS_PER_BLOCK);
            let x = x.at(0, b);
            for v in 0..3 {
                let w = w.add(g * CHUNK_BYTES / 2 + v * 32);
                let scales = pair_scales(sw.add(b * NR + v * 8));
                let sums: [__m256i; R] = if R == 6 {
                    let mut sums = [_mm256_setzero_si256(); R];
                    nibble_block_6x8(x, w, scales, here, sums.as_mut_ptr());
                    sums
                } else {
                    nibble_block::<R>(x, w, scales, here)
                };
                for (i, t) in t.iter_mut().enumerate() {
                    let scale = _mm256_broadcast_ss(&*x.scales.add(i * x.blocks));
                    t[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i]), scale, t[v]);
                }
                ahead.fetch();
            }
        }
        store_sums(&t, out, end);
    }
}

/// -8 times the sums of one chunk of inputs over positions {0,1} and {2,3} of its 8 steps, as two i16: what weights that are
/// 8 too large add too much.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn surplus_of(q: *const i8) -> i32 {
    // SAFETY: the caller guarantees a whole chunk.
    let v = _mm256_maddubs_epi16(_mm256_set1_epi8(1), unsafe { _mm256_loadu_si256(q.cast()) });
    let v = _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b00_00_00_01));
    _mm_cvtsi128_si32(_mm_sub_epi16(_mm_setzero_si128(), _mm_slli_epi16(v, 3)))
}

/// How many of `left` rows to take next. The nibble kernel splits 5, 7 and 8 so that no row is left alone. The other two are
/// so much faster with all their rows that a single row at the end costs less than two smaller calls.
fn next_rows(left: usize, most: usize) -> usize {
    match (most, left) {
        (6, 7 | 8) => 4,
        (6, 5) => 3,
        _ => left.min(most),
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_q(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    let nibbles = w.format() == Format::Q4;
    if nibbles && n >= UNPACK_FROM {
        // SAFETY: the same promises.
        return unsafe { avx2_blocks::matmul(w, x, n, bias, y, s) };
    }
    let (outputs, cols) = (w.rows(), w.cols());
    let l = panel_layout(cols, w.format());
    let stride = l.chunks * CHUNK;
    let data = w.as_bytes();
    let data_end = data.as_ptr_range().end;
    let packed_bytes = if nibbles { CHUNK_BYTES / 2 } else { CHUNK_BYTES };
    let kc = blocks_at_once(w.format(), n) * CHUNKS_PER_BLOCK;
    let most_rows = if nibbles { NIBBLE_ROWS } else { 3 };
    // SAFETY: every buffer is reserved for the largest index used; panels lie inside `data` by `byte_len`; y holds
    // n x outputs values, and a panel that sticks out over the last output goes through `s.acc` instead.
    unsafe {
        let q = s.x.reserve(n * stride);
        let scales = s.xs.reserve(n * (l.blocks + l.chunks) * 4).cast::<f32>();
        let surplus = scales.add(n * l.blocks).cast::<i32>();
        for i in 0..n {
            let q = q.add(i * stride);
            quantize_row(&x[i * cols..][..cols], q.cast(), scales.add(i * l.blocks));
            let flip = _mm256_set1_epi8(-128);
            for g in 0..l.chunks {
                let p = q.add(g * CHUNK).cast::<__m256i>();
                if nibbles {
                    *surplus.add(g * n + i) = surplus_of(p.cast());
                } else {
                    _mm256_store_si256(p, _mm256_xor_si256(_mm256_load_si256(p), flip));
                }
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
        // Paired scales of the blocks in use.
        let paired = s.panel.reserve(kc * NR * 4).cast::<i16>();
        let spare = s.acc.reserve(n * NR * 4).cast::<f32>();

        for p in 0..outputs.div_ceil(NR) {
            let panel = data.as_ptr().add(p * l.size);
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
            let mut g0 = 0;
            while g0 < l.chunks {
                let chunks = (l.chunks - g0).min(kc);
                let b0 = g0 / CHUNKS_PER_BLOCK;
                let packed = panel.add(l.weights + g0 * packed_bytes);
                let ready = Prepared {
                    w: packed.cast(),
                    sw: paired,
                    start: panel.add(l.start_values).cast::<i32>().wrapping_add(b0 * NR),
                };
                if !nibbles {
                    pair_all(panel, g0, chunks, paired.cast());
                }
                // While these weights are in use, fetch the ones that come next, spread evenly over the work.
                let calls = n.div_ceil(most_rows) * chunks.div_ceil(CHUNKS_PER_BLOCK) * if nibbles { 3 } else { 1 };
                let next = packed.wrapping_add(chunks * packed_bytes);
                let mut ahead = Ahead::new(next, kc.min(l.chunks) * packed_bytes + l.weights, data_end, calls);
                let end = (g0 + chunks == l.chunks).then_some(end);
                let (first, a) = (g0 == 0, &mut ahead);
                let mut i = 0;
                while i < n {
                    let (x, out) = (x.at(i, b0), t.row(i));
                    let r = next_rows(n - i, most_rows);
                    if nibbles {
                        let sw = panel.cast::<i16>().add(b0 * NR);
                        match r {
                            1 => nibble_rows::<1>(x, packed, sw, chunks, out, first, end, a),
                            2 => nibble_rows::<2>(x, packed, sw, chunks, out, first, end, a),
                            3 => nibble_rows::<3>(x, packed, sw, chunks, out, first, end, a),
                            4 => nibble_rows::<4>(x, packed, sw, chunks, out, first, end, a),
                            _ => nibble_rows::<6>(x, packed, sw, chunks, out, first, end, a),
                        }
                    } else {
                        match r {
                            1 => rows::<1, 2>(x, &ready, chunks, out, first, end, a),
                            2 => rows::<2, 2>(x, &ready, chunks, out, first, end, a),
                            _ => rows::<3, 2>(x, &ready, chunks, out, first, end, a),
                        }
                    }
                    i += r;
                }
                g0 += chunks;
            }
            if outs < NR {
                for i in 0..n {
                    std::ptr::copy_nonoverlapping(spare.add(i * NR), y.row(i).t, outs);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// f32 products
// ---------------------------------------------------------------------------------------------------------------------------

macro_rules! f32_cell {
    ($x:literal, $at:literal, $a:literal, $b:literal) => {
        concat!(
            concat!("vbroadcastss ymm14, dword ptr [", $x, " + ", $at, "]\n"),
            concat!("vfmadd231ps ", $a, ", ymm14, ymm12\n"),
            concat!("vfmadd231ps ", $b, ", ymm14, ymm13\n"),
        )
    };
}

macro_rules! f32_step {
    ($at:literal, $w:literal) => {
        concat!(
            concat!("vmovups ymm12, ymmword ptr [{w} + ", $w, "]\n"),
            concat!("vmovups ymm13, ymmword ptr [{w} + ", $w, " + 32]\n"),
            f32_cell!("{x0}", $at, "ymm0", "ymm1"),
            f32_cell!("{x0} + {s}", $at, "ymm2", "ymm3"),
            f32_cell!("{x0} + 2*{s}", $at, "ymm4", "ymm5"),
            f32_cell!("{x3}", $at, "ymm6", "ymm7"),
            f32_cell!("{x3} + {s}", $at, "ymm8", "ymm9"),
            f32_cell!("{x3} + 2*{s}", $at, "ymm10", "ymm11"),
        )
    };
}

/// t += a * w for 6 rows and 16 outputs over 2 * `pairs` inputs, at least one pair.
///
/// In assembly because the compiler walks from row to row with additions. Those 6 operations per input make 29, more than the CPU
/// takes in while it multiplies. Here it is 22, and the two multipliers are the limit.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_pairs_6(a: *const f32, a_stride: usize, w: *const f32, pairs: usize, t: &mut [[__m256; 2]; 6]) {
    debug_assert!(pairs > 0);
    let [[t0, t1], [t2, t3], [t4, t5], [t6, t7], [t8, t9], [t10, t11]] = t;
    // SAFETY: reads 2 * pairs values at each of 6 rows of a, and 32 * pairs at w. Registers and flags are declared, the stack is
    // not used.
    unsafe {
        asm!(
            "2:",
            f32_step!("0", "0"),
            f32_step!("4", "64"),
            "add {x0}, 8",
            "add {x3}, 8",
            "add {w}, 128",
            "dec {pairs}",
            "jnz 2b",
            x0 = inout(reg) a => _,
            x3 = inout(reg) a.wrapping_add(3 * a_stride) => _,
            s = in(reg) a_stride * 4,
            w = inout(reg) w => _,
            pairs = inout(reg) pairs => _,
            inout("ymm0") *t0, inout("ymm1") *t1, inout("ymm2") *t2, inout("ymm3") *t3,
            inout("ymm4") *t4, inout("ymm5") *t5, inout("ymm6") *t6, inout("ymm7") *t7,
            inout("ymm8") *t8, inout("ymm9") *t9, inout("ymm10") *t10, inout("ymm11") *t11,
            out("ymm12") _, out("ymm13") _, out("ymm14") _,
            options(nostack, readonly)
        );
    }
}

/// The same for `R` rows and `k` inputs, in assembly where it can be.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_steps<const R: usize>(a: *const f32, a_stride: usize, w: *const f32, k: usize, t: &mut [[__m256; 2]; R]) {
    let mut done = 0;
    // SAFETY: the callers provide k inputs for each row and k x 16 weights.
    unsafe {
        if let (Ok(t), 2..) = (<&mut [[__m256; 2]; 6]>::try_from(t.as_mut_slice()), k) {
            f32_pairs_6(a, a_stride, w, k / 2, t);
            done = k / 2 * 2;
        }
        for j in done..k {
            let w0 = _mm256_loadu_ps(w.add(j * NR_F));
            let w1 = _mm256_loadu_ps(w.add(j * NR_F + 8));
            for (i, t) in t.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*a.add(i * a_stride + j));
                t[0] = _mm256_fmadd_ps(x, w0, t[0]);
                t[1] = _mm256_fmadd_ps(x, w1, t[1]);
            }
        }
    }
}

/// c += a * w for `R` rows and 16 outputs over `k` inputs; `first` starts from zero. `bias` is added at the very end.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_rows<const R: usize>(
    a: *const f32,
    a_stride: usize,
    w: *const f32,
    k: usize,
    c: Out,
    first: bool,
    bias: Option<&[f32; NR_F]>,
) {
    // SAFETY: the callers provide k inputs for each row, k x 16 weights, and 16 values per row of c.
    unsafe {
        let mut t = [[_mm256_setzero_ps(); 2]; R];
        if !first {
            for (i, t) in t.iter_mut().enumerate() {
                *t = [
                    _mm256_loadu_ps(c.t.add(i * c.stride)),
                    _mm256_loadu_ps(c.t.add(i * c.stride + 8)),
                ];
            }
        }
        f32_steps(a, a_stride, w, k, &mut t);
        if let Some(bias) = bias {
            let bias = [_mm256_loadu_ps(bias.as_ptr()), _mm256_loadu_ps(bias.as_ptr().add(8))];
            for t in t.iter_mut() {
                *t = [_mm256_add_ps(t[0], bias[0]), _mm256_add_ps(t[1], bias[1])];
            }
        }
        for (i, t) in t.iter().enumerate() {
            _mm256_storeu_ps(c.t.add(i * c.stride), t[0]);
            _mm256_storeu_ps(c.t.add(i * c.stride + 8), t[1]);
        }
    }
}

/// All `m` rows for one panel of 16 outputs.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_panel(
    m: usize,
    a: *const f32,
    a_stride: usize,
    w: *const f32,
    k: usize,
    c: Out,
    first: bool,
    bias: Option<&[f32; NR_F]>,
) {
    let mut i = 0;
    while i < m {
        // SAFETY: rows i.. up to m exist in a and c.
        unsafe {
            let (a, c) = (
                a.add(i * a_stride),
                Out {
                    t: c.t.add(i * c.stride),
                    stride: c.stride,
                },
            );
            i += match m - i {
                1 => (f32_rows::<1>(a, a_stride, w, k, c, first, bias), 1).1,
                2 => (f32_rows::<2>(a, a_stride, w, k, c, first, bias), 2).1,
                3 => (f32_rows::<3>(a, a_stride, w, k, c, first, bias), 3).1,
                4 => (f32_rows::<4>(a, a_stride, w, k, c, first, bias), 4).1,
                5 => (f32_rows::<5>(a, a_stride, w, k, c, first, bias), 5).1,
                7 | 8 => (f32_rows::<4>(a, a_stride, w, k, c, first, bias), 4).1,
                _ => (f32_rows::<6>(a, a_stride, w, k, c, first, bias), 6).1,
            };
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_f32(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    let (outputs, cols) = (w.rows(), w.cols());
    let data = w.as_bytes().as_ptr().cast::<f32>();
    let part = s.acc.reserve(n * NR_F * 4).cast::<f32>();
    // SAFETY: the panels lie inside the packed bytes; the last, incomplete one writes to `part`, the others to y.
    unsafe {
        for p in 0..outputs.div_ceil(NR_F) {
            let outs = (outputs - p * NR_F).min(NR_F);
            let to = Out {
                t: y.as_mut_ptr().add(p * NR_F),
                stride: outputs,
            };
            let c = if outs == NR_F {
                to
            } else {
                Out { t: part, stride: NR_F }
            };
            let panel = data.add(p * NR_F * cols);
            let mut b = [0.0f32; NR_F];
            if let Some(bias) = bias {
                b[..outs].copy_from_slice(&bias[p * NR_F..][..outs]);
            }
            let mut j = 0;
            loop {
                let k = (cols - j).min(KC_F);
                let end = (j + k == cols).then_some(&b);
                f32_panel(n, x.as_ptr().add(j), cols, panel.add(j * NR_F), k, c, j == 0, end);
                j += k;
                if j >= cols {
                    break;
                }
            }
            if outs < NR_F {
                for i in 0..n {
                    std::ptr::copy_nonoverlapping(c.t.add(i * c.stride), to.t.add(i * to.stride), outs);
                }
            }
        }
    }
}

/// c = a * B for one row a of k values, without packing B.
#[target_feature(enable = "avx2,fma")]
unsafe fn row_times(k: usize, a: *const f32, b: &[f32], b_stride: usize, c: &mut [f32]) {
    let n = c.len();
    let mut j = 0;
    // SAFETY: a holds k values and b k rows of n values; j + 8 * V stays within n, or the mask cuts the rest off.
    unsafe {
        while j < n {
            let (b, c) = (b.as_ptr().wrapping_add(j), c.as_mut_ptr().add(j));
            j += match n - j {
                64.. => (columns::<8>(k, a, b, b_stride, c), 64).1,
                32.. => (columns::<4>(k, a, b, b_stride, c), 32).1,
                8.. => (columns::<1>(k, a, b, b_stride, c), 8).1,
                rest => {
                    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                    let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(rest as i32), lanes);
                    let mut t = _mm256_setzero_ps();
                    for l in 0..k {
                        let x = _mm256_broadcast_ss(&*a.add(l));
                        t = _mm256_fmadd_ps(x, _mm256_maskload_ps(b.add(l * b_stride), mask), t);
                    }
                    _mm256_maskstore_ps(c, mask, t);
                    rest
                }
            };
        }
    }
}

/// The same for `V` vectors of columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn columns<const V: usize>(k: usize, a: *const f32, b: *const f32, b_stride: usize, c: *mut f32) {
    // SAFETY: see `row_times`.
    unsafe {
        let mut t = [_mm256_setzero_ps(); V];
        for l in 0..k {
            let x = _mm256_broadcast_ss(&*a.add(l));
            for (v, t) in t.iter_mut().enumerate() {
                *t = _mm256_fmadd_ps(x, _mm256_loadu_ps(b.add(l * b_stride + v * 8)), *t);
            }
        }
        for (v, t) in t.iter().enumerate() {
            _mm256_storeu_ps(c.add(v * 8), *t);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    c_stride: usize,
    s: &mut Scratch,
) {
    if m <= GEMM_DIRECT_ROWS {
        for i in 0..m {
            // SAFETY: `Backend::gemm_f32` checked that row i of a and c exists, and all of b.
            unsafe {
                row_times(
                    k,
                    a.as_ptr().wrapping_add(i * a_stride),
                    b,
                    b_stride,
                    &mut c[i * c_stride..][..n],
                )
            };
        }
        return;
    }
    // SAFETY: `Backend::gemm_f32` checked that a, b and c hold these shapes; the packed panel holds KC_F x 16 values and the
    // spare columns m x 16.
    unsafe {
        let packed = s.panel.reserve(KC_F * NR_F * 4).cast::<f32>();
        let spare = s.acc.reserve(m * NR_F * 4).cast::<f32>();
        for j0 in (0..n).step_by(NR_F) {
            let width = (n - j0).min(NR_F);
            let to = Out {
                t: c.as_mut_ptr().add(j0),
                stride: c_stride,
            };
            let out = if width == NR_F {
                to
            } else {
                Out { t: spare, stride: NR_F }
            };
            let mut l0 = 0;
            loop {
                let depth = (k - l0).min(KC_F);
                for l in 0..depth {
                    let from = b.as_ptr().add((l0 + l) * b_stride + j0);
                    let to = packed.add(l * NR_F);
                    if width == NR_F {
                        _mm256_store_ps(to, _mm256_loadu_ps(from));
                        _mm256_store_ps(to.add(8), _mm256_loadu_ps(from.add(8)));
                    } else {
                        std::ptr::write_bytes(to, 0, NR_F);
                        std::ptr::copy_nonoverlapping(from, to, width);
                    }
                }
                f32_panel(
                    m,
                    a.as_ptr().wrapping_add(l0),
                    a_stride,
                    packed,
                    depth,
                    out,
                    l0 == 0,
                    None,
                );
                l0 += depth;
                if l0 >= k {
                    break;
                }
            }
            if width < NR_F {
                for i in 0..m {
                    std::ptr::copy_nonoverlapping(spare.add(i * NR_F), to.t.add(i * c_stride), width);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Attention with prepared keys and values
// ---------------------------------------------------------------------------------------------------------------------------
//
// Prepared keys: panels of 16 frames, each `head` x 16, the last one filled up with zeros. Prepared values: panels of 16
// outputs, each t x 16, the last one filled up too. So both products run through `f32_rows` without packing anything, and one
// row alone takes four panels at once, which keeps eight sums in flight.
//
// Softmax weights below 2^-30 of the largest count as zero. That changes a result by less than f32 rounds anyway, it keeps
// the tiniest numbers (slow on Intel) out of the products, and one row alone can skip those frames without reading them.

/// Rows of queries that share one buffer of scores: a multiple of both kernel heights.
const ATTENTION_ROWS: usize = 24;

fn attention_len(t: usize, head: usize) -> usize {
    t.next_multiple_of(NR_F) * head + t * head.next_multiple_of(NR_F)
}

/// Turns 8 x 8 values: `to[j * to_stride + i] = from[i * from_stride + j]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn turn_8x8(from: *const f32, from_stride: usize, to: *mut f32, to_stride: usize) {
    // SAFETY: the caller provides 8 rows of 8 values on both sides.
    unsafe {
        let r: [__m256; 8] = std::array::from_fn(|i| _mm256_loadu_ps(from.add(i * from_stride)));
        let pairs: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
            if i % 2 == 0 {
                _mm256_unpacklo_ps(a, b)
            } else {
                _mm256_unpackhi_ps(a, b)
            }
        });
        // Fours of rows 0-3 and 4-7: columns 0 and 4, 1 and 5, 2 and 6, 3 and 7.
        let fours: [__m256; 8] = std::array::from_fn(|i| {
            let (half, column) = (i / 4 * 4, i % 4);
            let (a, b) = (pairs[half + column / 2], pairs[half + 2 + column / 2]);
            if column % 2 == 0 {
                _mm256_shuffle_ps::<0b01_00_01_00>(a, b)
            } else {
                _mm256_shuffle_ps::<0b11_10_11_10>(a, b)
            }
        });
        for column in 0..4 {
            let (a, b) = (fours[column], fours[4 + column]);
            _mm256_storeu_ps(to.add(column * to_stride), _mm256_permute2f128_ps::<0x20>(a, b));
            _mm256_storeu_ps(to.add((column + 4) * to_stride), _mm256_permute2f128_ps::<0x31>(a, b));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_pack(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    const { assert!(PACK_FRAMES.is_multiple_of(NR_F), "a part has whole panels") };
    let (keys, values) = packed.split_at_mut(t.next_multiple_of(NR_F) * head);
    // Frames are counted from the start of the part, as k and v are.
    let n = part.len();
    let panels = keys
        .chunks_exact_mut((NR_F * head).max(1))
        .skip(part.start / NR_F)
        .take(n.div_ceil(NR_F));
    for (p, panel) in panels.enumerate() {
        for half in 0..2 {
            let first = p * NR_F + half * 8;
            let whole = if first + 8 <= n { head / 8 * 8 } else { 0 };
            for d in (0..whole).step_by(8) {
                let (from, to) = (&k[first * k_stride + d..], &mut panel[d * NR_F + half * 8..]);
                // SAFETY: frames first to first + 7 exist, with 8 more values each, and so do 8 rows of the panel.
                unsafe { turn_8x8(from.as_ptr(), k_stride, to.as_mut_ptr(), NR_F) };
            }
            for d in whole..head {
                for j in 0..8 {
                    let frame = first + j;
                    panel[d * NR_F + half * 8 + j] = if frame < n { k[frame * k_stride + d] } else { 0.0 };
                }
            }
        }
    }
    for (p, panel) in values.chunks_exact_mut((NR_F * t).max(1)).enumerate() {
        let from = p * NR_F;
        let width = head.saturating_sub(from).min(NR_F);
        for (i, to) in panel.as_chunks_mut::<NR_F>().0[part.clone()].iter_mut().enumerate() {
            to[..width].copy_from_slice(&v[i * v_stride + from..][..width]);
            to[width..].fill(0.0);
        }
    }
}

/// c = a * W for one row a of k values and `P` panels of 16 outputs, `panel` values apart. `used` lists the inputs that are
/// not zero, if somebody has looked.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn one_row<const P: usize>(
    a: *const f32,
    w: *const f32,
    panel: usize,
    k: usize,
    used: Option<&[u32]>,
    c: *mut f32,
) {
    // SAFETY: the caller provides k inputs, P panels of k x 16 values, 16 * P outputs, and indices below k.
    unsafe {
        let mut t = [[_mm256_setzero_ps(); 2]; P];
        let mut step = |j: usize| {
            let x = _mm256_broadcast_ss(&*a.add(j));
            for (p, t) in t.iter_mut().enumerate() {
                let w = w.add(p * panel + j * NR_F);
                t[0] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w), t[0]);
                t[1] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w.add(8)), t[1]);
            }
        };
        // Plain loops: code with AVX2 does not always get inlined through an iterator without it.
        if let Some(used) = used {
            for j in used {
                step(*j as usize);
            }
        } else {
            for j in 0..k {
                step(j);
            }
        }
        for (p, t) in t.iter().enumerate() {
            _mm256_storeu_ps(c.add(p * NR_F), t[0]);
            _mm256_storeu_ps(c.add(p * NR_F + 8), t[1]);
        }
    }
}

/// `m` rows a through all panels: c = a * W, with c in rows of whole panels.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn through_panels(
    m: usize,
    a: *const f32,
    a_stride: usize,
    w: *const f32,
    k: usize,
    panels: usize,
    used: Option<&[u32]>,
    c: Out,
) {
    let size = k * NR_F;
    // SAFETY: the caller provides m rows of k inputs, all panels, and m rows of 16 * panels outputs.
    unsafe {
        if m == 1 {
            let mut p = 0;
            while p < panels {
                let (w, c) = (w.add(p * size), c.t.add(p * NR_F));
                p += match panels - p {
                    4.. => (one_row::<4>(a, w, size, k, used, c), 4).1,
                    2.. => (one_row::<2>(a, w, size, k, used, c), 2).1,
                    _ => (one_row::<1>(a, w, size, k, used, c), 1).1,
                };
            }
            return;
        }
        for p in 0..panels {
            let c = Out {
                t: c.t.add(p * NR_F),
                stride: c.stride,
            };
            for j in (0..k).step_by(KC_F) {
                let w = w.add(p * size + j * NR_F);
                f32_panel(m, a.add(j), a_stride, w, (k - j).min(KC_F), c, j == 0, None);
            }
        }
    }
}

/// Softmax of one row, with weights below 2^-30 of the largest set to zero.
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_weights(row: &mut [f32]) {
    let top = _mm256_set1_ps(largest(row));
    let least = _mm256_set1_ps(-20.79);
    let mut sum = _mm256_setzero_ps();
    let p = row.as_mut_ptr();
    // SAFETY: map8 stays inside the row. Its padding is -infinity, so it adds nothing to the sum.
    unsafe {
        map8!(row.len(), p, p, p, f32::NEG_INFINITY, |x, _| {
            let below = _mm256_sub_ps(x, top);
            let e = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(below, least), exp8(below));
            sum = _mm256_add_ps(sum, e);
            e
        });
        let scale = _mm256_set1_ps(1.0 / sum8(sum));
        map8!(row.len(), p, p, p, 0.0f32, |x, _| _mm256_mul_ps(x, scale));
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    seen: Option<&mut [f32]>,
    s: &mut Scratch,
) {
    let (frames, outputs) = (t.next_multiple_of(NR_F), head.next_multiple_of(NR_F));
    let (keys, values) = packed.split_at(frames * head);
    let (keys, values) = (keys.as_ptr(), values.as_ptr());
    // SAFETY: `Backend::attention` checked packed, q and seen.
    unsafe {
        attend(
            t,
            head,
            q,
            q_stride,
            n,
            seen,
            s,
            |m, a, stride, to| through_panels(m, a, stride, keys, head, frames / NR_F, None, to),
            |m, a, stride, used, to| through_panels(m, a, stride, values, t, outputs / NR_F, used, to),
        );
    }
}

/// Attention without the two products. `score` takes rows, where they are and how far apart, through the keys, `sum` takes the
/// softmax weights through the values, with a list of those that are not zero if there is just one row. Both write whole panels.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend(
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    mut seen: Option<&mut [f32]>,
    s: &mut Scratch,
    score: impl Fn(usize, *const f32, usize, Out),
    sum: impl Fn(usize, *const f32, usize, Option<&[u32]>, Out),
) {
    if t == 0 || head == 0 {
        (0..n).for_each(|r| q[r * q_stride..][..head].fill(0.0));
        return;
    }
    let (frames, outputs) = (t.next_multiple_of(NR_F), head.next_multiple_of(NR_F));
    let rows = ATTENTION_ROWS.min(n);
    // SAFETY: the caller checked q and seen. The scores hold `rows` x frames values, `wide` rows x outputs
    // and `used` t indices. Products write whole panels: straight to q where the head is whole panels, else to `wide`.
    unsafe {
        let scores = s.acc.reserve(rows * frames * 4).cast::<f32>();
        let wide = s.panel.reserve(rows * outputs * 4).cast::<f32>();
        let used = s.xs.reserve(t * 4).cast::<u32>();
        for first in (0..n).step_by(ATTENTION_ROWS) {
            let m = ATTENTION_ROWS.min(n - first);
            let q = q.as_mut_ptr().add(first * q_stride);
            let to = Out {
                t: scores,
                stride: frames,
            };
            score(m, q, q_stride, to);
            for r in 0..m {
                attention_weights(std::slice::from_raw_parts_mut(scores.add(r * frames), t));
            }
            let last = std::slice::from_raw_parts(scores.add((m - 1) * frames), t);
            if let Some(seen) = &mut seen {
                let (to, from) = last_rows(seen.len(), m * t, (n - first - m) * t);
                for (r, seen) in (from.start / t..m).zip(seen[to].chunks_exact_mut(t)) {
                    add_scaled(seen, std::slice::from_raw_parts(scores.add(r * frames), t), 1.0);
                }
            }
            let mut count = 0;
            if m == 1 {
                for (i, w) in last.iter().enumerate() {
                    used.add(count).write(i as u32);
                    count += (*w != 0.0) as usize;
                }
            }
            let list = (m == 1).then(|| std::slice::from_raw_parts(used, count));
            let to = if outputs == head {
                Out { t: q, stride: q_stride }
            } else {
                Out {
                    t: wide,
                    stride: outputs,
                }
            };
            sum(m, scores, frames, list, to);
            if outputs != head {
                for r in 0..m {
                    std::ptr::copy_nonoverlapping(wide.add(r * outputs), q.add(r * q_stride), head);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Depthwise conv
// ---------------------------------------------------------------------------------------------------------------------------

/// y[c] = bias[c] + sum over i of rows[i][c] * kernel[(from + i) * channels + c]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_rows(rows: &[*const f32], from: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    let channels = y.len();
    let mut c = 0;
    // SAFETY: every row holds `channels` values and the kernel 9 x channels; c stays below channels.
    unsafe {
        while c + 32 <= channels {
            let mut s: [__m256; 4] = std::array::from_fn(|v| _mm256_loadu_ps(bias.as_ptr().add(c + v * 8)));
            for (i, row) in rows.iter().enumerate() {
                let k = kernel.as_ptr().add((from + i) * channels + c);
                for (v, s) in s.iter_mut().enumerate() {
                    *s = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c + v * 8)), _mm256_loadu_ps(k.add(v * 8)), *s);
                }
            }
            for (v, s) in s.iter().enumerate() {
                _mm256_storeu_ps(y.as_mut_ptr().add(c + v * 8), *s);
            }
            c += 32;
        }
        while c < channels {
            let mut s = bias[c];
            for (i, row) in rows.iter().enumerate() {
                s = (*row.add(c)).mul_add(kernel[(from + i) * channels + c], s);
            }
            y[c] = s;
            c += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn depthwise(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    if channels == 0 {
        return;
    }
    for (i, y) in y.chunks_exact_mut(channels).enumerate() {
        // Output i sees inputs i - 4 to i + 4; those outside count as zero.
        let first = i.saturating_sub(4);
        let last = (i + 5).min(t);
        let mut rows = [std::ptr::null(); 9];
        for (r, j) in rows.iter_mut().zip(first..last) {
            *r = x[j * channels..].as_ptr();
        }
        // SAFETY: the rows used are whole frames of x.
        unsafe { sum_rows(&rows[..last - first], first + 4 - i, kernel, bias, y) };
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sum(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    // SAFETY: `Backend::weighted_sum_9` checked that all rows are as long as y.
    unsafe { sum_rows(&rows.map(|r| r.as_ptr()), 0, kernel, bias, y) };
}

// ---------------------------------------------------------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------------------------------------------------------

/// e^x within 4 ulp, for x between -87.33 and 88.37. Beyond that it stays at the value of the nearer end.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp8(x: __m256) -> __m256 {
    let c = |v: f32| _mm256_set1_ps(v);
    let x = _mm256_max_ps(_mm256_min_ps(x, c(88.37)), c(-87.33));
    // Adding 1.5 * 2^23 rounds to a whole number n and leaves it in the lowest bits.
    let shifted = _mm256_fmadd_ps(x, c(std::f32::consts::LOG2_E), c(12_582_912.0));
    let n = _mm256_sub_ps(shifted, c(12_582_912.0));
    let r = _mm256_fnmadd_ps(n, c(std::f32::consts::LN_2), x);
    let mut p = c(8.290_272e-3);
    for k in [4.189_816e-2, 0.166_676_39, 0.499_991_48, 0.999_999_7, 1.0] {
        p = _mm256_fmadd_ps(p, r, c(k));
    }
    // Times 2^n: n goes straight into the exponent.
    let two_n = _mm256_slli_epi32(_mm256_castps_si256(shifted), 23);
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), two_n))
}

/// ln(x) for positive, normal x.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn log8(x: __m256) -> __m256 {
    let c = |v: f32| _mm256_set1_ps(v);
    // x = m * 2^e with m between sqrt(1/2) and sqrt(2).
    let shifted = _mm256_sub_epi32(_mm256_castps_si256(x), _mm256_set1_epi32(0x3f35_04f3));
    let e = _mm256_cvtepi32_ps(_mm256_srai_epi32(shifted, 23));
    let m = _mm256_add_epi32(
        _mm256_and_si256(shifted, _mm256_set1_epi32(0x007f_ffff)),
        _mm256_set1_epi32(0x3f35_04f3),
    );
    let f = _mm256_sub_ps(_mm256_castsi256_ps(m), c(1.0));
    let z = _mm256_mul_ps(f, f);
    let mut p = c(7.037_683_6e-2);
    for k in [
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_7e-1,
        2.000_071_4e-1,
        -2.499_999_4e-1,
        0.333_333_3,
    ] {
        p = _mm256_fmadd_ps(p, f, c(k));
    }
    let y = _mm256_mul_ps(_mm256_mul_ps(p, f), z);
    let y = _mm256_fmadd_ps(e, c(-2.121_944_4e-4), y);
    let y = _mm256_fnmadd_ps(c(0.5), z, y);
    _mm256_fmadd_ps(e, c(0.693_359_4), _mm256_add_ps(f, y))
}

/// x / (1 + e^-g), so silu for x = g.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn times_sigmoid(x: __m256, g: __m256) -> __m256 {
    let e = exp8(_mm256_xor_ps(g, _mm256_set1_ps(-0.0)));
    _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), e))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn silu(x: &mut [f32]) {
    let p = x.as_mut_ptr();
    // SAFETY (this and the helpers below): map8 stays inside the common length, which the callers checked.
    unsafe { map8!(x.len(), p, p, p, 0.0f32, |x, g| times_sigmoid(x, g)) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    unsafe {
        map8!(y.len(), gate.as_ptr(), up.as_ptr(), y.as_mut_ptr(), 0.0f32, |g, u| {
            _mm256_mul_ps(times_sigmoid(g, g), u)
        })
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    unsafe {
        map8!(y.len(), x.as_ptr(), gate.as_ptr(), y.as_mut_ptr(), 0.0f32, |x, g| {
            times_sigmoid(x, g)
        })
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp(x: &mut [f32]) {
    let p = x.as_mut_ptr();
    unsafe { map8!(x.len(), p, p, p, 0.0f32, |x, _| exp8(x)) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn log(x: &mut [f32]) {
    let p = x.as_mut_ptr();
    unsafe { map8!(x.len(), p, p, p, 1.0f32, |x, _| log8(x)) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn add_scaled(y: &mut [f32], x: &[f32], a: f32) {
    let a = _mm256_set1_ps(a);
    let p = y.as_mut_ptr();
    unsafe { map8!(x.len(), x.as_ptr(), p, p, 0.0f32, |x, y| _mm256_fmadd_ps(x, a, y)) }
}

/// Sum of 8 lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn sum8(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)))
}

/// The largest value of a row.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn largest(row: &[f32]) -> f32 {
    let mut top = _mm256_set1_ps(f32::NEG_INFINITY);
    let (whole, rest) = row.as_chunks::<8>();
    for v in whole {
        // SAFETY: v is 8 values.
        top = _mm256_max_ps(top, unsafe { _mm256_loadu_ps(v.as_ptr()) });
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: lanes is 8 values.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), top) };
    lanes.iter().chain(rest).fold(f32::NEG_INFINITY, |m, v| m.max(*v))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_exact_mut(cols) {
        let top = _mm256_set1_ps(largest(row));
        // Below e^-80 of the largest is zero: the scale would push it into the denormal numbers, which are slow.
        let least = _mm256_set1_ps(-80.0);
        let mut sum = _mm256_setzero_ps();
        let p = row.as_mut_ptr();
        // SAFETY: map8 stays inside the row. Its padding is -infinity, so it adds nothing to the sum.
        unsafe {
            map8!(row.len(), p, p, p, f32::NEG_INFINITY, |x, _| {
                let below = _mm256_sub_ps(x, top);
                let e = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(below, least), exp8(below));
                sum = _mm256_add_ps(sum, e);
                e
            });
            let scale = _mm256_set1_ps(1.0 / sum8(sum));
            map8!(row.len(), p, p, p, 0.0f32, |x, _| _mm256_mul_ps(x, scale));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    let d = weight.len();
    for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let mut s = [_mm256_setzero_ps(); 4];
        let (whole, rest) = x.as_chunks::<32>();
        for v in whole {
            for (i, s) in s.iter_mut().enumerate() {
                // SAFETY: v is 32 values.
                let v = unsafe { _mm256_loadu_ps(v.as_ptr().add(i * 8)) };
                *s = _mm256_fmadd_ps(v, v, *s);
            }
        }
        let sum = sum8(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
        let sum = sum + rest.iter().map(|v| v * v).sum::<f32>();
        let f = _mm256_set1_ps(1.0 / (sum / d as f32 + eps).sqrt());
        // SAFETY: x, weight and y all hold d values here.
        unsafe {
            map8!(d, x.as_ptr(), weight.as_ptr(), y.as_mut_ptr(), 0.0f32, |x, w| {
                _mm256_mul_ps(_mm256_mul_ps(x, f), w)
            })
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (a, b) = x.split_at_mut(half);
    let mut i = 0;
    while i + 8 <= half {
        // SAFETY: a, b, cos and sin all hold `half` values.
        unsafe {
            let (va, vb) = (_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)));
            let (c, s) = (
                _mm256_loadu_ps(cos.as_ptr().add(i)),
                _mm256_loadu_ps(sin.as_ptr().add(i)),
            );
            _mm256_storeu_ps(a.as_mut_ptr().add(i), _mm256_fmsub_ps(va, c, _mm256_mul_ps(vb, s)));
            _mm256_storeu_ps(b.as_mut_ptr().add(i), _mm256_fmadd_ps(vb, c, _mm256_mul_ps(va, s)));
        }
        i += 8;
    }
    for i in i..half {
        let (va, vb) = (a[i], b[i]);
        a[i] = va.mul_add(cos[i], -(vb * sin[i]));
        b[i] = vb.mul_add(cos[i], va * sin[i]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f32_to_f16(from: &[f32], to: &mut [u16]) {
    let ((from, from_rest), (to, to_rest)) = (from.as_chunks::<8>(), to.as_chunks_mut::<8>());
    for (v, h) in from.iter().zip(to) {
        // SAFETY: both sides hold 8 values.
        unsafe {
            let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(v.as_ptr()));
            _mm_storeu_si128(h.as_mut_ptr().cast(), half);
        }
    }
    (scalar::BACKEND.f32_to_f16)(from_rest, to_rest);
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_to_f32(from: &[u16], to: &mut [f32]) {
    let ((from, from_rest), (to, to_rest)) = (from.as_chunks::<8>(), to.as_chunks_mut::<8>());
    for (h, v) in from.iter().zip(to) {
        // SAFETY: both sides hold 8 values.
        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast()))) };
    }
    (scalar::BACKEND.f16_to_f32)(from_rest, to_rest);
}

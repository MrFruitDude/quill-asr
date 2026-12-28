//! x86-64 with AVX2 and FMA (Haswell, 2013, and later). No VNNI needed.
//!
//! # Why it looks like this
//!
//! `vpmaddubsw` multiplies 32 pairs of bytes but adds neighbours in 16 bits, and widening those sums to 32 bits every time costs
//! as much as the multiplication. So the sums stay in 16 bits for as long as the weights allow:
//!
//! * Q4: a whole group (8 steps of 4 inputs) before widening, 17 ALU operations for 256 products.
//! * Q8: two steps, thanks to the window rule in `mod.rs`, 5 ALU operations for 64 products.
//!
//! Three vector ports take these operations, so the ceilings are 45 and 38 multiply-adds per cycle, against 32 for the usual
//! widen-every-time int8 and 16 for f32. The widening multiplies by the group scale instead of by one, so a weight scale for
//! every 32 inputs is free.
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

pub static BACKEND: Backend = Backend {
    name: "avx2",
    exact: true,
    layout: "avx2-1",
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
    exp: |x| unsafe { exp(x) },
    log: |x| unsafe { log(x) },
};

pub fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Outputs per panel in the quantized formats.
const NR: usize = 24;
/// Outputs per panel for f32.
const NR_F: usize = 16;
/// Bytes of one group of one panel once every weight is a byte.
const GROUP_BYTES: usize = W_GROUP * NR;
/// Input blocks handled before moving on to the next rows: 6 x 128 inputs x 24 outputs = 18 KB, which leaves room for the
/// inputs in a 32 KB first-level cache.
const KC_BLOCKS: usize = 6;
/// The same for f32: 256 inputs x 16 outputs = 16 KB.
const KC_F: usize = 256;
const GROUPS_PER_BLOCK: usize = X_BLOCK / W_GROUP;
/// Up to this many rows it is cheaper to read the nibbles directly than to unpack them first.
const Q4_DIRECT_ROWS: usize = 2;

// ---------------------------------------------------------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------------------------------------------------------

/// Byte offsets inside one panel.
struct PanelLayout {
    groups: usize,
    blocks: usize,
    start_values: usize,
    base: usize,
    weights: usize,
    size: usize,
}

fn panel_layout(cols: usize, format: Format) -> PanelLayout {
    let groups = cols.div_ceil(W_GROUP);
    let blocks = cols.div_ceil(X_BLOCK);
    let start_values = (groups * NR * 2).next_multiple_of(32);
    let base = start_values + if format == Format::Q8 { blocks * NR * 4 } else { 0 };
    let weights = (base + NR * 4).next_multiple_of(64);
    let bytes = if format == Format::Q8 {
        GROUP_BYTES
    } else {
        GROUP_BYTES / 2
    };
    PanelLayout {
        groups,
        blocks,
        start_values,
        base,
        weights,
        size: (weights + groups * bytes).next_multiple_of(64),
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
                        sum += w[c] as i32 * sw[c / W_GROUP] as i32;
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
        let at = panel + (c / W_GROUP * NR + o) * 2;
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

/// Quantizes one row into `q` (whole groups, filled up with zeros), with one scale per block in `xs`.
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row(x: &[f32], q: *mut i8, xs: *mut f32) {
    // SAFETY: the caller provides `cols` rounded up to whole groups in `q` and one f32 per block in `xs`.
    unsafe {
        let abs = _mm256_set1_epi32(0x7fff_ffff);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (b, block) in x.chunks(X_BLOCK).enumerate() {
            let mut last = [0.0f32; W_GROUP];
            let whole = block.len() / W_GROUP;
            let rest = &block[whole * W_GROUP..];
            last[..rest.len()].copy_from_slice(rest);
            let groups = block.len().div_ceil(W_GROUP);
            let group = |g: usize| {
                if g < whole {
                    block.as_ptr().add(g * W_GROUP)
                } else {
                    last.as_ptr()
                }
            };
            // Without their sign, floats order like integers, with infinity and then NaN on top.
            let mut m = [_mm256_setzero_si256(); 4];
            for g in 0..groups {
                let p = group(g);
                for (i, m) in m.iter_mut().enumerate() {
                    *m = _mm256_max_epi32(*m, _mm256_and_si256(abs, _mm256_loadu_si256(p.add(i * 8).cast())));
                }
            }
            let m = _mm256_max_epi32(_mm256_max_epi32(m[0], m[1]), _mm256_max_epi32(m[2], m[3]));
            let m = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
            let m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
            let m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0b00_00_00_01));
            let m = f32::from_bits(_mm_cvtsi128_si32(m) as u32);
            let q = q.add(b * X_BLOCK);
            if !m.is_finite() || m < 1e-30 {
                std::ptr::write_bytes(q, 0, groups * W_GROUP);
                *xs.add(b) = if m.is_finite() { 0.0 } else { f32::NAN };
                continue;
            }
            *xs.add(b) = m / 127.0;
            let inv = _mm256_set1_ps(127.0 / m);
            for g in 0..groups {
                let p = group(g);
                let v = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(i * 8)), inv));
                let (a, b) = (_mm256_packs_epi32(v(0), v(1)), _mm256_packs_epi32(v(2), v(3)));
                let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
                _mm256_storeu_si256(q.add(g * W_GROUP).cast(), bytes);
            }
        }
    }
}

/// Copies 8 i16 scales into 8 pairs, ready for `vpmaddwd`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_scales(sw: *const i16) -> __m256i {
    // SAFETY: the caller guarantees 8 readable values.
    let v = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(sw.cast())) };
    _mm256_or_si256(v, _mm256_slli_epi32(v, 16))
}

/// Weights as bytes for some groups of one panel, with paired scales and start values.
struct Prepared {
    w: *const i8,
    sw: *const i16,
    start: *const i32,
}

/// Unpacks `groups` groups of nibbles to bytes, starting at a block boundary, and works out the start values.
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_q4(nibbles: *const u8, groups: usize, w: *mut i8, sw: *const i16, start: *mut i32) {
    // SAFETY: the caller sizes all buffers for `groups` groups.
    unsafe {
        let low = _mm256_set1_epi8(0x0f);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi8(1);
        let start = start.cast::<__m256i>();
        let mut sums = [_mm256_setzero_si256(); 3];
        for g in 0..groups {
            for (v, sum) in sums.iter_mut().enumerate() {
                let mut pairs = _mm256_setzero_si256();
                for k in 0..4 {
                    let both = _mm256_loadu_si256(nibbles.add(g * GROUP_BYTES / 2 + k * 96 + v * 32).cast());
                    let a = _mm256_sub_epi8(_mm256_and_si256(both, low), eight);
                    let b = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(both, 4), low), eight);
                    let to = w.add(g * GROUP_BYTES + k * 192 + v * 32).cast::<__m256i>();
                    _mm256_store_si256(to, a);
                    _mm256_store_si256(to.add(3), b);
                    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(ones, _mm256_add_epi8(a, b)));
                }
                let scales = _mm256_load_si256(sw.add(g * NR * 2 + v * 16).cast());
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, scales));
            }
            if (g + 1) % GROUPS_PER_BLOCK == 0 || g + 1 == groups {
                for (v, sum) in sums.iter_mut().enumerate() {
                    let negated = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(*sum, 7));
                    _mm256_store_si256(start.add(g / GROUPS_PER_BLOCK * 3 + v), negated);
                    *sum = _mm256_setzero_si256();
                }
            }
        }
    }
}

macro_rules! q4_row {
    ($step:literal, $x:literal, $a:literal, $b:literal, $c:literal) => {
        concat!(
            "vpbroadcastd ymm13, dword ptr [{",
            $x,
            "} + 4*",
            $step,
            "]\n",
            "vpmaddubsw ymm14, ymm13, ymm12\n",
            "vpaddw ",
            $a,
            ", ",
            $a,
            ", ymm14\n",
            "vpmaddubsw ymm14, ymm13, ymmword ptr [{w} + 96*",
            $step,
            " + 32]\n",
            "vpaddw ",
            $b,
            ", ",
            $b,
            ", ymm14\n",
            "vpmaddubsw ymm14, ymm13, ymmword ptr [{w} + 96*",
            $step,
            " + 64]\n",
            "vpaddw ",
            $c,
            ", ",
            $c,
            ", ymm14\n",
        )
    };
}

macro_rules! q4_step {
    ($step:literal) => {
        concat!(
            "vmovdqa ymm12, ymmword ptr [{w} + 96*",
            $step,
            "]\n",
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
            "vpbroadcastd ymm13, dword ptr [{",
            $x,
            "}]\n",
            "vpmaddubsw ",
            $a,
            ", ymm13, ymm12\n",
            "vpmaddubsw ",
            $b,
            ", ymm13, ymmword ptr [{w} + 32]\n",
            "vpmaddubsw ",
            $c,
            ", ymm13, ymmword ptr [{w} + 64]\n",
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

/// One block of up to 4 groups for 4 rows and 24 outputs. Adds to `acc` (4 x 24 i32).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_block_4x24(x: *const u8, stride: usize, w: *const i8, sw: *const i16, groups: usize, acc: *mut i32) {
    // SAFETY: reads groups * 32 bytes at each of the 4 rows of x, groups * 768 at w and groups * 96 at sw (both on 32-byte
    // boundaries), and updates 384 bytes at acc (same boundary). Registers and flags are declared, the stack is not used.
    unsafe {
        asm!(
            "2:",
            "vmovdqa ymm12, ymmword ptr [{w}]",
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
            "dec {groups}",
            "jnz 2b",
            x0 = inout(reg) x => _,
            x1 = inout(reg) x.add(stride) => _,
            x2 = inout(reg) x.add(stride * 2) => _,
            x3 = inout(reg) x.add(stride * 3) => _,
            w = inout(reg) w => _,
            sw = inout(reg) sw => _,
            groups = inout(reg) groups => _,
            acc = in(reg) acc,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _,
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

/// One block of up to 4 groups for 3 rows and 24 outputs. Adds to `acc` (3 x 24 i32).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_block_3x24(x: *const u8, stride: usize, w: *const i8, sw: *const i16, groups: usize, acc: *mut i32) {
    // SAFETY: reads groups * 32 bytes at each of the 3 rows of x, groups * 768 at w (any boundary) and groups * 96 at sw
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
            "dec {groups}",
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
            groups = inout(reg) groups => _,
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
    groups: usize,
    acc: *mut i32,
) {
    // SAFETY: the same ranges as the kernels above, for R rows.
    unsafe {
        let acc = acc.cast::<__m256i>();
        let mut sums: [[__m256i; 3]; R] =
            std::array::from_fn(|i| std::array::from_fn(|v| _mm256_load_si256(acc.add(i * 3 + v))));
        for g in 0..groups {
            let (x, w, sw) = (
                x.add(g * W_GROUP),
                w.add(g * GROUP_BYTES),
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
struct Out {
    t: *mut f32,
    stride: usize,
}

/// Lines of weights to fetch ahead of time while something else is being multiplied.
struct Ahead {
    next: *const u8,
    end: *const u8,
    lines: usize,
}

impl Ahead {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn fetch(&mut self) {
        for _ in 0..self.lines {
            if self.next >= self.end {
                return;
            }
            _mm_prefetch(self.next.cast(), _MM_HINT_T0);
            self.next = self.next.wrapping_add(64);
        }
    }
}

/// `R` rows through all prepared blocks.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows<const R: usize, const WINDOW: usize>(
    x: *const u8,
    x_stride: usize,
    xs: *const f32,
    xs_stride: usize,
    p: &Prepared,
    groups: usize,
    out: Out,
    first: bool,
    ahead: &mut Ahead,
) {
    // SAFETY: `matmul_q` hands over ranges that cover R rows and `groups` groups.
    unsafe {
        let mut acc = Acc([0; 4 * NR]);
        let mut t = [[_mm256_setzero_ps(); 3]; R];
        if !first {
            for (i, t) in t.iter_mut().enumerate() {
                for (v, t) in t.iter_mut().enumerate() {
                    *t = _mm256_loadu_ps(out.t.add(i * out.stride + v * 8));
                }
            }
        }
        for b in 0..groups.div_ceil(GROUPS_PER_BLOCK) {
            let g = b * GROUPS_PER_BLOCK;
            let here = (groups - g).min(GROUPS_PER_BLOCK);
            let sums = acc.0.as_mut_ptr();
            for v in 0..3 {
                let start = _mm256_loadu_si256(p.start.add(b * NR + v * 8).cast());
                for i in 0..R {
                    _mm256_store_si256(sums.add(i * NR + v * 8).cast(), start);
                }
            }
            let (x, w, sw) = (x.add(b * X_BLOCK), p.w.add(g * GROUP_BYTES), p.sw.add(g * NR * 2));
            match (R, WINDOW) {
                (4, 8) => q4_block_4x24(x, x_stride, w, sw, here, sums),
                (3, 2) => q8_block_3x24(x, x_stride, w, sw, here, sums),
                _ => block_rest::<R, WINDOW>(x, x_stride, w, sw, here, sums),
            }
            for (i, t) in t.iter_mut().enumerate() {
                let xs = _mm256_broadcast_ss(&*xs.add(i * xs_stride + b));
                for (v, t) in t.iter_mut().enumerate() {
                    let sum = _mm256_cvtepi32_ps(_mm256_load_si256(sums.add(i * NR + v * 8).cast()));
                    *t = _mm256_fmadd_ps(sum, xs, *t);
                }
            }
            ahead.fetch();
        }
        for (i, t) in t.iter().enumerate() {
            for (v, t) in t.iter().enumerate() {
                _mm256_storeu_ps(out.t.add(i * out.stride + v * 8), *t);
            }
        }
    }
}

/// y = t * base + bias for one panel; `outs` = how many of its 24 outputs exist.
#[target_feature(enable = "avx2,fma")]
unsafe fn finish(t: Out, n: usize, outs: usize, base: *const f32, bias: Option<*const f32>, y: Out) {
    // SAFETY: `matmul_q` provides 24 values per row at t and base, and `outs` values at bias and per row of y.
    unsafe {
        let mut b = [0.0f32; NR];
        if let Some(bias) = bias {
            std::ptr::copy_nonoverlapping(bias, b.as_mut_ptr(), outs);
        }
        let mut row = [0.0f32; NR];
        for i in 0..n {
            let to = if outs == NR {
                y.t.add(i * y.stride)
            } else {
                row.as_mut_ptr()
            };
            for v in 0..3 {
                let r = _mm256_fmadd_ps(
                    _mm256_loadu_ps(t.t.add(i * t.stride + v * 8)),
                    _mm256_loadu_ps(base.add(v * 8)),
                    _mm256_loadu_ps(b.as_ptr().add(v * 8)),
                );
                _mm256_storeu_ps(to.add(v * 8), r);
            }
            if outs < NR {
                std::ptr::copy_nonoverlapping(row.as_ptr(), y.t.add(i * y.stride), outs);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_q(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    let (outputs, cols) = (w.rows(), w.cols());
    let l = panel_layout(cols, w.format());
    let x_stride = l.groups * W_GROUP;
    let data = w.as_bytes();
    let q4 = w.format() == Format::Q4;
    let direct = q4 && n <= Q4_DIRECT_ROWS;
    // SAFETY: every buffer is reserved below for the largest index used; panels lie inside `data` by `byte_len`; y holds
    // n x outputs values, and a panel that sticks out over the last output goes through `s.acc` instead.
    unsafe {
        let xq = s.x.reserve(n * x_stride);
        let xs = s.xs.reserve(n * l.blocks * 4 + l.groups * 4).cast::<f32>();
        for i in 0..n {
            quantize_row(
                &x[i * cols..][..cols],
                xq.add(i * x_stride).cast(),
                xs.add(i * l.blocks),
            );
        }
        if !direct {
            let flip = _mm256_set1_epi8(-128);
            for i in 0..n * l.groups {
                let p = xq.add(i * W_GROUP).cast::<__m256i>();
                _mm256_store_si256(p, _mm256_xor_si256(_mm256_load_si256(p), flip));
            }
        }
        let kc = KC_BLOCKS * GROUPS_PER_BLOCK;
        let scales = s
            .panel
            .reserve(kc * NR * 4 + KC_BLOCKS * NR * 4 + kc * GROUP_BYTES)
            .cast::<i16>();
        let start = scales.add(kc * NR * 2).cast::<i32>();
        let bytes = start.add(KC_BLOCKS * NR).cast::<i8>();
        let spare = s.acc.reserve(n * NR * 4).cast::<f32>();
        let group_bytes = if q4 { GROUP_BYTES / 2 } else { GROUP_BYTES };
        let data_end = data.as_ptr().add(data.len());

        for p in 0..outputs.div_ceil(NR) {
            let panel = data.as_ptr().add(p * l.size);
            let outs = (outputs - p * NR).min(NR);
            let y = Out {
                t: y.as_mut_ptr().add(p * NR),
                stride: outputs,
            };
            let t = if outs == NR { y } else { Out { t: spare, stride: NR } };
            if direct {
                for i in 0..n {
                    let xs = std::slice::from_raw_parts(xs.add(i * l.blocks), l.blocks);
                    q4_direct(xq.add(i * x_stride).cast(), xs, panel, &l, t.t.add(i * t.stride));
                }
            } else {
                let mut g0 = 0;
                while g0 < l.groups || (g0 == 0 && l.groups == 0) {
                    let groups = (l.groups - g0).min(kc);
                    let sw = panel.cast::<i16>().add(g0 * NR);
                    for i in 0..groups * 3 {
                        _mm256_store_si256(scales.add(i * 16).cast(), pair_scales(sw.add(i * 8)));
                    }
                    let packed = panel.add(l.weights + g0 * group_bytes);
                    let b0 = g0 / GROUPS_PER_BLOCK;
                    let ready = if q4 {
                        unpack_q4(packed, groups, bytes, scales, start);
                        Prepared {
                            w: bytes,
                            sw: scales,
                            start,
                        }
                    } else {
                        let start = panel.add(l.start_values).cast::<i32>().add(b0 * NR);
                        Prepared {
                            w: packed.cast(),
                            sw: scales,
                            start,
                        }
                    };
                    // While these weights are in use, fetch the ones that come next, spread evenly over the calls.
                    let next = packed.add(groups * group_bytes);
                    let step = if q4 { 4 } else { 3 };
                    let calls = n.div_ceil(step) * groups.div_ceil(GROUPS_PER_BLOCK);
                    let want = (kc.min(l.groups) * group_bytes + l.weights).div_ceil(64);
                    let mut ahead = Ahead {
                        next,
                        end: next.wrapping_add(want * 64).min(data_end),
                        lines: want.div_ceil(calls.max(1)),
                    };
                    let mut i = 0;
                    while i < n {
                        let x = xq.add(i * x_stride + g0 * W_GROUP);
                        let xs = xs.add(i * l.blocks + b0);
                        let out = Out {
                            t: t.t.add(i * t.stride),
                            stride: t.stride,
                        };
                        let (a, z) = (&mut ahead, g0 == 0);
                        i += match (q4, n - i) {
                            (true, 1) => (rows::<1, 8>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 1).1,
                            (true, 2) => (rows::<2, 8>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 2).1,
                            (true, 3) => (rows::<3, 8>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 3).1,
                            (true, _) => (rows::<4, 8>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 4).1,
                            (false, 1) => (rows::<1, 2>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 1).1,
                            (false, 2) => (rows::<2, 2>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 2).1,
                            (false, _) => (rows::<3, 2>(x, x_stride, xs, l.blocks, &ready, groups, out, z, a), 3).1,
                        };
                    }
                    g0 += groups.max(1);
                }
            }
            let bias = bias.map(|b| b.as_ptr().add(p * NR));
            finish(t, n, outs, panel.add(l.base).cast(), bias, y);
        }
    }
}

/// One row straight from the nibbles. Here the weights are the unsigned operand (`w + 8`) and the inputs the signed one; the
/// surplus, 8 * sum(x), is the same for every output and is taken off in 16 bits.
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_direct(x: *const i8, xs: &[f32], panel: *const u8, l: &PanelLayout, t: *mut f32) {
    // SAFETY: `matmul_q` provides whole groups at x and 24 values at t; the panel offsets come from its layout.
    unsafe {
        let low = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi8(1);
        let sw = panel.cast::<i16>();
        let weights = panel.add(l.weights);
        let mut total = [_mm256_setzero_ps(); 3];
        for (b, xs) in xs.iter().enumerate() {
            let mut sums = [_mm256_setzero_si256(); 3];
            for g in b * GROUPS_PER_BLOCK..((b + 1) * GROUPS_PER_BLOCK).min(l.groups) {
                let x = x.add(g * W_GROUP);
                let w = weights.add(g * GROUP_BYTES / 2);
                // Six lines a group; the scales are a separate stream that the hardware follows on its own.
                for line in 0..6 {
                    _mm_prefetch(w.wrapping_add(1536 + line * 64).cast(), _MM_HINT_T0);
                }
                // Sum of x over positions {0,1} and {2,3} of the 8 steps, times -8, in every lane.
                let v = _mm256_maddubs_epi16(ones, _mm256_loadu_si256(x.cast()));
                let v = _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
                let v = _mm_add_epi16(v, _mm_shuffle_epi32(v, 0b00_00_00_01));
                let surplus = _mm256_broadcastd_epi32(_mm_slli_epi16(v, 3));
                let surplus = _mm256_sub_epi16(_mm256_setzero_si256(), surplus);
                let mut pairs = [surplus; 3];
                for k in 0..4 {
                    let x0 = _mm256_set1_epi32(x.add(k * 8).cast::<i32>().read_unaligned());
                    let x1 = _mm256_set1_epi32(x.add(k * 8 + 4).cast::<i32>().read_unaligned());
                    for (v, p) in pairs.iter_mut().enumerate() {
                        let both = _mm256_loadu_si256(w.add(k * 96 + v * 32).cast());
                        let a = _mm256_and_si256(both, low);
                        let b = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                        *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(a, x0));
                        *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(b, x1));
                    }
                }
                for (v, p) in pairs.iter().enumerate() {
                    let scales = pair_scales(sw.add(g * NR + v * 8));
                    sums[v] = _mm256_add_epi32(sums[v], _mm256_madd_epi16(*p, scales));
                }
            }
            let xs = _mm256_set1_ps(*xs);
            for (t, sum) in total.iter_mut().zip(sums) {
                *t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), xs, *t);
            }
        }
        for (v, total) in total.iter().enumerate() {
            _mm256_storeu_ps(t.add(v * 8), *total);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// f32 products
// ---------------------------------------------------------------------------------------------------------------------------

/// c += a * w for `R` rows and 16 outputs over `k` inputs; `first` starts from zero.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_rows<const R: usize>(a: *const f32, a_stride: usize, w: *const f32, k: usize, c: Out, first: bool) {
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
        for j in 0..k {
            let w0 = _mm256_loadu_ps(w.add(j * NR_F));
            let w1 = _mm256_loadu_ps(w.add(j * NR_F + 8));
            for (i, t) in t.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*a.add(i * a_stride + j));
                t[0] = _mm256_fmadd_ps(x, w0, t[0]);
                t[1] = _mm256_fmadd_ps(x, w1, t[1]);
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
unsafe fn f32_panel(m: usize, a: *const f32, a_stride: usize, w: *const f32, k: usize, c: Out, first: bool) {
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
                1 => (f32_rows::<1>(a, a_stride, w, k, c, first), 1).1,
                2 => (f32_rows::<2>(a, a_stride, w, k, c, first), 2).1,
                3 => (f32_rows::<3>(a, a_stride, w, k, c, first), 3).1,
                4 => (f32_rows::<4>(a, a_stride, w, k, c, first), 4).1,
                5 => (f32_rows::<5>(a, a_stride, w, k, c, first), 5).1,
                _ => (f32_rows::<6>(a, a_stride, w, k, c, first), 6).1,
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
            let mut j = 0;
            loop {
                let k = (cols - j).min(KC_F);
                f32_panel(n, x.as_ptr().add(j), cols, panel.add(j * NR_F), k, c, j == 0);
                j += k;
                if j >= cols {
                    break;
                }
            }
            for i in 0..n {
                for o in 0..outs {
                    *to.t.add(i * to.stride + o) =
                        *c.t.add(i * c.stride + o) + bias.map_or(0.0, |b| *b.get_unchecked(p * NR_F + o));
                }
            }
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
                f32_panel(m, a.as_ptr().wrapping_add(l0), a_stride, packed, depth, out, l0 == 0);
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

/// e^x, about 1 ulp. Zero below -87.33, and stops growing at 88.37.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp8(x: __m256) -> __m256 {
    let c = |v: f32| _mm256_set1_ps(v);
    let tiny = _mm256_cmp_ps::<_CMP_LT_OQ>(x, c(-87.33));
    let x = _mm256_max_ps(_mm256_min_ps(x, c(88.37)), c(-87.33));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        c(std::f32::consts::LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(n, c(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, c(-2.121_944_4e-4), r);
    let p = _mm256_fmadd_ps(c(1.987_569_1e-4), r, c(1.398_199_9e-3));
    let p = _mm256_fmadd_ps(p, r, c(8.333_452e-3));
    let p = _mm256_fmadd_ps(p, r, c(4.166_579_6e-2));
    let p = _mm256_fmadd_ps(p, r, c(1.666_666_5e-1));
    let p = _mm256_fmadd_ps(p, r, c(0.5));
    let p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, r);
    let p = _mm256_add_ps(p, c(1.0));
    let two_n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    _mm256_andnot_ps(tiny, _mm256_mul_ps(p, _mm256_castsi256_ps(two_n)))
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
fn times_sigmoid(x: __m256, g: __m256) -> __m256 {
    let e = exp8(_mm256_xor_ps(g, _mm256_set1_ps(-0.0)));
    _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), e))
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
fn sum8(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_exact_mut(cols) {
        let mut top = _mm256_set1_ps(f32::NEG_INFINITY);
        let (whole, rest) = row.as_chunks::<8>();
        for v in whole {
            // SAFETY: v is 8 values.
            top = _mm256_max_ps(top, unsafe { _mm256_loadu_ps(v.as_ptr()) });
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: lanes is 8 values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), top) };
        let top = lanes.iter().chain(rest).fold(f32::NEG_INFINITY, |m, v| m.max(*v));
        let top = _mm256_set1_ps(top);
        let mut sum = _mm256_setzero_ps();
        let p = row.as_mut_ptr();
        // SAFETY: map8 stays inside the row. Its padding is -infinity, so it adds nothing to the sum.
        unsafe {
            map8!(row.len(), p, p, p, f32::NEG_INFINITY, |x, _| {
                let e = exp8(_mm256_sub_ps(x, top));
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

//! x86-64 with VNNI, in two widths: AVX-512 VNNI (servers since Ice Lake, Zen 4) and AVX-VNNI (since Alder Lake, Zen 5).
//!
//! **Never chosen on its own.** Both give the same bits as the scalar version on a CPU that has the instructions (the test
//! output names the kernels it covered), but nobody has measured their speed yet. `QUILL_KERNELS=avx512-vnni` or
//! `QUILL_KERNELS=avx-vnni` selects one.
//!
//! `vpdpbusd` multiplies four unsigned by four signed bytes and adds the products to a 32-bit sum, so nothing has to be added
//! up in 16 bits first. The weights are the unsigned operand (`w + 8` for Q4, `w + 128` for Q8), the inputs the signed one.
//! What the shifted weights add too much is the same for all outputs: 8 or 128 times the sum of the inputs. The sums start
//! from its negative. Only products of 8-bit and 4-bit weights are different here, everything else is the AVX2 version.
//!
//! Layout: panels of two vectors of outputs. A panel starts with its `base` values (f32). Then comes one group of inputs after
//! the other: its scales (i16), then its weights in steps of 4 inputs. Q4 puts step 2k in the low half of each byte and step
//! 2k + 1 in the high half. So a product reads a panel from front to back.

use super::avx2::{self, Ahead, CHUNK};
use super::*;
use std::arch::x86_64::*;

pub static AVX512: Backend = Backend {
    name: "avx512-vnni",
    layout: "vnni-32-1",
    byte_len: |rows, cols, format| byte_len(wide::NR, rows, cols, format),
    pack_quantized: |q, out| pack(wide::NR, q, out),
    unpack_row: |w, row, out| unpack_row(wide::NR, w, row, out),
    matmul: |w, x, n, bias, y, s| match w.format() {
        Format::F32 => (avx2::TABLE.matmul)(w, x, n, bias, y, s),
        // SAFETY: this backend is only handed out when `avx512_supported()` is true; `kernels::matmul` checked all sizes.
        Format::Q8 => unsafe { wide::matmul::<false>(w, x, n, bias, y, s) },
        // SAFETY: as above.
        Format::Q4 => unsafe { wide::matmul::<true>(w, x, n, bias, y, s) },
    },
    // The shortcut of AVX2 reads another layout.
    joins: |_, _| false,
    feed_forward: None,
    ..avx2::TABLE
};

pub static AVX: Backend = Backend {
    name: "avx-vnni",
    layout: "vnni-16-1",
    byte_len: |rows, cols, format| byte_len(narrow::NR, rows, cols, format),
    pack_quantized: |q, out| pack(narrow::NR, q, out),
    unpack_row: |w, row, out| unpack_row(narrow::NR, w, row, out),
    matmul: |w, x, n, bias, y, s| match w.format() {
        Format::F32 => (avx2::TABLE.matmul)(w, x, n, bias, y, s),
        // SAFETY: this backend is only handed out when `avx_supported()` is true; `kernels::matmul` checked all sizes.
        Format::Q8 => unsafe { narrow::matmul::<false>(w, x, n, bias, y, s) },
        // SAFETY: as above.
        Format::Q4 => unsafe { narrow::matmul::<true>(w, x, n, bias, y, s) },
    },
    // The shortcut of AVX2 reads another layout.
    joins: |_, _| false,
    feed_forward: None,
    ..avx2::TABLE
};

pub fn avx512_supported() -> bool {
    avx2::supported()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
}

pub fn avx_supported() -> bool {
    avx2::supported() && is_x86_feature_detected!("avxvnni")
}

/// Blocks of inputs handled before moving on to the next rows, except for one or two rows. Not measured.
const BLOCKS: usize = 6;

/// What makes a weight unsigned.
fn offset(format: Format) -> i32 {
    if format == Format::Q4 { 8 } else { 128 }
}

/// Bytes of one group of one panel: scales, then weights.
fn group_bytes(nr: usize, format: Format) -> usize {
    let weights = w_group(format) * nr;
    nr * 2 + if format == Format::Q4 { weights / 2 } else { weights }
}

fn panel_bytes(nr: usize, cols: usize, format: Format) -> usize {
    nr * 4 + cols.div_ceil(w_group(format)) * group_bytes(nr, format)
}

fn byte_len(nr: usize, rows: usize, cols: usize, format: Format) -> usize {
    match format {
        Format::F32 => (avx2::TABLE.byte_len)(rows, cols, format),
        _ => rows.div_ceil(nr) * panel_bytes(nr, cols, format),
    }
}

/// Where the weight of output `o` and input `c` stands in its panel, and how far it is shifted up inside its byte.
fn place(nr: usize, format: Format, o: usize, c: usize) -> (usize, u32) {
    let group = w_group(format);
    let (step, i) = (c % group / 4, c % 4);
    let start = nr * 4 + c / group * group_bytes(nr, format) + nr * 2;
    if format == Format::Q4 {
        (start + step / 2 * nr * 4 + o * 4 + i, step as u32 % 2 * 4)
    } else {
        (start + step * nr * 4 + o * 4 + i, 0)
    }
}

fn pack(nr: usize, q: &Quantized, out: &mut [u8]) {
    let (size, group) = (panel_bytes(nr, q.cols, q.format), w_group(q.format));
    // Places for outputs and inputs that only fill up a panel keep zero scales, or meet inputs of zero.
    out.fill(0);
    for r in 0..q.rows {
        let (panel, o) = (&mut out[r / nr * size..][..size], r % nr);
        panel[o * 4..][..4].copy_from_slice(&q.base[r].to_le_bytes());
        for (g, sw) in q.sw[r * q.groups()..][..q.groups()].iter().enumerate() {
            let at = nr * 4 + g * group_bytes(nr, q.format) + o * 2;
            panel[at..][..2].copy_from_slice(&sw.to_le_bytes());
        }
        debug_assert!(q.cols.div_ceil(group) == q.groups());
        for (c, w) in q.w[r * q.cols..][..q.cols].iter().enumerate() {
            let (at, shift) = place(nr, q.format, o, c);
            panel[at] |= ((*w as i32 + offset(q.format)) as u8) << shift;
        }
    }
}

fn unpack_row(nr: usize, w: &Packed, row: usize, out: &mut [f32]) {
    let format = w.format();
    if format == Format::F32 {
        return (avx2::TABLE.unpack_row)(w, row, out);
    }
    let size = panel_bytes(nr, w.cols(), format);
    let (panel, o) = (&w.as_bytes()[row / nr * size..][..size], row % nr);
    let base = f32::from_le_bytes(panel[o * 4..][..4].try_into().unwrap());
    for (c, v) in out.iter_mut().enumerate() {
        let at = nr * 4 + c / w_group(format) * group_bytes(nr, format) + o * 2;
        let sw = i16::from_le_bytes([panel[at], panel[at + 1]]);
        let (at, shift) = place(nr, format, o, c);
        let stored = if format == Format::Q4 {
            panel[at] >> shift & 15
        } else {
            panel[at]
        };
        *v = (stored as i32 - offset(format)) as f32 * (sw as f32 * base);
    }
}

/// The quantized inputs: `n` rows of whole groups, one scale per block, and per group the start values of all rows.
#[derive(Clone, Copy)]
struct Inputs {
    q: *const i8,
    stride: usize,
    scales: *const f32,
    blocks: usize,
    starts: *const i32,
    n: usize,
}

/// The product, written once for both widths. The including module provides the vector operations.
macro_rules! product {
    ($features:tt, $most_rows:literal) => {
        /// Outputs per panel.
        pub const NR: usize = 2 * LANES;

        /// `R` rows through `groups` groups of one panel, starting with group `from`. `first` starts from zero, `end` holds
        /// `base` and the bias and is applied before the only store.
        #[inline]
        #[target_feature(enable = $features)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn rows<const R: usize, const Q4: bool>(
            x: Inputs,
            row: usize,
            weights: *const u8,
            from: usize,
            groups: usize,
            out: *mut f32,
            out_stride: usize,
            first: bool,
            end: Option<(*const f32, *const f32)>,
            ahead: &mut Ahead,
        ) {
            let format = if Q4 { Format::Q4 } else { Format::Q8 };
            let group = w_group(format);
            let per_block = X_BLOCK / group;
            // SAFETY: `matmul` hands over ranges that cover R rows and all these groups.
            unsafe {
                let low = low_halves();
                let mut t = [[zero_f32(); 2]; R];
                if !first {
                    for (i, t) in t.iter_mut().enumerate() {
                        *t = [
                            load_f32(out.add(i * out_stride)),
                            load_f32(out.add(i * out_stride + LANES)),
                        ];
                    }
                }
                let mut g = from;
                while g < from + groups {
                    let block = g / per_block;
                    let mut sums = [[set_i32(0); 2]; R];
                    while g < from + groups && g / per_block == block {
                        let scales = weights.add((g - from) * group_bytes(NR, format));
                        let w = scales.add(NR * 2);
                        let q = x.q.add(row * x.stride + g * group);
                        let mut acc: [[Ints; 2]; R] =
                            std::array::from_fn(|i| [set_i32(*x.starts.add(g * x.n + row + i)); 2]);
                        if Q4 {
                            for k in 0..group / 8 {
                                let both = [load(w.add(k * NR * 4)), load(w.add(k * NR * 4 + LANES * 4))];
                                let even = [and(both[0], low), and(both[1], low)];
                                let odd = [and(shift_4(both[0]), low), and(shift_4(both[1]), low)];
                                for (i, acc) in acc.iter_mut().enumerate() {
                                    let q = q.add(i * x.stride + k * 8).cast::<i32>();
                                    let (a, b) = (set_i32(q.read_unaligned()), set_i32(q.add(1).read_unaligned()));
                                    acc[0] = add_products(add_products(acc[0], even[0], a), odd[0], b);
                                    acc[1] = add_products(add_products(acc[1], even[1], a), odd[1], b);
                                }
                            }
                        } else {
                            for k in 0..group / 4 {
                                let w = [load(w.add(k * NR * 4)), load(w.add(k * NR * 4 + LANES * 4))];
                                for (i, acc) in acc.iter_mut().enumerate() {
                                    let q = q.add(i * x.stride + k * 4).cast::<i32>();
                                    let a = set_i32(q.read_unaligned());
                                    acc[0] = add_products(acc[0], w[0], a);
                                    acc[1] = add_products(acc[1], w[1], a);
                                }
                            }
                        }
                        let scales = [load_i16(scales.cast()), load_i16(scales.cast::<i16>().add(LANES))];
                        for (sums, acc) in sums.iter_mut().zip(&acc) {
                            sums[0] = add(sums[0], multiply(acc[0], scales[0]));
                            sums[1] = add(sums[1], multiply(acc[1], scales[1]));
                        }
                        ahead.fetch();
                        g += 1;
                    }
                    for (i, (t, sums)) in t.iter_mut().zip(&sums).enumerate() {
                        let scale = set_f32(*x.scales.add((row + i) * x.blocks + block));
                        t[0] = multiply_add(to_f32(sums[0]), scale, t[0]);
                        t[1] = multiply_add(to_f32(sums[1]), scale, t[1]);
                    }
                }
                for (i, t) in t.iter().enumerate() {
                    for (v, t) in t.iter().enumerate() {
                        let y = match end {
                            Some((base, bias)) => {
                                multiply_add(*t, load_f32(base.add(v * LANES)), load_f32(bias.add(v * LANES)))
                            }
                            None => *t,
                        };
                        store_f32(out.add(i * out_stride + v * LANES), y);
                    }
                }
            }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn matmul<const Q4: bool>(
            w: &Packed,
            x: &[f32],
            n: usize,
            bias: Option<&[f32]>,
            y: &mut [f32],
            s: &mut Scratch,
        ) {
            let format = w.format();
            let (outputs, cols, group) = (w.rows(), w.cols(), w_group(format));
            let (groups, blocks) = (cols.div_ceil(group), cols.div_ceil(X_BLOCK));
            let stride = groups * group;
            let data = w.as_bytes();
            let (size, group_size) = (panel_bytes(NR, cols, format), group_bytes(NR, format));
            let step = if n <= 2 {
                groups
            } else {
                BLOCKS * (X_BLOCK / group)
            };
            // SAFETY: every buffer is reserved for the largest index used; panels lie inside `data` by `byte_len`; y holds
            // n x outputs values, and a panel that sticks out over the last output goes through `s.acc` instead.
            unsafe {
                let q = s.x.reserve(n * stride).cast::<i8>();
                let scales = s.xs.reserve(n * (blocks + groups) * 4).cast::<f32>();
                let starts = scales.add(n * blocks).cast::<i32>();
                for i in 0..n {
                    let q = q.add(i * stride);
                    avx2::quantize_row(&x[i * cols..][..cols], q, scales.add(i * blocks));
                    let written = cols.next_multiple_of(CHUNK);
                    std::ptr::write_bytes(q.add(written), 0, stride - written);
                    for g in 0..groups {
                        let values = std::slice::from_raw_parts(q.add(g * group), group);
                        let sum: i32 = values.iter().map(|v| *v as i32).sum();
                        *starts.add(g * n + i) = -offset(format) * sum;
                    }
                }
                let x = Inputs {
                    q,
                    stride,
                    scales,
                    blocks,
                    starts,
                    n,
                };
                let spare = s.acc.reserve(n * NR * 4).cast::<f32>();
                for p in 0..outputs.div_ceil(NR) {
                    let panel = data.as_ptr().add(p * size);
                    let outs = (outputs - p * NR).min(NR);
                    let to = y.as_mut_ptr().add(p * NR);
                    let (out, out_stride) = if outs == NR { (to, outputs) } else { (spare, NR) };
                    let mut b = [0.0f32; NR];
                    if let Some(bias) = bias {
                        b[..outs].copy_from_slice(&bias[p * NR..][..outs]);
                    }
                    let mut from = 0;
                    while from < groups {
                        let here = step.min(groups - from);
                        let weights = panel.add(NR * 4 + from * group_size);
                        let next = weights.wrapping_add(here * group_size);
                        let calls = n.div_ceil($most_rows) * here;
                        let mut ahead = Ahead::new(
                            next,
                            step.min(groups) * group_size + NR * 4,
                            data.as_ptr_range().end,
                            calls,
                        );
                        let end = (from + here == groups).then_some((panel.cast::<f32>(), b.as_ptr()));
                        let (first, a) = (from == 0, &mut ahead);
                        let mut i = 0;
                        while i < n {
                            let out = out.add(i * out_stride);
                            macro_rules! take {
                                ($r:literal) => {{
                                    rows::<$r, Q4>(x, i, weights, from, here, out, out_stride, first, end, a);
                                    i += $r;
                                }};
                            }
                            match n - i {
                                8.. if $most_rows == 8 => take!(8),
                                4.. => take!(4),
                                3 => take!(3),
                                2 => take!(2),
                                _ => take!(1),
                            }
                        }
                        from += here;
                    }
                    if outs < NR {
                        for i in 0..n {
                            std::ptr::copy_nonoverlapping(spare.add(i * NR), to.add(i * outputs), outs);
                        }
                    }
                }
            }
        }
    };
}

/// One vector operation: a name, its arguments and what it stands for.
macro_rules! operations {
    ($features:tt; $($name:ident($($arg:ident: $type:ty),*) -> $out:ty = $body:expr;)*) => {
        $(
            #[inline]
            #[target_feature(enable = $features)]
            fn $name($($arg: $type),*) -> $out {
                $body
            }
        )*
    };
}

/// The same for operations that read or write memory: the caller guarantees one whole vector there.
macro_rules! memory_operations {
    ($features:tt; $($name:ident($($arg:ident: $type:ty),*) $(-> $out:ty)? = $body:expr;)*) => {
        $(
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn $name($($arg: $type),*) $(-> $out)? {
                // SAFETY: the caller guarantees one whole vector at the pointer.
                unsafe { $body }
            }
        )*
    };
}

mod wide {
    use super::*;

    type Ints = __m512i;
    const LANES: usize = 16;

    operations! { "avx2,fma,avx512f,avx512bw,avx512vnni";
        zero_f32() -> __m512 = _mm512_setzero_ps();
        set_f32(v: f32) -> __m512 = _mm512_set1_ps(v);
        set_i32(v: i32) -> Ints = _mm512_set1_epi32(v);
        low_halves() -> Ints = _mm512_set1_epi8(15);
        and(a: Ints, b: Ints) -> Ints = _mm512_and_si512(a, b);
        shift_4(a: Ints) -> Ints = _mm512_srli_epi16::<4>(a);
        add(a: Ints, b: Ints) -> Ints = _mm512_add_epi32(a, b);
        multiply(a: Ints, b: Ints) -> Ints = _mm512_mullo_epi32(a, b);
        add_products(sum: Ints, unsigned: Ints, signed: Ints) -> Ints = _mm512_dpbusd_epi32(sum, unsigned, signed);
        to_f32(a: Ints) -> __m512 = _mm512_cvtepi32_ps(a);
        multiply_add(a: __m512, b: __m512, c: __m512) -> __m512 = _mm512_fmadd_ps(a, b, c);
    }
    memory_operations! { "avx2,fma,avx512f,avx512bw,avx512vnni";
        load(p: *const u8) -> Ints = _mm512_loadu_si512(p.cast());
        load_i16(p: *const i16) -> Ints = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p.cast()));
        load_f32(p: *const f32) -> __m512 = _mm512_loadu_ps(p);
        store_f32(p: *mut f32, v: __m512) = _mm512_storeu_ps(p, v);
    }
    product!("avx2,fma,avx512f,avx512bw,avx512vnni", 8);
}

mod narrow {
    use super::*;

    type Ints = __m256i;
    const LANES: usize = 8;

    operations! { "avx2,fma,avxvnni";
        zero_f32() -> __m256 = _mm256_setzero_ps();
        set_f32(v: f32) -> __m256 = _mm256_set1_ps(v);
        set_i32(v: i32) -> Ints = _mm256_set1_epi32(v);
        low_halves() -> Ints = _mm256_set1_epi8(15);
        and(a: Ints, b: Ints) -> Ints = _mm256_and_si256(a, b);
        shift_4(a: Ints) -> Ints = _mm256_srli_epi16::<4>(a);
        add(a: Ints, b: Ints) -> Ints = _mm256_add_epi32(a, b);
        multiply(a: Ints, b: Ints) -> Ints = _mm256_mullo_epi32(a, b);
        add_products(sum: Ints, unsigned: Ints, signed: Ints) -> Ints = _mm256_dpbusd_avx_epi32(sum, unsigned, signed);
        to_f32(a: Ints) -> __m256 = _mm256_cvtepi32_ps(a);
        multiply_add(a: __m256, b: __m256, c: __m256) -> __m256 = _mm256_fmadd_ps(a, b, c);
    }
    memory_operations! { "avx2,fma,avxvnni";
        load(p: *const u8) -> Ints = _mm256_loadu_si256(p.cast());
        load_i16(p: *const i16) -> Ints = _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast()));
        load_f32(p: *const f32) -> __m256 = _mm256_loadu_ps(p);
        store_f32(p: *mut f32, v: __m256) = _mm256_storeu_ps(p, v);
    }
    product!("avx2,fma,avxvnni", 4);
}

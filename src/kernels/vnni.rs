//! x86-64 with VNNI, in two widths: AVX-512 VNNI (servers since Ice Lake, Zen 4) and AVX-VNNI (since Alder Lake, Zen 5).
//!
//! # The product
//!
//! `vpdpbusd` multiplies four unsigned by four signed bytes and adds the products to a 32-bit sum, so nothing has to be added
//! up in 16 bits first. The weights are the unsigned operand (`w + 8` for Q4, `w + 128` for Q8), the inputs the signed one: so
//! an input can come straight from memory, repeated for all outputs, and every row shares the work of splitting the nibbles.
//! What the shifted weights add too much is the same for all outputs, 8 or 128 times the sum of the inputs, and the sums start
//! from its negative.
//!
//! The kernel takes 12 rows. With 512 bits it takes two vectors of outputs at once, so two products share the load of an input:
//! AMD can load no more vectors than it can multiply. With 256 bits there are registers for only one. For 128 inputs, 32 outputs
//! and 12 rows of Q4 that is 768 products of 64 bytes, 96 operations to split nibbles and 76 to apply the scales. With two
//! 512-bit ports that is 104 multiply-adds per cycle on Intel, where all of it goes through these ports, and 117 on Zen 5. With
//! one port (or two of 256 bits) it is 59.
//!
//! The rows of such a group are stored interleaved, 4 inputs of each in turn, so the kernel reads them as one stream.
//!
//! # Memory layout
//!
//! Panels of 32 outputs, the same for both widths, so a packed file fits every CPU with VNNI. A panel starts with its `base`
//! values (32 x f32). Then comes one group of inputs after the other: its scales (32 x i16), then its weights, per step of 4
//! inputs 32 outputs x 4 weights. Q4 puts step 2k in the low nibbles and step 2k + 1 in the high nibbles. So a product reads a
//! panel from front to back, which counts when a single row waits for memory.

use super::avx2::{self, Ahead, CHUNK};
use super::*;
use std::arch::x86_64::*;

/// Names the packing of both backends.
const LAYOUT: &str = "vnni-4";

pub static AVX512: Backend = WIDE;

const WIDE: Backend = Backend {
    name: "avx512-vnni",
    layout: LAYOUT,
    byte_len,
    pack_quantized: pack,
    unpack_row,
    matmul: |w, x, n, bias, y, s| match w.format() {
        Format::F32 => (avx512::TABLE.matmul)(w, x, n, bias, y, s),
        // SAFETY: this backend is only handed out when `avx512_supported()` is true; `kernels::matmul` checked all sizes.
        Format::Q8 => unsafe { wide::matmul::<false>(w, x, n, bias, y, s) },
        // SAFETY: as above.
        Format::Q4 => unsafe { wide::matmul::<true>(w, x, n, bias, y, s) },
    },
    // The shortcut of AVX2 reads another layout.
    joins: |_, _| false,
    feed_forward: None,
    ..avx512::TABLE
};

/// The same with tiles for 4-bit weights and many rows.
pub static AMX: Backend = Backend {
    name: "avx512-amx",
    matmul: |w, x, n, bias, y, s| {
        let few = n % 16;
        let many = if few < amx::LEAST_ROWS { n - few } else { n };
        if w.format() != Format::Q4 || many == 0 {
            return (WIDE.matmul)(w, x, n, bias, y, s);
        }
        let (x, last_x) = x.split_at(many * w.cols());
        let (y, last_y) = y.split_at_mut(many * w.rows());
        // SAFETY: this backend is only handed out when `amx::supported()` is true; `kernels::matmul` checked all sizes.
        unsafe { amx::matmul(w, x, many, bias, y, s) };
        if many < n {
            (WIDE.matmul)(w, last_x, n - many, bias, last_y, s);
        }
    },
    ..WIDE
};

pub static AVX: Backend = Backend {
    name: "avx-vnni",
    layout: LAYOUT,
    byte_len,
    pack_quantized: pack,
    unpack_row,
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
    avx512::supported() && is_x86_feature_detected!("avx512vnni")
}

pub fn avx_supported() -> bool {
    avx2::supported() && is_x86_feature_detected!("avxvnni")
}

/// Whether the 512-bit backend is faster than AVX2 on this CPU: only where the whole program was measured and took clearly less
/// CPU time, 12 to 49% on these servers. A CPU can have the instructions and still lose with them: the first Intel generation that has them is known
/// to lower its clock a lot for 512-bit multiplications.
pub fn avx512_is_faster() -> bool {
    // SAFETY: every x86-64 CPU has this leaf. Newer compilers call the function safe.
    #[allow(unused_unsafe)]
    let version = unsafe { __cpuid(1).eax };
    avx512_supported() && measured(vendor(), version)
}

/// Whether tiles are faster still. The whole program was measured on Granite Rapids servers only.
pub fn amx_is_faster() -> bool {
    // SAFETY: as above.
    #[allow(unused_unsafe)]
    let version = unsafe { __cpuid(1).eax };
    amx::supported() && avx512_is_faster() && model_of(version) == 0xad
}

fn model_of(version: u32) -> u32 {
    (version >> 4 & 15) | (version >> 12 & 0xf0)
}

/// Twelve letters that name the maker of the CPU.
fn vendor() -> [u8; 12] {
    // SAFETY: as above.
    #[allow(unused_unsafe)]
    let name = unsafe { __cpuid(0) };
    let name = [name.ebx, name.edx, name.ecx].map(u32::to_le_bytes);
    name.as_flattened().try_into().expect("three times four letters")
}

/// The CPUs that were measured, by what `cpuid` says about them.
fn measured(vendor: [u8; 12], version: u32) -> bool {
    let family = (version >> 8 & 15) + (version >> 20 & 255);
    let model = model_of(version);
    match &vendor {
        // Servers with Zen 4 and with Zen 5. Desktops and laptops have other models, and some have narrower units.
        b"AuthenticAMD" => matches!((family, model), (0x19, 0x10..=0x1f) | (0x1a, 0..=0x0f)),
        // Ice Lake, Emerald Rapids and Granite Rapids servers. Ice Lake was only compared with older AVX2 kernels; against
        // today's its gain is calculated, 9 to 16%.
        b"GenuineIntel" => family == 6 && matches!(model, 0x6a | 0xcf | 0xad),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------------------------------------------------------

/// Outputs per panel.
pub(super) const NR: usize = 32;

/// Bytes of the `base` values, with which a panel starts.
pub(super) const BASE_BYTES: usize = NR * 4;
/// Bytes of the scales, with which a group starts.
pub(super) const SCALE_BYTES: usize = NR * 2;

/// Bytes of one group of inputs of one panel.
const fn group_bytes(format: Format) -> usize {
    let weights = w_group(format) * NR;
    SCALE_BYTES
        + if matches!(format, Format::Q4) {
            weights / 2
        } else {
            weights
        }
}

/// The same for one block. Inputs are filled up to whole blocks.
pub(super) const fn block_bytes(format: Format) -> usize {
    X_BLOCK / w_group(format) * group_bytes(format)
}

pub(super) fn panel_bytes(cols: usize, format: Format) -> usize {
    BASE_BYTES + cols.div_ceil(X_BLOCK) * block_bytes(format)
}

fn byte_len(rows: usize, cols: usize, format: Format) -> usize {
    match format {
        Format::F32 => (avx2::TABLE.byte_len)(rows, cols, format),
        _ => rows.div_ceil(NR) * panel_bytes(cols, format),
    }
}

/// What makes a weight unsigned.
const fn offset(format: Format) -> i32 {
    match format {
        Format::Q4 => 8,
        _ => 128,
    }
}

/// Where the scale of output `o` for input `c` stands in its panel.
fn scale_place(format: Format, o: usize, c: usize) -> usize {
    BASE_BYTES + c / w_group(format) * group_bytes(format) + o * 2
}

/// Where the weight of output `o` and input `c` stands in its panel, and how far it is shifted up.
fn place(format: Format, o: usize, c: usize) -> (usize, u32) {
    let (step, i) = (c % w_group(format) / 4, c % 4);
    let start = scale_place(format, 0, c) + SCALE_BYTES + o * 4 + i;
    match format {
        Format::Q4 => (start + step / 2 * NR * 4, step as u32 % 2 * 4),
        _ => (start + step * NR * 4, 0),
    }
}

fn pack(q: &Quantized, out: &mut [u8]) {
    let size = panel_bytes(q.cols, q.format);
    // Places for outputs and inputs that only fill up a panel keep zero scales, or meet inputs of zero.
    out.fill(0);
    for r in 0..q.rows {
        let (panel, o) = (&mut out[r / NR * size..][..size], r % NR);
        panel[o * 4..][..4].copy_from_slice(&q.base[r].to_le_bytes());
        for (g, sw) in q.sw[r * q.groups()..][..q.groups()].iter().enumerate() {
            panel[scale_place(q.format, o, g * w_group(q.format))..][..2].copy_from_slice(&sw.to_le_bytes());
        }
        for (c, w) in q.w[r * q.cols..][..q.cols].iter().enumerate() {
            let (at, shift) = place(q.format, o, c);
            panel[at] |= ((*w as i32 + offset(q.format)) as u8) << shift;
        }
    }
}

fn unpack_row(w: &Packed, row: usize, out: &mut [f32]) {
    let format = w.format();
    if format == Format::F32 {
        return (avx2::TABLE.unpack_row)(w, row, out);
    }
    let size = panel_bytes(w.cols(), format);
    let (panel, o) = (&w.as_bytes()[row / NR * size..][..size], row % NR);
    let base = f32::from_le_bytes(panel[o * 4..][..4].try_into().unwrap());
    for (c, v) in out.iter_mut().enumerate() {
        let at = scale_place(format, o, c);
        let sw = i16::from_le_bytes([panel[at], panel[at + 1]]);
        let (at, shift) = place(format, o, c);
        let stored = match format {
            Format::Q4 => panel[at] >> shift & 15,
            _ => panel[at],
        };
        *v = (stored as i32 - offset(format)) as f32 * (sw as f32 * base);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------------------------------------

/// Rows that go through the kernel together.
#[derive(Clone, Copy)]
struct Group {
    first: usize,
    rows: usize,
}

/// Cuts `n` rows into groups of at most `most`.
fn groups_of(n: usize, most: usize) -> impl Iterator<Item = Group> {
    let mut first = 0;
    std::iter::from_fn(move || {
        let rows = match (n - first).min(most) {
            r @ (0 | 1 | 2 | 4 | 6 | 8 | 12) => r,
            3 => 2,
            5 => 4,
            7 => 6,
            _ => 8,
        };
        first += rows;
        (rows > 0).then_some(Group {
            first: first - rows,
            rows,
        })
    })
}

/// The quantized inputs, `n` rows of `blocks` blocks.
#[derive(Clone, Copy)]
struct Inputs {
    /// Group after group. Within one, 4 inputs of each of its rows in turn.
    q: *const i8,
    blocks: usize,
    /// One per block, row after row.
    scales: *const f32,
    /// What the sums start from. Group after group, then for every group of weights one value for each row.
    starts: *const i32,
}

/// Quantizes all rows, works out the start values and stores the rows of a group interleaved.
#[target_feature(enable = "avx2,fma")]
unsafe fn prepare(
    x: &[f32],
    n: usize,
    cols: usize,
    format: Format,
    most: usize,
    quantize_row: unsafe fn(&[f32], *mut i8, *mut f32),
    s: &mut Scratch,
) -> Inputs {
    let blocks = cols.div_ceil(X_BLOCK);
    let stride = blocks * X_BLOCK;
    let weight_groups = stride / w_group(format);
    // SAFETY: `q` holds n rows and 4 more of `stride` bytes, `scales` n x blocks values and `starts` n x weight_groups.
    unsafe {
        let q = s.x.reserve((n + 4) * stride).cast::<i8>();
        let aside = q.add(n * stride);
        let scales = s.xs.reserve(n * (blocks + weight_groups) * 4).cast::<f32>();
        let starts = scales.add(n * blocks).cast::<i32>();
        for group in groups_of(n, most) {
            let to = q.add(group.first * stride);
            for i in (0..group.rows).step_by(4) {
                let here = (group.rows - i).min(4);
                let rows = if group.rows == 1 { to } else { aside };
                for r in 0..here {
                    let (row, q) = (group.first + i + r, rows.add(r * stride));
                    quantize_row(&x[row * cols..][..cols], q, scales.add(row * blocks));
                    let written = cols.next_multiple_of(CHUNK);
                    std::ptr::write_bytes(q.add(written), 0, stride - written);
                    for g in 0..weight_groups {
                        let sum = sum_of(q.add(g * w_group(format)), w_group(format));
                        let at = group.first * weight_groups + g * group.rows + i + r;
                        *starts.add(at) = -offset(format) * sum;
                    }
                }
                if group.rows > 1 {
                    interleave(aside.cast(), here, stride / 4, to.cast::<i32>().add(i), group.rows);
                }
            }
        }
        Inputs {
            q,
            blocks,
            scales,
            starts,
        }
    }
}

/// The sum of `len` bytes, a multiple of 32.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_of(q: *const i8, len: usize) -> i32 {
    let (zero, flip) = (_mm256_setzero_si256(), _mm256_set1_epi8(-128));
    let mut sum = zero;
    for i in (0..len).step_by(32) {
        // SAFETY: the caller guarantees `len` bytes.
        let v = unsafe { _mm256_loadu_si256(q.add(i).cast()) };
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(_mm256_xor_si256(v, flip), zero));
    }
    let sum = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    let sum = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
    _mm_cvtsi128_si32(sum) - 128 * len as i32
}

/// `to[step * stride + r] = from[r * steps + step]` for up to 4 rows. `steps` is a multiple of 4.
#[target_feature(enable = "avx2,fma")]
unsafe fn interleave(from: *const i32, rows: usize, steps: usize, to: *mut i32, stride: usize) {
    // SAFETY: the caller provides `rows` rows of `steps` values, and as many places in `to`.
    unsafe {
        if rows < 4 {
            for r in 0..rows {
                for step in 0..steps {
                    *to.add(step * stride + r) = *from.add(r * steps + step);
                }
            }
            return;
        }
        for step in (0..steps).step_by(4) {
            let row = |r: usize| _mm_loadu_si128(from.add(r * steps + step).cast());
            let (a, b) = (_mm_unpacklo_epi32(row(0), row(1)), _mm_unpackhi_epi32(row(0), row(1)));
            let (c, d) = (_mm_unpacklo_epi32(row(2), row(3)), _mm_unpackhi_epi32(row(2), row(3)));
            let turned = [
                _mm_unpacklo_epi64(a, c),
                _mm_unpackhi_epi64(a, c),
                _mm_unpacklo_epi64(b, d),
                _mm_unpackhi_epi64(b, d),
            ];
            for (i, v) in turned.into_iter().enumerate() {
                _mm_storeu_si128(to.add((step + i) * stride).cast(), v);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------------------------------------

/// Most rows of Q4 in one call of the kernel.
const ROWS: usize = 12;
/// Blocks of inputs that all outputs see before the next ones come, from 8 rows on. The sums of the outputs wait in `y` until then.
/// That is dear: 6 blocks of 64 rows would stay in the first-level cache, but taking all 30 of the larger model's widest matrix at
/// once makes that model 2 to 3% faster, and 10% with AMX.
pub(super) const BLOCKS: usize = 32;
/// Weights of one panel for the blocks in use, and what belongs to them.
#[derive(Clone, Copy)]
struct Weights {
    blocks: *const u8,
    /// `base` and bias, applied with the last store.
    end: Option<(*const f32, *const f32)>,
}

/// Where the outputs of a panel go: row i starts at `t + i * stride`.
#[derive(Clone, Copy)]
struct Out {
    t: *mut f32,
    stride: usize,
}

/// The product, written once for both widths. The including module provides the vector operations.
macro_rules! product {
    ($features:tt) => {
        /// One block of inputs for `R` rows and `V` vectors of outputs: the sums I of the module text above, as f32. Every sum
        /// adds up in `U` registers in turn, because one can only take a new product every 3 to 6 cycles.
        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn block<const R: usize, const V: usize, const U: usize, const Q4: bool>(
            q: *const i32,
            starts: *const i32,
            w: *const u8,
            o: usize,
        ) -> [[Floats; V]; R] {
            // SAFETY: the caller provides a block of R interleaved rows, the start values of its groups, and one block of
            // one panel, of which the vectors from output o on are used.
            unsafe {
                let mut out = [[zero_f32(); V]; R];
                if Q4 {
                    let low = low_halves();
                    let mut sums = [[[zero(); U]; V]; R];
                    for (i, sums) in sums.iter_mut().enumerate() {
                        for sums in sums {
                            sums[0] = set_i32(*starts.add(i));
                        }
                    }
                    // Two steps of 8 inputs in turn, so that it is known beforehand which register takes which product.
                    for k in 0..X_BLOCK / 16 {
                        for half in 0..2 {
                            let k = k * 2 + half;
                            let (mut even, mut odd) = ([zero(); V], [zero(); V]);
                            for v in 0..V {
                                let both = load(w.add(SCALE_BYTES + (k * NR + o + v * LANES) * 4));
                                even[v] = and(both, low);
                                odd[v] = and(shift_4(both), low);
                            }
                            let (a, b) = (half * 2 % U, (half * 2 + 1) % U);
                            for (i, sums) in sums.iter_mut().enumerate() {
                                let x = set_i32(*q.add(k * 2 * R + i));
                                for (sums, w) in sums.iter_mut().zip(even) {
                                    sums[a] = add_products(sums[a], w, x);
                                }
                                let x = set_i32(*q.add((k * 2 + 1) * R + i));
                                for (sums, w) in sums.iter_mut().zip(odd) {
                                    sums[b] = add_products(sums[b], w, x);
                                }
                            }
                        }
                    }
                    // Both factors are whole numbers below 2^24, so this rounds once, as the conversion of their product does.
                    for v in 0..V {
                        let scales = to_f32(load_i16(w.cast::<i16>().add(o + v * LANES)));
                        for (out, sums) in out.iter_mut().zip(&sums) {
                            let mut sum = sums[v][0];
                            for more in &sums[v][1..] {
                                sum = add(sum, *more);
                            }
                            out[v] = multiply_f32(to_f32(sum), scales);
                        }
                    }
                } else {
                    const { assert!(Q4 || V == 1) };
                    let mut sums = [zero(); R];
                    let steps = w_group(Format::Q8) / 4;
                    for g in 0..X_BLOCK / w_group(Format::Q8) {
                        let mut parts = [zero(); R];
                        for (i, part) in parts.iter_mut().enumerate() {
                            *part = set_i32(*starts.add(g * R + i));
                        }
                        let w = w.add(g * group_bytes(Format::Q8));
                        for k in 0..steps {
                            let w = load(w.add(SCALE_BYTES + (k * NR + o) * 4));
                            for (i, part) in parts.iter_mut().enumerate() {
                                *part = add_products(*part, w, set_i32(*q.add((g * steps + k) * R + i)));
                            }
                        }
                        let scales = load_i16(w.cast::<i16>().add(o));
                        for (sum, part) in sums.iter_mut().zip(parts) {
                            *sum = add(*sum, multiply(part, scales));
                        }
                    }
                    for (out, sum) in out.iter_mut().zip(sums) {
                        out[0] = to_f32(sum);
                    }
                }
                out
            }
        }

        /// The rows of one group through blocks `from..to` of one panel, `V` vectors of outputs at a time.
        #[target_feature(enable = $features)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn rows<const R: usize, const V: usize, const U: usize, const Q4: bool>(
            x: Inputs,
            first: usize,
            w: Weights,
            from: usize,
            to: usize,
            out: Out,
            ahead: &mut Ahead,
        ) {
            let format = if Q4 { Format::Q4 } else { Format::Q8 };
            let groups = X_BLOCK / w_group(format);
            // SAFETY: `matmul` hands over ranges that cover R rows, starting with `first`, and all these blocks.
            unsafe {
                let q = x.q.add(first * x.blocks * X_BLOCK).cast::<i32>();
                let starts = x.starts.add(first * x.blocks * groups);
                for o in (0..NR).step_by(LANES * V) {
                    let mut t = [[zero_f32(); V]; R];
                    if from > 0 {
                        for (i, t) in t.iter_mut().enumerate() {
                            for (v, t) in t.iter_mut().enumerate() {
                                *t = load_f32(out.t.add(i * out.stride + o + v * LANES));
                            }
                        }
                    }
                    for b in from..to {
                        let sums = block::<R, V, U, Q4>(
                            q.add(b * X_BLOCK / 4 * R),
                            starts.add(b * groups * R),
                            w.blocks.add((b - from) * block_bytes(format)),
                            o,
                        );
                        for (i, (t, sums)) in t.iter_mut().zip(sums).enumerate() {
                            let scale = set_f32(*x.scales.add((first + i) * x.blocks + b));
                            for (t, sum) in t.iter_mut().zip(sums) {
                                *t = multiply_add(sum, scale, *t);
                            }
                        }
                        ahead.fetch();
                    }
                    for (i, t) in t.into_iter().enumerate() {
                        for (v, t) in t.into_iter().enumerate() {
                            let o = o + v * LANES;
                            let y = match w.end {
                                Some((base, bias)) => multiply_add(t, load_f32(base.add(o)), load_f32(bias.add(o))),
                                None => t,
                            };
                            store_f32(out.t.add(i * out.stride + o), y);
                        }
                    }
                }
            }
        }

        /// One or two rows of Q4 through a whole panel, two vectors of outputs at a time. They mostly wait for weights from
        /// memory, and on AMD this plain loop with one sum per output takes less time then than `rows`.
        #[target_feature(enable = $features)]
        unsafe fn few_rows<const R: usize>(x: Inputs, w: Weights, out: Out, ahead: &mut Ahead) {
            // SAFETY: `matmul` hands over R rows, the first ones, and all blocks of one panel.
            unsafe {
                let low = low_halves();
                for o in (0..NR).step_by(LANES * 2) {
                    let mut t = [[zero_f32(); 2]; R];
                    for b in 0..x.blocks {
                        let w = w.blocks.add(b * block_bytes(Format::Q4));
                        let q = x.q.cast::<i32>().add(b * X_BLOCK / 4 * R);
                        let mut sums = [[zero(); 2]; R];
                        for (i, sums) in sums.iter_mut().enumerate() {
                            *sums = [set_i32(*x.starts.add(b * R + i)); 2];
                        }
                        for k in 0..X_BLOCK / 8 {
                            let at = w.add(SCALE_BYTES + (k * NR + o) * 4);
                            let both = [load(at), load(at.add(LANES * 4))];
                            let even = [and(both[0], low), and(both[1], low)];
                            let odd = [and(shift_4(both[0]), low), and(shift_4(both[1]), low)];
                            for (i, sums) in sums.iter_mut().enumerate() {
                                let first = set_i32(*q.add(k * 2 * R + i));
                                let second = set_i32(*q.add((k * 2 + 1) * R + i));
                                sums[0] = add_products(add_products(sums[0], even[0], first), odd[0], second);
                                sums[1] = add_products(add_products(sums[1], even[1], first), odd[1], second);
                            }
                        }
                        let scales = w.cast::<i16>().add(o);
                        let scales = [load_i16(scales), load_i16(scales.add(LANES))];
                        for (i, (t, sums)) in t.iter_mut().zip(&sums).enumerate() {
                            let scale = set_f32(*x.scales.add(i * x.blocks + b));
                            t[0] = multiply_add(to_f32(multiply(sums[0], scales[0])), scale, t[0]);
                            t[1] = multiply_add(to_f32(multiply(sums[1], scales[1])), scale, t[1]);
                        }
                        ahead.fetch();
                    }
                    for (i, t) in t.into_iter().enumerate() {
                        for (v, t) in t.into_iter().enumerate() {
                            let o = o + v * LANES;
                            let y = match w.end {
                                Some((base, bias)) => multiply_add(t, load_f32(base.add(o)), load_f32(bias.add(o))),
                                None => t,
                            };
                            store_f32(out.t.add(i * out.stride + o), y);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = $features)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn matmul<const Q4: bool>(
            w: &Packed,
            x: &[f32],
            n: usize,
            bias: Option<&[f32]>,
            y: &mut [f32],
            s: &mut Scratch,
        ) {
            let format = w.format();
            let (outputs, cols) = (w.rows(), w.cols());
            let size = panel_bytes(cols, format);
            let (data, panels) = (w.as_bytes(), outputs.div_ceil(NR));
            // Q8 needs a second register for each row.
            let most = if Q4 { ROWS } else { Q8_ROWS };
            // SAFETY: `prepare` reserves what it writes; panels lie inside `data` by `byte_len`; y holds n x outputs values, and
            // a panel that sticks out over the last output goes through `spare` instead.
            unsafe {
                let x = prepare(x, n, cols, format, most, quantize_row, s);
                let spare = s.acc.reserve(n * NR * 4).cast::<f32>();
                let step = if n < 8 { x.blocks } else { BLOCKS };
                let count = groups_of(n, most).count() * NR / LANES / if Q4 { VECTORS } else { 1 };
                for from in (0..x.blocks).step_by(step) {
                    let to = (from + step).min(x.blocks);
                    for p in 0..panels {
                        let panel = data.as_ptr().add(p * size);
                        let outs = (outputs - p * NR).min(NR);
                        let out = if outs == NR {
                            Out {
                                t: y.as_mut_ptr().add(p * NR),
                                stride: outputs,
                            }
                        } else {
                            Out { t: spare, stride: NR }
                        };
                        let mut b = [0.0f32; NR];
                        if let Some(bias) = bias {
                            b[..outs].copy_from_slice(&bias[p * NR..][..outs]);
                        }
                        let part = Weights {
                            blocks: panel.add(BASE_BYTES + from * block_bytes(format)),
                            end: (to == x.blocks).then_some((panel.cast(), b.as_ptr())),
                        };
                        // While these weights are in use, fetch the ones that come next, spread evenly over the work. What comes
                        // first in the next panel is its `base`.
                        let data_end = data.as_ptr_range().end;
                        let (mut next, skipped) = match p + 1 < panels {
                            true => (panel.wrapping_add(size), from),
                            false if to < x.blocks => (data.as_ptr(), to),
                            false => (data_end, 0),
                        };
                        if skipped > 0 {
                            _mm_prefetch::<_MM_HINT_T0>(next.cast());
                            _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(64).cast());
                            next = next.wrapping_add(BASE_BYTES + skipped * block_bytes(format));
                        }
                        let bytes = (to - from) * block_bytes(format) + BASE_BYTES;
                        let mut ahead = Ahead::new(next, bytes, data_end, count * (to - from));
                        // With 256 bits there are too few registers for it.
                        if Q4 && VECTORS == 2 && n <= 2 {
                            match n {
                                1 => few_rows::<1>(x, part, out, &mut ahead),
                                _ => few_rows::<2>(x, part, out, &mut ahead),
                            }
                            continue;
                        }
                        for group in groups_of(n, most) {
                            let out = Out {
                                t: out.t.add(group.first * out.stride),
                                ..out
                            };
                            let (first, a) = (group.first, &mut ahead);
                            macro_rules! take {
                                ($r:literal, $u:literal) => {
                                    if Q4 {
                                        rows::<$r, VECTORS, $u, true>(x, first, part, from, to, out, a)
                                    } else {
                                        rows::<$r, 1, 1, false>(x, first, part, from, to, out, a)
                                    }
                                };
                            }
                            match group.rows {
                                1 => take!(1, 4),
                                2 => take!(2, 4),
                                4 => take!(4, 2),
                                6 => take!(6, 2),
                                8 => take!(8, 1),
                                _ => take!(12, 1),
                            }
                        }
                    }
                }
                let whole = outputs / NR * NR;
                for i in 0..n {
                    let to = y.as_mut_ptr().add(i * outputs + whole);
                    std::ptr::copy_nonoverlapping(spare.add(i * NR), to, outputs - whole);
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
    use super::avx512::quantize_row;
    use super::*;

    type Ints = __m512i;
    type Floats = __m512;
    const LANES: usize = 16;
    /// Vectors of outputs that Q4 takes at once.
    const VECTORS: usize = 2;
    const Q8_ROWS: usize = 8;

    operations! { "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni";
        zero() -> Ints = _mm512_setzero_si512();
        zero_f32() -> Floats = _mm512_setzero_ps();
        set_f32(v: f32) -> Floats = _mm512_set1_ps(v);
        set_i32(v: i32) -> Ints = _mm512_set1_epi32(v);
        low_halves() -> Ints = _mm512_set1_epi8(15);
        and(a: Ints, b: Ints) -> Ints = _mm512_and_si512(a, b);
        shift_4(a: Ints) -> Ints = _mm512_srli_epi16::<4>(a);
        add(a: Ints, b: Ints) -> Ints = _mm512_add_epi32(a, b);
        multiply(a: Ints, b: Ints) -> Ints = _mm512_mullo_epi32(a, b);
        add_products(sum: Ints, unsigned: Ints, signed: Ints) -> Ints = _mm512_dpbusd_epi32(sum, unsigned, signed);
        to_f32(a: Ints) -> Floats = _mm512_cvtepi32_ps(a);
        multiply_f32(a: Floats, b: Floats) -> Floats = _mm512_mul_ps(a, b);
        multiply_add(a: Floats, b: Floats, c: Floats) -> Floats = _mm512_fmadd_ps(a, b, c);
    }
    memory_operations! { "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni";
        load(p: *const u8) -> Ints = _mm512_loadu_si512(p.cast());
        load_i16(p: *const i16) -> Ints = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p.cast()));
        load_f32(p: *const f32) -> Floats = _mm512_loadu_ps(p);
        store_f32(p: *mut f32, v: Floats) = _mm512_storeu_ps(p, v);
    }
    product!("avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni");
}

mod narrow {
    use super::avx2::quantize_row;
    use super::*;

    type Ints = __m256i;
    type Floats = __m256;
    const LANES: usize = 8;
    const VECTORS: usize = 1;
    const Q8_ROWS: usize = 6;

    operations! { "avx2,fma,avxvnni";
        zero() -> Ints = _mm256_setzero_si256();
        zero_f32() -> Floats = _mm256_setzero_ps();
        set_f32(v: f32) -> Floats = _mm256_set1_ps(v);
        set_i32(v: i32) -> Ints = _mm256_set1_epi32(v);
        low_halves() -> Ints = _mm256_set1_epi8(15);
        and(a: Ints, b: Ints) -> Ints = _mm256_and_si256(a, b);
        shift_4(a: Ints) -> Ints = _mm256_srli_epi16::<4>(a);
        add(a: Ints, b: Ints) -> Ints = _mm256_add_epi32(a, b);
        multiply(a: Ints, b: Ints) -> Ints = _mm256_mullo_epi32(a, b);
        add_products(sum: Ints, unsigned: Ints, signed: Ints) -> Ints = _mm256_dpbusd_avx_epi32(sum, unsigned, signed);
        to_f32(a: Ints) -> Floats = _mm256_cvtepi32_ps(a);
        multiply_f32(a: Floats, b: Floats) -> Floats = _mm256_mul_ps(a, b);
        multiply_add(a: Floats, b: Floats, c: Floats) -> Floats = _mm256_fmadd_ps(a, b, c);
    }
    memory_operations! { "avx2,fma,avxvnni";
        load(p: *const u8) -> Ints = _mm256_loadu_si256(p.cast());
        load_i16(p: *const i16) -> Ints = _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast()));
        load_f32(p: *const f32) -> Floats = _mm256_loadu_ps(p);
        store_f32(p: *mut f32, v: Floats) = _mm256_storeu_ps(p, v);
    }
    product!("avx2,fma,avxvnni");
}

//! The f32 half of the AVX-512 backend: attention, depthwise convolution and the vector helpers in 512 bits.
//!
//! Every function gives the same bits as its AVX2 version. A chain of multiply-adds does not care how many outputs stand beside
//! each other, and where values are added up across a vector, that still happens in 8 lanes and in the same order. Layouts are
//! those of AVX2 too: its panels of 16 are one vector here.
//!
//! Products of f32 weights and anything not listed in `TABLE` stay with AVX2.

use super::avx2::{self, largest, sum8};
use super::*;
use std::arch::x86_64::*;

/// What `vnni` builds its 512-bit backend on.
pub(super) const TABLE: Backend = Backend {
    // SAFETY (all below): the backend is only handed out when `supported()` is true, and `Backend`'s methods checked all sizes.
    gemm_f32: |m, n, k, a, sa, b, sb, c, sc, s| unsafe { gemm(m, n, k, a, sa, b, sb, c, sc, s) },
    depthwise_9: |x, t, ch, k, b, y| unsafe { depthwise(x, t, ch, k, b, y) },
    weighted_sum_9: |rows, k, b, y| unsafe { sum_rows(&rows.map(|r| r.as_ptr()), 0, k, b, y) },
    silu: |x| unsafe { silu(x) },
    swiglu: |g, u, y| unsafe { swiglu(g, u, y) },
    glu: |x, g, y| unsafe { glu(x, g, y) },
    softmax_rows: |x, cols| unsafe { softmax_rows(x, cols) },
    rms_norm: |x, w, eps, y| unsafe { rms_norm(x, w, eps, y) },
    add_scaled: |y, x, a| unsafe { add_scaled(y, x, a) },
    rotate: |x, c, s| unsafe { rotate(x, c, s) },
    exp: |x| unsafe { exp(x) },
    attention: |packed, t, head, q, q_stride, n, seen, s| unsafe {
        attention(packed, t, head, q, q_stride, n, seen, s)
    },
    ..avx2::TABLE
};

pub(super) fn supported() -> bool {
    avx2::supported()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
}

/// The first `n` lanes, for `n` up to 16.
fn first(n: usize) -> __mmask16 {
    ((1u32 << n) - 1) as __mmask16
}

/// Applies `$f` to 16 values at a time: `y[i] = f(a[i], b[i])`. For the last few, `$fill` stands in the lanes without a value.
macro_rules! map16 {
    ($len:expr, $a:expr, $b:expr, $y:expr, $fill:expr, $f:expr) => {{
        let (len, a, b, y): (usize, *const f32, *const f32, *mut f32) = ($len, $a, $b, $y);
        let mut i = 0;
        while i + 16 <= len {
            _mm512_storeu_ps(y.add(i), $f(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i))));
            i += 16;
        }
        if i < len {
            let (some, fill) = (first(len - i), _mm512_set1_ps($fill));
            let (va, vb) = (
                _mm512_mask_loadu_ps(fill, some, a.add(i)),
                _mm512_mask_loadu_ps(fill, some, b.add(i)),
            );
            _mm512_mask_storeu_ps(y.add(i), some, $f(va, vb));
        }
    }};
}

// ---------------------------------------------------------------------------------------------------------------------------
// Inputs of the quantized products
// ---------------------------------------------------------------------------------------------------------------------------

/// The same as `avx2::quantize_row`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) unsafe fn quantize_row(x: &[f32], q: *mut i8, xs: *mut f32) {
    let (blocks, rest) = x.as_chunks::<X_BLOCK>();
    // SAFETY: the caller provides x.len() rounded up to whole chunks in `q` and one f32 per block in `xs`.
    unsafe {
        let abs = _mm512_set1_epi32(0x7fff_ffff);
        let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        for (b, block) in blocks.iter().enumerate() {
            let load = |i: usize| _mm512_loadu_ps(block.as_ptr().add(i * 16));
            // Without their sign, floats order like integers, with infinity and then NaN on top.
            let mut m = [_mm512_setzero_si512(); 2];
            for i in 0..8 {
                m[i % 2] = _mm512_max_epi32(m[i % 2], _mm512_and_si512(abs, _mm512_castps_si512(load(i))));
            }
            let m = f32::from_bits(_mm512_reduce_max_epi32(_mm512_max_epi32(m[0], m[1])) as u32);
            let q = q.add(b * X_BLOCK);
            if !m.is_finite() || m < 1e-30 {
                std::ptr::write_bytes(q, 0, X_BLOCK);
                *xs.add(b) = if m.is_finite() { 0.0 } else { f32::NAN };
                continue;
            }
            *xs.add(b) = m / 127.0;
            let inv = _mm512_set1_ps(127.0 / m);
            for half in 0..2 {
                let v = |i: usize| _mm512_cvtps_epi32(_mm512_mul_ps(load(half * 4 + i), inv));
                let (a, b) = (_mm512_packs_epi32(v(0), v(1)), _mm512_packs_epi32(v(2), v(3)));
                let bytes = _mm512_permutexvar_epi32(order, _mm512_packs_epi16(a, b));
                _mm512_storeu_si512(q.add(half * 64).cast(), bytes);
            }
        }
        if !rest.is_empty() {
            avx2::quantize_row(rest, q.add(blocks.len() * X_BLOCK), xs.add(blocks.len()));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// f32 products and attention
// ---------------------------------------------------------------------------------------------------------------------------

/// Outputs per panel of prepared keys and values.
const NR: usize = 16;
/// Inputs handled before moving on to the next rows: three panels of 128 x 16 values are 24 KB.
const KC: usize = 128;
/// Rows of queries that share one buffer of scores.
const ATTENTION_ROWS: usize = 24;

/// Where the outputs go: row i starts at `t + i * stride`.
#[derive(Clone, Copy)]
struct Out {
    t: *mut f32,
    stride: usize,
}

/// c += a * W for `R` rows and `P` panels, `panel` values apart, over `k` inputs; `start` starts from zero.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn panel_rows<const R: usize, const P: usize>(
    a: *const f32,
    a_stride: usize,
    w: *const f32,
    panel: usize,
    k: usize,
    c: Out,
    start: bool,
) {
    // SAFETY: the caller provides k inputs for each row, k x 16 weights in each panel, and 16 * P values per row of c.
    unsafe {
        let mut t = [[_mm512_setzero_ps(); P]; R];
        if !start {
            for (i, t) in t.iter_mut().enumerate() {
                for (p, t) in t.iter_mut().enumerate() {
                    *t = _mm512_loadu_ps(c.t.add(i * c.stride + p * NR));
                }
            }
        }
        for j in 0..k {
            let mut line = [_mm512_setzero_ps(); P];
            for (p, line) in line.iter_mut().enumerate() {
                *line = _mm512_loadu_ps(w.add(p * panel + j * NR));
            }
            for (i, t) in t.iter_mut().enumerate() {
                let x = _mm512_set1_ps(*a.add(i * a_stride + j));
                for (t, w) in t.iter_mut().zip(line) {
                    *t = _mm512_fmadd_ps(x, w, *t);
                }
            }
        }
        for (i, t) in t.iter().enumerate() {
            for (p, t) in t.iter().enumerate() {
                _mm512_storeu_ps(c.t.add(i * c.stride + p * NR), *t);
            }
        }
    }
}

/// c = a * W for one row and `P` panels. `used` lists the inputs that are not zero, if somebody has looked.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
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
        let mut t = [_mm512_setzero_ps(); P];
        let mut step = |j: usize| {
            let x = _mm512_set1_ps(*a.add(j));
            for (p, t) in t.iter_mut().enumerate() {
                *t = _mm512_fmadd_ps(x, _mm512_loadu_ps(w.add(p * panel + j * NR)), *t);
            }
        };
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
            _mm512_storeu_ps(c.add(p * NR), *t);
        }
    }
}

/// `m` rows a through all panels: c = a * W, with c in rows of whole panels.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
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
    let size = k * NR;
    let mut p = 0;
    // SAFETY: the caller provides m rows of k inputs, all panels, and m rows of 16 * panels outputs.
    unsafe {
        while p < panels {
            let (w, to) = (w.add(p * size), c.t.add(p * NR));
            if m == 1 {
                p += match panels - p {
                    8.. => (one_row::<8>(a, w, size, k, used, to), 8).1,
                    6.. => (one_row::<6>(a, w, size, k, used, to), 6).1,
                    4.. => (one_row::<4>(a, w, size, k, used, to), 4).1,
                    2.. => (one_row::<2>(a, w, size, k, used, to), 2).1,
                    _ => (one_row::<1>(a, w, size, k, used, to), 1).1,
                };
                continue;
            }
            let wide = (panels - p).min(3);
            for j in (0..k).step_by(KC) {
                let (a, w, depth) = (a.add(j), w.add(j * NR), (k - j).min(KC));
                let mut i = 0;
                while i < m {
                    let a = a.add(i * a_stride);
                    let c = Out {
                        t: to.add(i * c.stride),
                        ..c
                    };
                    macro_rules! take {
                        ($r:literal) => {{
                            match wide {
                                3 => panel_rows::<$r, 3>(a, a_stride, w, size, depth, c, j == 0),
                                2 => panel_rows::<$r, 2>(a, a_stride, w, size, depth, c, j == 0),
                                _ => panel_rows::<$r, 1>(a, a_stride, w, size, depth, c, j == 0),
                            }
                            i += $r;
                        }};
                    }
                    match m - i {
                        8.. => take!(8),
                        4.. => take!(4),
                        2.. => take!(2),
                        _ => take!(1),
                    }
                }
            }
            p += wide;
        }
    }
}

/// Softmax of one row, with weights below 2^-30 of the largest set to zero.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn attention_weights(row: &mut [f32]) {
    // SAFETY: as for `softmax`.
    unsafe { softmax(row, -20.79) }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    mut seen: Option<&mut [f32]>,
    s: &mut Scratch,
) {
    if t == 0 || head == 0 {
        (0..n).for_each(|r| q[r * q_stride..][..head].fill(0.0));
        return;
    }
    let (frames, outputs) = (t.next_multiple_of(NR), head.next_multiple_of(NR));
    let (keys, values) = packed.split_at(frames * head);
    let rows = ATTENTION_ROWS.min(n);
    // SAFETY: `Backend::attention` checked packed, q and seen. The scores hold `rows` x frames values, `wide` rows x outputs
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
            through_panels(m, q, q_stride, keys.as_ptr(), head, frames / NR, None, to);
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
            through_panels(m, scores, frames, values.as_ptr(), t, outputs / NR, list, to);
            if outputs != head {
                for r in 0..m {
                    std::ptr::copy_nonoverlapping(wide.add(r * outputs), q.add(r * q_stride), head);
                }
            }
        }
    }
}

/// c = a * B for `V` vectors of columns, of which the last one has `some` lanes.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn columns<const V: usize>(
    k: usize,
    a: *const f32,
    b: *const f32,
    b_stride: usize,
    some: __mmask16,
    c: *mut f32,
) {
    // SAFETY: the caller provides k values in a, and k rows of this many columns in b.
    unsafe {
        let mut t = [_mm512_setzero_ps(); V];
        for l in 0..k {
            let (x, b) = (_mm512_set1_ps(*a.add(l)), b.wrapping_add(l * b_stride));
            for (v, t) in t.iter_mut().enumerate() {
                let b = b.wrapping_add(v * 16);
                let b = if v + 1 == V {
                    _mm512_maskz_loadu_ps(some, b)
                } else {
                    _mm512_loadu_ps(b)
                };
                *t = _mm512_fmadd_ps(x, b, *t);
            }
        }
        for (v, t) in t.iter().enumerate() {
            let some = if v + 1 == V { some } else { 0xffff };
            _mm512_mask_storeu_ps(c.wrapping_add(v * 16), some, *t);
        }
    }
}

/// One or two rows of A read B where it is, which is what the decoder needs. The rest is AVX2's.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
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
    if m > 2 {
        return (avx2::TABLE.gemm_f32)(m, n, k, a, a_stride, b, b_stride, c, c_stride, s);
    }
    for i in 0..m {
        let c = &mut c[i * c_stride..][..n];
        let mut j = 0;
        while j < n {
            let vectors = (n - j).div_ceil(16);
            // SAFETY: `Backend::gemm_f32` checked that row i of a and c exists, and all of b; the mask cuts off what lies
            // beyond column n.
            unsafe {
                let (a, b) = (a.as_ptr().wrapping_add(i * a_stride), b.as_ptr().wrapping_add(j));
                let (c, some) = (c.as_mut_ptr().add(j), |v: usize| first((n - j - (v - 1) * 16).min(16)));
                j += 16
                    * match vectors {
                        8.. => (columns::<8>(k, a, b, b_stride, some(8), c), 8).1,
                        4.. => (columns::<4>(k, a, b, b_stride, some(4), c), 4).1,
                        2.. => (columns::<2>(k, a, b, b_stride, some(2), c), 2).1,
                        _ => (columns::<1>(k, a, b, b_stride, some(1), c), 1).1,
                    };
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Depthwise conv
// ---------------------------------------------------------------------------------------------------------------------------

/// y[c] = bias[c] + sum over i of rows[i][c] * kernel[(from + i) * channels + c]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn sum_rows(rows: &[*const f32], from: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    let channels = y.len();
    let mut c = 0;
    // SAFETY: every row holds `channels` values and the kernel 9 x channels; c stays below channels, and the mask cuts off
    // what lies beyond.
    unsafe {
        while c + 64 <= channels {
            let mut s = [_mm512_setzero_ps(); 4];
            for (v, s) in s.iter_mut().enumerate() {
                *s = _mm512_loadu_ps(bias.as_ptr().add(c + v * 16));
            }
            for (i, row) in rows.iter().enumerate() {
                let k = kernel.as_ptr().add((from + i) * channels + c);
                for (v, s) in s.iter_mut().enumerate() {
                    let x = _mm512_loadu_ps(row.add(c + v * 16));
                    *s = _mm512_fmadd_ps(x, _mm512_loadu_ps(k.add(v * 16)), *s);
                }
            }
            for (v, s) in s.iter().enumerate() {
                _mm512_storeu_ps(y.as_mut_ptr().add(c + v * 16), *s);
            }
            c += 64;
        }
        while c < channels {
            let some = first((channels - c).min(16));
            let mut s = _mm512_maskz_loadu_ps(some, bias.as_ptr().add(c));
            for (i, row) in rows.iter().enumerate() {
                let k = kernel.as_ptr().add((from + i) * channels + c);
                let x = _mm512_maskz_loadu_ps(some, row.add(c));
                s = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(some, k), s);
            }
            _mm512_mask_storeu_ps(y.as_mut_ptr().add(c), some, s);
            c += 16;
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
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

// ---------------------------------------------------------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------------------------------------------------------

/// The same operations as `exp8` of AVX2.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
fn exp16(x: __m512) -> __m512 {
    let c = |v: f32| _mm512_set1_ps(v);
    let x = _mm512_max_ps(_mm512_min_ps(x, c(88.37)), c(-87.33));
    let shifted = _mm512_fmadd_ps(x, c(std::f32::consts::LOG2_E), c(12_582_912.0));
    let n = _mm512_sub_ps(shifted, c(12_582_912.0));
    let r = _mm512_fnmadd_ps(n, c(std::f32::consts::LN_2), x);
    let mut p = c(8.290_272e-3);
    for k in [4.189_816e-2, 0.166_676_39, 0.499_991_48, 0.999_999_7, 1.0] {
        p = _mm512_fmadd_ps(p, r, c(k));
    }
    let two_n = _mm512_slli_epi32::<23>(_mm512_castps_si512(shifted));
    _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(p), two_n))
}

/// x / (1 + e^-g), so silu for x = g.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
fn times_sigmoid(x: __m512, g: __m512) -> __m512 {
    let e = exp16(_mm512_xor_ps(g, _mm512_set1_ps(-0.0)));
    _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0), e))
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn silu(x: &mut [f32]) {
    let p = x.as_mut_ptr();
    // SAFETY (this and the helpers below): map16 stays inside the common length, which the callers checked.
    unsafe { map16!(x.len(), p, p, p, 0.0f32, |x, g| times_sigmoid(x, g)) }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    unsafe {
        map16!(y.len(), gate.as_ptr(), up.as_ptr(), y.as_mut_ptr(), 0.0f32, |g, u| {
            _mm512_mul_ps(times_sigmoid(g, g), u)
        })
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    unsafe {
        map16!(y.len(), x.as_ptr(), gate.as_ptr(), y.as_mut_ptr(), 0.0f32, |x, g| {
            times_sigmoid(x, g)
        })
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn exp(x: &mut [f32]) {
    let p = x.as_mut_ptr();
    unsafe { map16!(x.len(), p, p, p, 0.0f32, |x, _| exp16(x)) }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn add_scaled(y: &mut [f32], x: &[f32], a: f32) {
    let a = _mm512_set1_ps(a);
    let p = y.as_mut_ptr();
    unsafe { map16!(x.len(), x.as_ptr(), p, p, 0.0f32, |x, y| _mm512_fmadd_ps(x, a, y)) }
}

/// Softmax of one row. Weights below e^`least` of the largest become zero.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn softmax(row: &mut [f32], least: f32) {
    let (top, least) = (_mm512_set1_ps(largest(row)), _mm512_set1_ps(least));
    let mut sum = _mm256_setzero_ps();
    let p = row.as_mut_ptr();
    // SAFETY: map16 stays inside the row. What it fills in is -infinity, so it adds nothing to the sum.
    unsafe {
        map16!(row.len(), p, p, p, f32::NEG_INFINITY, |x, _| {
            let below = _mm512_sub_ps(x, top);
            let kept = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(below, least);
            let e = _mm512_maskz_mov_ps(kept, exp16(below));
            // Two times 8 lanes, in the order of the AVX2 version: the same bits.
            sum = _mm256_add_ps(sum, _mm512_castps512_ps256(e));
            sum = _mm256_add_ps(sum, _mm512_extractf32x8_ps::<1>(e));
            e
        });
        let scale = _mm512_set1_ps(1.0 / sum8(sum));
        map16!(row.len(), p, p, p, 0.0f32, |x, _| _mm512_mul_ps(x, scale));
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_exact_mut(cols) {
        // SAFETY: this function has the same features. Below e^-80 the scale would lead to denormal numbers, which are slow.
        unsafe { softmax(row, -80.0) };
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    let d = weight.len();
    for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        // Four sums of 8 lanes, two in each vector.
        let mut s = [_mm512_setzero_ps(); 2];
        let (whole, rest) = x.as_chunks::<32>();
        for v in whole {
            for (i, s) in s.iter_mut().enumerate() {
                // SAFETY: v is 32 values.
                let v = unsafe { _mm512_loadu_ps(v.as_ptr().add(i * 16)) };
                *s = _mm512_fmadd_ps(v, v, *s);
            }
        }
        let pair = |s: __m512| _mm256_add_ps(_mm512_castps512_ps256(s), _mm512_extractf32x8_ps::<1>(s));
        let sum = sum8(_mm256_add_ps(pair(s[0]), pair(s[1])));
        let sum = sum + rest.iter().map(|v| v * v).sum::<f32>();
        let f = _mm512_set1_ps(1.0 / (sum / d as f32 + eps).sqrt());
        // SAFETY: x, weight and y all hold d values here.
        unsafe {
            map16!(d, x.as_ptr(), weight.as_ptr(), y.as_mut_ptr(), 0.0f32, |x, w| {
                _mm512_mul_ps(_mm512_mul_ps(x, f), w)
            })
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (a, b) = x.split_at_mut(half);
    for i in (0..half).step_by(16) {
        let some = first((half - i).min(16));
        // SAFETY: a, b, cos and sin all hold `half` values, and the mask cuts off what lies beyond.
        unsafe {
            let (va, vb) = (
                _mm512_maskz_loadu_ps(some, a.as_ptr().add(i)),
                _mm512_maskz_loadu_ps(some, b.as_ptr().add(i)),
            );
            let (c, s) = (
                _mm512_maskz_loadu_ps(some, cos.as_ptr().add(i)),
                _mm512_maskz_loadu_ps(some, sin.as_ptr().add(i)),
            );
            _mm512_mask_storeu_ps(
                a.as_mut_ptr().add(i),
                some,
                _mm512_fmsub_ps(va, c, _mm512_mul_ps(vb, s)),
            );
            _mm512_mask_storeu_ps(
                b.as_mut_ptr().add(i),
                some,
                _mm512_fmadd_ps(vb, c, _mm512_mul_ps(va, s)),
            );
        }
    }
}

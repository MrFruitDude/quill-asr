//! Attention over keys and values that are kept in half precision, for the decoder. It makes them once per clip and reads the keys
//! again for every word, from memory, because they do not fit any cache. Half as many bytes take half the room and half the
//! time to read. The sums are still f32.
//!
//! The order is that of the f32 version: panels of 16 frames for the keys, panels of 16 outputs for the values.

use super::*;

pub static BACKEND: Backend = Backend {
    name: "avx2-half",
    attention_len: len,
    // SAFETY (both): the backend is only handed out when `supported()` is true, and `Backend`'s methods checked all sizes.
    attention_pack: |k, k_stride, v, v_stride, part, t, head, packed| unsafe {
        pack(k, k_stride, v, v_stride, part, t, head, packed)
    },
    attention: |packed, t, head, q, q_stride, n, seen, s| unsafe {
        attention(packed, t, head, q, q_stride, n, seen, s)
    },
    ..TABLE
};

pub fn supported() -> bool {
    super::supported() && is_x86_feature_detected!("f16c")
}

/// Two halves per f32. Both products of `attention_len` are even.
fn len(t: usize, head: usize) -> usize {
    attention_len(t, head) / 2
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    // SAFETY: two halves lie in one f32 and are aligned to less, and every bit pattern is valid on both sides.
    let packed = unsafe { std::slice::from_raw_parts_mut(packed.as_mut_ptr().cast::<u16>(), packed.len() * 2) };
    let (keys, values) = packed.split_at_mut(t.next_multiple_of(NR_F) * head);
    // Frames are counted from the start of the part, as k and v are.
    let n = part.len();
    let panels = keys
        .chunks_exact_mut((NR_F * head).max(1))
        .skip(part.start / NR_F)
        .take(n.div_ceil(NR_F));
    // Up to 8 dimensions of 16 frames, turned.
    let mut turned = [0f32; 8 * NR_F];
    for (p, panel) in panels.enumerate() {
        for d in (0..head).step_by(8) {
            let dims = (head - d).min(8);
            for half in 0..2 {
                let first = p * NR_F + half * 8;
                if dims == 8 && first + 8 <= n {
                    let (from, to) = (&k[first * k_stride + d..], &mut turned[half * 8..]);
                    // SAFETY: frames first to first + 7 exist, with 8 more values each, and `turned` has 8 rows of 16.
                    unsafe { turn_8x8(from.as_ptr(), k_stride, to.as_mut_ptr(), NR_F) };
                    continue;
                }
                for row in 0..dims {
                    for j in 0..8 {
                        let frame = first + j;
                        turned[row * NR_F + half * 8 + j] = if frame < n { k[frame * k_stride + d + row] } else { 0.0 };
                    }
                }
            }
            let size = dims * NR_F;
            // SAFETY: F16C is there, see `supported`.
            unsafe { f32_to_f16(&turned[..size], &mut panel[d * NR_F..][..size]) };
        }
    }
    for (p, panel) in values.chunks_exact_mut((NR_F * t).max(1)).enumerate() {
        let from = p * NR_F;
        let width = head.saturating_sub(from).min(NR_F);
        let mut row = [0f32; NR_F];
        for (i, to) in panel.as_chunks_mut::<NR_F>().0[part.clone()].iter_mut().enumerate() {
            row[..width].copy_from_slice(&v[i * v_stride + from..][..width]);
            // SAFETY: as above.
            unsafe { f32_to_f16(&row, to) };
        }
    }
}

/// As the f32 version of the same name.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn one_row<const P: usize>(
    a: *const f32,
    w: *const u16,
    panel: usize,
    k: usize,
    used: Option<&[u32]>,
    c: *mut f32,
) {
    // SAFETY: the caller provides k inputs, P panels of k x 16 halves, 16 * P outputs, and indices below k.
    unsafe {
        let mut t = [[_mm256_setzero_ps(); 2]; P];
        let mut step = |j: usize| {
            let x = _mm256_broadcast_ss(&*a.add(j));
            for (p, t) in t.iter_mut().enumerate() {
                let w = w.add(p * panel + j * NR_F);
                t[0] = _mm256_fmadd_ps(x, _mm256_cvtph_ps(_mm_loadu_si128(w.cast())), t[0]);
                t[1] = _mm256_fmadd_ps(x, _mm256_cvtph_ps(_mm_loadu_si128(w.add(8).cast())), t[1]);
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
            _mm256_storeu_ps(c.add(p * NR_F), t[0]);
            _mm256_storeu_ps(c.add(p * NR_F + 8), t[1]);
        }
    }
}

/// `m` rows a through all panels: c = a * W, with c in rows of whole panels. Several rows share the work of making a panel f32
/// again, in `wide`, which has room for one.
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn through_panels(
    m: usize,
    a: *const f32,
    a_stride: usize,
    w: *const u16,
    k: usize,
    panels: usize,
    used: Option<&[u32]>,
    c: Out,
    wide: *mut f32,
) {
    let size = k * NR_F;
    // SAFETY: the caller provides m rows of k inputs, all panels, m rows of 16 * panels outputs, and 16 * k values at `wide`.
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
            let halves = std::slice::from_raw_parts(w.add(p * size), size);
            f16_to_f32(halves, std::slice::from_raw_parts_mut(wide, size));
            for j in (0..k).step_by(KC_F) {
                f32_panel(
                    m,
                    a.add(j),
                    a_stride,
                    wide.add(j * NR_F),
                    (k - j).min(KC_F),
                    c,
                    j == 0,
                    None,
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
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
    let keys = packed.as_ptr().cast::<u16>();
    // SAFETY: `Backend::attention` checked packed, q and seen, so `packed` holds frames * head keys and then t * outputs values. A
    // panel of either has at most 16 * max(t, head) values. `attend` does not touch `s.x`.
    unsafe {
        let values = keys.add(frames * head);
        let wide = s.x.reserve(NR_F * t.max(head) * 4).cast::<f32>();
        attend(
            t,
            head,
            q,
            q_stride,
            n,
            seen,
            s,
            |m, a, stride, to| through_panels(m, a, stride, keys, head, frames / NR_F, None, to, wide),
            |m, a, stride, used, to| through_panels(m, a, stride, values, t, outputs / NR_F, used, to, wide),
        );
    }
}

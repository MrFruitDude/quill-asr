//! Products of 4-bit weights with AMX, the matrix unit of Intel servers since Sapphire Rapids. Same layout and same bits as
//! `vnni`, which also does everything else on these CPUs.
//!
//! One `tdpbssd` multiplies 16 rows of 64 inputs by the weights of 16 outputs, 16,384 multiply-adds, and takes 16 cycles. Two
//! 512-bit ports manage 2,048 in that time. The unit only knows bytes, so the nibbles are unpacked on the way, for one
//! panel and up to 32 rows at a time.
//!
//! The tiles only do the whole numbers of one block of inputs. What comes out is stored, and AVX-512 applies the scales. While
//! the tiles work on one block, the vector ports unpack the next one and finish the one before.
//!
//! Rust has no stable intrinsics for tiles, so these few instructions are in assembly. Linux wants to be asked once before a
//! process uses them, because they make its saved state 8 KB larger.

use super::avx2::CHUNK;
use super::avx512::quantize_row;
use super::vnni::{BASE_BYTES, NR, SCALE_BYTES, block_bytes, panel_bytes};
use super::*;
use std::arch::asm;
use std::arch::x86_64::*;

/// Rows of inputs in one tile, and outputs: half a panel.
const TILE: usize = 16;
/// Bytes of one tile: 16 rows of 64.
const TILE_BYTES: usize = 1024;
/// Fewer rows than this are not worth a tile.
pub(super) const LEAST_ROWS: usize = 4;
/// Blocks of inputs that stay in the first-level cache while all outputs pass by.
const BLOCKS: usize = 6;

pub(super) fn supported() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    *FOUND.get_or_init(|| vnni::avx512_supported() && is_x86_feature_detected!("gfni") && has_tiles() && allowed())
}

/// The CPU has tiles with products of bytes, and the system saves them when it switches between threads.
fn has_tiles() -> bool {
    // SAFETY: every CPU with AVX-512 has leaf 7 and, once the system has switched AVX on, `xgetbv`.
    #[allow(unused_unsafe)]
    unsafe {
        let found = __cpuid_count(7, 0).edx;
        let saved: u32;
        asm!("xgetbv", in("ecx") 0, out("eax") saved, out("edx") _, options(nomem, nostack, preserves_flags));
        found >> 24 & 0b11 == 0b11 && saved >> 17 & 0b11 == 0b11
    }
}

/// Asks Linux for the use of tiles, for all threads of this process.
#[cfg(target_os = "linux")]
fn allowed() -> bool {
    const ARCH_PRCTL: i64 = 158;
    const REQUEST_PERMISSION: i64 = 0x1023;
    const TILE_DATA: i64 = 18;
    let answer: i64;
    // SAFETY: a system call without pointers; the registers it changes are declared.
    unsafe {
        asm!("syscall", inlateout("rax") ARCH_PRCTL => answer, in("rdi") REQUEST_PERMISSION, in("rsi") TILE_DATA,
            out("rcx") _, out("r11") _, options(nostack));
    }
    answer == 0
}

#[cfg(not(target_os = "linux"))]
fn allowed() -> bool {
    false
}

/// Shapes of the tiles, as the CPU wants them: palette 1, and for all eight tiles 64 bytes a row (16 bits each, from byte 16
/// on) and 16 rows (8 bits each, from byte 48 on).
static SHAPES: [u8; 64] = {
    let mut s = [0; 64];
    s[0] = 1;
    let mut tile = 0;
    while tile < 8 {
        s[16 + tile * 2] = 64;
        s[48 + tile] = TILE as u8;
        tile += 1;
    }
    s
};

/// Working memory for one panel and 32 rows. Weights and sums exist twice, for the block at work and the one beside it.
#[repr(C, align(64))]
struct Work {
    /// Per block: first the weights of the first 16 outputs, two tiles, then those of the others.
    weights: [[u8; 4 * TILE_BYTES]; 2],
    /// Per block: rows 0-15 and 16-31 of the first 16 outputs, then of the others.
    sums: [[i32; TILE_BYTES]; 2],
    /// Two vectors for each row.
    t: [f32; 2 * TILE * NR],
}

/// Turns the nibbles of one block, two weights in every byte, into four tiles of signed bytes.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,gfni")]
unsafe fn unpack(nibbles: *const u8, soon: *const u8, to: *mut u8) {
    // Bit by bit: the lower three bits of a nibble stay, and all higher ones become the opposite of its fourth. That takes the
    // 8 away that was added when the weights were packed.
    let low = _mm512_set1_epi64(0x0102_0408_0808_0808);
    let high = _mm512_set1_epi64(0x1020_4080_8080_8080);
    for k in 0..X_BLOCK / 8 {
        for v in 0..2 {
            // SAFETY: the caller provides 2 KB of nibbles and room for 4 KB. Prefetching never faults.
            unsafe {
                let at = k * 128 + v * 64;
                _mm_prefetch::<_MM_HINT_T0>(soon.wrapping_add(at).cast());
                let both = _mm512_loadu_si512(nibbles.add(at).cast());
                let to = to.add(v * 2 * TILE_BYTES + k * 128).cast::<__m512i>();
                _mm512_storeu_si512(to, _mm512_gf2p8affine_epi64_epi8::<0xf8>(both, low));
                _mm512_storeu_si512(to.add(1), _mm512_gf2p8affine_epi64_epi8::<0xf8>(both, high));
            }
        }
    }
}

/// One block of inputs, 16 or 32 rows, times the weights of one panel.
#[inline]
unsafe fn tiles(two: bool, x: [*const i8; 2], weights: *const u8, sums: *mut i32) {
    // SAFETY: the caller has loaded `SHAPES` and provides two tiles of inputs per group of rows, four of weights and four of
    // sums. Tiles hold nothing before or after.
    unsafe {
        if two {
            asm!(
                "tilezero tmm0",
                "tilezero tmm1",
                "tilezero tmm2",
                "tilezero tmm3",
                "tileloadd tmm4, [{x0} + {s}*1]",
                "tileloadd tmm6, [{w} + {s}*1]",
                "tdpbssd tmm0, tmm4, tmm6",
                "tileloadd tmm5, [{x1} + {s}*1]",
                "tdpbssd tmm1, tmm5, tmm6",
                "tileloadd tmm7, [{w} + {s}*1 + 2048]",
                "tdpbssd tmm2, tmm4, tmm7",
                "tdpbssd tmm3, tmm5, tmm7",
                "tileloadd tmm4, [{x0} + {s}*1 + 1024]",
                "tileloadd tmm6, [{w} + {s}*1 + 1024]",
                "tdpbssd tmm0, tmm4, tmm6",
                "tileloadd tmm5, [{x1} + {s}*1 + 1024]",
                "tdpbssd tmm1, tmm5, tmm6",
                "tileloadd tmm7, [{w} + {s}*1 + 3072]",
                "tdpbssd tmm2, tmm4, tmm7",
                "tdpbssd tmm3, tmm5, tmm7",
                "tilestored [{t} + {s}*1], tmm0",
                "tilestored [{t} + {s}*1 + 1024], tmm1",
                "tilestored [{t} + {s}*1 + 2048], tmm2",
                "tilestored [{t} + {s}*1 + 3072], tmm3",
                x0 = in(reg) x[0],
                x1 = in(reg) x[1],
                w = in(reg) weights,
                t = in(reg) sums,
                s = in(reg) 64usize,
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack, preserves_flags)
            );
        } else {
            asm!(
                "tilezero tmm0",
                "tilezero tmm2",
                "tileloadd tmm4, [{x0} + {s}*1]",
                "tileloadd tmm6, [{w} + {s}*1]",
                "tdpbssd tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{w} + {s}*1 + 2048]",
                "tdpbssd tmm2, tmm4, tmm7",
                "tileloadd tmm5, [{x0} + {s}*1 + 1024]",
                "tileloadd tmm6, [{w} + {s}*1 + 1024]",
                "tdpbssd tmm0, tmm5, tmm6",
                "tileloadd tmm7, [{w} + {s}*1 + 3072]",
                "tdpbssd tmm2, tmm5, tmm7",
                "tilestored [{t} + {s}*1], tmm0",
                "tilestored [{t} + {s}*1 + 2048], tmm2",
                x0 = in(reg) x[0],
                w = in(reg) weights,
                t = in(reg) sums,
                s = in(reg) 64usize,
                out("tmm0") _, out("tmm2") _, out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack, preserves_flags)
            );
        }
    }
}

/// t += round(sum * weight scale) * input scale, for `rows` rows of one panel.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,gfni")]
unsafe fn finish(
    rows: usize,
    sums: *const i32,
    weight_scales: *const i16,
    scales: *const f32,
    blocks: usize,
    t: *mut f32,
) {
    // SAFETY: the caller provides four tiles of sums, the scales of one panel, one input scale for every row, `blocks` apart,
    // and two vectors of t for every row.
    unsafe {
        let load = |p: *const i16| _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(p.cast())));
        let by = [load(weight_scales), load(weight_scales.add(TILE))];
        for i in 0..rows {
            let scale = _mm512_set1_ps(*scales.add(i * blocks));
            for (v, by) in by.iter().enumerate() {
                let sum = _mm512_loadu_si512(sums.add((v * 2 * TILE + i) * TILE).cast());
                let t = t.add((i * 2 + v) * TILE);
                // Two whole numbers below 2^24, so their product rounds once, like the conversion of a whole product.
                let sum = _mm512_mul_ps(_mm512_cvtepi32_ps(sum), *by);
                _mm512_storeu_ps(t, _mm512_fmadd_ps(sum, scale, _mm512_loadu_ps(t)));
            }
        }
    }
}

/// The lanes of a vector that starts with output `o` that are outputs.
fn lanes(outputs: usize, o: usize) -> __mmask16 {
    ((1u32 << outputs.saturating_sub(o).min(TILE)) - 1) as __mmask16
}

/// The product for Q4, for at least one row; rows are filled up to whole tiles.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,gfni")]
pub(super) unsafe fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch) {
    let (outputs, cols) = (w.rows(), w.cols());
    let size = panel_bytes(cols, Format::Q4);
    let (blocks, groups, panels) = (cols.div_ceil(X_BLOCK), n.div_ceil(TILE), outputs.div_ceil(NR));
    let stride = blocks * X_BLOCK;
    let data = w.as_bytes().as_ptr();
    // SAFETY: the inputs take groups x 16 rows of `stride` bytes and one more row aside, the scales n x blocks values. Panels lie
    // inside `data`; y holds n x outputs values, and masks cut off what a panel has beyond the last output.
    unsafe {
        let q = s.x.reserve((groups * TILE + 1) * stride).cast::<i8>();
        let aside = q.add(groups * TILE * stride);
        let scales = s.xs.reserve(n * blocks * 4).cast::<f32>();
        for i in 0..groups * TILE {
            if i < n {
                quantize_row(&x[i * cols..][..cols], aside, scales.add(i * blocks));
                let written = cols.next_multiple_of(CHUNK);
                std::ptr::write_bytes(aside.add(written), 0, stride - written);
            } else {
                std::ptr::write_bytes(aside, 0, stride);
            }
            // Tile after tile, 64 inputs of each row in turn.
            let to = q.add(i / TILE * TILE * stride + i % TILE * 64);
            for piece in 0..stride / 64 {
                let v = _mm512_loadu_si512(aside.add(piece * 64).cast());
                _mm512_storeu_si512(to.add(piece * TILE_BYTES).cast(), v);
            }
        }
        let work = &mut *s.panel.reserve(size_of::<Work>()).cast::<Work>();
        asm!("ldtilecfg [{}]", in(reg) SHAPES.as_ptr(), options(nostack, preserves_flags, readonly));
        for from in (0..blocks).step_by(BLOCKS) {
            let to = (from + BLOCKS).min(blocks);
            for p in 0..panels {
                let panel = data.add(p * size);
                let block = |b: usize| panel.add(BASE_BYTES + b * block_bytes(Format::Q4));
                for group in (0..groups).step_by(2) {
                    let (first, two) = (group * TILE, group + 1 < groups);
                    let rows = (n - first).min(if two { 2 * TILE } else { TILE });
                    let t = work.t.as_mut_ptr();
                    for i in 0..rows {
                        for v in 0..2 {
                            let o = p * NR + v * TILE;
                            let start = if from == 0 {
                                _mm512_setzero_ps()
                            } else {
                                _mm512_maskz_loadu_ps(
                                    lanes(outputs, o),
                                    y.as_ptr().wrapping_add((first + i) * outputs + o),
                                )
                            };
                            _mm512_storeu_ps(t.add((i * 2 + v) * TILE), start);
                        }
                    }
                    let prepare = |b: usize, to: *mut u8| {
                        // What the next panel needs here comes soon.
                        let nibbles = block(b).add(SCALE_BYTES);
                        unpack(nibbles, nibbles.wrapping_add(size), to);
                    };
                    let complete = |b: usize, sums: *const i32| {
                        finish(rows, sums, block(b).cast(), scales.add(first * blocks + b), blocks, t);
                    };
                    prepare(from, work.weights[from % 2].as_mut_ptr());
                    for b in from..to {
                        let x0 = q.add(first * stride + b * 2 * TILE_BYTES);
                        let x1 = x0.wrapping_add(TILE * stride);
                        tiles(
                            two,
                            [x0, x1],
                            work.weights[b % 2].as_ptr(),
                            work.sums[b % 2].as_mut_ptr(),
                        );
                        if b + 1 < to {
                            prepare(b + 1, work.weights[(b + 1) % 2].as_mut_ptr());
                        }
                        if b > from {
                            complete(b - 1, work.sums[(b - 1) % 2].as_ptr());
                        }
                    }
                    complete(to - 1, work.sums[(to - 1) % 2].as_ptr());
                    for v in 0..2 {
                        let o = p * NR + v * TILE;
                        let some = lanes(outputs, o);
                        let base = _mm512_loadu_ps(panel.cast::<f32>().add(v * TILE));
                        let bias = match bias {
                            Some(bias) => _mm512_maskz_loadu_ps(some, bias.as_ptr().wrapping_add(o)),
                            None => _mm512_setzero_ps(),
                        };
                        for i in 0..rows {
                            let mut sum = _mm512_loadu_ps(t.add((i * 2 + v) * TILE));
                            if to == blocks {
                                sum = _mm512_fmadd_ps(sum, base, bias);
                            }
                            _mm512_mask_storeu_ps(y.as_mut_ptr().wrapping_add((first + i) * outputs + o), some, sum);
                        }
                    }
                }
            }
        }
        asm!("tilerelease", options(nostack, nomem, preserves_flags));
    }
}

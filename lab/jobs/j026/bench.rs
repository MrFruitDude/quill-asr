//! What one core can read, and how close products of one to six rows come to it. Made-up weights, 40 MB, so nothing stays in the
//! cache from pass to pass unless a variant wants it to.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
#[path = "perf.rs"]
mod perf;
use perf::Counter;
use std::arch::x86_64::*;
use std::hint::black_box;

const COLS: usize = 1024;
const CHUNKS: usize = COLS / 32;
const BLOCKS: usize = COLS / 128;
const HEAD: usize = 512;
const PANEL: usize = HEAD + CHUNKS * 384;
const PANELS: usize = 3276;
const BYTES: usize = PANEL * PANELS;
const OUTS: usize = 256 * 24;

unsafe extern "C" {
    fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn madvise(a: *mut u8, n: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, off: i64, n: i64, advice: i32) -> i32;
}

fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        })
        .collect()
}

fn floats(n: usize, seed: u64) -> Vec<f32> {
    noise(n * 2, seed)
        .chunks(2)
        .map(|b| (b[0] as f32 + b[1] as f32 / 256.) / 128. - 1.)
        .collect()
}

/// Weights in the layout of the crate, with sane scales.
fn weights() -> Vec<u8> {
    let mut w = noise(BYTES, 7);
    for (p, panel) in w.chunks_exact_mut(PANEL).enumerate() {
        for i in 0..BLOCKS * 24 {
            let sw = 8000 + (panel[i * 2] as i16) * 30;
            panel[i * 2..][..2].copy_from_slice(&sw.to_le_bytes());
        }
        for o in 0..24 {
            panel[BLOCKS * 48 + o * 4..][..4].copy_from_slice(&(1e-6 * (1 + (p + o) % 7) as f32).to_le_bytes());
        }
    }
    w
}

/// Inputs of R rows, as the crate prepares them for the nibble kernel.
struct X {
    q: Vec<i8>,
    scales: Vec<f32>,
    surplus: Vec<i32>,
    n: usize,
}

fn inputs(n: usize) -> X {
    let q: Vec<i8> = noise(n * COLS, 3).iter().map(|b| (*b as i8).max(-127)).collect();
    let mut surplus = vec![0; CHUNKS * n];
    for i in 0..n {
        for g in 0..CHUNKS {
            let (mut a, mut b) = (0i32, 0i32);
            for (j, v) in q[i * COLS + g * 32..][..32].iter().enumerate() {
                if j % 4 < 2 { a += *v as i32 } else { b += *v as i32 }
            }
            surplus[g * n + i] = ((-8 * a) as i16 as u16 as u32 | ((-8 * b) as i16 as u16 as u32) << 16) as i32;
        }
    }
    X {
        q,
        scales: floats(n * BLOCKS, 9),
        surplus,
        n,
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_scales(sw: *const i16) -> __m256i {
    let v = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(sw.cast())) };
    _mm256_or_si256(v, _mm256_slli_epi32(v, 16))
}

/// 0 nothing, 1 first level, 2 second level, 3 past the caches
#[inline(always)]
unsafe fn fetch<const H: u8>(p: *const u8) {
    unsafe {
        match H {
            1 => _mm_prefetch::<_MM_HINT_T0>(p.cast()),
            2 => _mm_prefetch::<_MM_HINT_T1>(p.cast()),
            3 => _mm_prefetch::<_MM_HINT_NTA>(p.cast()),
            _ => {}
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn finish(t: &[[__m256; 3]], panel: *const u8, y: *mut f32) {
    unsafe {
        for (i, t) in t.iter().enumerate() {
            for (v, t) in t.iter().enumerate() {
                let base = _mm256_loadu_ps(panel.add(BLOCKS * 48).cast::<f32>().add(v * 8));
                _mm256_storeu_ps(y.add(i * OUTS + v * 8), _mm256_fmadd_ps(*t, base, _mm256_setzero_ps()));
            }
        }
    }
}

/// As the crate does it now: 8 outputs through a block, then the next 8, and a burst of early fetches after each.
#[target_feature(enable = "avx2,fma")]
unsafe fn now<const R: usize>(x: &X, panel: *const u8, y: *mut f32, lines: usize, end: *const u8) {
    unsafe {
        let low = _mm256_set1_epi8(15);
        let mut t = [[_mm256_setzero_ps(); 3]; R];
        let w = panel.add(HEAD);
        let mut next = panel.wrapping_add(PANEL);
        for b in 0..BLOCKS {
            for v in 0..3 {
                let w = w.add(b * 4 * 384 + v * 32);
                let scales = pair_scales(panel.cast::<i16>().add(b * 24 + v * 8));
                let mut sums = [_mm256_setzero_si256(); R];
                for g in 0..4 {
                    let mut pairs: [__m256i; R] =
                        std::array::from_fn(|i| _mm256_set1_epi32(*x.surplus.as_ptr().add((b * 4 + g) * x.n + i)));
                    for k in 0..4 {
                        let both = _mm256_loadu_si256(w.add(g * 384 + k * 96).cast());
                        let even = _mm256_and_si256(both, low);
                        let odd = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                        for (i, p) in pairs.iter_mut().enumerate() {
                            let x = x.q.as_ptr().add(i * COLS + b * 128 + g * 32 + k * 8).cast::<i32>();
                            let (x0, x1) = (
                                _mm256_set1_epi32(x.read_unaligned()),
                                _mm256_set1_epi32(x.add(1).read_unaligned()),
                            );
                            *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(even, x0));
                            *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(odd, x1));
                        }
                    }
                    for (s, p) in sums.iter_mut().zip(pairs) {
                        *s = _mm256_add_epi32(*s, _mm256_madd_epi16(p, scales));
                    }
                }
                for (i, t) in t.iter_mut().enumerate() {
                    let scale = _mm256_broadcast_ss(&*x.scales.as_ptr().add(i * BLOCKS + b));
                    t[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i]), scale, t[v]);
                }
                for _ in 0..lines {
                    if next < end {
                        _mm_prefetch::<_MM_HINT_T0>(next.cast());
                        next = next.wrapping_add(64);
                    }
                }
            }
        }
        finish(&t, panel, y);
    }
}

/// All 24 outputs of a step before the next step: the weights are read in the order in which they lie, with one early fetch
/// per line, `ahead` bytes in front.
#[target_feature(enable = "avx2,fma")]
unsafe fn straight<const R: usize, const H: u8>(x: &X, panel: *const u8, y: *mut f32, ahead: usize) {
    unsafe {
        let low = _mm256_set1_epi8(15);
        let mut t = [[_mm256_setzero_ps(); 3]; R];
        let mut w = panel.add(HEAD);
        for i in 0..HEAD / 64 {
            fetch::<H>(panel.wrapping_add(ahead + i * 64));
        }
        for b in 0..BLOCKS {
            let mut sums = [[_mm256_setzero_si256(); 3]; R];
            let scales: [__m256i; 3] = std::array::from_fn(|v| pair_scales(panel.cast::<i16>().add(b * 24 + v * 8)));
            for g in 0..4 {
                let mut pairs: [[__m256i; 3]; R] =
                    std::array::from_fn(|i| [_mm256_set1_epi32(*x.surplus.as_ptr().add((b * 4 + g) * x.n + i)); 3]);
                for k in 0..4 {
                    let at = [0, 128, 192, 320][k];
                    fetch::<H>(w.wrapping_add(ahead + at));
                    if k % 2 == 0 {
                        fetch::<H>(w.wrapping_add(ahead + at + 64));
                    }
                    for v in 0..3 {
                        let both = _mm256_loadu_si256(w.add(k * 96 + v * 32).cast());
                        let even = _mm256_and_si256(both, low);
                        let odd = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                        for (i, p) in pairs.iter_mut().enumerate() {
                            let x = x.q.as_ptr().add(i * COLS + b * 128 + g * 32 + k * 8).cast::<i32>();
                            let (x0, x1) = (
                                _mm256_set1_epi32(x.read_unaligned()),
                                _mm256_set1_epi32(x.add(1).read_unaligned()),
                            );
                            p[v] = _mm256_add_epi16(p[v], _mm256_maddubs_epi16(even, x0));
                            p[v] = _mm256_add_epi16(p[v], _mm256_maddubs_epi16(odd, x1));
                        }
                    }
                }
                for (s, p) in sums.iter_mut().zip(pairs) {
                    for v in 0..3 {
                        s[v] = _mm256_add_epi32(s[v], _mm256_madd_epi16(p[v], scales[v]));
                    }
                }
                w = w.add(384);
            }
            for (i, t) in t.iter_mut().enumerate() {
                let scale = _mm256_broadcast_ss(&*x.scales.as_ptr().add(i * BLOCKS + b));
                for v in 0..3 {
                    t[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i][v]), scale, t[v]);
                }
            }
        }
        finish(&t, panel, y);
    }
}

/// The present order with one early fetch per line inside the loop instead of bursts.
#[target_feature(enable = "avx2,fma")]
unsafe fn even<const R: usize, const H: u8>(x: &X, panel: *const u8, y: *mut f32, ahead: usize) {
    unsafe {
        let low = _mm256_set1_epi8(15);
        let mut t = [[_mm256_setzero_ps(); 3]; R];
        let w = panel.add(HEAD);
        for i in 0..HEAD / 64 {
            fetch::<H>(panel.wrapping_add(ahead + i * 64));
        }
        for b in 0..BLOCKS {
            for v in 0..3 {
                let start = w.add(b * 4 * 384);
                let w = start.add(v * 32);
                let scales = pair_scales(panel.cast::<i16>().add(b * 24 + v * 8));
                let mut sums = [_mm256_setzero_si256(); R];
                for g in 0..4 {
                    let mut pairs: [__m256i; R] =
                        std::array::from_fn(|i| _mm256_set1_epi32(*x.surplus.as_ptr().add((b * 4 + g) * x.n + i)));
                    // 24 lines per block in 12 steps.
                    fetch::<H>(start.wrapping_add(ahead + (v * 8 + g * 2) * 64));
                    for k in 0..4 {
                        let both = _mm256_loadu_si256(w.add(g * 384 + k * 96).cast());
                        let even = _mm256_and_si256(both, low);
                        let odd = _mm256_and_si256(_mm256_srli_epi16(both, 4), low);
                        for (i, p) in pairs.iter_mut().enumerate() {
                            let x = x.q.as_ptr().add(i * COLS + b * 128 + g * 32 + k * 8).cast::<i32>();
                            let (x0, x1) = (
                                _mm256_set1_epi32(x.read_unaligned()),
                                _mm256_set1_epi32(x.add(1).read_unaligned()),
                            );
                            *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(even, x0));
                            *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(odd, x1));
                        }
                        if k == 1 {
                            fetch::<H>(start.wrapping_add(ahead + (v * 8 + g * 2 + 1) * 64));
                        }
                    }
                    for (s, p) in sums.iter_mut().zip(pairs) {
                        *s = _mm256_add_epi32(*s, _mm256_madd_epi16(p, scales));
                    }
                }
                for (i, t) in t.iter_mut().enumerate() {
                    let scale = _mm256_broadcast_ss(&*x.scales.as_ptr().add(i * BLOCKS + b));
                    t[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i]), scale, t[v]);
                }
            }
        }
        finish(&t, panel, y);
    }
}

/// Reads `S` neighbouring pages side by side, line by line.
#[target_feature(enable = "avx2,fma")]
unsafe fn read<const S: usize, const H: u8>(from: *const u8, bytes: usize, ahead: usize) -> i32 {
    unsafe {
        let mut t = [_mm256_setzero_si256(); 4];
        for group in 0..bytes / (4096 * S) {
            let from = from.add(group * 4096 * S);
            for line in 0..64 {
                for s in 0..S {
                    let p = from.add(s * 4096 + line * 64);
                    fetch::<H>(p.wrapping_add(ahead));
                    let q = p.cast::<__m256i>();
                    t[s % 2 * 2] = _mm256_or_si256(t[s % 2 * 2], _mm256_loadu_si256(q));
                    t[s % 2 * 2 + 1] = _mm256_or_si256(t[s % 2 * 2 + 1], _mm256_loadu_si256(q.add(1)));
                }
            }
        }
        let t = _mm256_or_si256(_mm256_or_si256(t[0], t[1]), _mm256_or_si256(t[2], t[3]));
        _mm256_movemask_epi8(t)
    }
}

/// One row of 128 values times keys: 4 panels of 16 frames side by side, as in the crate, or one panel of 64 frames.
#[target_feature(enable = "avx2,fma")]
unsafe fn keys<const WIDE: bool, const H: u8>(q: &[f32], k: *const f32, c: *mut f32, ahead: usize) {
    unsafe {
        let mut t = [_mm256_setzero_ps(); 8];
        for j in 0..128 {
            let x = _mm256_broadcast_ss(&q[j]);
            for p in 0..4 {
                let w = if WIDE {
                    k.add(j * 64 + p * 16)
                } else {
                    k.add(p * 2048 + j * 16)
                };
                fetch::<H>(w.cast::<u8>().wrapping_add(ahead));
                t[p * 2] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w), t[p * 2]);
                t[p * 2 + 1] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w.add(8)), t[p * 2 + 1]);
            }
        }
        for (i, t) in t.iter().enumerate() {
            _mm256_storeu_ps(c.add(i * 8), *t);
        }
    }
}

/// The same in half precision, 64 frames in one straight stream.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn half_keys<const W: usize, const H: u8>(q: &[f32], k: *const u16, c: *mut f32, ahead: usize) {
    unsafe {
        let mut t = [_mm256_setzero_ps(); 8];
        for j in 0..128 {
            let x = _mm256_broadcast_ss(&q[j]);
            for p in 0..2 {
                fetch::<H>(k.add(j * 64 + p * 32).cast::<u8>().wrapping_add(ahead));
            }
            for (i, t) in t.iter_mut().enumerate() {
                *t = _mm256_fmadd_ps(x, _mm256_cvtph_ps(_mm_loadu_si128(k.add(j * 64 + i * 8).cast())), *t);
            }
        }
        for (i, t) in t.iter().enumerate() {
            _mm256_storeu_ps(c.add(i * 8), *t);
        }
    }
}

type Run<'a> = (String, f64, Box<dyn FnMut() + 'a>);

fn huge_kb(what: &str) -> u64 {
    let maps = std::fs::read_to_string("/proc/self/smaps").unwrap_or_default();
    maps.lines()
        .filter(|l| l.starts_with(what))
        .filter_map(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        .sum()
}

fn measure(title: &str, unit: &str, counter: &Counter, mut runs: Vec<Run>) {
    println!("\n{title}\n{:<44} {:>9} {:>9} {:>9}", "", unit, "median", "GB/s");
    let mut times = vec![vec![]; runs.len()];
    for pass in 0..4 {
        for (r, times) in runs.iter_mut().zip(&mut times) {
            r.2();
            for _ in 0..if pass == 0 { 2 } else { 4 } {
                let start = counter.read();
                r.2();
                times.push(counter.since(start));
            }
        }
    }
    for (r, mut times) in runs.iter().zip(times) {
        times.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (best, median) = (times[0], times[times.len() / 2]);
        println!(
            "{:<44} {:>9.2} {:>9.2} {:>9.1}",
            r.0,
            r.1 / best.0,
            r.1 / median.0,
            r.1 / best.1 / 1e9
        );
    }
}

macro_rules! hints {
    ($h:expr, $f:ident :: < $($c:tt),* > ( $($a:expr),* )) => {
        match $h { 0 => $f::<$($c,)* 0>($($a),*), 1 => $f::<$($c,)* 1>($($a),*), 2 => $f::<$($c,)* 2>($($a),*), _ => $f::<$($c,)* 3>($($a),*) }
    };
}

macro_rules! by_rows {
    ($r:expr, $R:ident => $e:expr) => {
        match $r {
            1 => { const $R: usize = 1; $e }
            2 => { const $R: usize = 2; $e }
            3 => { const $R: usize = 3; $e }
            4 => { const $R: usize = 4; $e }
            _ => { const $R: usize = 6; $e }
        }
    };
}

const HINTS: [&str; 4] = ["none", "L1", "L2", "NTA"];

unsafe fn product(kind: u8, r: usize, h: u8, x: &X, w: *const u8, panels: std::ops::Range<usize>, y: *mut f32, ahead: usize) {
    unsafe {
        let end = w.add(BYTES);
        for p in panels {
            let (panel, y) = (w.add(p * PANEL), y.add(p % 256 * 24));
            by_rows!(r, R => match kind {
                0 => now::<R>(x, panel, y, (PANEL as usize).div_ceil(64).div_ceil(24 * R.div_ceil(6)), end),
                1 => hints!(h, straight::<R>(x, panel, y, ahead)),
                _ => hints!(h, even::<R>(x, panel, y, ahead)),
            });
        }
    }
}

fn main() {
    let counter = Counter::new();
    let source = weights();
    let path = std::env::args().nth(1).expect("a file to write");
    std::fs::write(&path, &source).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    file.sync_all().unwrap();
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    let (small, huge, anonymous) = unsafe {
        // Two maps of one file: small pages, and large ones where the kernel can.
        posix_fadvise(fd, 0, 0, 4);
        let huge = mmap(std::ptr::null_mut(), BYTES, 1, 1, fd, 0);
        println!("huge map at {huge:?}, advice {}", madvise(huge, BYTES, 14));
        let start = counter.read();
        let sum: u64 = (0..BYTES).step_by(4096).map(|i| *huge.add(i) as u64).sum();
        println!(
            "first touch {:.4} CPU s ({sum}), file pages in 2 MB: {} kB",
            counter.since(start).1,
            huge_kb("FilePmdMapped")
        );
        let start = counter.read();
        let result = madvise(huge, BYTES, 25);
        println!(
            "collapse {result} ({}), {:.4} CPU s, now {} kB",
            std::io::Error::last_os_error(),
            counter.since(start).1,
            huge_kb("FilePmdMapped")
        );
        let small = mmap(std::ptr::null_mut(), BYTES, 1, 1, fd, 0);
        // An odd place in the address space keeps this map in small pages even if the file lies in large ones.
        madvise(small, BYTES, 15);
        let a = mmap(std::ptr::null_mut(), BYTES + (4 << 20), 3, 0x22, -1, 0);
        let a = a.add(a.align_offset(2 << 20));
        madvise(a, BYTES + (2 << 20), 14);
        std::ptr::copy_nonoverlapping(source.as_ptr(), a, BYTES);
        println!("anonymous 2 MB pages: {} kB", huge_kb("AnonHugePages"));
        (small as *const u8, huge as *const u8, a as *const u8)
    };
    drop(source);
    let start = counter.read();
    black_box(unsafe { (0..BYTES).step_by(4096).map(|i| *small.add(i) as u64).sum::<u64>() });
    println!(
        "small pages, first touch {:.4} CPU s; file in 2 MB after that: {} kB",
        counter.since(start).1,
        huge_kb("FilePmdMapped")
    );

    // Same bits?
    let xs: Vec<X> = [1, 2, 3, 4, 6].map(inputs).into();
    for x in &xs {
        let mut want = vec![0f32; 6 * OUTS];
        unsafe { product(0, x.n, 0, x, small, 0..200, want.as_mut_ptr(), 0) };
        assert!(want.iter().any(|v| *v != 0.));
        for kind in [1, 2] {
            let mut got = vec![0f32; 6 * OUTS];
            unsafe { product(kind, x.n, 1, x, small, 0..200, got.as_mut_ptr(), 2048) };
            assert!(
                want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "kind {kind}, {} rows",
                x.n
            );
        }
    }
    println!("all orders give the same bits");

    let bytes = BYTES / 32768 * 32768;
    let maps = [("4K", small), ("2M", huge), ("anon 2M", anonymous)];
    let mut runs: Vec<Run> = vec![];
    for (name, w) in maps {
        for (h, aheads) in [
            (0u8, &[0usize][..]),
            (1, &[512, 1024, 2048, 4096, 8192][..]),
            (2, &[1024, 2048, 4096, 8192, 16384][..]),
            (3, &[512, 1024, 2048, 4096][..]),
        ] {
            for &ahead in aheads {
                runs.push((
                    format!("{name}, {} {ahead}", HINTS[h as usize]),
                    bytes as f64,
                    Box::new(move || {
                        black_box(unsafe { hints!(h, read::<1>(w, bytes, ahead)) });
                    }),
                ));
            }
        }
        for (h, ahead) in [(0u8, 0), (1, 256), (1, 512), (1, 1024), (2, 1024)] {
            runs.push((
                format!("{name}, 2 pages at once, {} {ahead}", HINTS[h as usize]),
                bytes as f64,
                Box::new(move || {
                    black_box(unsafe { hints!(h, read::<2>(w, bytes, ahead)) });
                }),
            ));
            runs.push((
                format!("{name}, 4 pages at once, {} {ahead}", HINTS[h as usize]),
                bytes as f64,
                Box::new(move || {
                    black_box(unsafe { hints!(h, read::<4>(w, bytes, ahead)) });
                }),
            ));
        }
    }
    measure("1. Reading 40 MB, nothing else", "B/cycle", &counter, runs);

    // Keep a part in the last-level cache: read it the usual way, the rest past the caches.
    let mut runs: Vec<Run> = vec![];
    for keep in [0usize, 2, 4, 6, 8] {
        for ahead in [1024usize, 2048] {
            let keep = keep << 20;
            runs.push((
                format!("{} MB kept, rest NTA {ahead}", keep >> 20),
                bytes as f64,
                Box::new(move || {
                    black_box(unsafe {
                        read::<1, 1>(anonymous, keep, 1024) + read::<1, 3>(anonymous.add(keep), bytes - keep, ahead)
                    });
                }),
            ));
        }
    }
    for size in [2usize, 4, 6] {
        let size = size << 20;
        runs.push((
            format!("{} MB alone, L1 512", size >> 20),
            size as f64,
            Box::new(move || {
                black_box(unsafe { read::<1, 1>(anonymous, size, 512) });
            }),
        ));
    }
    measure(
        "2. The same with a part kept in the last-level cache",
        "B/cycle",
        &counter,
        runs,
    );

    let mut ys: Vec<Vec<f32>> = xs.iter().map(|_| vec![0f32; 6 * OUTS]).collect();
    let ys: Vec<*mut f32> = ys.iter_mut().map(|y| y.as_mut_ptr()).collect();
    let mut runs: Vec<Run> = vec![];
    for (x, &y) in xs.iter().zip(&ys) {
        let r = x.n;
        let units = (r * PANELS * COLS * 24) as f64;
        for (name, w) in maps {
            runs.push((
                format!("{r} rows, {name}, as now"),
                units,
                Box::new(move || unsafe { product(0, r, 0, x, w, 0..PANELS, y, 0) }),
            ));
            for (h, ahead) in [
                (0u8, 0usize),
                (1, 1024),
                (1, 2048),
                (1, 4096),
                (1, 8192),
                (2, 2048),
                (2, 8192),
                (3, 1024),
                (3, 2048),
            ] {
                if name == "anon 2M" && h != 1 {
                    continue;
                }
                if r < 6 {
                    runs.push((
                        format!("{r} rows, {name}, straight, {} {ahead}", HINTS[h as usize]),
                        units,
                        Box::new(move || unsafe { product(1, r, h, x, w, 0..PANELS, y, ahead) }),
                    ));
                }
                if h == 1 {
                    runs.push((
                        format!("{r} rows, {name}, by 8, {} {ahead}", HINTS[h as usize]),
                        units,
                        Box::new(move || unsafe { product(2, r, h, x, w, 0..PANELS, y, ahead) }),
                    ));
                }
            }
        }
        // Three panels again and again: all in the first or second level.
        for (kind, name) in [(0u8, "as now"), (1, "straight"), (2, "by 8")] {
            runs.push((
                format!("{r} rows, in the cache, {name}"),
                units,
                Box::new(move || {
                    for _ in 0..PANELS / 2 {
                        unsafe { product(kind, r, 0, x, small, 0..2, y, 0) };
                    }
                }),
            ));
        }
    }
    measure(
        "3. Products (GB/s means G multiply-adds per second here)",
        "MAC/cycle",
        &counter,
        runs,
    );

    // Keys of the cross-attention: 40 MB of them pass by. Every number is a normal one, read as f32 and as two halves.
    let numbers = unsafe { std::slice::from_raw_parts_mut(anonymous as *mut u32, BYTES / 4) };
    numbers.iter_mut().for_each(|v| *v = *v & 0x3fff_3fff | 0x3000_3000);
    let q = floats(128, 5);
    let mut c = [0f32; 64];
    let c = c.as_mut_ptr();
    let groups = BYTES / 32768;
    let mut runs: Vec<Run> = vec![];
    for (h, ahead) in [(0u8, 0usize), (1, 256), (1, 512), (1, 1024), (1, 2048), (1, 4096)] {
        let q = &q;
        runs.push((
            format!("4 panels, {} {ahead}", HINTS[h as usize]),
            bytes as f64,
            Box::new(move || {
                (0..groups).for_each(|g| unsafe { hints!(h, keys::<false>(q, anonymous.add(g * 32768).cast(), c, ahead)) });
            }),
        ));
        runs.push((
            format!("1 wide panel, {} {ahead}", HINTS[h as usize]),
            bytes as f64,
            Box::new(move || {
                (0..groups).for_each(|g| unsafe { hints!(h, keys::<true>(q, anonymous.add(g * 32768).cast(), c, ahead)) });
            }),
        ));
        runs.push((
            format!("half precision, {} {ahead}", HINTS[h as usize]),
            bytes as f64,
            Box::new(move || {
                (0..groups * 2).for_each(|g| unsafe { hints!(h, half_keys::<8>(q, anonymous.add(g * 16384).cast(), c, ahead)) });
            }),
        ));
    }
    measure("4. Keys times one query", "B/cycle", &counter, runs);
}

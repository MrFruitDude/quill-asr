//! What the shared tests in `kernels/tests.rs` cannot reach: the version without the dot product, every tile and group size,
//! half precision, and the edges of `exp` and `log`. The benchmark at the end runs with
//! `cargo test --release -- --ignored --nocapture neon_speed`.
use super::*;
use crate::kernels::scalar::quantize_x_block;
use std::hint::black_box;
use std::time::Instant;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.
    }
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.value()).collect()
    }
}

const NASTY: usize = 6;

/// Inputs that break careless kernels.
fn nasty(kind: usize, n: usize, random: &mut Random) -> Vec<f32> {
    let mut x = random.values(n);
    match kind {
        1 => x.fill(0.),
        // One outlier per 300 values, so that some blocks have one and some do not.
        2 => x.iter_mut().step_by(300).for_each(|x| *x = 5000.),
        // Every input at the end of the range, with the sign that adds up.
        3 => x.fill(-7.5),
        4 => x.iter_mut().for_each(|x| *x *= 1e-36),
        5 => x
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = if i % 2 == 0 { 3. } else { -3. }),
        _ => {}
    }
    x
}

/// Any whole numbers the formats allow. `extreme`: all at the end of the range, so that the sums are as large as they get.
fn weights(shape: Shape, extreme: bool, random: &mut Random) -> Quantized {
    let Shape { rows, cols, format, .. } = shape;
    // 8 bits: every window of 4 weights sums to at most 128, as the format demands.
    let (low, high, top) = if format == Format::Q4 {
        (-8i32, 7, 16384)
    } else {
        (-32, 32, 2048)
    };
    let mut pick = |low: i32, high: i32| {
        if extreme {
            low
        } else {
            low + random.below((high - low + 1) as usize) as i32
        }
    };
    Quantized {
        rows,
        cols,
        format,
        w: (0..rows * cols).map(|_| pick(low, high) as i8).collect(),
        sw: (0..rows * shape.groups()).map(|_| pick(-top, top) as i16).collect(),
        base: (0..rows).map(|r| 1e-6 * (r as f32 - 2.5)).collect(),
    }
}

/// The formula in the module text, for any group size.
fn slow_matmul(shape: Shape, w: &Quantized, x: &[f32], n: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let Shape { rows, cols, group, .. } = shape;
    let mut y = Vec::new();
    for x in x.chunks(cols).take(n) {
        let mut q = vec![0i8; cols];
        let scales: Vec<f32> = x
            .chunks(X_BLOCK)
            .zip(q.chunks_mut(X_BLOCK))
            .map(|(x, q)| quantize_x_block(x, q))
            .collect();
        for r in 0..rows {
            let mut total = 0f32;
            for (b, scale) in scales.iter().enumerate() {
                let sum: i64 = (b * X_BLOCK..((b + 1) * X_BLOCK).min(cols))
                    .map(|c| q[c] as i64 * w.w[r * cols + c] as i64 * w.sw[r * shape.groups() + c / group] as i64)
                    .sum();
                total = (i32::try_from(sum).unwrap() as f32).mul_add(*scale, total);
            }
            y.push(total.mul_add(w.base[r], bias.map_or(0., |b| b[r])));
        }
    }
    y
}

fn packed(shape: Shape, w: &Quantized) -> Vec<Line> {
    let mut lines = vec![Line([0; 64]); shape.byte_len().div_ceil(64)];
    pack(shape, w, &mut bytes_mut(&mut lines)[..shape.byte_len()]);
    lines
}

fn bytes_mut(lines: &mut [Line]) -> &mut [u8] {
    // SAFETY: a line is 64 plain bytes without padding.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * 64) }
}

fn bytes(lines: &[Line]) -> &[u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * 64) }
}

fn assert_close(got: &[f32], want: &[f32], size: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len());
    for i in 0..got.len() {
        let error = (got[i] - want[i]).abs();
        assert!(
            error <= tolerance * size[i] + 1e-37,
            "{what}: value {i} is {}, not {}",
            got[i],
            want[i]
        );
    }
}

#[test]
fn neon_matmul_in_every_variant() {
    let mut random = Random(0x1234_5678_9abc_def1);
    let mut buffers = Buffers::default();
    let mut shapes = vec![
        (1, 1, 1),
        (8, 128, 0),
        (0, 5, 3),
        (9, 129, 105),
        (16, 768, 9),
        (17, 1024, 1),
        (3, 131, 104),
    ];
    for _ in 0..200 {
        shapes.push((1 + random.below(40), 1 + random.below(420), random.below(30)));
    }
    for (case, &(rows, cols, n)) in shapes.iter().enumerate() {
        for format in [Format::Q8, Format::Q4] {
            let group = [16, 32, 64, 128][case % 4];
            let kind = case % NASTY;
            let x = nasty(kind, n * cols, &mut random);
            let bias = (case % 3 > 0).then(|| random.values(rows));
            for step in [4, 8] {
                let shape = Shape {
                    rows,
                    cols,
                    format,
                    group,
                    step,
                };
                let w = weights(shape, kind == 3, &mut random);
                let data = packed(shape, &w);
                let data = &bytes(&data)[..shape.byte_len()];
                let want = slow_matmul(shape, &w, &x, n, bias.as_deref());
                for choice in choices(step) {
                    let mut y = vec![f32::NAN; n * rows];
                    matmul_as(shape, data, &x, n, bias.as_deref(), &mut y, &mut buffers, choice);
                    if let Some(i) = (0..y.len()).find(|&i| y[i].to_bits() != want[i].to_bits()) {
                        panic!(
                            "{shape:?} x{n} kind {kind} {choice:?}: value {i} is {}, not {}",
                            y[i], want[i]
                        );
                    }
                }
            }
        }
    }
}

/// Every variant this CPU can run on weights in steps of `step` inputs.
fn choices(step: usize) -> Vec<Choice> {
    let mut all = Vec::new();
    for kind in [Kind::Plain, Kind::Dot, Kind::Matrix] {
        if kind.supported() && kind.step() == step {
            for tile in 1..=TILE {
                for halves in [0, 1000] {
                    all.push(Choice { kind, tile, halves });
                }
            }
        }
    }
    all
}

#[test]
fn neon_half_products() {
    let mut random = Random(99);
    let mut buffers = Buffers::default();
    for case in 0..200 {
        let (m, n, k) = (random.below(40), random.below(50), random.below(120));
        let (a_stride, b_stride, c_stride) = (k + random.below(5), n + random.below(5), n + random.below(5));
        let kind = case % NASTY;
        let a = nasty(kind, m * a_stride, &mut random);
        let b = nasty(if kind == 2 { 0 } else { kind }, k * b_stride, &mut random);
        let (mut want, mut size) = (vec![7f32; m * c_stride], vec![0f32; m * c_stride]);
        for i in 0..m {
            for j in 0..n {
                let terms = (0..k).map(|p| a[i * a_stride + p] as f64 * b[p * b_stride + j] as f64);
                want[i * c_stride + j] = terms.clone().sum::<f64>() as f32;
                size[i * c_stride + j] = terms.map(f64::abs).sum::<f64>() as f32;
            }
        }
        let mut c = vec![7f32; m * c_stride];
        gemm_half(m, n, k, &a, a_stride, &b, b_stride, &mut c, c_stride, &mut buffers);
        // Values below 6e-8 are zero in half precision, hence the fixed part.
        let size: Vec<f32> = size.iter().map(|s| if *s > 0. { s + 1e-3 } else { 0. }).collect();
        assert_close(&c, &want, &size, 2e-2, &format!("half {m} {n} {k} kind {kind}"));
    }
}

#[test]
fn neon_half_falls_back_when_out_of_range() {
    let mut buffers = Buffers::default();
    let (a, b) = (vec![300f32; 64], vec![300f32; 64]);
    let mut c = vec![0f32; 1];
    gemm_half(1, 1, 64, &a, 64, &b, 1, &mut c, 1, &mut buffers);
    assert_eq!(c[0], 5_760_000.);
}

#[test]
fn neon_exp_and_log() {
    let mut x: Vec<f32> = (-900_000..900_000).map(|i| i as f32 * 1e-4).collect();
    x.extend([
        f32::NEG_INFINITY,
        f32::INFINITY,
        -200.,
        200.,
        0.,
        -0.,
        88.7228,
        -87.3365,
    ]);
    let mut y = x.clone();
    exp(&mut y);
    for (x, y) in x.iter().zip(&y) {
        let want = (*x as f64).exp();
        if want > f32::MAX as f64 {
            assert_eq!(*y, f32::INFINITY, "e^{x}");
        } else if want < f32::MIN_POSITIVE as f64 {
            assert!(*y >= 0. && *y <= 1.2e-38, "e^{x} is {y}");
        } else {
            assert!((*y as f64 - want).abs() <= 3e-7 * want, "e^{x} is {y}, not {want}");
        }
    }
    let mut bad = [f32::NAN, 1.];
    exp(&mut bad);
    assert!(bad[0].is_nan() && bad[1].is_finite());

    let mut x: Vec<f32> = (1..0x7f80_0000u32).step_by(1021).map(f32::from_bits).collect();
    x.extend((0..200_000).map(|i| 0.9 + i as f32 * 1e-6));
    let mut y = x.clone();
    log(&mut y);
    for (x, y) in x.iter().zip(&y) {
        let want = (*x as f64).ln();
        assert!(
            (*y as f64 - want).abs() <= 3e-7 * want.abs() + 1e-12,
            "ln {x} is {y}, not {want}"
        );
    }
    let mut edges = [0., f32::INFINITY, -1., f32::NAN, 1.];
    log(&mut edges);
    assert!(edges[0] == f32::NEG_INFINITY && edges[1] == f32::INFINITY && edges[2].is_nan() && edges[3].is_nan());
    assert_eq!(edges[4], 0.);
}

// ---------------------------------------------------------------------------------------------------------------------

/// Clock rate right now, from a chain of additions that each wait for the last: one cycle each on every ARM core.
fn cycles_per_second() -> f64 {
    let rounds = 200_000u64;
    let start = Instant::now();
    // SAFETY: only counts in registers.
    unsafe {
        std::arch::asm!(
            "2:",
            ".rept 100",
            "add {a}, {a}, {b}",
            ".endr",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            a = inout(reg) 1u64 => _,
            b = in(reg) 3u64,
            n = inout(reg) rounds => _,
        );
    }
    rounds as f64 * 100. / start.elapsed().as_secs_f64()
}

/// Swap in use in MB, and how many pages this Mac has moved to or from it since it started.
fn swap_now() -> (f64, u64) {
    let run = |program: &str, args: &[&str]| {
        let out = std::process::Command::new(program).args(args).output();
        out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    };
    let used = run("sysctl", &["-n", "vm.swapusage"]);
    let used = used
        .split("used = ")
        .nth(1)
        .and_then(|t| t.split('M').next()?.parse().ok())
        .unwrap_or(0.);
    let pages = run("vm_stat", &[]);
    let pages = pages
        .lines()
        .filter(|l| l.starts_with("Swapins") || l.starts_with("Swapouts"));
    (
        used,
        pages
            .filter_map(|l| l.rsplit(' ').next()?.trim_end_matches('.').parse::<u64>().ok())
            .sum(),
    )
}

/// Best of nine runs of about 30 ms each, with the clock measured beside each run. When the machine swapped meanwhile, the
/// whole measurement is taken again, up to four times, and the line says if it never got a quiet moment.
fn report(name: &str, work: f64, limit: f64, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    f();
    let times = (0.03 / start.elapsed().as_secs_f64().max(1e-9)).ceil().max(1.);
    for attempt in 1..=4 {
        let (_, before) = swap_now();
        let (mut rate, mut per_cycle) = (0f64, 0f64);
        for _ in 0..9 {
            let clock = cycles_per_second();
            let start = Instant::now();
            for _ in 0..times as usize {
                f();
            }
            let now = work * times / start.elapsed().as_secs_f64();
            let clock = clock.max(cycles_per_second());
            if now > rate {
                (rate, per_cycle) = (now, now / clock);
            }
        }
        let (used, after) = swap_now();
        let moved = after.saturating_sub(before);
        if moved > 0 && attempt < 4 {
            continue;
        }
        let share = if limit > 0. {
            format!("{:5.1}% of {limit}", 100. * per_cycle / limit)
        } else {
            String::new()
        };
        println!(
            "{name:<66} {:8.2} G/s {per_cycle:7.2} per cycle {share:<14} swap {used:.0} MB, {moved} pages moved, try {attempt}",
            rate / 1e9
        );
        return;
    }
}

/// Times one instruction (`\\r` is the running sum) that does `$work` multiply-adds.
macro_rules! peak {
    ($name:literal, $line:literal, $work:expr, $limit:expr) => {
        report($name, 200_000. * 24. * $work, $limit, || {
            // SAFETY: only computes in registers, and the CPU has the instruction: every Mac has the first ones, and the
            // caller asked for the others.
            unsafe {
                std::arch::asm!(
                    ".arch_extension dotprod",
                    "movi v30.16b, #0",
                    "movi v31.16b, #0",
                    "2:",
                    ".irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23",
                    $line,
                    ".endr",
                    "subs {n:w}, {n:w}, #1",
                    "b.ne 2b",
                    n = inout(reg) 200_000u64 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                    out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                    out("v21") _, out("v22") _, out("v23") _, out("v30") _, out("v31") _,
                );
            }
        });
    };
}

#[test]
#[ignore = "a benchmark"]
fn neon_speed() {
    // Four 128-bit units on the Apple cores. A Graviton 3 has four as well, a Graviton 2, Ampere Altra or A76 has two.
    let units: f64 = std::env::var("NEON_UNITS")
        .ok()
        .and_then(|u| u.parse().ok())
        .unwrap_or(4.);
    let (int8, single, half) = (16. * units, 4. * units, 8. * units);
    let mut random = Random(42);
    let mut buffers = Buffers::default();
    println!("clock {:.2} GHz, multiply-adds:", cycles_per_second() / 1e9);
    println!("-- what the CPU can do: 24 independent sums, no memory");
    peak!("sdot by element", "sdot v\\r\\().4s, v30.16b, v31.4b[1]", 16., int8);
    peak!("sdot by vector", "sdot v\\r\\().4s, v30.16b, v31.16b", 16., int8);
    if matrix_supported() {
        peak!(
            "smmla",
            ".arch_extension i8mm\nsmmla v\\r\\().4s, v30.16b, v31.16b",
            32.,
            2. * int8
        );
    }
    peak!("fmla f32 by element", "fmla v\\r\\().4s, v30.4s, v31.s[1]", 4., single);
    peak!(
        "fmla f16 by vector",
        ".arch_extension fp16\nfmla v\\r\\().8h, v30.8h, v31.8h",
        8.,
        half
    );
    peak!("mla i32", "mla v\\r\\().4s, v30.4s, v31.4s", 4., single);
    if std::env::var("NEON_ONLY_PEAK").is_ok() {
        return;
    }

    let mut integer = |rows: usize, cols: usize, n: usize, format, group, choice: Choice, copies: usize| {
        let shape = Shape {
            rows,
            cols,
            format,
            group,
            step: choice.kind.step(),
        };
        let w = weights(shape, false, &mut random);
        let data = vec![packed(shape, &w); copies];
        let x = random.values(n * cols);
        let mut y = vec![0.; n * rows];
        let bias = vec![0.5; rows];
        let Choice { kind, tile, halves } = choice;
        let label = format!(
            "{cols}->{rows} x{n} {format:?}/{group} {kind:?} tile {tile}{}{}",
            if format == Format::Q4 {
                if n <= halves { " halves" } else { " unpacked" }
            } else {
                ""
            },
            if copies > 1 { " from memory" } else { "" },
        );
        let limit = if kind == Kind::Matrix { 2. * int8 } else { int8 };
        report(&label, (rows * cols * n * copies) as f64, limit, || {
            for data in &data {
                let data = &bytes(data)[..shape.byte_len()];
                matmul_as(shape, data, black_box(&x), n, Some(&bias), &mut y, &mut buffers, choice);
                black_box(&mut y);
            }
        });
    };
    let both = [Format::Q8, Format::Q4];
    // NEON_STEP=8 times only the matrix product.
    let only: Option<usize> = std::env::var("NEON_STEP").ok().and_then(|s| s.parse().ok());
    for step in [4, 8] {
        let best = Choice::best(step);
        if !best.kind.supported() || only.is_some_and(|only| only != step) {
            continue;
        }
        println!("-- {:?}: the variants, 768->2304 x125", best.kind);
        for format in both {
            for tile in 1..=8 {
                integer(2304, 768, 125, format, W_GROUP, Choice { tile, ..best }, 1);
            }
            for group in [16, 64, 128] {
                integer(2304, 768, 125, format, group, best, 1);
            }
            integer(2304, 768, 125, format, 128, Choice { tile: 8, ..best }, 1);
        }
        if step == 4 {
            integer(
                2304,
                768,
                125,
                Format::Q8,
                W_GROUP,
                Choice {
                    kind: Kind::Plain,
                    ..best
                },
                1,
            );
            integer(
                2304,
                768,
                125,
                Format::Q4,
                W_GROUP,
                Choice {
                    kind: Kind::Plain,
                    ..best
                },
                1,
            );
        }
        println!("-- {:?}: the big products", best.kind);
        for format in both {
            for (cols, rows) in [(768, 2304), (2304, 768), (768, 768), (768, 1536)] {
                for n in [12, 125, 437] {
                    integer(rows, cols, n, format, W_GROUP, best, 1);
                }
            }
        }
        println!(
            "-- {:?}: live blocks, first from the cache, then with 64 MB of weights or more",
            best.kind
        );
        for n in [6, 8, 12, 16, 25] {
            integer(2304, 768, n, Format::Q8, W_GROUP, best, 1);
            integer(2304, 768, n, Format::Q8, W_GROUP, best, 36);
            for halves in [0, 1000] {
                integer(2304, 768, n, Format::Q4, W_GROUP, Choice { halves, ..best }, 1);
                integer(2304, 768, n, Format::Q4, W_GROUP, Choice { halves, ..best }, 72);
            }
        }
        println!("-- {:?}: one row from the cache", best.kind);
        for format in both {
            for group in [32, 128] {
                integer(64, 1024, 1, format, group, best, 1);
            }
        }
        println!("-- {:?}: one row with more weights than any cache holds", best.kind);
        let big = vec![1u64; 12 << 20];
        report("reading 96 MB, bytes", 96. * 1048576., 0., || {
            // SAFETY: NEON is part of every 64-bit ARM target, and each part holds the 64 bytes that are read.
            let all = black_box(&big[..]).as_chunks::<8>().0.iter().fold(
                [unsafe { vdupq_n_u64(0) }; 4],
                |mut all, x| unsafe {
                    for i in 0..4 {
                        all[i] = veorq_u64(all[i], vld1q_u64(x.as_ptr().add(i * 2)));
                    }
                    all
                },
            );
            black_box(all);
        });
        drop(big);
        for (format, more) in [(Format::Q8, 1), (Format::Q4, 2)] {
            for (cols, rows, copies) in [(1024, 3072, 24), (3072, 1024, 24), (1024, 1024, 72), (1024, 16384, 4)] {
                integer(rows, cols, 1, format, W_GROUP, best, copies * more);
            }
            integer(3072, 1024, 1, format, 128, best, 24 * more);
        }
    }
    if std::env::var("NEON_ONLY_INTEGER").is_ok() {
        return;
    }

    println!("-- f32 products");
    let mut random = Random(43);
    let mut buffers = Buffers::default();
    for t in [12, 125, 437] {
        for (what, m, n, k) in [("scores", t, t, 96), ("values", t, 96, t)] {
            let (a, b, mut c) = (random.values(m * k), random.values(k * n), vec![0.; m * n]);
            report(
                &format!("gemm_f32 {what} {m} x {k} x {n}"),
                (m * n * k) as f64,
                single,
                || {
                    gemm_f32(m, n, k, black_box(&a), k, &b, n, &mut c, n, &mut buffers);
                    black_box(&mut c);
                },
            );
            report(
                &format!("gemm_half {what} {m} x {k} x {n}"),
                (m * n * k) as f64,
                half,
                || {
                    gemm_half(m, n, k, black_box(&a), k, &b, n, &mut c, n, &mut buffers);
                    black_box(&mut c);
                },
            );
        }
    }
    let (w, x, mut y) = (
        random.values(2304 * 768),
        random.values(125 * 768),
        vec![0.; 125 * 2304],
    );
    let packed = Packed::from_f32_with(&BACKEND, &w, 2304, 768, Format::F32);
    let mut scratch = crate::kernels::Scratch::new();
    report("matmul f32 768->2304 x125", (2304 * 768 * 125) as f64, single, || {
        crate::kernels::matmul(&packed, black_box(&x), 125, None, &mut y, &mut scratch);
        black_box(&mut y);
    });
    report("matmul f32 768->2304 x1", (2304 * 768) as f64, single, || {
        crate::kernels::matmul(&packed, black_box(&x[..768]), 1, None, &mut y[..2304], &mut scratch);
        black_box(&mut y);
    });
    let (kernel, bias) = (random.values(9 * 768), random.values(768));
    let mut y = vec![0.; 125 * 768];
    report("depthwise_9 125 x 768", (125 * 768 * 9) as f64, single, || {
        depthwise_9(black_box(&x), 125, 768, &kernel, &bias, &mut y);
        black_box(&mut y);
    });

    println!("-- values, not multiply-adds");
    let (gate, up, mut y) = (random.values(2304), random.values(2304), vec![0.; 2304]);
    report("swiglu 2304", 2304., 0., || {
        swiglu(black_box(&gate), &up, &mut y);
        black_box(&mut y);
    });
    report("silu 2304", 2304., 0., || {
        y.copy_from_slice(&gate);
        silu(black_box(&mut y));
    });
    report("log 2304", 2304., 0., || {
        y.iter_mut().zip(&gate).for_each(|(y, g)| *y = g + 2.);
        log(black_box(&mut y));
    });
    report("rms_norm 2304", 2304., 0., || {
        rms_norm(black_box(&gate), &up, 1e-10, &mut y);
        black_box(&mut y);
    });
    report("softmax_rows 8 x 288", 2304., 0., || {
        y.copy_from_slice(&gate);
        softmax_rows(black_box(&mut y), 288);
    });
}

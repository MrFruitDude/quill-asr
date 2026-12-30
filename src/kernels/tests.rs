//! Every backend this CPU can run, against `scalar`, with random shapes and nasty values.
use super::*;

/// xorshift64*, so the tests need no crate and always see the same numbers.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (((self.next() >> 32) * n as u64) >> 32) as usize
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Roughly normal.
    fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.unit()).sum::<f32>() - 6.0
    }
    fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * scale).collect()
    }
}

fn others() -> Vec<&'static Backend> {
    let mut all = available();
    all.pop();
    // Without this, a machine that hides its vector unit would pass every comparison by comparing nothing.
    assert!(
        !all.is_empty() || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")),
        "no fast backend to test. Under Rosetta, set ROSETTA_ADVERTISE_AVX=1"
    );
    all
}

/// Inputs that have broken integer kernels before.
fn nasty_rows(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    let mut x = rng.normals(n * cols, 1.0);
    for (i, row) in x.chunks_mut(cols.max(1)).enumerate() {
        match i % 8 {
            1 => row.fill(0.0),
            2 => row[rng.below(cols)] = 4800.0,
            3 => row.fill(3.5),
            4 => row.fill(-3.5),
            5 => row.iter_mut().for_each(|v| *v = v.signum()),
            6 => row.iter_mut().for_each(|v| *v *= 1e-38),
            7 => row.iter_mut().for_each(|v| *v *= 1e30),
            _ => {}
        }
    }
    x
}

fn same_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{what}: value {i} is {a}, scalar says {b}"
        );
    }
}

fn check_matmul(
    b: &'static Backend,
    q: &Packed,
    r: &Packed,
    x: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    s: &mut Scratch,
) {
    let mut y = vec![7.0; n * q.rows()];
    let mut want = vec![-7.0; n * q.rows()];
    matmul(q, x, n, bias, &mut y, s);
    matmul(r, x, n, bias, &mut want, s);
    let what = format!("{} {:?} {}x{} n={n}", b.name, q.format(), q.rows(), q.cols());
    if b.exact || q.format() == Format::F32 {
        return same_bits(&y, &want, &what);
    }
    let mut w = vec![0.0; q.cols()];
    for o in 0..q.rows() {
        r.row(o, &mut w);
        let bias = bias.map_or(0.0, |b| b[o].abs());
        for (i, x) in x.chunks(q.cols()).enumerate() {
            let size: f32 = x.iter().zip(&w).map(|(x, w)| (x * w).abs()).sum::<f32>() + bias;
            let (a, b) = (y[i * q.rows() + o], want[i * q.rows() + o]);
            assert!(
                (a - b).abs() <= size * 2e-5 + 1e-37,
                "{what}: row {i} output {o} is {a}, scalar says {b}"
            );
        }
    }
}

#[test]
fn matmul_matches_scalar_bit_for_bit() {
    let mut rng = Rng(1);
    let mut s = Scratch::new();
    for b in others() {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            for case in 0..120 {
                let (rows, cols) = match case {
                    0 => (1, 1),
                    1 => (24, 32),
                    2 => (25, 33),
                    3 => (48, 768),
                    4 => (56, 1024),
                    5 => (16, 2304),
                    6 => (40, 3072),
                    7 => (17, 4096),
                    _ => (1 + rng.below(80), 1 + rng.below(700)),
                };
                let n = if case < 8 { 9 } else { rng.below(45) };
                let w = rng.normals(rows * cols, 0.02);
                let q = Packed::from_f32_with(b, &w, rows, cols, format);
                let r = Packed::from_f32_with(&scalar::BACKEND, &w, rows, cols, format);
                let x = nasty_rows(&mut rng, n, cols);
                let bias = rng.normals(rows, 0.5);
                check_matmul(b, &q, &r, &x, n, (case % 3 != 0).then_some(&bias[..]), &mut s);
            }
        }
    }
}

/// One to nine rows, as the decoder has them, with every way to split them and to end a block.
#[test]
fn few_rows_match_scalar_bit_for_bit() {
    let mut rng = Rng(11);
    let mut s = Scratch::new();
    for b in others() {
        for (rows, cols) in [
            (1, 5),
            (24, 128),
            (25, 130),
            (61, 300),
            (56, 1024),
            (50, 1500),
            (31, 3072),
        ] {
            for format in [Format::F32, Format::Q8, Format::Q4] {
                let w = rng.normals(rows * cols, 0.02);
                let q = Packed::from_f32_with(b, &w, rows, cols, format);
                let r = Packed::from_f32_with(&scalar::BACKEND, &w, rows, cols, format);
                for n in 1..10 {
                    let x = nasty_rows(&mut rng, n, cols);
                    let bias = rng.normals(rows, 0.5);
                    check_matmul(b, &q, &r, &x, n, (n % 2 == 0).then_some(&bias[..]), &mut s);
                }
            }
        }
    }
}

/// Weights and inputs at the very edge of the limits in the module text.
#[test]
fn matmul_survives_the_largest_integers() {
    let mut rng = Rng(2);
    let mut s = Scratch::new();
    for b in others() {
        for format in [Format::Q8, Format::Q4] {
            for case in 0..60 {
                let (rows, cols, n) = (1 + rng.below(50), 1 + rng.below(400), 1 + rng.below(13));
                let groups = cols.div_ceil(w_group(format));
                let mut q = Quantized {
                    rows,
                    cols,
                    format,
                    w: vec![0; rows * cols],
                    sw: vec![0; rows * groups],
                    base: rng.normals(rows, 1.0),
                };
                let sign = if case % 2 == 0 { 1 } else { -1 };
                match format {
                    Format::Q4 => {
                        q.w.fill(if case % 2 == 0 { 7 } else { -8 });
                        q.sw.fill(if case % 4 < 2 { 16384 } else { -16384 });
                    }
                    _ => {
                        // Fills every window up to 128: either four times 32, or 127 and 1.
                        for (i, w) in q.w.iter_mut().enumerate() {
                            let j = i % cols % 32;
                            let one = if j < 4 && j % 2 == 0 {
                                127
                            } else {
                                ((4..8).contains(&j) && j % 2 == 0) as i32
                            };
                            *w = (sign * if case % 4 < 2 { 32 } else { one }) as i8;
                        }
                        q.sw.fill(if case % 3 == 0 { -2048 } else { 2048 });
                    }
                }
                let p = Packed::from_integers_with(b, &q);
                let r = Packed::from_integers_with(&scalar::BACKEND, &q);
                for v in [1.0, -1.0] {
                    check_matmul(b, &p, &r, &vec![v; n * cols], n, None, &mut s);
                }
                let x: Vec<f32> = (0..n * cols)
                    .map(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 })
                    .collect();
                check_matmul(b, &p, &r, &x, n, None, &mut s);
            }
        }
    }
}

/// Random integers that use the whole allowed range, unlike what the quantizer produces from bell-shaped weights.
#[test]
fn matmul_with_wild_integers() {
    let mut rng = Rng(3);
    let mut s = Scratch::new();
    for b in others() {
        for case in 0..60 {
            let (rows, cols, n) = (1 + rng.below(60), 1 + rng.below(500), 1 + rng.below(18));
            let format = if case % 2 == 0 { Format::Q4 } else { Format::Q8 };
            let groups = cols.div_ceil(w_group(format));
            let (span, low, top) = if case % 2 == 0 {
                (16, 8, Q4_SW_MAX)
            } else {
                (65, 32, Q8_SW_MAX)
            };
            let q = Quantized {
                rows,
                cols,
                format,
                w: (0..rows * cols).map(|_| (rng.below(span) as i32 - low) as i8).collect(),
                sw: (0..rows * groups)
                    .map(|_| (rng.below(2 * top as usize + 1) as i32 - top) as i16)
                    .collect(),
                base: rng.normals(rows, 1e-6),
            };
            let p = Packed::from_integers_with(b, &q);
            let r = Packed::from_integers_with(&scalar::BACKEND, &q);
            let x = nasty_rows(&mut rng, n, cols);
            check_matmul(b, &p, &r, &x, n, None, &mut s);
        }
    }
}

/// Lanes of 64 weights whose sizes sum to 258, the most that 127 times stays inside 16 bits, and to one more or less. Every
/// input is as large as possible and has the sign that makes the sum of one output largest.
#[test]
fn matmul_at_the_edge_of_16_bits() {
    let mut rng = Rng(12);
    let mut s = Scratch::new();
    let (rows, cols, n) = (30, 256, 14);
    for b in others() {
        for total in [257, 258, 259, 300, 448] {
            let mut q = Quantized {
                rows,
                cols,
                format: Format::Q4,
                w: vec![0; rows * cols],
                sw: vec![Q4_SW_MAX as i16; rows * 2],
                base: rng.normals(rows, 1.0),
            };
            for row in q.w.chunks_mut(cols) {
                for (c, w) in row.iter_mut().enumerate() {
                    // The 64 weights of a lane, numbered: some are one larger than the others.
                    let i = c % 128 / 4 * 2 + c % 2;
                    let size = (total / 64 + (i < total % 64) as usize) as i8;
                    *w = if rng.below(2) == 0 { size } else { -size };
                }
            }
            let x: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let (row, sign) = (&q.w[i * 2 * cols..][..cols], if i % 2 == 0 { 1 } else { -1 });
                    row.iter().map(move |w| (w.signum() * sign) as f32)
                })
                .collect();
            let p = Packed::from_integers_with(b, &q);
            let r = Packed::from_integers_with(&scalar::BACKEND, &q);
            for _ in 0..2 {
                check_matmul(b, &p, &r, &x, n, None, &mut s);
            }
        }
    }
}

/// The shortcut for a whole feed-forward step against its three parts.
#[test]
fn feed_forward_in_one_pass_changes_no_bit() {
    let mut rng = Rng(13);
    let mut s = Scratch::new();
    for b in others() {
        for case in 0..32 {
            let (width, inner) = [(128, 384), (50, 768), (300, 384), (768, 2304)][case % 4];
            // The encoder sends 64 rows at once, and up to 80 at the end of a clip.
            let n = [32, 64, 80].get(case / 4).copied().unwrap_or_else(|| 1 + rng.below(80));
            let format = if case == 13 { Format::Q8 } else { Format::Q4 };
            let mut matrix = |rows: usize, cols: usize| {
                let mut w = rng.normals(rows * cols, 0.05);
                // Some blocks with weights that are all large, which take another way.
                w.chunks_mut(cols * 3).step_by(9).for_each(|w| w.fill(0.05));
                Packed::from_f32_with(b, &w, rows, cols, format)
            };
            let (input, output) = (matrix(2 * inner, width), matrix(width, inner));
            let x = nasty_rows(&mut rng, n, width);
            let (b0, b1) = (rng.normals(2 * inner, 0.5), rng.normals(width, 0.5));
            let bias = [(case % 3 != 0).then_some(&b0[..]), (case % 5 != 0).then_some(&b1[..])];
            let mut y = vec![7.0; n * width];
            if !joins([&input, &output], n) {
                assert!(b.name != "avx2" || format != Format::Q4 || n < 12, "no shortcut");
                continue;
            }
            feed_forward([&input, &output], &x, n, bias, &mut y, &mut s);
            let (mut both, mut z, mut want) = (vec![0.0; 2 * n * inner], vec![0.0; n * inner], vec![0.0; n * width]);
            matmul(&input, &x, n, bias[0], &mut both, &mut s);
            for (both, z) in both.chunks(2 * inner).zip(z.chunks_mut(inner)) {
                b.swiglu(&both[..inner], &both[inner..], z);
            }
            matmul(&output, &z, n, bias[1], &mut want, &mut s);
            same_bits(&y, &want, &format!("{} feed-forward {width} {inner} n={n}", b.name));
        }
    }
}

#[test]
fn a_row_does_not_depend_on_its_neighbours() {
    let mut rng = Rng(4);
    let mut s = Scratch::new();
    let (rows, cols, n) = (61, 300, 11);
    let w = rng.normals(rows * cols, 0.1);
    let x = nasty_rows(&mut rng, n, cols);
    for b in available() {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let p = Packed::from_f32_with(b, &w, rows, cols, format);
            let mut all = vec![0.0; n * rows];
            matmul(&p, &x, n, None, &mut all, &mut s);
            for i in 0..n {
                let mut one = vec![0.0; rows];
                matmul(&p, &x[i * cols..][..cols], 1, None, &mut one, &mut s);
                same_bits(
                    &one,
                    &all[i * rows..][..rows],
                    &format!("{} {format:?} row {i}", b.name),
                );
            }
        }
    }
}

#[test]
fn a_bad_input_shows_in_its_own_row_only() {
    let mut s = Scratch::new();
    let w = vec![0.5; 30 * 200];
    for b in available() {
        for format in [Format::Q8, Format::Q4] {
            let p = Packed::from_f32_with(b, &w, 30, 200, format);
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut x = vec![1.0; 3 * 200];
                x[200 + 140] = bad;
                let mut y = vec![0.0; 3 * 30];
                matmul(&p, &x, 3, None, &mut y, &mut s);
                assert!(
                    y[30..60].iter().all(|v| v.is_nan()),
                    "{} {format:?} hides {bad}",
                    b.name
                );
                assert!(
                    y[..30].iter().chain(&y[60..]).all(|v| (v - 100.0).abs() < 0.5),
                    "{}",
                    b.name
                );
            }
        }
    }
}

#[test]
fn quantizer_keeps_the_limits_and_is_close() {
    let mut rng = Rng(5);
    for format in [Format::Q8, Format::Q4] {
        for case in 0..40 {
            let (rows, cols) = (1 + rng.below(20), 1 + rng.below(300));
            let mut w = rng.normals(rows * cols, 0.02);
            match case % 5 {
                1 => w.iter_mut().for_each(|v| *v = 0.02),
                2 => w[0] = 5.0,
                3 => w.iter_mut().for_each(|v| *v = -v.abs()),
                4 => w[..cols].fill(0.0),
                _ => {}
            }
            let q = quantize(&w, rows, cols, format);
            q.check().unwrap();
            if case % 5 == 0 {
                let d = q.dequantize();
                let err: f64 = w.iter().zip(&d).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                let all: f64 = w.iter().map(|a| (*a as f64).powi(2)).sum();
                let limit = if format == Format::Q8 { 4e-4 } else { 1.5e-2 };
                assert!(
                    err / all < limit,
                    "{format:?} {rows}x{cols}: relative error {}",
                    err / all
                );
            }
        }
    }
}

#[test]
fn a_packed_row_comes_back() {
    let mut rng = Rng(11);
    let (rows, cols) = (53, 301);
    let w = rng.normals(rows * cols, 0.02);
    for b in available() {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let p = Packed::from_f32_with(b, &w, rows, cols, format);
            let want = if format == Format::F32 {
                w.clone()
            } else {
                quantize(&w, rows, cols, format).dequantize()
            };
            let mut out = vec![9.0; cols];
            for r in 0..rows {
                p.row(r, &mut out);
                same_bits(
                    &out,
                    &want[r * cols..][..cols],
                    &format!("{} {format:?} row {r}", b.name),
                );
            }
        }
    }
}

#[test]
fn packed_bytes_can_be_used_again() {
    let mut rng = Rng(6);
    let mut s = Scratch::new();
    let (rows, cols, n) = (50, 256, 5);
    let w = rng.normals(rows * cols, 1.0);
    let x = rng.normals(n * cols, 1.0);
    for format in [Format::F32, Format::Q8, Format::Q4] {
        let p = Packed::from_f32(&w, rows, cols, format);
        let again = Packed::from_bytes(Bytes::from_slice(p.as_bytes()), rows, cols, format).unwrap();
        let (mut a, mut b) = (vec![0.0; n * rows], vec![0.0; n * rows]);
        matmul(&p, &x, n, None, &mut a, &mut s);
        matmul(&again, &x, n, None, &mut b, &mut s);
        same_bits(&a, &b, "from_bytes");
        assert!(Packed::from_bytes(Bytes::from_slice(&p.as_bytes()[1..]), rows, cols, format).is_err());
    }
}

/// A matrix in pieces, each used from a copy of its bytes, gives what it gives as a whole.
#[test]
fn pieces_of_a_matrix_give_the_same_bits() {
    let mut rng = Rng(16);
    let mut s = Scratch::new();
    for b in others() {
        for (rows, cols) in [(1000, 256), (96, 128), (50, 256), (193, 128)] {
            let w = rng.normals(rows * cols, 1.0);
            for format in [Format::F32, Format::Q8, Format::Q4] {
                let p = Packed::from_f32_with(b, &w, rows, cols, format);
                for (n, step) in [(1, 96), (3, 192), (17, 480)] {
                    let x = nasty_rows(&mut rng, n, cols);
                    let mut want = vec![0.0; n * rows];
                    matmul(&p, &x, n, None, &mut want, &mut s);
                    let mut length = 0;
                    for start in (0..rows).step_by(step) {
                        let range = start..(start + step).min(rows);
                        let piece = p.cut(range.clone()).unwrap();
                        length += piece.as_bytes().len();
                        let copy = Bytes::from_slice(piece.as_bytes());
                        let piece = piece.over(piece.bytes(), &copy);
                        let mut got = vec![0.0; n * range.len()];
                        matmul(&piece, &x, n, None, &mut got, &mut s);
                        let part: Vec<f32> = want.chunks(rows).flat_map(|y| &y[range.clone()]).copied().collect();
                        same_bits(
                            &got,
                            &part,
                            &format!("{} {format:?} {rows} x {cols}, rows {range:?}", b.name),
                        );
                        let (mut a, mut b) = (vec![0.0; cols], vec![0.0; cols]);
                        p.row(range.end - 1, &mut a);
                        piece.row(range.len() - 1, &mut b);
                        same_bits(&a, &b, "row");
                    }
                    assert_eq!(length, p.as_bytes().len(), "pieces leave nothing out");
                }
                assert!(p.cut(1..rows).is_none() && p.cut(0..rows.min(97) - 7).is_none());
            }
        }
    }
}

#[test]
fn parts_of_a_file_come_as_they_are() {
    let path = std::env::temp_dir().join(format!("quill-test-{}-disk", std::process::id()));
    let all: Vec<u8> = (0..70_001u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    std::fs::write(&path, &all).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let (map, mut disk) = (Bytes::map(&file).unwrap(), Disk::new(&file).unwrap());
    // Another file takes the name. The first one stays what is read.
    std::fs::remove_file(&path).unwrap();
    let mut buffer = Vec::new();
    for place in [
        0..1,
        0..70_001,
        4096..8192,
        64..65,
        69_999..70_001,
        8191..8193,
        5000..5000,
    ] {
        disk.in_place = false;
        let (copy, left) = disk.bring(&map.part(place.clone()).unwrap(), buffer);
        assert!(copy.as_slice() == &all[place.clone()] && left.is_none(), "{place:?}");
        buffer = copy.into_pages().expect("a copy, and nobody else has it");
        disk.in_place = true;
        let (same, left) = disk.bring(&map.part(place.clone()).unwrap(), buffer);
        assert!(same.as_slice() == &all[place.clone()], "{place:?}");
        buffer = left.or_else(|| same.into_pages()).unwrap();
    }
    assert!(disk.fill(70_000..70_002, &mut buffer).is_err(), "behind the end");
}

/// The system calls every page of a file cached that we may not write. Such a file has to be read, not used in place.
#[test]
#[cfg(target_os = "linux")]
fn a_protected_file_is_not_believed_to_be_in_memory() {
    let path = std::env::temp_dir().join(format!("quill-test-{}-protected", std::process::id()));
    std::fs::write(&path, [7; 10_000]).unwrap();
    let open = || {
        let file = std::fs::File::open(&path).unwrap();
        (Bytes::map(&file).unwrap(), Disk::new(&file).unwrap())
    };
    let (map, disk) = open();
    assert!(disk.in_place && disk.bring(&map, Vec::new()).1.is_some());
    let mut rights = std::fs::metadata(&path).unwrap().permissions();
    rights.set_readonly(true);
    std::fs::set_permissions(&path, rights).unwrap();
    let (map, disk) = open();
    // Root may write everything.
    if std::fs::File::options().write(true).open(&path).is_err() {
        let (copy, left) = disk.bring(&map, Vec::new());
        assert!(!disk.in_place && left.is_none() && copy.as_slice() == [7; 10_000]);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn gemm_matches_scalar_bit_for_bit() {
    let mut rng = Rng(7);
    let mut s = Scratch::new();
    for b in others() {
        for case in 0..150 {
            let (m, n, k) = match case {
                0 => (12, 96, 437),
                1 => (20, 437, 96),
                2 => (3, 5, 0),
                _ => (rng.below(20), rng.below(50), 1 + rng.below(600)),
            };
            let (sa, sb, sc) = (k + rng.below(5), n + rng.below(5), n + rng.below(5));
            let a = rng.normals((m * sa).max(1), 1.0);
            let bm = rng.normals((k * sb).max(1), 1.0);
            let mut c = vec![9.0; (m * sc).max(1)];
            let mut want = c.clone();
            b.gemm_f32(m, n, k, &a, sa, &bm, sb, &mut c, sc, &mut s);
            scalar::BACKEND.gemm_f32(m, n, k, &a, sa, &bm, sb, &mut want, sc, &mut s);
            same_bits(&c, &want, &format!("{} gemm {m}x{n}x{k}", b.name));
        }
    }
}

#[test]
fn depthwise_matches_scalar_bit_for_bit() {
    let mut rng = Rng(8);
    for b in others() {
        for case in 0..80 {
            let (t, ch) = match case {
                0 => (0, 8),
                1 => (1, 768),
                2 => (3, 768),
                3 => (437, 768),
                _ => (rng.below(30), 1 + rng.below(100)),
            };
            let (x, k, bias) = (rng.normals(t * ch, 1.0), rng.normals(9 * ch, 1.0), rng.normals(ch, 1.0));
            let (mut y, mut want) = (vec![1.0; t * ch], vec![2.0; t * ch]);
            b.depthwise_9(&x, t, ch, &k, &bias, &mut y);
            scalar::BACKEND.depthwise_9(&x, t, ch, &k, &bias, &mut want);
            same_bits(&y, &want, &format!("{} depthwise t={t} channels={ch}", b.name));
            if t >= 9 {
                let rows: [&[f32]; 9] = std::array::from_fn(|i| &x[i * ch..][..ch]);
                b.weighted_sum_9(rows, &k, &bias, &mut y[..ch]);
                scalar::BACKEND.weighted_sum_9(rows, &k, &bias, &mut want[..ch]);
                same_bits(&y[..ch], &want[..ch], "weighted_sum_9");
            }
        }
    }
}

fn close(a: &[f32], b: &[f32], ulps: f32, floor: f32, what: &str) {
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        let ok = a.to_bits() == b.to_bits()
            || (a.is_nan() && b.is_nan())
            || (a - b).abs() <= b.abs() * ulps * f32::EPSILON + floor;
        assert!(ok, "{what}: value {i} is {a:e}, scalar says {b:e}");
    }
}

#[test]
fn vector_helpers_are_within_a_few_ulp() {
    let mut rng = Rng(9);
    let s = &scalar::BACKEND;
    for b in others() {
        for case in 0..200 {
            let n = if case < 20 { case } else { rng.below(3000) };
            let spread = [0.1, 1.0, 10.0, 100.0][case % 4];
            let mut x = rng.normals(n, spread);
            for (v, special) in x
                .iter_mut()
                .zip([0.0, -0.0, 88.0, -87.0, -104.0, 200.0, -2000.0, 1e-30, 3e4])
            {
                if case % 5 == 0 {
                    *v = special;
                }
            }
            let up = rng.normals(n, 1.0);
            let run = |f: fn(&Backend, &mut Vec<f32>, &[f32]), ulps: f32, floor: f32, what: &str| {
                let (mut a, mut w) = (x.clone(), x.clone());
                f(b, &mut a, &up);
                f(s, &mut w, &up);
                close(&a, &w, ulps, floor, &format!("{} {what} n={n}", b.name));
            };
            run(|b, x, _| (b.silu)(x), 6.0, 1e-34, "silu");
            run(
                |b, x, u| {
                    let g = x.clone();
                    b.swiglu(&g, u, x)
                },
                6.0,
                1e-34,
                "swiglu",
            );
            run(
                |b, x, u| {
                    let g = x.clone();
                    b.glu(u, &g, x)
                },
                6.0,
                1e-34,
                "glu",
            );
            run(|b, x, u| b.add_scaled(x, u, 0.37), 0.0, 0.0, "add_scaled");
            run(
                |b, x, _| {
                    x.iter_mut().for_each(|v| *v = v.min(88.3));
                    (b.exp)(x)
                },
                4.0,
                1.2e-38,
                "exp",
            );
            run(
                |b, x, _| {
                    x.iter_mut().for_each(|v| *v = v.abs().max(1.2e-38));
                    (b.log)(x)
                },
                3.0,
                6e-8,
                "log",
            );
            if n > 0 {
                run(
                    |b, x, _| {
                        let c = x.len();
                        b.softmax_rows(x, c)
                    },
                    60.0,
                    2e-35,
                    "softmax",
                );
                run(
                    |b, x, u| {
                        let g = x.clone();
                        b.rms_norm(&g, u, 2.44e-10, x)
                    },
                    12.0,
                    0.0,
                    "rms_norm",
                );
            }
            let half = n / 2;
            let (cos, sin): (Vec<f32>, Vec<f32>) = (0..half).map(|i| ((i as f32).cos(), (i as f32).sin())).unzip();
            let (mut a, mut w) = (x[..half * 2].to_vec(), x[..half * 2].to_vec());
            b.rotate(&mut a, &cos, &sin);
            s.rotate(&mut w, &cos, &sin);
            same_bits(&a, &w, "rotate");
        }
    }
}

#[test]
fn rms_norm_of_zeros_is_zero_and_softmax_sums_to_one() {
    let mut rng = Rng(10);
    for b in available() {
        let mut y = vec![1.0; 768];
        b.rms_norm(&vec![0.0; 768], &vec![2.0; 768], 2.44e-10, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
        let mut x = rng.normals(5 * 437, 20.0);
        b.softmax_rows(&mut x, 437);
        for row in x.chunks(437) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        let mut x = vec![f32::NEG_INFINITY; 20];
        x[3] = 1.0;
        b.softmax_rows(&mut x, 20);
        assert!(
            x[3] == 1.0 && x.iter().sum::<f32>() == 1.0,
            "{}: masked softmax",
            b.name
        );
    }
}

#[test]
fn portable_codes_and_scales_become_the_same_weights() {
    let mut rng = Rng(12);
    for format in [Format::Q8, Format::Q4] {
        for group in [32, 64, 128, 384].into_iter().filter(|g| g % w_group(format) == 0) {
            let (rows, cols) = (20, 384);
            let top = if format == Format::Q8 { 127 } else { 7 };
            let codes: Vec<i8> = rng
                .normals(rows * cols, top as f32 / 3.0)
                .iter()
                .map(|v| v.clamp(-(top as f32), top as f32) as i8)
                .collect();
            let scales = rng.normals(rows * cols / group, 0.01);
            let q = Quantized::from_scaled(&codes, &scales, group, rows, cols, format);
            q.check().unwrap();
            let packed = Packed::from_quantized(&codes, &scales, rows, cols, format);
            let mut row = vec![0.0; cols];
            packed.row(7, &mut row);
            same_bits(&row, &q.dequantize()[7 * cols..][..cols], "from_quantized");
            let want: Vec<f32> = (0..rows * cols).map(|i| codes[i] as f32 * scales[i / group]).collect();
            if format == Format::Q4 {
                assert_eq!(q.w, codes);
            }
            let err: f32 = q.dequantize().iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
            let all: f32 = want.iter().map(|a| a * a).sum();
            let limit = if format == Format::Q8 { 4e-4 } else { 1e-7 };
            assert!(
                err / all < limit,
                "{format:?} groups of {group}: relative error {}",
                err / all
            );
        }
    }
}

#[test]
fn a_matrix_without_inputs_gives_the_bias() {
    let mut s = Scratch::new();
    for b in available() {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let p = Packed::from_f32_with(b, &[], 3, 0, format);
            let mut y = vec![9.0; 6];
            matmul(&p, &[], 2, Some(&[1.0, 2.0, 3.0]), &mut y, &mut s);
            assert_eq!(y, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
            matmul(&p, &[], 2, None, &mut y, &mut s);
            assert_eq!(y, [0.0; 6]);
        }
    }
}

fn is_nan_half(h: u16) -> bool {
    h & 0x7fff > 0x7c00
}

#[test]
fn half_precision_is_exact_one_way_and_nearest_the_other() {
    let halves: Vec<u16> = (0..=u16::MAX).collect();
    let mut wide = vec![0.0; halves.len()];
    let s = &scalar::BACKEND;
    s.f16_to_f32(&halves, &mut wide);
    // Known values, so that scalar is not only compared with itself.
    for (h, v) in [
        (0x3c00, 1.0),
        (0xc000, -2.0),
        (0x7bff, 65504.0),
        (0x0001, 5.960_464_5e-8),
        (0x0400, 6.103_515_6e-5),
    ] {
        assert_eq!(wide[h], v);
    }
    // Every half, the points in the middle of two, and their neighbours.
    let mut x = wide.clone();
    for pair in wide[..0x7c00].windows(2) {
        let middle = (pair[0] + pair[1]) / 2.0;
        x.extend([middle, -middle, middle.next_up(), middle.next_down()]);
    }
    x.extend([
        65519.0,
        65520.0,
        -65520.0,
        1e30,
        -1e30,
        1e-30,
        -1e-30,
        1e-42,
        f32::INFINITY,
        f32::NAN,
    ]);
    let mut want = vec![0; x.len()];
    s.f32_to_f16(&x, &mut want);
    for (h, back) in halves.iter().zip(&want) {
        assert!(
            h == back || (is_nan_half(*h) && is_nan_half(*back)),
            "{h:#x} came back as {back:#x}"
        );
    }
    let mut tie = [0];
    s.f32_to_f16(&[1.0 + 1.0 / 2048.0], &mut tie);
    assert_eq!(tie, [0x3c00], "ties go to even");
    s.f32_to_f16(&[1.0 + 3.0 / 2048.0], &mut tie);
    assert_eq!(tie, [0x3c02], "ties go to even");
    for b in others() {
        let mut y = vec![0.0; halves.len()];
        b.f16_to_f32(&halves, &mut y);
        same_bits(&y, &wide, b.name);
        // From position 3 on too, so that values also land in the leftovers.
        for from in [0, 3] {
            let mut got = vec![0; x.len() - from];
            b.f32_to_f16(&x[from..], &mut got);
            for ((x, a), b_) in x[from..].iter().zip(&got).zip(&want[from..]) {
                assert!(
                    a == b_ || (is_nan_half(*a) && is_nan_half(*b_)),
                    "{}: {x:e} is {a:#x}, not {b_:#x}",
                    b.name
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "cannot take groups of 32")]
fn small_groups_of_4_bits_are_refused() {
    Packed::from_quantized(&[1; 256], &[1.0; 8], 1, 256, Format::Q4);
}

/// How far attention may be off for values around 1. Both ARM backends work in half precision where they can. The one for x86
/// only keeps its keys and values so.
fn attention_limit(b: &Backend, head: usize) -> f64 {
    #[cfg(target_arch = "aarch64")]
    if b.name.starts_with("neon") && super::neon::half_attention(head) {
        return 3e-2;
    }
    let _ = head;
    if b.name == "avx2-half" { 1e-2 } else { 2e-5 }
}

/// Every backend, and the one for keys and values that are kept in half precision.
fn attention_backends() -> Vec<&'static Backend> {
    let all = available();
    #[cfg(target_arch = "x86_64")]
    let all = [
        all,
        avx2::half::supported()
            .then_some(&avx2::half::BACKEND)
            .into_iter()
            .collect(),
    ]
    .concat();
    all
}

/// Every backend, `scalar` with the portable version included, against the definition in f64.
#[test]
fn attention_matches_its_definition() {
    let mut rng = Rng(13);
    let mut s = Scratch::new();
    for b in attention_backends() {
        // The largest error, with the strict limit and with the other one.
        let mut worst = [0.0f64; 2];
        for case in 0..60 {
            let (t, head, n) = match case {
                0 => (0, 96, 3),
                1 => (5, 96, 0),
                2 => (438, 96, 33),
                3 => (317, 128, 1),
                4 => (161, 96, 64),
                _ => (1 + rng.below(90), 1 + rng.below(130), rng.below(70)),
            };
            let (sk, sv, sq) = (head + rng.below(5), head + rng.below(5), head + rng.below(5));
            let k = rng.normals(t * sk, 2.0 / (head as f32).sqrt());
            let v = rng.normals(t * sv, 1.0);
            let start = rng.normals(n * sq, 1.0);
            let mut packed = vec![f32::NAN; (b.attention_len)(t, head)];
            b.attention_pack(&k, sk, &v, sv, t, head, &mut packed);

            // The weights of the last row, of a few, or of all.
            let rows = [1, 1 + rng.below(12), n][case % 3].clamp(1, n.max(1));
            let (mut q, mut seen) = (start.clone(), vec![1.0; rows * t]);
            b.attention(&packed, t, head, &mut q, sq, n, Some(&mut seen), &mut s);
            let what = format!("{} t={t} head={head} n={n}", b.name);
            let limit = attention_limit(b, head);
            let worst = &mut worst[usize::from(limit > 1e-3)];
            let mut weights = vec![0.0f64; rows.saturating_sub(n) * t];
            for (q, start) in q.chunks(sq).zip(start.chunks(sq)) {
                let scores: Vec<f64> = (0..t)
                    .map(|i| (0..head).map(|d| start[d] as f64 * k[i * sk + d] as f64).sum())
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|x| (x - top).exp()).sum();
                weights.extend(scores.iter().map(|x| (x - top).exp() / sum));
                let last = &weights[weights.len() - t..];
                for d in 0..head {
                    let want: f64 = (0..t).map(|i| last[i] * v[i * sv + d] as f64).sum();
                    let error = (q[d] as f64 - want).abs();
                    assert!(error < limit, "{what}: {} is not {want}", q[d]);
                    *worst = worst.max(error);
                }
                assert_eq!(q[head..], start[head..], "{what}: wrote beside the head");
            }
            for (got, want) in seen.iter().zip(&weights[weights.len() - seen.len()..]) {
                assert!(
                    (*got as f64 - 1.0 - want).abs() < limit,
                    "{what}: seen {got}, not 1 + {want}"
                );
            }

            // Any part of the rows gives the same bits.
            let (mut parts, mut at) = (start.clone(), 0);
            while at < n {
                let m = (1 + rng.below(40)).min(n - at);
                b.attention(&packed, t, head, &mut parts[at * sq..], sq, m, None, &mut s);
                at += m;
            }
            same_bits(&parts, &q, &what);
        }
        println!(
            "{}: at most {:.1e} off, in half precision {:.1e}",
            b.name, worst[0], worst[1]
        );
    }
}

/// Keys and values that come in parts end up as the same bits, the filling included.
#[test]
fn attention_can_be_prepared_in_parts() {
    let mut rng = Rng(15);
    for b in attention_backends() {
        for (t, head) in [(1, 96), (16, 128), (31, 96), (33, 20), (90, 5), (318, 128), (438, 96)] {
            let (sk, sv) = (head + rng.below(5), head + rng.below(5));
            let (k, v) = (rng.normals(t * sk, 1.0), rng.normals(t * sv, 1.0));
            let mut whole = vec![f32::NAN; (b.attention_len)(t, head)];
            b.attention_pack(&k, sk, &v, sv, t, head, &mut whole);
            for size in [PACK_FRAMES, 2 * PACK_FRAMES] {
                let mut parts = vec![f32::NAN; whole.len()];
                for start in (0..t).step_by(size) {
                    let part = start..(start + size).min(t);
                    let (k, v) = (&k[start * sk..part.end * sk], &v[start * sv..part.end * sv]);
                    b.attention_pack_part(k, sk, v, sv, part, t, head, &mut parts);
                }
                same_bits(&parts, &whole, &format!("{} t={t} head={head} parts of {size}", b.name));
            }
        }
    }
}

/// Scores so far apart that nearly all softmax weights vanish. A backend may skip those frames, but only for every number of
/// rows alike, and without a visible error.
#[test]
fn attention_with_nearly_all_weight_on_few_frames() {
    let mut rng = Rng(14);
    let mut s = Scratch::new();
    for b in attention_backends() {
        for (t, head, n) in [(438, 128, 7), (40, 96, 25), (17, 20, 30), (1, 96, 2), (16, 16, 4)] {
            let k = rng.normals(t * head, 4.0);
            let v = rng.normals(t * head, 1.0);
            let start = rng.normals(n * head, 1.0);
            let mut packed = vec![f32::NAN; (b.attention_len)(t, head)];
            b.attention_pack(&k, head, &v, head, t, head, &mut packed);
            let mut all = start.clone();
            b.attention(&packed, t, head, &mut all, head, n, None, &mut s);
            let what = format!("{} t={t} head={head}", b.name);
            // Scores up to 180, where the steps of half precision are 1/8 wide.
            let limit = if attention_limit(b, head) > 1e-3 { 0.3 } else { 1e-4 };
            for (all, start) in all.chunks(head).zip(start.chunks(head)) {
                let mut one = start.to_vec();
                b.attention(&packed, t, head, &mut one, head, 1, None, &mut s);
                same_bits(&one, all, &what);
                let scores: Vec<f64> = k
                    .chunks(head)
                    .map(|k| k.iter().zip(start).map(|(k, q)| *k as f64 * *q as f64).sum())
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|x| (x - top).exp()).sum();
                for d in 0..head {
                    let want: f64 = (0..t)
                        .map(|i| (scores[i] - top).exp() / sum * v[i * head + d] as f64)
                        .sum();
                    assert!((one[d] as f64 - want).abs() < limit, "{what}: {} is not {want}", one[d]);
                }
            }
        }
    }
}

/// The wider x86 backends promise the bits of AVX2, not only its accuracy: then a program gives the same text on all of them.
#[test]
#[cfg(target_arch = "x86_64")]
fn wider_backends_give_the_bits_of_avx2() {
    if !avx2::supported() {
        return;
    }
    let mut rng = Rng(15);
    let mut s = Scratch::new();
    let old = &avx2::BACKEND;
    for b in available()
        .into_iter()
        .filter(|b| b.name.starts_with("avx") && b.name != old.name)
    {
        for case in 0..300 {
            let n = if case < 70 { case } else { rng.below(3000) };
            let mut x = rng.normals(n, [0.1, 1.0, 10.0, 100.0][case % 4]);
            for (v, special) in
                x.iter_mut()
                    .zip([0.0, -0.0, 88.0, -87.0, -104.0, 200.0, 1e-30, 1e-41, f32::NEG_INFINITY])
            {
                if case % 5 == 0 {
                    *v = special;
                }
            }
            let up = rng.normals(n, 1.0);
            let mut both = |f: &dyn Fn(&Backend, &mut Vec<f32>, &mut Scratch), what: &str| {
                let (mut a, mut w) = (x.clone(), x.clone());
                f(b, &mut a, &mut s);
                f(old, &mut w, &mut s);
                same_bits(&a, &w, &format!("{} {what} n={n}, against avx2", b.name));
            };
            both(&|b, x, _| (b.silu)(x), "silu");
            both(&|b, x, _| b.swiglu(&x.clone(), &up, x), "swiglu");
            both(&|b, x, _| b.glu(&up, &x.clone(), x), "glu");
            both(&|b, x, _| (b.exp)(x), "exp");
            both(&|b, x, _| b.add_scaled(x, &up, 0.37), "add_scaled");
            if n > 0 {
                both(&|b, x, _| b.softmax_rows(x, n), "softmax");
                both(&|b, x, _| b.rms_norm(&x.clone(), &up, 2.44e-10, x), "rms_norm");
            }
        }
        for case in 0..80 {
            let (t, head, n) = match case {
                0 => (438, 96, 32),
                1 => (317, 128, 1),
                _ => (1 + rng.below(200), 1 + rng.below(130), 1 + rng.below(40)),
            };
            let k = rng.normals(t * head, [0.2, 4.0][case % 2]);
            let v = rng.normals(t * head, 1.0);
            let start = rng.normals(n * head, 1.0);
            let mut run = |b: &Backend| {
                let mut packed = vec![f32::NAN; (b.attention_len)(t, head)];
                b.attention_pack(&k, head, &v, head, t, head, &mut packed);
                // The weights of one row, or of several.
                let (mut q, mut seen) = (start.clone(), vec![1.0; t * (1 + case % n.min(30))]);
                b.attention(&packed, t, head, &mut q, head, n, Some(&mut seen), &mut s);
                q.extend(seen);
                q
            };
            let (a, w) = (run(b), run(old));
            same_bits(
                &a,
                &w,
                &format!("{} attention t={t} head={head} n={n}, against avx2", b.name),
            );
        }
    }
}

/// Shows which backends this CPU can run, so that a green result says what it covers. Written past the capture of the test
/// runner on purpose: it hides what passing tests print.
#[test]
fn show_what_this_cpu_can_run() {
    use std::io::Write;
    let names: Vec<_> = available().iter().map(|b| b.name).collect();
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut text = format!("kernels tested here: {}\n", names.join(", "));
    #[cfg(target_arch = "x86_64")]
    {
        let features = [
            ("avx2", is_x86_feature_detected!("avx2")),
            ("fma", is_x86_feature_detected!("fma")),
            ("f16c", is_x86_feature_detected!("f16c")),
            ("avxvnni", is_x86_feature_detected!("avxvnni")),
            ("avx512f", is_x86_feature_detected!("avx512f")),
            ("avx512bw", is_x86_feature_detected!("avx512bw")),
            ("avx512vnni", is_x86_feature_detected!("avx512vnni")),
            ("amx, and allowed", amx::supported()),
        ];
        for (name, found) in features {
            text += &format!("  {name}: {}\n", if found { "yes" } else { "no" });
        }
    }
    std::io::stderr().write_all(text.as_bytes()).unwrap();
    assert_eq!(names.last(), Some(&"scalar"));
}

/// Kernels whose speed nobody has measured must not become the default by accident.
#[test]
#[cfg(target_arch = "x86_64")]
fn the_default_is_one_that_was_measured() {
    let want = if vnni::amx_is_faster() {
        "avx512-amx"
    } else if vnni::avx512_is_faster() {
        "avx512-vnni"
    } else {
        "avx2"
    };
    assert_eq!(available()[0].name, want);
}

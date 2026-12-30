//! Multiply-adds per second and per core cycle of every kernel, one thread.
//!
//! `cargo run --release --example kernel_bench [filter,filter] [milliseconds per line]`
//!
//! Weights come from a pool larger than the last-level cache, as they do in the model, where 24 layers pass by in turn. Each
//! line is the best and the median of many short runs, so a busy machine disturbs it as little as possible. Cycles are user-mode
//! core cycles from Linux perf events; elsewhere only the rates are shown, from wall time.
#[path = "perf/mod.rs"]
mod perf;

use perf::Counter;
use quill::kernels::{self as k, Backend, Format, Packed, Scratch};

/// Weights that pass by before the same ones come again.
const POOL_BYTES: usize = 48 << 20;

struct Bench {
    counter: Counter,
    filter: String,
    budget: f64,
}

impl Bench {
    fn wants(&self, name: &str) -> bool {
        self.filter.split(',').any(|f| name.contains(f))
    }

    /// `units` = multiply-adds (or values) one call of `f` handles.
    fn run(&self, name: &str, units: f64, mut f: impl FnMut(usize)) {
        if !self.wants(name) {
            return;
        }
        for i in 0..2 {
            f(i);
        }
        let mut runs = vec![];
        let begin = self.counter.read();
        let mut i = 2;
        while runs.len() < 5 || self.counter.since(begin).1 < self.budget {
            let start = self.counter.read();
            f(i);
            runs.push(self.counter.since(start));
            i += 1;
        }
        runs.sort_by(|a, b| a.1.total_cmp(&b.1));
        let median = runs[runs.len() / 2];
        let by_cycles = runs.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
        println!(
            "{name:<42} {:>8.2} {:>8.2} {:>9.1} {:>9.1} {:>7}",
            units / by_cycles,
            units / median.0,
            units / runs[0].1 / 1e9,
            units / median.1 / 1e9,
            runs.len()
        );
    }
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Weights shaped like a bell, as in a model: how large 4-bit weights are decides which kernel AVX2 can use.
fn weights(n: usize, seed: u64) -> Vec<f32> {
    let mut w = vec![0.0; n];
    for k in 0..6 {
        let part = noise(n, seed + 1000 * k);
        w.iter_mut().zip(part).for_each(|(w, p)| *w += p);
    }
    w
}

fn products(b: &Bench, backend: &'static Backend) {
    // The matrices as the engine stacks them. It works on 32 frames at a time in the encoder and one token in the decoder.
    let encoder: [(usize, usize, &[usize]); 9] = [
        (768, 4608, &[6, 12, 16, 25, 32, 40, 128]),
        (2304, 768, &[6, 12, 16, 25, 32, 40, 128]),
        (768, 2304, &[32]),
        (768, 768, &[32]),
        (4096, 768, &[32]),
        // The larger model.
        (1280, 7680, &[16, 32, 48, 64]),
        (3840, 1280, &[16, 32, 48, 64]),
        (1280, 3840, &[32]),
        (1280, 1280, &[32]),
    ];
    let decoder: [(usize, usize, &[usize]); 4] = [
        (1024, 6144, &[1, 2, 3, 4, 6]),
        (3072, 1024, &[1, 2, 4, 6]),
        (1024, 1024, &[1, 2, 4, 6]),
        (1024, 16384, &[1, 2, 3, 4, 6]),
    ];
    for (cols, rows, ns) in encoder.into_iter().chain(decoder) {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let name = |n: usize| format!("{format:?} {cols}->{rows} n={n}");
            if !ns.iter().any(|n| b.wants(&name(*n))) {
                continue;
            }
            let first = Packed::from_f32_with(backend, &weights(rows * cols, 7), rows, cols, format);
            let pool: Vec<Packed> = (0..(POOL_BYTES / first.as_bytes().len()).max(1))
                .map(|_| Packed::from_bytes(k::Bytes::from_slice(first.as_bytes()), rows, cols, format).unwrap())
                .collect();
            for n in ns {
                let x = noise(n * cols, 3);
                let mut y = vec![0.0; n * rows];
                let mut s = Scratch::new();
                b.run(&name(*n), (n * rows * cols) as f64, |i| {
                    k::matmul(&pool[i % pool.len()], &x, *n, None, &mut y, &mut s);
                });
            }
        }
    }
}

/// The same products with the weights in a mapped file, in small pages, as the engine uses them.
fn mapped(b: &Bench) {
    for (cols, rows, n) in [(768, 4608, 6), (768, 4608, 32), (1024, 6144, 1)] {
        for format in [Format::Q8, Format::Q4] {
            let name = format!("{format:?} {cols}->{rows} n={n} mapped");
            if !b.wants(&name) {
                continue;
            }
            let first = Packed::from_f32(&weights(rows * cols, 7), rows, cols, format);
            let len = first.as_bytes().len();
            let copies = (POOL_BYTES / len).max(1);
            let path = std::env::temp_dir().join(format!("kernel_bench_{}", std::process::id()));
            std::fs::write(&path, first.as_bytes().repeat(copies)).unwrap();
            let file = k::Bytes::map(&std::fs::File::open(&path).unwrap()).unwrap();
            std::fs::remove_file(&path).unwrap();
            let pool: Vec<Packed> = (0..copies)
                .map(|i| Packed::from_bytes(file.part(i * len..(i + 1) * len).unwrap(), rows, cols, format).unwrap())
                .collect();
            let (x, mut y, mut s) = (noise(n * cols, 3), vec![0.0; n * rows], Scratch::new());
            b.run(&name, (n * rows * cols) as f64, |i| {
                k::matmul(&pool[i % copies], &x, n, None, &mut y, &mut s)
            });
        }
    }
}

/// A whole feed-forward step of the encoder: its three parts one after the other, and in one pass where there is such a way.
fn feed_forward(b: &Bench, width: usize, inner: usize) {
    let name = |n: usize, how: &str| format!("Q4 feed-forward {width} n={n} {how}");
    let ns = [12, 16, 32, 48, 64];
    if !ns
        .iter()
        .any(|n| b.wants(&name(*n, "apart")) || b.wants(&name(*n, "together")))
    {
        return;
    }
    let first = Packed::from_f32(&weights(2 * inner * width, 7), 2 * inner, width, Format::Q4);
    let second = Packed::from_f32(&weights(width * inner, 8), width, inner, Format::Q4);
    let again =
        |p: &Packed| Packed::from_bytes(k::Bytes::from_slice(p.as_bytes()), p.rows(), p.cols(), Format::Q4).unwrap();
    let layers = POOL_BYTES / (first.as_bytes().len() + second.as_bytes().len());
    let pool: Vec<[Packed; 2]> = (0..layers).map(|_| [again(&first), again(&second)]).collect();
    for n in ns {
        let (x, mut y, mut s) = (noise(n * width, 3), vec![0.0; n * width], Scratch::new());
        let (mut both, mut z) = (vec![0.0; 2 * n * inner], vec![0.0; n * inner]);
        let units = (3 * n * width * inner) as f64;
        b.run(&name(n, "apart"), units, |i| {
            let [input, output] = &pool[i % layers];
            k::matmul(input, &x, n, None, &mut both, &mut s);
            for (both, z) in both.chunks(2 * inner).zip(z.chunks_mut(inner)) {
                k::swiglu(&both[..inner], &both[inner..], z);
            }
            k::matmul(output, &z, n, None, &mut y, &mut s);
        });
        // together: begin
        let [input, output] = &pool[0];
        if k::joins([input, output], n) {
            b.run(&name(n, "together"), units, |i| {
                let [input, output] = &pool[i % layers];
                k::feed_forward([input, output], &x, n, [None; 2], &mut y, &mut s);
            });
        }
        // together: end
    }
}

fn helpers(b: &Bench, be: &'static Backend) {
    let mut s = Scratch::new();
    // Attention of 32 frames over T: scores, then values. Last one: a decoder step over the encoder output.
    for (m, n, d) in [
        (32, 125, 96),
        (32, 96, 125),
        (32, 438, 96),
        (32, 96, 438),
        (1, 438, 128),
        (1, 128, 438),
    ] {
        let (a, w, mut c) = (noise(m * d, 1), noise(d * n, 2), vec![0.0; m * n]);
        b.run(&format!("gemm {m}x{n}, depth {d}"), (m * n * d) as f64, |_| {
            be.gemm_f32(m, n, d, &a, d, &w, n, &mut c, n, &mut s);
        });
    }
    // The same attention with prepared keys and values. Peaked: most frames get next to no weight, as when a word is written.
    for (n, t, head) in [
        (12, 125, 96),
        (32, 125, 96),
        (32, 312, 96),
        (32, 438, 96),
        (32, 300, 160),
        (1, 125, 128),
        (1, 312, 128),
        (1, 438, 128),
    ] {
        for (how, scale) in [("even", 0.1), ("peaked", 3.0)] {
            let keys: Vec<f32> = noise(t * head, 1).iter().map(|v| v * scale).collect();
            let (values, start) = (noise(t * head, 2), noise(n * head, 3));
            let one = (be.attention_len)(t, head);
            // As many heads as in the model pass by, so that a single row does not find everything in the cache.
            let mut packed = vec![0.0; one * 32];
            packed
                .chunks_mut(one)
                .for_each(|p| be.attention_pack(&keys, head, &values, head, t, head, p));
            let mut q = start.clone();
            b.run(
                &format!("attention {n} rows, {t} frames, {how}"),
                (2 * n * t * head) as f64,
                |i| {
                    q.copy_from_slice(&start);
                    be.attention(&packed[i % 32 * one..][..one], t, head, &mut q, head, n, None, &mut s);
                },
            );
            if how == "even" {
                b.run(
                    &format!("attention_pack {t} frames of {head}, values"),
                    (2 * t * head) as f64,
                    |i| {
                        be.attention_pack(&keys, head, &values, head, t, head, &mut packed[i % 32 * one..][..one]);
                    },
                );
            }
        }
    }
    let (t, ch) = (125, 768);
    let (x, mut y) = (noise(t * ch, 1), vec![0.0; t * ch]);
    let (kernel, bias) = (noise(9 * ch, 2), noise(ch, 3));
    b.run("depthwise 125x768", (t * ch * 9) as f64, |_| {
        be.depthwise_9(&x, t, ch, &kernel, &bias, &mut y)
    });
    println!("from here on: values, not multiply-adds");
    let x: Vec<f32> = noise(12 * 2304, 1).iter().map(|v| v * 4.0).collect();
    let up = noise(x.len(), 2);
    let mut y = x.clone();
    let len = x.len() as f64;
    b.run("silu", len, |_| (be.silu)(&mut y));
    b.run("swiglu", len, |_| be.swiglu(&x, &up, &mut y));
    b.run("glu", len, |_| be.glu(&x, &up, &mut y));
    b.run("softmax rows of 128", len, |_| be.softmax_rows(&mut y, 128));
    b.run("rms_norm rows of 768", len, |_| {
        be.rms_norm(&x, &up[..768], 1e-9, &mut y)
    });
    b.run("add_scaled", len, |_| be.add_scaled(&mut y, &x, 1e-9));
    let (cos, sin): (Vec<f32>, Vec<f32>) = (0..48).map(|i| ((i as f32).cos(), (i as f32).sin())).unzip();
    y.copy_from_slice(&x);
    b.run("rotate rows of 96", len, |_| {
        y.chunks_mut(96).for_each(|h| be.rotate(h, &cos, &sin))
    });
    b.run("exp", len, |_| {
        y.copy_from_slice(&x);
        (be.exp)(&mut y);
    });
    b.run("log", len, |_| {
        y.fill(3.0);
        (be.log)(&mut y);
    });
}

/// How fast this core can read memory at all: the limit for a single row.
fn memory(b: &Bench) {
    let data = noise(POOL_BYTES / 4, 5);
    let mut total = 0u32;
    b.run("read memory, bytes", POOL_BYTES as f64, |_| {
        total = data.iter().fold(total, |t, v| t.wrapping_add(v.to_bits()));
    });
    std::hint::black_box(total);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let filter = args.next().unwrap_or_default();
    let budget = args.next().map_or(0.3, |ms| ms.parse::<f64>().unwrap() / 1e3);
    let b = Bench {
        counter: Counter::new(),
        filter,
        budget,
    };
    let backend = k::best();
    println!("backend {}, best of many short runs, one thread", backend.name);
    println!(
        "{:<42} {:>8} {:>8} {:>9} {:>9} {:>7}",
        "", "/cycle", "median", "G/s", "median", "runs"
    );
    memory(&b);
    products(&b, backend);
    mapped(&b);
    feed_forward(&b, 768, 2304);
    feed_forward(&b, 1280, 3840);
    helpers(&b, backend);
}

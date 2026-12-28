//! Features to encoder frames of 80 ms.
//!
//! A layer is half a feed-forward, attention, a convolution and the other half of the feed-forward. Only attention and the
//! depthwise convolution look at other frames. So the work between two of these is done block by block, and a block of
//! frames stays in the cache through all steps:
//!
//! 1. `before`: feed-forward, then queries, keys and values
//! 2. `attend`: attention, one head at a time. The result takes the place of the queries
//! 3. `after`: its output matrix, then the first half of the convolution
//! 4. `finish`: depthwise convolution and the rest, second feed-forward, and right away step 1 of the next layer
use crate::Result;
use crate::config::{Config, SUBSAMPLING, Stack, TAPS};
use crate::kernels::{self, Bytes, Packed, Scratch};
use crate::weights::{Linear, Source};
use crate::worker::{Part, Worker, blocks, room, share};
use std::ops::Range;

/// Frames that go through the matrices together.
const BLOCK: usize = 32;

pub struct Encoder {
    pub size: Stack,
    eps: f32,
    subsampling: Subsampling,
    layers: Vec<Layer>,
    norm: Bytes,
}

struct Layer {
    ff1: FeedForward,
    ff2: FeedForward,
    att_norm: Bytes,
    att_in: Packed,
    q_norm: Bytes,
    k_norm: Bytes,
    att_out: Linear,
    conv_norm: Bytes,
    conv_in: Linear,
    depth: Bytes,
    depth_bias: Bytes,
    conv_out: Linear,
}

pub struct FeedForward {
    norm: Bytes,
    /// Gate and up in one matrix.
    input: Linear,
    output: Linear,
}

/// Encoder frames for a number of feature frames.
pub fn frames(features: usize) -> usize {
    features.div_ceil(SUBSAMPLING)
}

impl Linear {
    pub fn run(&self, x: &[f32], y: &mut [f32], scratch: &mut Scratch) {
        let bias = self.bias.as_ref().map(Bytes::as_f32);
        kernels::matmul(&self.weight, x, x.len() / self.weight.cols(), bias, y, scratch);
    }
}

impl FeedForward {
    pub fn load(source: &impl Source, name: &str, size: &Stack, bias: bool) -> Result<FeedForward> {
        let linear = |name: &str, rows, cols| match bias {
            true => source.linear_with_bias(name, rows, cols),
            false => source.linear(name, rows, cols),
        };
        Ok(FeedForward {
            norm: source.vector(&format!("{name}.norm"), size.width)?,
            input: linear(&format!("{name}.in"), 2 * size.inner, size.width)?,
            output: linear(&format!("{name}.out"), size.width, size.inner)?,
        })
    }

    /// x += out(silu(gate) * up)
    pub fn add(&self, x: &mut [f32], eps: f32, space: &mut Vec<f32>, scratch: &mut Scratch) {
        let (width, inner) = (self.output.weight.rows(), self.output.weight.cols());
        let n = x.len() / width;
        let space = room(space, n * (width + 3 * inner));
        let (h, space) = space.split_at_mut(n * width);
        let (both, y) = space.split_at_mut(2 * n * inner);
        kernels::rms_norm(x, self.norm.as_f32(), eps, h);
        self.input.run(h, both, scratch);
        for (both, y) in both.chunks_exact(2 * inner).zip(y.chunks_exact_mut(inner)) {
            let (gate, up) = both.split_at(inner);
            kernels::swiglu(gate, up, y);
        }
        self.output.run(y, h, scratch);
        kernels::add_scaled(x, h, 1.);
    }
}

/// Cosines and sines of the rotary position, one row of half a head per position.
pub struct Rotary {
    half: usize,
    rates: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotary {
    pub fn new(size: &Stack) -> Rotary {
        let half = size.head / 2;
        Rotary {
            half,
            rates: (0..half)
                .map(|i| 1. / size.theta.powf((2 * i) as f32 / size.head as f32))
                .collect(),
            cos: Vec::new(),
            sin: Vec::new(),
        }
    }

    pub fn reserve(&mut self, positions: usize) {
        for p in self.cos.len() / self.half..positions {
            self.cos.extend(self.rates.iter().map(|r| (p as f32 * r).cos()));
            self.sin.extend(self.rates.iter().map(|r| (p as f32 * r).sin()));
        }
    }

    /// Rotates all heads of the frame at `position`.
    pub fn turn(&self, position: usize, x: &mut [f32]) {
        let row = position * self.half..(position + 1) * self.half;
        for head in x.chunks_exact_mut(2 * self.half) {
            kernels::rotate(head, &self.cos[row.clone()], &self.sin[row.clone()]);
        }
    }
}

impl Encoder {
    pub fn load(source: &impl Source) -> Result<Encoder> {
        let config = source.config();
        let size = config.encoder.clone();
        if size.kv_heads != size.heads || size.heads * size.head != size.width {
            return Err("an encoder with grouped heads is not supported".into());
        }
        let layers = (0..size.layers).map(|i| Layer::load(source, i, &size));
        Ok(Encoder {
            eps: config.eps,
            subsampling: Subsampling::load(source, config)?,
            layers: layers.collect::<Result<_>>()?,
            norm: source.vector("enc.norm", size.width)?,
            size,
        })
    }

    /// Values that `run` works with for `t` frames.
    pub fn space(&self, t: usize) -> usize {
        5 * t * self.size.width
    }

    /// Encodes `mel` (rows of one value per band). The result is one row of `width` values for every encoder frame, at the
    /// start of `space`. The rest of `space` is free again afterwards.
    pub fn run(&self, mel: &[f32], rotary: &mut Rotary, space: &mut [f32], workers: &mut [Worker]) {
        let width = self.size.width;
        let t = frames(mel.len() / self.subsampling.bands);
        rotary.reserve(t);
        let rotary = &*rotary;
        let mut parts = space[..self.space(t)].chunks_exact_mut((t * width).max(1));
        // `q` holds the queries and then the result of the attention. `g` holds the input of the depthwise convolution.
        let [x, q, k, v, g] = std::array::from_fn(|_| parts.next().unwrap_or_default());

        share(
            workers,
            t,
            width,
            [&mut *x, &mut *q, &mut *k, &mut *v],
            |worker, range, [x, q, k, v]| {
                for (b, [x, q, k, v]) in rows(range, width, [x, q, k, v]) {
                    self.subsampling.run(mel, b.clone(), x, worker);
                    self.before(0, b, x, [q, k, v], rotary, worker);
                }
            },
        );
        for i in 0..self.layers.len() {
            let (k_all, v_all) = (&*k, &*v);
            share(workers, t, width, [&mut *q], |worker, range, [q]| {
                self.attend(range, q, k_all, v_all, worker);
            });
            share(
                workers,
                t,
                width,
                [&mut *x, &mut *q, &mut *g],
                |worker, range, [x, q, g]| {
                    for (b, [x, q, g]) in rows(range, width, [x, q, g]) {
                        self.after(i, b, x, q, g, worker);
                    }
                },
            );
            let g_all = &*g;
            share(
                workers,
                t,
                width,
                [&mut *x, &mut *q, &mut *k, &mut *v],
                |worker, range, [x, q, k, v]| {
                    for (b, [x, q, k, v]) in rows(range, width, [x, q, k, v]) {
                        self.finish(i, b.clone(), x, g_all, worker);
                        if i + 1 < self.layers.len() {
                            self.before(i + 1, b, x, [q, k, v], rotary, worker);
                        } else {
                            // The last norm, through the queries, which are free now.
                            kernels::rms_norm(x, self.norm.as_f32(), self.eps, q);
                            x.copy_from_slice(q);
                        }
                    }
                },
            );
        }
        if let Some(trace) = &mut workers[0].trace {
            trace.put("enc.final", width, 0, x);
        }
    }

    fn before(&self, i: usize, b: Range<usize>, x: &mut [f32], qkv: [&mut [f32]; 3], rotary: &Rotary, w: &mut Worker) {
        let (width, layer, eps) = (self.size.width, &self.layers[i], self.eps);
        layer.ff1.add(x, eps, &mut w.space, &mut w.scratch);
        w.lap(Part::FeedForward);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.after_ff1"), width, b.start, x);
        }
        let (h, all) = room(&mut w.space, 4 * x.len()).split_at_mut(x.len());
        kernels::rms_norm(x, layer.att_norm.as_f32(), eps, h);
        kernels::matmul(&layer.att_in, h, b.len(), None, all, &mut w.scratch);
        let [q, k, v] = qkv;
        for (n, all) in all.chunks_exact(3 * width).enumerate() {
            let at = n * width..(n + 1) * width;
            let (q, k) = (&mut q[at.clone()], &mut k[at.clone()]);
            kernels::rms_norm(&all[..width], layer.q_norm.as_f32(), eps, q);
            kernels::rms_norm(&all[width..2 * width], layer.k_norm.as_f32(), eps, k);
            rotary.turn(b.start + n, q);
            rotary.turn(b.start + n, k);
            v[at].copy_from_slice(&all[2 * width..]);
        }
        w.lap(Part::AttentionIn);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.k_rope"), width, b.start, k);
            trace.put(&format!("enc.{i}.v"), width, b.start, v);
        }
    }

    fn attend(&self, range: Range<usize>, q: &mut [f32], k: &[f32], v: &[f32], w: &mut Worker) {
        let (width, head) = (self.size.width, self.size.head);
        let t = k.len() / width;
        let (turned, scores) = room(&mut w.space, (head + BLOCK) * t).split_at_mut(head * t);
        for at in (0..width).step_by(head) {
            for (n, row) in k.chunks_exact(width).enumerate() {
                for (d, &x) in row[at..at + head].iter().enumerate() {
                    turned[d * t + n] = x;
                }
            }
            for (b, [q]) in rows(range.clone(), width, [&mut *q]) {
                let scores = &mut scores[..b.len() * t];
                kernels::gemm_f32(b.len(), t, head, &q[at..], width, turned, t, scores, t, &mut w.scratch);
                kernels::softmax_rows(scores, t);
                kernels::gemm_f32(
                    b.len(),
                    head,
                    t,
                    scores,
                    t,
                    &v[at..],
                    width,
                    &mut q[at..],
                    width,
                    &mut w.scratch,
                );
            }
        }
        w.lap(Part::Attention);
    }

    fn after(&self, i: usize, b: Range<usize>, x: &mut [f32], q: &[f32], g: &mut [f32], w: &mut Worker) {
        let (width, layer) = (self.size.width, &self.layers[i]);
        let h = room(&mut w.space, x.len());
        layer.att_out.run(q, h, &mut w.scratch);
        kernels::add_scaled(x, h, 1.);
        w.lap(Part::AttentionOut);
        let (h, u) = room(&mut w.space, 3 * x.len()).split_at_mut(x.len());
        kernels::rms_norm(x, layer.conv_norm.as_f32(), self.eps, h);
        layer.conv_in.run(h, u, &mut w.scratch);
        for (u, g) in u.chunks_exact(2 * width).zip(g.chunks_exact_mut(width)) {
            let (value, gate) = u.split_at(width);
            kernels::glu(value, gate, g);
        }
        w.lap(Part::Convolution);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.attn_ctx"), width, b.start, q);
            trace.put(&format!("enc.{i}.after_attn"), width, b.start, x);
            trace.put(&format!("enc.{i}.conv_glu"), width, b.start, g);
        }
    }

    fn finish(&self, i: usize, b: Range<usize>, x: &mut [f32], g: &[f32], w: &mut Worker) {
        let (width, layer) = (self.size.width, &self.layers[i]);
        let space = room(&mut w.space, 2 * x.len() + width);
        let (outside, space) = space.split_at_mut(width);
        outside.fill(0.);
        let outside = &*outside;
        let (h, y) = space.split_at_mut(x.len());
        for (t, h) in b.clone().zip(h.chunks_exact_mut(width)) {
            // Frames before the start and after the end count as silence.
            let seen = std::array::from_fn(|tap| {
                let from = ((t + tap).wrapping_sub(TAPS / 2)).saturating_mul(width);
                g.get(from..from.saturating_add(width)).unwrap_or(outside)
            });
            kernels::weighted_sum_9(seen, layer.depth.as_f32(), layer.depth_bias.as_f32(), h);
        }
        kernels::silu(h);
        layer.conv_out.run(h, y, &mut w.scratch);
        kernels::add_scaled(x, y, 1.);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.conv_silu"), width, b.start, h);
            trace.put(&format!("enc.{i}.after_conv"), width, b.start, x);
        }
        w.lap(Part::Convolution);
        layer.ff2.add(x, self.eps, &mut w.space, &mut w.scratch);
        w.lap(Part::FeedForward);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.out"), width, b.start, x);
        }
    }
}

impl Layer {
    fn load(source: &impl Source, i: usize, size: &Stack) -> Result<Layer> {
        let name = |part: &str| format!("enc.{i}.{part}");
        let d = size.width;
        Ok(Layer {
            ff1: FeedForward::load(source, &name("ff1"), size, true)?,
            ff2: FeedForward::load(source, &name("ff2"), size, true)?,
            att_norm: source.vector(&name("att.norm"), d)?,
            att_in: source.matrix(&name("att.in"), 3 * d, d)?,
            q_norm: source.vector(&name("att.q_norm"), size.head)?,
            k_norm: source.vector(&name("att.k_norm"), size.head)?,
            att_out: source.linear_with_bias(&name("att.out"), d, d)?,
            conv_norm: source.vector(&name("conv.norm"), d)?,
            conv_in: source.linear_with_bias(&name("conv.in"), 2 * d, d)?,
            depth: source.vector(&name("conv.depth"), TAPS * d)?,
            depth_bias: source.vector(&name("conv.depth.bias"), d)?,
            conv_out: source.linear_with_bias(&name("conv.out"), d, d)?,
        })
    }
}

/// Walks through `range` in blocks and hands out the matching rows of every buffer.
fn rows<const N: usize>(
    range: Range<usize>,
    width: usize,
    buffers: [&mut [f32]; N],
) -> impl Iterator<Item = (Range<usize>, [&mut [f32]; N])> {
    let mut buffers = buffers;
    blocks(range, BLOCK).map(move |b| {
        let parts = buffers
            .each_mut()
            .map(|x| x.split_off_mut(..b.len() * width).expect("too small"));
        (b, parts)
    })
}

/// Three convolutions that halve time and frequency each, then one matrix. A clip's feature maps would take 90 MB. Here
/// only the last rows of each exist, because a row needs just three rows of the map before.
struct Subsampling {
    bands: usize,
    channels: usize,
    conv: Linear,
    depth: [(Bytes, Bytes); 2],
    point: [Linear; 2],
    out: Linear,
}

/// The last rows of a feature map. Row `r` sits in place `r % 4`.
struct Recent<'a> {
    rows: [&'a mut [f32]; 4],
    held: [Option<usize>; 4],
}

impl<'a> Recent<'a> {
    fn new(space: &'a mut [f32]) -> Recent<'a> {
        let mut parts = space.chunks_exact_mut(space.len() / 4);
        Recent {
            rows: std::array::from_fn(|_| parts.next().unwrap_or_default()),
            held: [None; 4],
        }
    }

    fn missing(&self, r: usize) -> bool {
        self.held[r % 4] != Some(r)
    }
}

impl Subsampling {
    fn load(source: &impl Source, config: &Config) -> Result<Subsampling> {
        let c = config.sub_channels;
        let depth = |name: &str| -> Result<(Bytes, Bytes)> {
            Ok((source.vector(name, 9 * c)?, source.vector(&format!("{name}.bias"), c)?))
        };
        let inputs = c * config.mels / SUBSAMPLING;
        Ok(Subsampling {
            bands: config.mels,
            channels: c,
            conv: source.linear_with_bias("sub.conv", c, 9)?,
            depth: [depth("sub.depth1")?, depth("sub.depth2")?],
            point: [
                source.linear_with_bias("sub.point1", c, c)?,
                source.linear_with_bias("sub.point2", c, c)?,
            ],
            out: source.linear_with_bias("sub.out", config.encoder.width, inputs)?,
        })
    }

    /// Encoder frames `range` of the features `mel`, into `out`.
    fn run(&self, mel: &[f32], range: Range<usize>, out: &mut [f32], w: &mut Worker) {
        let (bands, c) = (self.bands, self.channels);
        let total = mel.len() / bands;
        // Values in a row of the three maps, and how many rows the first two have.
        let sizes = [bands / 2 * c, bands / 4 * c, bands / 8 * c];
        let lengths = [total.div_ceil(2), total.div_ceil(2).div_ceil(2)];
        let (start, n) = (range.start, range.len());
        let sums = sizes[1];
        let space = room(
            &mut w.space,
            4 * sizes[0] + 4 * sizes[1] + n * sizes[2] + sums + 9 * bands / 2 + c,
        );
        let (first, space) = space.split_at_mut(4 * sizes[0]);
        let (second, space) = space.split_at_mut(4 * sizes[1]);
        let (third, space) = space.split_at_mut(n * sizes[2]);
        let (sums, space) = space.split_at_mut(sums);
        let (patches, outside) = space.split_at_mut(9 * bands / 2);
        outside.fill(0.);
        let outside = &*outside;
        let (mut first, mut second) = (Recent::new(first), Recent::new(second));
        let scratch = &mut w.scratch;

        for (t, third) in range.zip(third.chunks_exact_mut(sizes[2])) {
            for r2 in around(t, lengths[1]) {
                if !second.missing(r2) {
                    continue;
                }
                for r1 in around(r2, lengths[0]) {
                    if first.missing(r1) {
                        self.patches(mel, r1, patches);
                        let row = &mut *first.rows[r1 % 4];
                        self.conv.run(patches, row, scratch);
                        kernels::silu(row);
                        first.held[r1 % 4] = Some(r1);
                    }
                }
                let row = &mut *second.rows[r2 % 4];
                self.halve(0, &first, r2, lengths[0], outside, sums, row, scratch);
                second.held[r2 % 4] = Some(r2);
            }
            self.halve(1, &second, t, lengths[1], outside, sums, third, scratch);
        }
        self.out.run(third, out, scratch);
        w.lap(Part::Subsampling);
        if let Some(trace) = &mut w.trace {
            trace.put("sub.out", self.out.weight.rows(), start, out);
        }
    }

    /// The 3 x 3 features around every second band, for row `r` of the first map.
    fn patches(&self, mel: &[f32], r: usize, patches: &mut [f32]) {
        let bands = self.bands;
        for (f, patch) in patches.as_chunks_mut::<9>().0.iter_mut().enumerate() {
            for (i, patch) in patch.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let row = (2 * r + i).wrapping_sub(1).saturating_mul(bands);
                let row = mel.get(row..row.saturating_add(bands));
                for (j, y) in patch.iter_mut().enumerate() {
                    let at = (2 * f + j).wrapping_sub(1);
                    *y = row.and_then(|row| row.get(at)).copied().unwrap_or(0.);
                }
            }
        }
    }

    /// Row `r` of the next map: a depthwise 3 x 3 convolution with stride 2, a matrix over the channels, and SiLU.
    #[allow(clippy::too_many_arguments)]
    fn halve(
        &self,
        stage: usize,
        map: &Recent,
        r: usize,
        length: usize,
        outside: &[f32],
        sums: &mut [f32],
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        let c = self.channels;
        let (kernel, bias) = &self.depth[stage];
        let sums = &mut sums[..out.len()];
        for (f, sum) in sums.chunks_exact_mut(c).enumerate() {
            let seen = std::array::from_fn(|i| {
                let row = (2 * r + i / 3).wrapping_sub(1);
                let at = (2 * f + i % 3).wrapping_sub(1).saturating_mul(c);
                let row: &[f32] = if row < length { &*map.rows[row % 4] } else { &[] };
                row.get(at..at.saturating_add(c)).unwrap_or(outside)
            });
            kernels::weighted_sum_9(seen, kernel.as_f32(), bias.as_f32(), sum);
        }
        self.point[stage].run(sums, out, scratch);
        kernels::silu(out);
    }
}

/// Rows of the map before that row `r` needs.
fn around(r: usize, length: usize) -> Range<usize> {
    (2 * r).saturating_sub(1)..(2 * r + 2).min(length)
}

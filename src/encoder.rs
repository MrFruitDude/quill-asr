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
//!
//! While somebody is still speaking, the frames come in steps. Then [`Past`] holds what the layers need from the frames that
//! are final. A finished clip is the same computation with nothing in the past.
use crate::Result;
use crate::config::{Config, SUBSAMPLING, Stack, TAPS};
use crate::kernels::{self, Bytes, Packed, Scratch};
use crate::weights::{Linear, Source};
use crate::worker::{Part, Worker, blocks, room, share};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// Feature frames in one encoder frame.
pub const MELS: usize = SUBSAMPLING;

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

/// What a live call keeps of the encoder's frames that are final: for some of the layers the keys and values of the last
/// [`Past::MOST`] frames, in 8 bits, and the last rows that went into the depthwise convolution. Positions count from the start
/// of the turn, so nothing that is stored ever changes.
pub struct Past {
    /// Final frames of the turn. New frames have positions from here on.
    frames: usize,
    /// How many of the last ones are stored.
    held: usize,
    head: usize,
    first_layer: usize,
    layers: Vec<PastLayer>,
}

struct PastLayer {
    keys: Rows,
    values: Rows,
    /// The newest [`REACH`] rows.
    conv: Vec<f32>,
}

/// One row per frame, with one scale for every head.
struct Rows {
    data: Vec<i8>,
    scales: Vec<f32>,
}

impl Rows {
    /// Adds rows behind the first `held`. If there are too many, the oldest go.
    fn push(&mut self, held: usize, head: usize, width: usize, x: &[f32]) {
        let heads = width / head;
        let new = (x.len() / width).min(Past::MOST);
        let x = &x[x.len() - new * width..];
        let stay = held.min(Past::MOST - new);
        self.data.copy_within((held - stay) * width..held * width, 0);
        self.scales.copy_within((held - stay) * heads..held * heads, 0);
        self.data.resize((stay + new) * width, 0);
        self.scales.resize((stay + new) * heads, 0.);
        let parts = x
            .chunks_exact(head)
            .zip(self.data[stay * width..].chunks_exact_mut(head));
        for ((x, q), scale) in parts.zip(&mut self.scales[stay * heads..]) {
            *scale = x.iter().fold(1e-20f32, |m, x| m.max(x.abs())) / 127.;
            for (q, x) in q.iter_mut().zip(x) {
                *q = (x / *scale).round_ties_even() as i8;
            }
        }
    }

    /// Head number `j` of row `t`.
    fn widen(&self, t: usize, j: usize, head: usize, width: usize, y: &mut [f32]) {
        let scale = self.scales[t * (width / head) + j];
        for (y, &q) in y.iter_mut().zip(&self.data[t * width + j * head..][..head]) {
            *y = f32::from(q) * scale;
        }
    }
}

/// Frames before and after its own that the depthwise convolution looks at.
const REACH: usize = TAPS / 2;
/// Encoder frames before the first new one whose features the subsampling has to see again.
const CONTEXT: usize = 2;

impl Past {
    /// Older frames are forgotten: 10 s are enough, 5 s are not.
    pub const MOST: usize = 125;

    pub fn new(size: &Stack, layers: Range<usize>) -> Past {
        let rows = || Rows {
            data: Vec::new(),
            scales: Vec::new(),
        };
        let layer = |_| PastLayer {
            keys: rows(),
            values: rows(),
            conv: vec![0.; REACH * size.width],
        };
        Past {
            frames: 0,
            held: 0,
            head: size.head,
            first_layer: layers.start,
            layers: layers.map(layer).collect(),
        }
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The first encoder frame whose features the next step has to be given.
    pub fn first(&self) -> usize {
        self.frames.saturating_sub(CONTEXT)
    }

    pub fn memory(&self) -> usize {
        let rows = |r: &Rows| r.data.capacity() + 4 * r.scales.capacity();
        let layer = |l: &PastLayer| rows(&l.keys) + rows(&l.values) + 4 * l.conv.len();
        self.layers.iter().map(layer).sum()
    }

    /// Forgets everything. The next new frame is number `frame` of the turn.
    pub fn restart(&mut self, frame: usize) {
        (self.frames, self.held) = (frame, 0);
        for layer in &mut self.layers {
            layer.conv.fill(0.);
        }
    }

    /// Adds rows of keys and values of layer `i`. They count only once `frames` and `held` are moved on.
    fn keep(&mut self, i: usize, k: &[f32], v: &[f32]) {
        let layer = &mut self.layers[i - self.first_layer];
        let width = layer.conv.len() / REACH;
        layer.keys.push(self.held, self.head, width, k);
        layer.values.push(self.held, self.head, width, v);
    }

    /// Moves the window of rows for the depthwise convolution on by the rows of `g`.
    fn keep_conv(&mut self, i: usize, g: &[f32]) {
        let conv = &mut self.layers[i - self.first_layer].conv;
        let g = &g[g.len().saturating_sub(conv.len())..];
        conv.copy_within(g.len().., 0);
        let from = conv.len() - g.len();
        conv[from..].copy_from_slice(g);
    }
}

/// What the encoder starts from.
pub enum Input<'a> {
    /// Rows of one value per band.
    Mel(&'a [f32]),
    /// That many frames which the layers before have already written to the start of the working space.
    Ready(usize),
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

    /// The number of layers that a live call runs while somebody speaks. The others need the whole turn.
    pub fn lower(&self) -> usize {
        self.size.layers / 2
    }

    /// Runs some of the layers. The result is one row of `width` values for every encoder frame, at the start of `space`. The
    /// rest of `space` is free again afterwards.
    ///
    /// With a `past`, the features start at encoder frame [`Past::first`], and the result is only for the frames after the
    /// final ones. The first `keep` of these become final too. With `keep` 0 nothing changes.
    ///
    /// Returns false if `stop` was set before the end. A step that makes frames final always runs to its end, because half a
    /// step would leave the past half changed.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        input: Input,
        layers: Range<usize>,
        mut past: Option<(&mut Past, usize)>,
        rotary: &mut Rotary,
        space: &mut [f32],
        workers: &mut [Worker],
        stop: &AtomicBool,
    ) -> bool {
        let width = self.size.width;
        // Position of the first new frame, and how many frames at the start of `mel` are only there for the subsampling.
        let start = past.as_ref().map_or(0, |(p, _)| p.frames);
        let skip = past.as_ref().map_or(0, |(p, _)| p.frames - p.first());
        let t = match input {
            Input::Mel(mel) => frames(mel.len() / self.subsampling.bands) - skip,
            Input::Ready(t) => t,
        };
        rotary.reserve(start + t);
        let rotary = &*rotary;
        if let Some((past, keep)) = &mut past {
            assert!(*keep <= t && past.first_layer == layers.start && past.layers.len() == layers.len());
        }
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
                    if let Input::Mel(mel) = input {
                        self.subsampling.run(mel, b.start + skip..b.end + skip, x, worker);
                    }
                    self.before(layers.start, b.start + start, x, [q, k, v], rotary, worker);
                }
            },
        );
        for i in layers.clone() {
            let looking = past.as_ref().is_none_or(|(_, keep)| *keep == 0);
            if looking && stop.load(Ordering::Relaxed) {
                return false;
            }
            let (k_all, v_all, before) = (&*k, &*v, past.as_ref().map(|(p, _)| &**p));
            share(workers, t, width, [&mut *q], |worker, range, [q]| {
                self.attend(i, range, q, k_all, v_all, before, worker);
            });
            if let Some((past, keep)) = &mut past {
                past.keep(i, &k[..*keep * width], &v[..*keep * width]);
            }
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
            let (g_all, before) = (
                &*g,
                past.as_ref().map(|(p, _)| p.layers[i - layers.start].conv.as_slice()),
            );
            share(
                workers,
                t,
                width,
                [&mut *x, &mut *q, &mut *k, &mut *v],
                |worker, range, [x, q, k, v]| {
                    for (b, [x, q, k, v]) in rows(range, width, [x, q, k, v]) {
                        self.finish(i, b.clone(), x, g_all, before, worker);
                        if i + 1 < layers.end {
                            self.before(i + 1, b.start + start, x, [q, k, v], rotary, worker);
                        } else if i + 1 == self.layers.len() {
                            // The last norm, through the queries, which are free now.
                            kernels::rms_norm(x, self.norm.as_f32(), self.eps, q);
                            x.copy_from_slice(q);
                        }
                    }
                },
            );
            if let Some((past, keep)) = &mut past {
                past.keep_conv(i, &g[..*keep * width]);
            }
        }
        if let Some((past, keep)) = &mut past {
            past.frames += *keep;
            past.held = (past.held + *keep).min(Past::MOST);
        }
        if let Some(trace) = &mut workers[0].trace {
            trace.put("enc.final", width, start, x);
        }
        true
    }

    /// `start` is the position of the first row of `x`.
    fn before(&self, i: usize, start: usize, x: &mut [f32], qkv: [&mut [f32]; 3], rotary: &Rotary, w: &mut Worker) {
        let (width, layer, eps) = (self.size.width, &self.layers[i], self.eps);
        layer.ff1.add(x, eps, &mut w.space, &mut w.scratch);
        w.lap(Part::FeedForward);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.after_ff1"), width, start, x);
        }
        let (h, all) = room(&mut w.space, 4 * x.len()).split_at_mut(x.len());
        kernels::rms_norm(x, layer.att_norm.as_f32(), eps, h);
        kernels::matmul(&layer.att_in, h, x.len() / width, None, all, &mut w.scratch);
        let [q, k, v] = qkv;
        for (n, all) in all.chunks_exact(3 * width).enumerate() {
            let at = n * width..(n + 1) * width;
            let (q, k) = (&mut q[at.clone()], &mut k[at.clone()]);
            kernels::rms_norm(&all[..width], layer.q_norm.as_f32(), eps, q);
            kernels::rms_norm(&all[width..2 * width], layer.k_norm.as_f32(), eps, k);
            rotary.turn(start + n, q);
            rotary.turn(start + n, k);
            v[at].copy_from_slice(&all[2 * width..]);
        }
        w.lap(Part::AttentionIn);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.k_rope"), width, start, k);
            trace.put(&format!("enc.{i}.v"), width, start, v);
        }
    }

    /// Attention of the queries `q` for rows `range` over the frames of the past and the new ones, `k` and `v`.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        i: usize,
        range: Range<usize>,
        q: &mut [f32],
        k: &[f32],
        v: &[f32],
        past: Option<&Past>,
        w: &mut Worker,
    ) {
        let (width, head) = (self.size.width, self.size.head);
        let old = past.map_or(0, |p| p.held);
        let t = old + k.len() / width;
        let space = room(&mut w.space, (head + BLOCK + head) * t + head);
        let (keys, space) = space.split_at_mut(head * t);
        let (scores, space) = space.split_at_mut(BLOCK * t);
        let (joined, row) = space.split_at_mut(head * t);
        for (j, at) in (0..width).step_by(head).enumerate() {
            // The keys of this head, one row per dimension.
            let mut turn = |n: usize, row: &[f32]| {
                for (d, &x) in row.iter().enumerate() {
                    keys[d * t + n] = x;
                }
            };
            for (n, k) in k.chunks_exact(width).enumerate() {
                turn(old + n, &k[at..at + head]);
            }
            let (values, stride) = match past {
                Some(past) if old > 0 => {
                    let layer = &past.layers[i - past.first_layer];
                    let (before, new) = joined.split_at_mut(old * head);
                    for (n, value) in before.chunks_exact_mut(head).enumerate() {
                        layer.keys.widen(n, j, head, width, row);
                        turn(n, row);
                        layer.values.widen(n, j, head, width, value);
                    }
                    for (to, v) in new.chunks_exact_mut(head).zip(v.chunks_exact(width)) {
                        to.copy_from_slice(&v[at..at + head]);
                    }
                    (&*joined, head)
                }
                _ => (&v[at..], width),
            };
            for (b, [q]) in rows(range.clone(), width, [&mut *q]) {
                let (n, scores) = (b.len(), &mut scores[..b.len() * t]);
                kernels::gemm_f32(n, t, head, &q[at..], width, keys, t, scores, t, &mut w.scratch);
                kernels::softmax_rows(scores, t);
                let out = &mut q[at..];
                kernels::gemm_f32(n, head, t, scores, t, values, stride, out, width, &mut w.scratch);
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

    /// `before` are the rows that came before `g`, if there were any.
    fn finish(&self, i: usize, b: Range<usize>, x: &mut [f32], g: &[f32], before: Option<&[f32]>, w: &mut Worker) {
        let (width, layer) = (self.size.width, &self.layers[i]);
        let space = room(&mut w.space, 2 * x.len() + width);
        let (outside, space) = space.split_at_mut(width);
        outside.fill(0.);
        let outside = &*outside;
        let (h, y) = space.split_at_mut(x.len());
        for (t, h) in b.clone().zip(h.chunks_exact_mut(width)) {
            // Frames before the start and after the end count as silence.
            let seen = std::array::from_fn(|tap| {
                let (rows, row) = match (t + tap).checked_sub(REACH) {
                    Some(row) => (g, row),
                    None => (before.unwrap_or_default(), t + tap),
                };
                rows.get(row * width..(row + 1) * width).unwrap_or(outside)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Format;
    use crate::tokenizer::Tokenizer;

    /// A small network with random weights.
    struct Random(Config);

    impl Random {
        fn new() -> Random {
            let size = Stack {
                layers: 3,
                width: 16,
                inner: 24,
                heads: 2,
                kv_heads: 2,
                head: 8,
                theta: 1e4,
            };
            Random(Config {
                mels: 16,
                sub_channels: 4,
                encoder: size.clone(),
                decoder: size,
                vocab: 8,
                end_token: 3,
                max_tokens: 16,
                eps: 1e-9,
            })
        }

        fn numbers(name: &str, count: usize) -> Vec<f32> {
            let mut seed = name
                .bytes()
                .fold(7u32, |s, b| s.wrapping_mul(31).wrapping_add(b.into()));
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) as f32 / 32768. - 1.) * 0.7
            };
            (0..count).map(|_| next()).collect()
        }
    }

    impl Source for Random {
        fn config(&self) -> &Config {
            &self.0
        }

        fn config_json(&self) -> String {
            String::new()
        }

        fn tokenizer(&self) -> Result<Tokenizer> {
            Err("none".into())
        }

        fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
            let w = Random::numbers(name, rows * cols);
            Ok(Packed::from_f32(&w, rows, cols, Format::F32))
        }

        fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
            Ok(Bytes::from_f32(Random::numbers(name, len)))
        }
    }

    /// Runs `cuts`, pairs of (frames that are final afterwards, frames heard). Returns the final frames.
    fn steps(encoder: &Encoder, mel: &[f32], cuts: &[(usize, usize)], threads: usize) -> Vec<f32> {
        let (bands, never) = (16, AtomicBool::new(false));
        let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::default()).collect();
        let (mut past, mut rotary) = (Past::new(&encoder.size, 0..3), Rotary::new(&encoder.size));
        let mut out = Vec::new();
        for &(last, heard) in cuts {
            let keep = last - past.frames();
            let end = (heard * 8 * bands).min(mel.len());
            let part = &mel[past.first() * 8 * bands..end];
            let mut space = vec![f32::NAN; encoder.space(heard - past.frames())];
            encoder.run(
                Input::Mel(part),
                0..3,
                Some((&mut past, keep)),
                &mut rotary,
                &mut space,
                &mut workers,
                &never,
            );
            out.extend_from_slice(&space[..keep * encoder.size.width]);
        }
        out
    }

    fn close(a: &[f32], b: &[f32], most: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= most)
    }

    #[test]
    fn steps_and_whole_passes_agree() {
        let encoder = Encoder::load(&Random::new()).unwrap();
        // 90 frames, the last of them not complete.
        let mel = Random::numbers("mel", (90 * 8 - 3) * 16);
        let never = AtomicBool::new(false);
        let (mut rotary, mut space) = (Rotary::new(&encoder.size), vec![f32::NAN; encoder.space(90)]);
        let mut workers = [Worker::default()];
        assert!(encoder.run(
            Input::Mel(&mel),
            0..3,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            &never
        ));
        let whole = space[..90 * 16].to_vec();
        // Two parts of the layers, one after the other, are the same as all at once.
        space.fill(f32::NAN);
        assert!(encoder.run(
            Input::Mel(&mel),
            0..1,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            &never
        ));
        assert!(encoder.run(
            Input::Ready(90),
            1..3,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            &never
        ));
        assert!(close(&space[..90 * 16], &whole, 0.));

        // One step over everything is a whole pass, with any number of threads.
        assert!(close(&steps(&encoder, &mel, &[(90, 90)], 1), &whole, 1e-5));
        assert!(close(&steps(&encoder, &mel, &[(90, 90)], 3), &whole, 1e-5));

        // The first step does not know what follows.
        let two = steps(&encoder, &mel, &[(25, 37), (50, 62), (90, 90)], 1);
        let start = steps(&encoder, &mel[..37 * 8 * 16], &[(37, 37)], 1);
        assert!(close(&two[..25 * 16], &start[..25 * 16], 1e-5));
        assert!(!close(&two[..25 * 16], &whole[..25 * 16], 1e-3));
        // Looks that keep nothing change nothing, and threads do not either.
        let looks = [(0, 5), (25, 37), (25, 40), (25, 51), (50, 62), (50, 90), (90, 90)];
        assert!(close(&steps(&encoder, &mel, &looks, 1), &two, 1e-6));
        assert!(close(
            &steps(&encoder, &mel, &[(25, 37), (50, 62), (90, 90)], 2),
            &two,
            1e-5
        ));
    }

    /// The rule for a step, computed the slow way: every layer runs over all frames so far, but the results of final frames are
    /// replaced by what they were when they became final.
    #[test]
    fn a_later_step_reads_the_past_as_it_was() {
        let encoder = Encoder::load(&Random::new()).unwrap();
        let mel = Random::numbers("mel", 60 * 8 * 16);
        let got = steps(&encoder, &mel, &[(25, 37), (60, 60)], 1);

        let (d, bands) = (16, 16);
        let mut worker = Worker::default();
        let mut rotary = Rotary::new(&encoder.size);
        rotary.reserve(60);
        // Per layer: keys, values and rows for the convolution of the frames that are final.
        let mut held: Vec<[Vec<f32>; 3]> = vec![Default::default(); 3];
        let (mut out, mut first) = (Vec::new(), 0);
        for (last, heard) in [(25, 37), (60, 60)] {
            let n = heard - first;
            let mut x = vec![0.; n * d];
            encoder
                .subsampling
                .run(&mel[..heard * 8 * bands], first..heard, &mut x, &mut worker);
            for (i, held) in held.iter_mut().enumerate() {
                let [mut q, mut k, mut v, mut g] = [0; 4].map(|_| vec![0.; n * d]);
                encoder.before(i, first, &mut x, [&mut q, &mut k, &mut v], &rotary, &mut worker);
                let join = |old: &[f32], new: &[f32]| [old, new].concat();
                let (all_k, all_v) = (join(&held[0], &k), join(&held[1], &v));
                encoder.attend(i, 0..n, &mut q, &all_k, &all_v, None, &mut worker);
                encoder.after(i, 0..n, &mut x, &q, &mut g, &mut worker);
                let all_g = join(&held[2], &g);
                // The convolution over all rows, of which only the new ones are used.
                encoder.finish(i, first..heard, &mut x, &all_g, None, &mut worker);
                for (held, new) in held.iter_mut().zip([&k, &v, &g]) {
                    held.extend_from_slice(&new[..(last - first) * d]);
                }
            }
            let mut y = vec![0.; n * d];
            kernels::rms_norm(&x, encoder.norm.as_f32(), encoder.eps, &mut y);
            out.extend_from_slice(&y[..(last - first) * d]);
            first = last;
        }
        // The past is kept in 8 bits, so this is not exact.
        assert!(close(&got, &out, 0.05));
        assert!(!close(&got, &out, 1e-6));
        assert!(close(&got[..25 * d], &out[..25 * d], 1e-5));
    }

    #[test]
    fn only_the_newest_rows_stay() {
        let mut rows = Rows {
            data: Vec::new(),
            scales: Vec::new(),
        };
        let (width, head) = (8, 4);
        let row = |t: usize| -> Vec<f32> { (0..width).map(|d| (t * width + d) as f32 / 100. - 3.).collect() };
        let mut held = 0;
        for (from, to) in [(0, 60), (60, 61), (61, 130), (130, 170), (170, 400)] {
            let new: Vec<f32> = (from..to).flat_map(row).collect();
            rows.push(held, head, width, &new);
            held = (held + to - from).min(Past::MOST);
            assert_eq!(rows.data.len(), held * width);
            let mut y = [0.; 4];
            for n in 0..held {
                for j in 0..2 {
                    rows.widen(n, j, head, width, &mut y);
                    let want = &row(to - held + n)[j * head..][..head];
                    let most = want.iter().fold(0f32, |m, x| m.max(x.abs()));
                    assert!(close(&y, want, most / 250.), "{to} {n} {j}: {y:?}, not {want:?}");
                }
            }
        }
    }
}

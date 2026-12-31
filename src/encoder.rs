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
use crate::shelf::{Shelf, product};
use crate::weights::{Linear, Source};
use crate::worker::{Part, Worker, blocks, room, share};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// Frames that go through the matrices together. The weights are read once per block, so 64 frames cost less than 32 for the whole
/// program: on x86-64 with AVX2 2 to 3%, on ARM servers 1 to 2% and with the larger model 2 to 5%. On an Apple M1 it is the same.
const BLOCK: usize = 64;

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

/// A layer for use right now: the one in the mapped file, or a copy that was read for the moment.
enum Ready<'a> {
    Here(&'a Layer),
    Copy(Box<Layer>, Bytes),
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

    /// The same with weights that may have been left on the disk.
    fn run_from(&self, x: &[f32], y: &mut [f32], scratch: &mut Scratch, shelf: Option<&mut Shelf>) {
        let bias = self.bias.as_ref().map(Bytes::as_f32);
        product(&self.weight, x, x.len() / self.weight.cols(), bias, y, scratch, shelf);
    }

    fn over(&self, from: &Bytes, copy: &Bytes) -> Linear {
        Linear {
            weight: self.weight.over(from, copy),
            bias: self.bias.as_ref().map(|b| b.over(from, copy)),
        }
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
    pub fn add(
        &self,
        x: &mut [f32],
        eps: f32,
        space: &mut Vec<f32>,
        scratch: &mut Scratch,
        mut shelf: Option<&mut Shelf>,
    ) {
        let (width, inner) = (self.output.weight.rows(), self.output.weight.cols());
        let n = x.len() / width;
        let both = [&self.input, &self.output];
        let weights = both.map(|m| &m.weight);
        let here = shelf.as_ref().is_none_or(|s| weights.iter().all(|w| s.holds(w)));
        let joined = here && kernels::joins(weights, n);
        // All of it at once: growing later could lose `h`.
        let space = room(space, n * (width + if joined { width } else { 3 * inner }));
        let (h, space) = space.split_at_mut(n * width);
        kernels::rms_norm(x, self.norm.as_f32(), eps, h);
        if joined {
            let bias = both.map(|m| m.bias.as_ref().map(Bytes::as_f32));
            kernels::feed_forward(weights, h, n, bias, space, scratch);
            return kernels::add_scaled(x, space, 1.);
        }
        let (both, y) = space.split_at_mut(2 * n * inner);
        self.input.run_from(h, both, scratch, shelf.as_deref_mut());
        self.activate(both, y);
        self.output.run_from(y, h, scratch, shelf);
        kernels::add_scaled(x, h, 1.);
    }

    /// Both matrices, in the order in which they are used.
    pub fn weights(&self) -> [&Packed; 2] {
        [&self.input.weight, &self.output.weight]
    }

    fn over(&self, from: &Bytes, copy: &Bytes) -> FeedForward {
        FeedForward {
            norm: self.norm.over(from, copy),
            input: self.input.over(from, copy),
            output: self.output.over(from, copy),
        }
    }

    /// silu(gate) * up
    fn activate(&self, both: &[f32], y: &mut [f32]) {
        let inner = self.output.weight.cols();
        for (both, y) in both.chunks_exact(2 * inner).zip(y.chunks_exact_mut(inner)) {
            let (gate, up) = both.split_at(inner);
            kernels::swiglu(gate, up, y);
        }
    }

    /// The same as [`FeedForward::add`] for all frames of a clip, but similar neighbours share one row: a frame joins the group
    /// that began up to 3 frames before it if the cosine between their normed rows is at least `least`. The group's mean goes
    /// through the matrices, and all its frames get the result. `h` and `y` are working space as large as `x`.
    /// Returns the number of groups.
    fn add_shared(
        &self,
        x: &mut [f32],
        [h, y]: [&mut [f32]; 2],
        least: f32,
        eps: f32,
        workers: &mut [Worker],
    ) -> usize {
        let (width, inner) = (self.output.weight.rows(), self.output.weight.cols());
        let frames = x.len() / width;
        let all = &*x;
        share(workers, frames, width, [&mut *h], |w, range, [h]| {
            kernels::rms_norm(&all[range.start * width..range.end * width], self.norm.as_f32(), eps, h);
            w.lap(Part::FeedForward);
        });
        workers[0].start();
        let groups = join_similar(h, width, least);
        let count = groups.last().map_or(0, |g| g + 1);
        workers[0].lap(Part::FeedForward);
        let means = &h[..count * width];
        share(workers, count, width, [&mut y[..count * width]], |w, range, [y]| {
            for (b, [y]) in rows(range, width, [y]) {
                let (both, z) = room(&mut w.space, 3 * b.len() * inner).split_at_mut(2 * b.len() * inner);
                self.input
                    .run(&means[b.start * width..b.end * width], both, &mut w.scratch);
                self.activate(both, z);
                self.output.run(z, y, &mut w.scratch);
            }
            w.lap(Part::FeedForward);
        });
        workers[0].start();
        for (x, g) in x.chunks_exact_mut(width).zip(groups) {
            kernels::add_scaled(x, &y[g * width..][..width], 1.);
        }
        workers[0].lap(Part::FeedForward);
        workers[0].rows[0] += count;
        workers[0].rows[1] += frames;
        count
    }
}

/// Most frames that share one row.
const GROUP: usize = 4;

/// Joins similar neighbours of the rows `h`: puts the means of the groups at the start of `h`, and returns the group of every row.
fn join_similar(h: &mut [f32], width: usize, least: f32) -> Vec<usize> {
    let frames = h.len() / width;
    let row = |t: usize| t * width..(t + 1) * width;
    let mut groups = Vec::with_capacity(frames);
    // The first frame of the group, its length as a vector, and how many groups there are with this one.
    let (mut first, mut length, mut count) = (0, 0., 0);
    for t in 0..frames {
        let size = dot(&h[row(t)], &h[row(t)]).sqrt();
        let joins = count > 0 && t - first < GROUP && dot(&h[row(t)], &h[row(first)]) >= least * size * length;
        if !joins {
            (first, length, count) = (t, size, count + 1);
        }
        groups.push(count - 1);
    }
    // A mean never lands on a row that is still needed, because there are never more groups than rows so far.
    let mut t = 0;
    for g in 0..count {
        let size = groups[t..].iter().take_while(|&&x| x == g).count();
        h.copy_within(row(t), g * width);
        let (means, rest) = h.split_at_mut((g + 1) * width);
        let mean = &mut means[g * width..];
        for other in t + 1..t + size {
            let at = (other - g - 1) * width;
            kernels::add_scaled(mean, &rest[at..at + width], 1.);
        }
        if size > 1 {
            mean.iter_mut().for_each(|m| *m /= size as f32);
        }
        t += size;
    }
    groups
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, b) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0f32; 8];
    for (a, b) in a.0.iter().zip(b.0) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a.1.iter().zip(b.1).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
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
#[derive(Default)]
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
        // All the room there will ever be, at once. Growing by doubling would end at half as much again.
        self.data.reserve_exact(Past::MOST * width - self.data.len());
        self.scales.reserve_exact(Past::MOST * heads - self.scales.len());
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
        let layer = |_| PastLayer {
            keys: Rows::default(),
            values: Rows::default(),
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

    /// The layers it belongs to.
    pub fn layers(&self) -> Range<usize> {
        self.first_layer..self.first_layer + self.layers.len()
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

    /// Gives the memory of its rows back until there are final frames again: between two turns a call needs none.
    pub fn release(&mut self) {
        self.restart(0);
        for layer in &mut self.layers {
            (layer.keys, layer.values) = (Rows::default(), Rows::default());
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

/// What the encoder starts from. It is in the working space already.
#[derive(Clone, Copy)]
pub enum Input {
    /// That many rows of features, at [`Encoder::features`].
    Mel(usize),
    /// That many frames which the layers before have written, at the start.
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

    /// Values that `run` works with for `t` new frames, made from `count` rows of features if it starts from those.
    pub fn space(&self, t: usize, count: usize) -> usize {
        self.features(t) + (t * self.size.width).max(count * self.subsampling.bands)
    }

    /// Bytes of weights in one layer.
    pub fn layer(&self) -> usize {
        self.layers[0].whole().len()
    }

    /// Bytes that so many threads work in for `t` frames: each has one block of them in the middle of a feed-forward, and all
    /// together have never more than there are.
    pub fn working(&self, threads: usize, t: usize) -> usize {
        let rows = threads.max(1) * (BLOCK + BLOCK / 4).min(t.div_ceil(threads.max(1)));
        // And for each its stack, rounded inputs and small buffers: 0.2 to 0.3 MB, measured with 8 to 16 threads.
        4 * rows * (self.size.width + 3 * self.size.inner) + threads * (320 << 10)
    }

    /// Where in that space the features have to be. Once the first layer has begun nobody needs them, and their place is used
    /// for something else.
    pub fn features(&self, t: usize) -> usize {
        4 * t * self.size.width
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
    /// With `share_least`, similar neighbours share their feed-forward ([`FeedForward::add_shared`]). Only for finished clips.
    ///
    /// With a `shelf`, the layers are read from the disk one after the other and forgotten again.
    ///
    /// Returns false if `stop` was set before the end. A step that makes frames final always runs to its end, because half a
    /// step would leave the past half changed.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        input: Input,
        layers: Range<usize>,
        share_least: Option<f32>,
        mut past: Option<(&mut Past, usize)>,
        rotary: &mut Rotary,
        space: &mut [f32],
        workers: &mut [Worker],
        mut shelf: Option<&mut Shelf>,
        stop: &AtomicBool,
    ) -> bool {
        let width = self.size.width;
        // Position of the first new frame, and how many frames at the start of the features are only there for the subsampling.
        let start = past.as_ref().map_or(0, |(p, _)| p.frames);
        let skip = past.as_ref().map_or(0, |(p, _)| p.frames - p.first());
        let (t, count) = match input {
            Input::Mel(count) => (frames(count) - skip, count),
            Input::Ready(t) => (t, 0),
        };
        rotary.reserve(start + t);
        let rotary = &*rotary;
        if let Some((past, keep)) = &mut past {
            assert!(*keep <= t && past.first_layer == layers.start && past.layers.len() == layers.len());
        }
        let (space, rest) = space[..self.space(t, count)].split_at_mut(self.features(t));
        let mut parts = space.chunks_exact_mut((t * width).max(1));
        // `q` holds the queries and then the result of the attention.
        let [x, q, k, v] = std::array::from_fn(|_| parts.next().unwrap_or_default());

        if let Some(shelf) = &mut shelf {
            let order = self.layers[layers.clone()].iter().map(Layer::whole).collect();
            let buffers = shelf.layers;
            shelf.start(order, false, buffers);
        }
        let mut now = self.layers[layers.start].ready(&mut shelf);

        let mel = &rest[..count * self.subsampling.bands];
        share(
            workers,
            t,
            width,
            [&mut *x, &mut *q, &mut *k, &mut *v],
            |worker, range, [x, q, k, v]| {
                for (b, [x, q, k, v]) in rows(range, width, [x, q, k, v]) {
                    if let Input::Mel(_) = input {
                        self.subsampling.run(mel, b.start + skip..b.end + skip, x, worker);
                    }
                    if share_least.is_none() {
                        self.before(layers.start, now.layer(), b.start + start, x, [q, k, v], rotary, worker);
                    }
                }
            },
        );
        // From here on that is the place for the input of the depthwise convolution.
        let g = &mut rest[..t * width];
        if shelf.is_some() && count > 0 {
            self.subsampling.release();
        }
        // Groups may reach across blocks, so all frames go through one step before any goes on.
        let ask = |i: usize, layer: &Layer, x: &mut [f32], [q, k, v]: [&mut [f32]; 3], workers: &mut [Worker]| {
            share(workers, t, width, [x, q, k, v], |worker, range, [x, q, k, v]| {
                for (b, [x, q, k, v]) in rows(range, width, [x, q, k, v]) {
                    self.ask(i, layer, b.start + start, x, [q, k, v], rotary, worker);
                }
            });
        };
        if let Some(least) = share_least {
            let layer = now.layer();
            layer.ff1.add_shared(x, [&mut *k, &mut *v], least, self.eps, workers);
            ask(layers.start, layer, &mut *x, [&mut *q, &mut *k, &mut *v], workers);
        }
        for i in layers.clone() {
            let looking = past.as_ref().is_none_or(|(_, keep)| *keep == 0);
            if looking && stop.load(Ordering::Relaxed) {
                return false;
            }
            let (k_all, v_all, before) = (&*k, &*v, past.as_ref().map(|(p, _)| &**p));
            share(workers, t, width, [&mut *q], |worker, _, [q]| {
                self.attend(i, q, k_all, v_all, before, worker);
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
                        self.after(i, now.layer(), b, x, q, g, worker);
                    }
                },
            );
            let next = (i + 1 < layers.end).then(|| self.layers[i + 1].ready(&mut shelf));
            let (layer, following) = (now.layer(), next.as_ref().map(Ready::layer));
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
                        if share_least.is_some() {
                            self.convolve(i, layer, b, x, g_all, before, worker);
                            continue;
                        }
                        self.finish(i, layer, b.clone(), x, g_all, before, worker);
                        if let Some(following) = following {
                            self.before(i + 1, following, b.start + start, x, [q, k, v], rotary, worker);
                        } else if i + 1 == self.layers.len() {
                            // The last norm, through the queries, which are free now.
                            kernels::rms_norm(x, self.norm.as_f32(), self.eps, q);
                            x.copy_from_slice(q);
                        }
                    }
                },
            );
            if let Some(least) = share_least {
                layer.ff2.add_shared(x, [&mut *k, &mut *v], least, self.eps, workers);
                if let Some(following) = following {
                    following
                        .ff1
                        .add_shared(x, [&mut *k, &mut *v], least, self.eps, workers);
                    ask(i + 1, following, &mut *x, [&mut *q, &mut *k, &mut *v], workers);
                } else if i + 1 == self.layers.len() {
                    kernels::rms_norm(x, self.norm.as_f32(), self.eps, q);
                    x.copy_from_slice(q);
                }
            }
            if let Some((past, keep)) = &mut past {
                past.keep_conv(i, &g[..*keep * width]);
            }
            let done = match next {
                Some(next) => std::mem::replace(&mut now, next),
                None => break,
            };
            if let (Ready::Copy(layer, copy), Some(shelf)) = (done, &mut shelf) {
                drop(layer);
                shelf.back(copy);
            }
        }
        if let Some(shelf) = shelf {
            shelf.start(Vec::new(), false, 0);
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
    #[allow(clippy::too_many_arguments)]
    fn before(
        &self,
        i: usize,
        layer: &Layer,
        start: usize,
        x: &mut [f32],
        qkv: [&mut [f32]; 3],
        rotary: &Rotary,
        w: &mut Worker,
    ) {
        layer.ff1.add(x, self.eps, &mut w.space, &mut w.scratch, None);
        w.lap(Part::FeedForward);
        self.ask(i, layer, start, x, qkv, rotary, w);
    }

    /// Queries, keys and values.
    #[allow(clippy::too_many_arguments)]
    fn ask(
        &self,
        i: usize,
        layer: &Layer,
        start: usize,
        x: &[f32],
        qkv: [&mut [f32]; 3],
        rotary: &Rotary,
        w: &mut Worker,
    ) {
        let (width, eps) = (self.size.width, self.eps);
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

    /// Attention of the queries `q` over the frames of the past and the new ones, `k` and `v`. The result takes their place.
    fn attend(&self, i: usize, q: &mut [f32], k: &[f32], v: &[f32], past: Option<&Past>, w: &mut Worker) {
        let (width, head) = (self.size.width, self.size.head);
        let past = past.filter(|p| p.held > 0);
        let old = past.map_or(0, |p| p.held);
        let (n, t) = (q.len() / width, old + k.len() / width);
        let size = kernels::attention_len(t, head);
        let widened = if past.is_some() { 2 * t * head } else { 0 };
        let (packed, joined) = room(&mut w.space, size + widened).split_at_mut(size);
        for (j, at) in (0..width).step_by(head).enumerate() {
            if let Some(past) = past {
                // Keys and values of the past are kept in 8 bits. One head at a time becomes f32 again, followed by the new rows.
                let layer = &past.layers[i - past.first_layer];
                let (keys, values) = joined.split_at_mut(t * head);
                for (rows, new, joined) in [(&layer.keys, k, &mut *keys), (&layer.values, v, &mut *values)] {
                    let (before, after) = joined.split_at_mut(old * head);
                    for (n, row) in before.chunks_exact_mut(head).enumerate() {
                        rows.widen(n, j, head, width, row);
                    }
                    for (to, row) in after.chunks_exact_mut(head).zip(new.chunks_exact(width)) {
                        to.copy_from_slice(&row[at..at + head]);
                    }
                }
                kernels::attention_pack(keys, head, values, head, t, head, packed);
            } else {
                kernels::attention_pack(&k[at..], width, &v[at..], width, t, head, packed);
            }
            kernels::attention(packed, t, head, &mut q[at..], width, n, None, &mut w.scratch);
        }
        w.lap(Part::Attention);
    }

    #[allow(clippy::too_many_arguments)]
    fn after(&self, i: usize, layer: &Layer, b: Range<usize>, x: &mut [f32], q: &[f32], g: &mut [f32], w: &mut Worker) {
        let width = self.size.width;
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

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        i: usize,
        layer: &Layer,
        b: Range<usize>,
        x: &mut [f32],
        g: &[f32],
        before: Option<&[f32]>,
        w: &mut Worker,
    ) {
        self.convolve(i, layer, b.clone(), x, g, before, w);
        layer.ff2.add(x, self.eps, &mut w.space, &mut w.scratch, None);
        w.lap(Part::FeedForward);
        if let Some(trace) = &mut w.trace {
            trace.put(&format!("enc.{i}.out"), self.size.width, b.start, x);
        }
    }

    /// `before` are the rows that came before `g`, if there were any.
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        i: usize,
        layer: &Layer,
        b: Range<usize>,
        x: &mut [f32],
        g: &[f32],
        before: Option<&[f32]>,
        w: &mut Worker,
    ) {
        let width = self.size.width;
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

    /// All its weights in one piece, which lie in the file in the order in which they are loaded above.
    fn whole(&self) -> Bytes {
        let last = self.conv_out.bias.as_ref();
        let whole = last.and_then(|last| self.ff1.norm.reach(last));
        whole.expect("a mapped file")
    }

    fn ready(&self, shelf: &mut Option<&mut Shelf>) -> Ready<'_> {
        let Some(shelf) = shelf else { return Ready::Here(self) };
        let copy = shelf.next();
        Ready::Copy(Box::new(self.over(&self.whole(), &copy)), copy)
    }

    /// The same layer in `copy`, which holds what `from` holds.
    fn over(&self, from: &Bytes, copy: &Bytes) -> Layer {
        let bytes = |b: &Bytes| b.over(from, copy);
        Layer {
            ff1: self.ff1.over(from, copy),
            ff2: self.ff2.over(from, copy),
            att_norm: bytes(&self.att_norm),
            att_in: self.att_in.over(from, copy),
            q_norm: bytes(&self.q_norm),
            k_norm: bytes(&self.k_norm),
            att_out: self.att_out.over(from, copy),
            conv_norm: bytes(&self.conv_norm),
            conv_in: self.conv_in.over(from, copy),
            depth: bytes(&self.depth),
            depth_bias: bytes(&self.depth_bias),
            conv_out: self.conv_out.over(from, copy),
        }
    }
}

impl Ready<'_> {
    fn layer(&self) -> &Layer {
        match self {
            Ready::Here(layer) => layer,
            Ready::Copy(layer, _) => layer,
        }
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

    /// Gives the pages of its weights back to the system. Should they lie in the file in another order than they are loaded in,
    /// pages that are still needed go too and simply come back.
    fn release(&self) {
        let last = self.out.bias.as_ref();
        if let Some(all) = last.and_then(|last| self.conv.weight.bytes().reach(last)) {
            all.release();
        }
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
pub(crate) mod tests {
    use super::*;
    use crate::kernels::Format;
    use crate::tokenizer::Tokenizer;
    use crate::weights::Tensors;

    /// A small network with random weights.
    pub(crate) struct Random(pub Config, pub Format);

    impl Random {
        pub(crate) fn new() -> Random {
            let size = Stack {
                layers: 3,
                width: 16,
                inner: 24,
                heads: 2,
                kv_heads: 2,
                head: 8,
                theta: 1e4,
            };
            let config = Config {
                mels: 16,
                sub_channels: 4,
                encoder: size.clone(),
                decoder: size,
                vocab: 8,
                end_token: 3,
                max_tokens: 16,
                eps: 1e-9,
            };
            Random(config, Format::F32)
        }

        pub(crate) fn numbers(name: &str, count: usize) -> Vec<f32> {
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
    }

    impl Tensors for Random {
        fn config_json(&self) -> String {
            let stack = |s: &Stack| {
                serde_json::json!({
                    "num_hidden_layers": s.layers, "hidden_size": s.width, "intermediate_size": s.inner, "hidden_act": "silu",
                    "num_attention_heads": s.heads, "num_key_value_heads": s.kv_heads, "head_dim": s.head,
                    "rope_parameters": {"rope_type": "default", "rope_theta": s.theta},
                })
            };
            let (mut encoder, mut decoder) = (stack(&self.0.encoder), stack(&self.0.decoder));
            for (key, value) in [
                ("subsampling_factor", SUBSAMPLING),
                ("conv_kernel_size", TAPS),
                ("subsampling_conv_kernel_size", 3),
                ("subsampling_conv_stride", 2),
                ("num_mel_bins", self.0.mels),
                ("subsampling_conv_channels", self.0.sub_channels),
            ] {
                encoder[key] = value.into();
            }
            encoder["rms_norm_eps"] = self.0.eps.into();
            decoder["vocab_size"] = self.0.vocab.into();
            decoder["eos_token_id"] = self.0.end_token.into();
            serde_json::json!({"encoder_config": encoder, "decoder_config": decoder}).to_string()
        }

        fn tokenizer(&self) -> Result<Tokenizer> {
            Ok(Tokenizer::new((0..self.0.vocab).map(|_| "a"), 5))
        }

        fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
            let w = Random::numbers(name, rows * cols);
            Ok(Packed::from_f32(&w, rows, cols, self.1))
        }

        fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
            Ok(Bytes::from_f32(Random::numbers(name, len)))
        }
    }

    /// Working space for `t` new frames with these features in their place, and what to tell the encoder.
    fn space_with(encoder: &Encoder, mel: &[f32], t: usize) -> (Vec<f32>, Input) {
        let count = mel.len() / encoder.subsampling.bands;
        let mut space = vec![f32::NAN; encoder.space(t, count)];
        space[encoder.features(t)..][..mel.len()].copy_from_slice(mel);
        (space, Input::Mel(count))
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
            let (mut space, input) = space_with(encoder, part, heard - past.frames());
            encoder.run(
                input,
                0..3,
                None,
                Some((&mut past, keep)),
                &mut rotary,
                &mut space,
                &mut workers,
                None,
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
        let mut rotary = Rotary::new(&encoder.size);
        let (mut space, input) = space_with(&encoder, &mel, 90);
        let mut workers = [Worker::default()];
        assert!(encoder.run(
            input,
            0..3,
            None,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            None,
            &never
        ));
        let whole = space[..90 * 16].to_vec();
        // Two parts of the layers, one after the other, are the same as all at once.
        let (mut space, input) = space_with(&encoder, &mel, 90);
        assert!(encoder.run(
            input,
            0..1,
            None,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            None,
            &never
        ));
        assert!(encoder.run(
            Input::Ready(90),
            1..3,
            None,
            None,
            &mut rotary,
            &mut space,
            &mut workers,
            None,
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
                encoder.before(
                    i,
                    &encoder.layers[i],
                    first,
                    &mut x,
                    [&mut q, &mut k, &mut v],
                    &rotary,
                    &mut worker,
                );
                let join = |old: &[f32], new: &[f32]| [old, new].concat();
                let (all_k, all_v) = (join(&held[0], &k), join(&held[1], &v));
                encoder.attend(i, &mut q, &all_k, &all_v, None, &mut worker);
                encoder.after(i, &encoder.layers[i], 0..n, &mut x, &q, &mut g, &mut worker);
                let all_g = join(&held[2], &g);
                // The convolution over all rows, of which only the new ones are used.
                encoder.finish(i, &encoder.layers[i], first..heard, &mut x, &all_g, None, &mut worker);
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

    #[test]
    fn a_threshold_out_of_reach_changes_no_bit() {
        let encoder = Encoder::load(&Random::new()).unwrap();
        let mel = Random::numbers("mel", (90 * 8 - 3) * 16);
        let run = |least: Option<f32>, threads: usize| {
            let mut rotary = Rotary::new(&encoder.size);
            let (mut space, input) = space_with(&encoder, &mel, 90);
            let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::default()).collect();
            let never = AtomicBool::new(false);
            assert!(encoder.run(
                input,
                0..3,
                least,
                None,
                &mut rotary,
                &mut space,
                &mut workers,
                None,
                &never
            ));
            space.truncate(90 * 16);
            (space, workers[0].rows)
        };
        let (plain, rows) = run(None, 1);
        assert_eq!(rows, [0, 0]);
        for threads in [1, 3] {
            let (same, rows) = run(Some(1.5), threads);
            assert_eq!(rows, [6 * 90, 6 * 90]);
            assert!(plain.iter().zip(&same).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        // Within reach it does change something, in the same way with any number of threads.
        let (one, rows) = run(Some(0.3), 1);
        assert!(rows[0] < rows[1] && !close(&one, &plain, 1e-3));
        assert!(run(Some(0.3), 3) == (one, rows));
    }

    /// The rule written down frame by frame, one row at a time through the matrices.
    #[test]
    fn sharing_follows_the_rule() {
        let source = Random::new();
        let size = &source.config().encoder;
        let ff = FeedForward::load(&source, "enc.0.ff1", size, true).unwrap();
        let (d, frames, least, eps) = (size.width, 75, 0.8f32, 1e-9);
        // Neighbours that are alike, less and less towards the end.
        let fresh = Random::numbers("frames", frames * d);
        let mut x = fresh.clone();
        for t in 1..frames {
            let new = t as f32 / frames as f32;
            for i in 0..d {
                x[t * d + i] = (1. - new) * x[(t - 1) * d + i] + new * fresh[t * d + i];
            }
        }
        let mut worker = Worker::default();
        let mut h = vec![0.; x.len()];
        kernels::rms_norm(&x, ff.norm.as_f32(), eps, &mut h);
        let row = |t: usize| &h[t * d..(t + 1) * d];
        let cosine = |a: &[f32], b: &[f32]| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>();
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
        };
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for t in 0..frames {
            match groups.last_mut() {
                Some(g) if t - g[0] < 4 && cosine(row(t), row(g[0])) >= f64::from(least) => g.push(t),
                _ => groups.push(vec![t]),
            }
        }
        let mut want = x.clone();
        for g in &groups {
            let mean: Vec<f32> = (0..d)
                .map(|i| g.iter().map(|&t| row(t)[i]).sum::<f32>() / g.len() as f32)
                .collect();
            let (mut both, mut y, mut out) = (vec![0.; 2 * size.inner], vec![0.; size.inner], vec![0.; d]);
            ff.input.run(&mean, &mut both, &mut worker.scratch);
            for i in 0..size.inner {
                let gate = both[i];
                y[i] = gate / (1. + (-gate).exp()) * both[size.inner + i];
            }
            ff.output.run(&y, &mut out, &mut worker.scratch);
            for &t in g {
                (0..d).for_each(|i| want[t * d + i] += out[i]);
            }
        }
        // All sizes of groups occur, so the test means something.
        for n in 1..=4 {
            assert!(groups.iter().any(|g| g.len() == n), "no group of {n}: {groups:?}");
        }
        for threads in [1, 3] {
            let mut got = x.clone();
            let (mut a, mut b) = (vec![f32::NAN; x.len()], vec![f32::NAN; x.len()]);
            let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::default()).collect();
            let count = ff.add_shared(&mut got, [&mut a, &mut b], least, eps, &mut workers);
            assert_eq!(count, groups.len());
            assert!(close(&got, &want, 1e-5));
        }
    }
}

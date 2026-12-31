//! Features to finished frames of 40 ms: an offline Zipformer.
//!
//! Its stacks of layers work at different rates, from 20 ms a frame to 160 ms and back. A layer computes its attention weights once and
//! uses them three times: the first head for all channels (`mix`), and all heads for `look1` and `look2`. Around that are three
//! feed-forwards, two convolutions and two mixes with what came into the layer.
//!
//! Attention and depthwise convolutions look at other frames, so there all threads wait for each other. Between two such places a block of
//! frames goes through all steps at once:
//!
//! 1. `ask`: queries, keys and places. Before it the end of the layer before
//! 2. `weigh`: attention weights, first feed-forward, values for `mix`
//! 3. `mix`, values for `look1`
//! 4. `look1`, first half of `conv1`
//! 5. the rest of `conv1`, second feed-forward, mix with the start, values for `look2`
//! 6. `look2`, first half of `conv2`
//! 7. `end`: the rest of `conv2`, third feed-forward, norm, mix with the start
//!
//! All stacks work on the same rows of `width` values, each on as many channels from the first one on as it is wide. What a narrower stack
//! does not touch stays, and that is just what belongs into the finished frame.
use super::config::{Config, DISTANCE, PLACE, QUERY, Stack, VALUE};
use super::subsampling::Subsampling;
use crate::Result;
use crate::kernels::{self, Bytes, Packed, plain};
use crate::team::{Team, split};
use crate::weights::{Linear, Tensors};
use crate::worker::{Part, Worker, blocks, room};
use std::ops::Range;

/// Frames that go through the matrices together.
const BLOCK: usize = 64;
/// Values of a matrix that a kernel gets at once, see [`product`]: about 128 KB.
const COPY: usize = 32 << 10;
/// The same for attention, where a row has a value for every frame of the piece.
const ROWS: usize = 32;

pub struct Encoder {
    config: Config,
    subsampling: Subsampling,
    stacks: Vec<Layers>,
    down: Bytes,
}

struct Layers {
    size: Stack,
    layers: Vec<Layer>,
    /// Weights of the frames that become one, and how much of the result counts per channel. Not for the first stack.
    slower: Option<(Bytes, Bytes)>,
}

struct Layer {
    ask: Linear,
    place: Packed,
    ff: [Pair; 3],
    mix: Pair,
    look: [Pair; 2],
    conv: [Convolution; 2],
    middle: Bytes,
    norm: Bytes,
    norm_scale: Bytes,
    bypass: Bytes,
}

/// Two matrices with something in between.
struct Pair {
    input: Linear,
    output: Linear,
}

struct Convolution {
    ends: Pair,
    depth: Bytes,
    bias: Bytes,
}

/// What the process takes besides layers and buffers: its code, small blocks, the first convolutions or the search with their weights.
const OWN: usize = 6 << 20;
/// Weights outside the layers, if all stay.
const REST: usize = 2 << 20;
/// Whether the system takes pages and freed buffers back at once. On a Mac they still counted when they were needed no more: with a limit
/// the model took as much as without. Other systems were not tried.
const GIVES_BACK: bool = cfg!(target_os = "linux");
/// What a thread takes besides the buffers that are counted: its stack and what the kernels work in.
const THREAD: usize = if GIVES_BACK { 512 << 10 } else { 2 << 20 };

/// Working memory for one piece of sound. It grows to the longest and stays.
#[derive(Default)]
pub struct Space {
    /// Frames of 20 ms in the longest piece that will come. Buffers that have to grow become large enough for it at once: a system may keep
    /// what a buffer leaves behind when it grows, and what is never written takes up nothing.
    pub longest: usize,
    /// All frames of 20 ms, and those of a slower stack.
    x: Vec<f32>,
    y: Vec<f32>,
    /// What came into the layer.
    from: Vec<f32>,
    ask: [Vec<f32>; 3],
    values: [Vec<f32>; 2],
    factors: Vec<f32>,
    gated: Vec<f32>,
    /// Attention weights in half precision: for every frame and head one value per frame.
    weights: Vec<u16>,
    distances: Vec<f32>,
}

impl Space {
    /// Gives all buffers back. Only the size of the longest piece stays known.
    pub fn free(&mut self) {
        *self = Space {
            longest: self.longest,
            ..Space::default()
        };
    }
}

/// C = A * B with `n` columns, a part of them at a time. Some kernels first copy all of B that they are given, and every thread keeps that
/// copy: nearly a megabyte for half a minute of sound. The bits are the same, because no column depends on another.
#[allow(clippy::too_many_arguments)]
fn product(
    m: usize,
    n: usize,
    k: usize,
    (a, a_stride): (&[f32], usize),
    (b, b_stride): (&[f32], usize),
    (c, c_stride): (&mut [f32], usize),
    w: &mut kernels::Scratch,
) {
    let columns = (COPY / k).max(1).next_multiple_of(16);
    for from in (0..n).step_by(columns) {
        let count = columns.min(n - from);
        kernels::gemm_f32(
            m,
            count,
            k,
            a,
            a_stride,
            &b[from..],
            b_stride,
            &mut c[from..],
            c_stride,
            w,
        );
    }
}

/// The first `size` values of a buffer. If it has to grow, it gets `most` values, and what was in it is lost.
fn grown<T: Copy + Default>(space: &mut Vec<T>, size: usize, most: usize) -> &mut [T] {
    if space.len() < size {
        // Old and new never exist together.
        *space = Vec::new();
        *space = vec![T::default(); most.max(size)];
    }
    &mut space[..size]
}

/// Frames of 20 ms for a number of feature frames.
pub fn early_frames(features: usize) -> usize {
    Subsampling::frames(features)
}

/// Finished frames for a number of feature frames.
pub fn frames(features: usize) -> usize {
    early_frames(features).div_ceil(2)
}

pub type Rows<'a, const N: usize> = [(&'a mut [f32], usize); N];

/// Every thread gets its share of the frames, with the rows of all buffers that belong to it. A buffer comes with its values per frame.
pub fn share<const N: usize>(
    team: &mut Team,
    workers: &mut [Worker],
    frames: usize,
    buffers: Rows<N>,
    work: impl Fn(&mut Worker, Range<usize>, [&mut [f32]; N]) + Sync,
) {
    let nothing = vec![(); workers.len()];
    share_with(team, workers, frames, nothing, buffers, |w, range, (), rows| {
        work(w, range, rows)
    });
}

/// The same with something more for every thread.
fn share_with<const N: usize, T: Send>(
    team: &mut Team,
    workers: &mut [Worker],
    frames: usize,
    more: Vec<T>,
    mut buffers: Rows<N>,
    work: impl Fn(&mut Worker, Range<usize>, T, [&mut [f32]; N]) + Sync,
) {
    let mut part = |range: &Range<usize>| {
        buffers
            .each_mut()
            .map(|(data, width)| data.split_off_mut(..range.len() * *width).expect("too small"))
    };
    let parts = team.ranges(frames).into_iter().zip(workers).zip(more);
    let parts = parts
        .map(|((range, worker), more)| {
            let rows = part(&range);
            (range, worker, more, rows)
        })
        .collect();
    team.each(parts, |_, (range, worker, more, rows)| {
        worker.start();
        work(worker, range, more, rows);
    });
}

/// Walks through `range` in blocks of `size` and hands out the matching rows.
fn rows<const N: usize>(
    range: Range<usize>,
    size: usize,
    buffers: Rows<'_, N>,
) -> impl Iterator<Item = (Range<usize>, [&mut [f32]; N])> {
    let mut buffers = buffers;
    blocks(range, size).map(move |b| {
        let parts = buffers
            .each_mut()
            .map(|(x, width)| x.split_off_mut(..b.len() * *width).expect("too small"));
        (b, parts)
    })
}

/// One row of `out` is the weighted sum of as many rows of `x` as there are weights. The last row stands in for missing ones.
fn slower(x: &[f32], stride: usize, weights: &[f32], range: Range<usize>, width: usize, out: &mut [f32]) {
    let last = x.len() / stride - 1;
    for (t, y) in range.zip(out.chunks_exact_mut(width)) {
        y.fill(0.);
        for (i, &weight) in weights.iter().enumerate() {
            let at = (t * weights.len() + i).min(last) * stride;
            kernels::add_scaled(y, &x[at..at + width], weight);
        }
    }
}

/// For every distance from -(t - 1) to t - 1 a column of [`DISTANCE`] values that describe it.
fn distances(t: usize) -> Vec<f32> {
    let count = 2 * t - 1;
    let mut out = vec![0.; count * DISTANCE];
    let near = (DISTANCE as f64).sqrt();
    for (i, row) in out.as_chunks_mut::<DISTANCE>().0.iter_mut().enumerate() {
        let x = i as f64 - (t - 1) as f64;
        // Close distances are told apart, far ones hardly.
        let x = near * x.signum() * ((x.abs() + near).ln() - near.ln());
        let angle = (x / (DISTANCE as f64 / std::f64::consts::TAU)).atan();
        for (n, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (sin, cos) = (angle * (n + 1) as f64).sin_cos();
            *pair = [cos as f32, sin as f32];
        }
        row[DISTANCE - 1] = 1.;
    }
    out
}

impl Pair {
    fn load(source: &impl Tensors, name: &str, width: usize, input: usize, output: usize) -> Result<Pair> {
        Ok(Pair {
            input: source.linear_with_bias(&format!("{name}.in"), input, width)?,
            output: source.linear_with_bias(&format!("{name}.out"), width, output)?,
        })
    }

    /// x += output(h), where there is room for x once more.
    fn add(&self, h: &[f32], x: &mut [f32], space: &mut [f32], w: &mut kernels::Scratch) {
        self.output.run(h, space, w);
        kernels::add_scaled(x, space, 1.);
    }

    /// A feed-forward step: x += output(SwooshL(input(x)))
    fn feed_forward(&self, x: &mut [f32], w: &mut Worker) {
        let hidden = x.len() / self.input.weight.cols() * self.input.weight.rows();
        let (h, y) = room(&mut w.space, hidden + x.len()).split_at_mut(hidden);
        self.input.run(x, h, &mut w.scratch);
        plain::swoosh_l(h);
        self.add(h, x, y, &mut w.scratch);
        w.lap(Part::FeedForward);
    }
}

impl Convolution {
    fn load(source: &impl Tensors, name: &str, size: &Stack) -> Result<Convolution> {
        let width = size.width;
        Ok(Convolution {
            ends: Pair::load(source, name, width, 2 * width, width)?,
            depth: source.vector(&format!("{name}.depth"), size.taps * width)?,
            bias: source.vector(&format!("{name}.depth.bias"), width)?,
        })
    }

    /// g = value * sigmoid(gate), both made from x.
    fn begin(&self, x: &[f32], g: &mut [f32], w: &mut Worker) {
        let width = self.ends.output.weight.rows();
        let both = room(&mut w.space, 2 * x.len());
        self.ends.input.run(x, both, &mut w.scratch);
        for (both, g) in both.chunks_exact(2 * width).zip(g.chunks_exact_mut(width)) {
            let (value, gate) = both.split_at(width);
            kernels::glu(value, gate, g);
        }
        w.lap(Part::Convolution);
    }

    /// The depthwise convolution over all rows of `g`, for the frames `b`, and the way back into x.
    fn finish(&self, b: Range<usize>, x: &mut [f32], g: &[f32], w: &mut Worker) {
        let (bias, depth) = (self.bias.as_f32(), self.depth.as_f32());
        let width = bias.len();
        let (taps, t) = (depth.len() / width, g.len() / width);
        let (h, y) = room(&mut w.space, 2 * x.len()).split_at_mut(x.len());
        for (at, h) in b.zip(h.chunks_exact_mut(width)) {
            // Frames before the start and after the end count as silence.
            let (first, reach) = (taps / 2, taps / 2 + 1);
            let seen = at.saturating_sub(first)..(at + reach).min(t);
            let from = seen.start + first - at;
            let taps = seen.len() * width;
            h.copy_from_slice(bias);
            plain::add_taps(h, &g[seen.start * width..][..taps], &depth[from * width..][..taps]);
        }
        plain::swoosh_r(h);
        self.ends.add(h, x, y, &mut w.scratch);
        w.lap(Part::Convolution);
    }
}

impl Layer {
    /// All its weights in one piece, if they lie in a mapped file. They are there in the order in which they are loaded.
    fn whole(&self) -> Option<Bytes> {
        self.ask.weight.bytes().reach(&self.bypass)
    }

    fn load(source: &impl Tensors, name: &str, size: &Stack) -> Result<Layer> {
        let (width, heads, inner) = (size.width, size.heads, size.inner);
        let part = |part: &str| format!("{name}.{part}");
        let pair = |name: &str, hidden| Pair::load(source, &part(name), width, hidden, hidden);
        let all = heads * VALUE;
        Ok(Layer {
            ask: source.linear_with_bias(&part("att.in"), heads * (2 * QUERY + PLACE), width)?,
            place: source.matrix(&part("att.pos"), heads * PLACE, DISTANCE)?,
            ff: [
                pair("ff1", inner / 4 * 3)?,
                pair("ff2", inner)?,
                pair("ff3", inner / 4 * 5)?,
            ],
            mix: Pair::load(source, &part("mix"), width, 3 * size.mixed(), size.mixed())?,
            look: [pair("look1", all)?, pair("look2", all)?],
            conv: [
                Convolution::load(source, &part("conv1"), size)?,
                Convolution::load(source, &part("conv2"), size)?,
            ],
            middle: source.vector(&part("middle"), width)?,
            norm: source.vector(&part("norm"), width)?,
            norm_scale: source.vector(&part("norm.scale"), 1)?,
            bypass: source.vector(&part("bypass"), width)?,
        })
    }

    /// Queries, keys and places of the rows y, each buffer frame by frame.
    fn ask(&self, y: &[f32], [q, k, p]: [&mut [f32]; 3], w: &mut Worker) {
        let (width, all) = (self.ask.weight.cols(), self.ask.weight.rows());
        let heads = all / (2 * QUERY + PLACE);
        let space = room(&mut w.space, y.len() / width * all);
        self.ask.run(y, space, &mut w.scratch);
        let (query, place) = (heads * QUERY, heads * PLACE);
        for (i, row) in space.chunks_exact(all).enumerate() {
            q[i * query..][..query].copy_from_slice(&row[..query]);
            k[i * query..][..query].copy_from_slice(&row[query..2 * query]);
            p[i * place..][..place].copy_from_slice(&row[2 * query..]);
        }
        w.lap(Part::AttentionIn);
    }

    /// How much each frame of `range` listens to every one of the t frames. `k` holds the keys of all, and `far` for every head
    /// [`PLACE`] rows with a value for every distance.
    #[allow(clippy::too_many_arguments)]
    fn weigh(
        &self,
        range: Range<usize>,
        t: usize,
        [q, k, p]: [&[f32]; 3],
        far: &[f32],
        weights: &mut [u16],
        w: &mut Worker,
    ) {
        let heads = self.place.rows() / PLACE;
        let (query, place) = (heads * QUERY, heads * PLACE);
        let (keys, scores) = room(&mut w.space, QUERY * t + (ROWS + ROWS / 4) * t).split_at_mut(QUERY * t);
        for head in 0..heads {
            plain::turn(k, query, head * QUERY, QUERY, keys);
            let far: [&[f32]; PLACE] = std::array::from_fn(|i| &far[(head * PLACE + i) * (2 * t - 1)..][..2 * t - 1]);
            for b in blocks(range.clone(), ROWS) {
                let (n, first) = (b.len(), b.start - range.start);
                let scores = &mut scores[..n * t];
                let q = &q[first * query + head * QUERY..];
                product(n, t, QUERY, (q, query), (keys, t), (scores, t), &mut w.scratch);
                for (at, row) in b.clone().zip(scores.chunks_exact_mut(t)) {
                    let p = &p[(at - range.start) * place + head * PLACE..];
                    let by = std::array::from_fn(|i| p[i]);
                    plain::add_four(row, far.map(|far| &far[t - 1 - at..][..t]), by);
                }
                kernels::softmax_rows(scores, t);
                for (i, row) in scores.chunks_exact(t).enumerate() {
                    kernels::f32_to_f16(row, &mut weights[((first + i) * heads + head) * t..][..t]);
                }
            }
        }
        w.lap(Part::Attention);
    }

    /// Tanh-gated values and factors for `mix`.
    fn mix_in(&self, x: &[f32], values: &mut [f32], factors: &mut [f32], w: &mut Worker) {
        let mixed = self.mix.output.weight.cols();
        let space = room(&mut w.space, 3 * values.len());
        self.mix.input.run(x, space, &mut w.scratch);
        for (i, row) in space.chunks_exact(3 * mixed).enumerate() {
            let at = i * mixed..(i + 1) * mixed;
            let (gate, rest) = row.split_at(mixed);
            let (value, factor) = rest.split_at(mixed);
            plain::times_tanh(value, gate, &mut values[at.clone()]);
            factors[at].copy_from_slice(factor);
        }
        w.lap(Part::AttentionIn);
    }

    /// `weights` are those of the rows x, `values` those of all frames.
    fn mix(&self, x: &mut [f32], weights: &[u16], values: &[f32], factors: &[f32], w: &mut Worker) {
        let mixed = self.mix.output.weight.cols();
        let (n, t) = (factors.len() / mixed, values.len() / mixed);
        // Taken out for a while, so that the clock can be read in between.
        let mut space = std::mem::take(&mut w.space);
        let (h, rest) = room(&mut space, factors.len() + x.len().max(n * t)).split_at_mut(factors.len());
        let a = &mut rest[..n * t];
        for (row, half) in a.chunks_exact_mut(t).zip(weights.chunks_exact(weights.len() / n)) {
            kernels::f16_to_f32(&half[..t], row);
        }
        product(n, mixed, t, (a, t), (values, mixed), (h, mixed), &mut w.scratch);
        plain::times(h, factors);
        w.lap(Part::Attention);
        self.mix.add(h, x, &mut rest[..x.len()], &mut w.scratch);
        w.space = space;
        w.lap(Part::AttentionOut);
    }

    /// The values for `look`.
    fn look_in(&self, i: usize, x: &[f32], values: &mut [f32], w: &mut Worker) {
        self.look[i].input.run(x, values, &mut w.scratch);
        w.lap(Part::AttentionIn);
    }

    fn look(&self, i: usize, x: &mut [f32], weights: &[u16], values: &[f32], w: &mut Worker) {
        let all = self.look[i].output.weight.cols();
        let (n, t) = (x.len() / self.ask.weight.cols(), values.len() / all);
        let mut space = std::mem::take(&mut w.space);
        let (h, rest) = room(&mut space, n * all + x.len().max(n * t)).split_at_mut(n * all);
        let a = &mut rest[..n * t];
        for (head, weights) in (0..all / VALUE).map(|head| (head, &weights[head * t..])) {
            for (row, half) in a.chunks_exact_mut(t).zip(weights.chunks(all / VALUE * t)) {
                kernels::f16_to_f32(&half[..t], row);
            }
            let at = head * VALUE;
            product(
                n,
                VALUE,
                t,
                (a, t),
                (&values[at..], all),
                (&mut h[at..], all),
                &mut w.scratch,
            );
        }
        w.lap(Part::Attention);
        self.look[i].add(h, x, &mut rest[..x.len()], &mut w.scratch);
        w.space = space;
        w.lap(Part::AttentionOut);
    }
}

/// Keeps values for a comparison with the reference.
fn note(w: &mut Worker, name: impl Fn() -> String, width: usize, from: usize, data: &[f32]) {
    if let Some(trace) = &mut w.trace {
        trace.put(&name(), width, from, data);
    }
}

impl Encoder {
    pub fn load(source: &impl Tensors, config: &Config) -> Result<Encoder> {
        let stacks = config.stacks.iter().enumerate().map(|(s, size)| {
            let layers = (0..size.layers).map(|l| Layer::load(source, &format!("{s}.{l}"), size));
            Ok(Layers {
                layers: layers.collect::<Result<_>>()?,
                slower: match s {
                    0 => None,
                    _ => Some((
                        source.vector(&format!("{s}.down"), size.step)?,
                        source.vector(&format!("{s}.join"), size.width)?,
                    )),
                },
                size: size.clone(),
            })
        });
        Ok(Encoder {
            config: config.clone(),
            subsampling: Subsampling::load(source, config.bands, config.stacks[0].width)?,
            stacks: stacks.collect::<Result<_>>()?,
            down: source.vector("down", 2)?,
        })
    }

    /// How many layers can stay in memory all the time if everything together may take `bytes`, for pieces of up to `t` frames of 20 ms:
    /// `Ok(None)` if nothing has to be given back at all. If it is too little, `Err` says how many bytes it takes at least. Nothing if the
    /// weights do not lie in a mapped file, because then they cannot come again.
    pub fn fit(&self, bytes: usize, t: usize, threads: usize) -> Option<std::result::Result<Option<usize>, usize>> {
        let sizes: Vec<Vec<usize>> = self
            .stacks
            .iter()
            .map(|s| s.layers.iter().map(|l| l.whole().map(|w| w.len())).collect())
            .collect::<Option<_>>()?;
        let count: usize = sizes.iter().map(Vec::len).sum();
        // With `kept` layers in memory, the stack counts that needs most: its buffers and its largest layer that comes and goes.
        let needs = |kept: usize| {
            let (mut first, mut stay, mut most) = (0, 0, 0);
            for (s, sizes) in sizes.iter().enumerate() {
                let here = kept.saturating_sub(first).min(sizes.len());
                stay += sizes[..here].iter().sum::<usize>();
                let largest = sizes[here..].iter().max().copied().unwrap_or(0);
                most = most.max(self.working(s, t, threads) + largest);
                first += sizes.len();
            }
            OWN + stay + most
        };
        // Without giving anything back, the sound and its features stay as well, and the weights outside the layers.
        let sound = 4 * (t * 2 * 160 + t * 2 * self.config.bands);
        let all = needs(count) + sound + REST;
        if all <= bytes {
            return Some(Ok(None));
        }
        if !GIVES_BACK {
            return Some(Err(all));
        }
        Some(match (0..=count).rev().find(|&kept| needs(kept) <= bytes) {
            Some(kept) => Ok(Some(kept)),
            None => Err(needs(0)),
        })
    }

    /// Bytes of all buffers while stack `s` works on `t` frames of 20 ms.
    fn working(&self, s: usize, t: usize, threads: usize) -> usize {
        let Stack {
            step,
            width,
            inner,
            heads,
            ..
        } = self.stacks[s].size;
        let all = t * self.config.width();
        let mixed = self.stacks[s].size.mixed();
        let t = t.div_ceil(step);
        // y, from, gated; queries and keys; places; both kinds of values; factors.
        let frame = 3 * width + 2 * heads * QUERY + heads * PLACE + 2 * mixed + heads * VALUE;
        let distances = (2 * t - 1) * (2 * heads * PLACE + DISTANCE);
        // For each thread the larger one of: keys and scores of one head, and a block of the widest feed-forward.
        let block = BLOCK + BLOCK / 4;
        let thread = ((QUERY + ROWS + ROWS / 4) * t).max(block * (inner / 4 * 5 + width));
        4 * (all + t * frame + distances + threads * thread) + 2 * t * heads * t + threads * THREAD
    }

    /// Returns one row of [`Config::width`] values for every finished frame. `mel` begins with `count` rows of features, at least 9.
    ///
    /// With `kept`, only so many layers stay in memory, from the first one on, see [`Encoder::fit`]. The weights of the others and all large
    /// buffers go back to the system as soon as nobody needs them any more. The weights come again from its cache or from the disk.
    /// That takes a little longer and gives the same frames.
    pub fn run<'s>(
        &self,
        mel: &mut Vec<f32>,
        count: usize,
        kept: Option<usize>,
        space: &'s mut Space,
        team: &mut Team,
        workers: &mut [Worker],
    ) -> &'s [f32] {
        let t = Subsampling::frames(count);
        let width = self.config.width();
        let longest = t.max(space.longest);
        let Space { x, y, .. } = space;
        let x = grown(x, t * width, longest * width);
        // The widest rows of a slower stack, and later the finished ones.
        grown(y, t.div_ceil(2) * width, longest.div_ceil(2) * width);
        let rows = &mel[..count * self.config.bands];
        share(team, workers, t, [(&mut *x, width)], |w, range, [x]| {
            self.subsampling.run(rows, range, x, width, w);
        });
        if kept.is_some() {
            *mel = Vec::new();
            self.subsampling.release();
        }
        for s in 0..self.stacks.len() {
            self.stack(s, t, kept, space, team, workers);
        }
        let most = t.max(space.longest).div_ceil(2) * width;
        let Space { x, y, .. } = space;
        grown(y, t.div_ceil(2) * width, most);
        let (x, last) = (&x[..t * width], frames(count));
        let y = &mut y[..last * width];
        share(team, workers, last, [(&mut *y, width)], |w, range, [y]| {
            slower(x, width, self.down.as_f32(), range.clone(), width, y);
            note(w, || "enc.out".into(), width, range.start, y);
        });
        y
    }

    fn stack(
        &self,
        s: usize,
        t: usize,
        kept: Option<usize>,
        space: &mut Space,
        team: &mut Team,
        workers: &mut [Worker],
    ) {
        let before: usize = self.stacks[..s].iter().map(|s| s.layers.len()).sum();
        let done = |l: usize| {
            if kept.is_some_and(|kept| before + l >= kept)
                && let Some(weights) = self.stacks[s].layers[l].whole()
            {
                weights.release();
            }
        };
        let (stack, all) = (&self.stacks[s], self.config.width());
        let Stack { step, width, heads, .. } = stack.size;
        let mixed = stack.size.mixed();
        let whole = t;
        let most = t.max(space.longest).div_ceil(step);
        let t = t.div_ceil(step);
        let (query, place, looked) = (heads * QUERY, heads * PLACE, heads * VALUE);
        let x = &mut space.x[..whole * all];
        // The first stack works in `from` and `y` as well, so that every layer finds its rows without gaps.
        let y = grown(&mut space.y, t * width, most * width);
        let from = grown(&mut space.from, t * width, most * width);
        let [q, k, p] = &mut space.ask;
        let [q, k] = [q, k].map(|v| grown(v, t * query, most * query));
        let p = grown(p, t * place, most * place);
        let [mixing, looking] = &mut space.values;
        let mixing = grown(mixing, t * mixed, most * mixed);
        let looking = grown(looking, t * looked, most * looked);
        let factors = grown(&mut space.factors, t * mixed, most * mixed);
        let gated = grown(&mut space.gated, t * width, most * width);
        let weights = grown(&mut space.weights, t * heads * t, most * heads * most);
        let far = grown(
            &mut space.distances,
            2 * place * (2 * t - 1),
            2 * place * (2 * most - 1),
        );
        let (far, turned) = far.split_at_mut(place * (2 * t - 1));
        let table = distances(t);

        for (l, layer) in stack.layers.iter().enumerate() {
            let name = |part: &str| format!("{s}.{l}.{part}");
            let before = l.checked_sub(1).map(|l| &stack.layers[l]);
            workers[0].start();
            let scratch = &mut workers[0].scratch;
            kernels::matmul(&layer.place, &table, 2 * t - 1, None, far, scratch);
            plain::turn(far, place, 0, place, turned);
            workers[0].lap(Part::AttentionIn);

            let (x, g) = (&*x, &*gated);
            let buffers = [
                (&mut *y, width),
                (&mut *from, width),
                (&mut *q, query),
                (&mut *k, query),
                (&mut *p, place),
            ];
            share(team, workers, t, buffers, |w, range, [y, from, q, k, p]| {
                let buffers = [(y, width), (from, width), (q, query), (k, query), (p, place)];
                for (b, [y, from, q, k, p]) in rows(range, BLOCK, buffers) {
                    match (before, &stack.slower) {
                        (Some(before), _) => self.end(before, b.clone(), y, from, g, w, &format!("{s}.{}", l - 1)),
                        (None, Some((down, _))) => slower(x, all, down.as_f32(), b.clone(), width, y),
                        (None, None) => {
                            for (y, x) in y.chunks_exact_mut(width).zip(x[b.start * all..].chunks_exact(all)) {
                                y.copy_from_slice(&x[..width]);
                            }
                        }
                    }
                    from.copy_from_slice(y);
                    layer.ask(y, [q, k, p], w);
                }
            });
            if let Some(l) = l.checked_sub(1) {
                done(l);
            }

            let (q, k, p, far) = (&*q, &*k, &*p, &*turned);
            let parts = split(&team.ranges(t), heads * t, weights);
            let buffers = [(&mut *y, width), (&mut *mixing, mixed), (&mut *factors, mixed)];
            share_with(
                team,
                workers,
                t,
                parts,
                buffers,
                |w, range, weights, [y, values, factors]| {
                    let q = &q[range.start * query..range.end * query];
                    let p = &p[range.start * place..range.end * place];
                    layer.weigh(range.clone(), t, [q, k, p], far, weights, w);
                    if w.trace.is_some() {
                        let mut wide = vec![0.; weights.len()];
                        kernels::f16_to_f32(weights, &mut wide);
                        note(w, || name("att"), heads * t, range.start, &wide);
                    }
                    let buffers = [(y, width), (values, mixed), (factors, mixed)];
                    for (b, [y, values, factors]) in rows(range, BLOCK, buffers) {
                        layer.ff[0].feed_forward(y, w);
                        note(w, || name("ff1"), width, b.start, y);
                        layer.mix_in(y, values, factors, w);
                    }
                },
            );

            let weights = &*weights;
            let weights = |b: &Range<usize>| &weights[b.start * heads * t..b.end * heads * t];
            let (values, factors) = (&*mixing, &*factors);
            let buffers = [(&mut *y, width), (&mut *looking, looked)];
            share(team, workers, t, buffers, |w, range, [y, out]| {
                for (b, [y, out]) in rows(range, ROWS, [(y, width), (out, looked)]) {
                    let factors = &factors[b.start * mixed..b.end * mixed];
                    layer.mix(y, weights(&b), values, factors, w);
                    note(w, || name("mix"), width, b.start, y);
                    layer.look_in(0, y, out, w);
                }
            });

            for i in 0..2 {
                let values = &*looking;
                let buffers = [(&mut *y, width), (&mut *gated, width)];
                share(team, workers, t, buffers, |w, range, [y, g]| {
                    for (b, [y, g]) in rows(range, ROWS, [(y, width), (g, width)]) {
                        layer.look(i, y, weights(&b), values, w);
                        note(w, || name(["look1", "look2"][i]), width, b.start, y);
                        layer.conv[i].begin(y, g, w);
                    }
                });
                if i == 1 {
                    break;
                }
                let (g, from) = (&*gated, &*from);
                let buffers = [(&mut *y, width), (&mut *looking, looked)];
                share(team, workers, t, buffers, |w, range, [y, out]| {
                    for (b, [y, out]) in rows(range, BLOCK, [(y, width), (out, looked)]) {
                        layer.conv[0].finish(b.clone(), y, g, w);
                        note(w, || name("conv1"), width, b.start, y);
                        layer.ff[1].feed_forward(y, w);
                        note(w, || name("ff2"), width, b.start, y);
                        plain::bypass(y, &from[b.start * width..b.end * width], layer.middle.as_f32());
                        note(w, || name("middle"), width, b.start, y);
                        layer.look_in(1, y, out, w);
                    }
                });
            }
        }

        let (Some(layer), g, start) = (stack.layers.last(), &*gated, &*from) else {
            return;
        };
        share(team, workers, t, [(&mut *y, width)], |w, range, [y]| {
            for (b, [y]) in rows(range, BLOCK, [(y, width)]) {
                let start = &start[b.start * width..b.end * width];
                self.end(layer, b, y, start, g, w, &format!("{s}.{}", stack.layers.len() - 1));
            }
        });
        done(stack.layers.len() - 1);
        let y = &*y;
        share(team, workers, whole, [(x, all)], |w, range, [x]| {
            for (at, x) in range.zip(x.chunks_exact_mut(all)) {
                let (x, y) = (&mut x[..width], &y[at / step * width..][..width]);
                match &stack.slower {
                    // x + (y - x) * join
                    Some((_, join)) => {
                        let h = room(&mut w.space, width);
                        h.copy_from_slice(y);
                        plain::bypass(h, x, join.as_f32());
                        x.copy_from_slice(h);
                    }
                    None => x.copy_from_slice(y),
                }
                note(w, || format!("{s}.out"), width, at, x);
            }
        });
        if kept.is_some() {
            // Each stack needs other sizes, and the attention weights of the first one are the largest block of all.
            let x = std::mem::take(&mut space.x);
            space.free();
            space.x = x;
            workers.iter_mut().for_each(|w| w.space = Vec::new());
        }
    }

    /// The last steps of a layer.
    #[allow(clippy::too_many_arguments)]
    fn end(&self, layer: &Layer, b: Range<usize>, y: &mut [f32], from: &[f32], g: &[f32], w: &mut Worker, name: &str) {
        let width = layer.ask.weight.cols();
        layer.conv[1].finish(b.clone(), y, g, w);
        note(w, || format!("{name}.conv2"), width, b.start, y);
        layer.ff[2].feed_forward(y, w);
        note(w, || format!("{name}.ff3"), width, b.start, y);
        plain::bias_norm(y, layer.norm.as_f32(), layer.norm_scale.as_f32()[0]);
        plain::bypass(y, from, layer.bypass.as_f32());
        note(w, || format!("{name}.out"), width, b.start, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_in_parts_has_the_same_bits() {
        let mut seed = 3u32;
        let mut numbers = |count: usize| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as f32 / 32768. - 1.
            };
            (0..count).map(|_| next()).collect()
        };
        let mut w = kernels::Scratch::new();
        // Many rows and few, columns that fit and that do not, and an inner size for which one part is not enough.
        for (m, n, k) in [
            (32, 144, 1500),
            (40, 144, 750),
            (3, 288, 188),
            (1, 12, 1500),
            (32, 1500, 32),
            (7, 33, 5000),
            (1, 20, COPY + 1),
        ] {
            let (a, b) = (numbers(m * k), numbers(k * (n + 3)));
            let (mut whole, mut parts) = (vec![0.; m * (n + 5)], vec![0.; m * (n + 5)]);
            kernels::gemm_f32(m, n, k, &a, k, &b, n + 3, &mut whole, n + 5, &mut w);
            product(m, n, k, (&a, k), (&b, n + 3), (&mut parts, n + 5), &mut w);
            let same = whole.iter().zip(&parts).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{m} x {k} x {n}");
        }
    }

    #[test]
    fn the_last_frame_stands_in_for_missing_ones() {
        // Three frames of two channels in rows of three.
        let x = [1., 2., 9., 3., 4., 9., 5., 6., 9.];
        let mut y = [0.; 4];
        slower(&x, 3, &[0.25, 0.75], 0..2, 2, &mut y);
        assert_eq!(y, [2.5, 3.5, 5., 6.]);
    }

    #[test]
    fn distances_are_mirrored() {
        let table = distances(5);
        let row = |i: usize| &table[i * DISTANCE..][..DISTANCE];
        assert!(row(4)[..46].as_chunks::<2>().0.iter().all(|&p| p == [1., 0.]) && row(4)[47] == 1.);
        for i in 0..4 {
            for (n, (a, b)) in row(i).iter().zip(row(8 - i)).enumerate() {
                let sign = if n % 2 == 1 && n < 47 { -1. } else { 1. };
                assert!((a - sign * b).abs() < 1e-6);
            }
        }
    }
}

//! Encoder frames to tokens, one step after the other.
use crate::Result;
use crate::config::Stack;
use crate::encoder::{FeedForward, Rotary};
use crate::kernels::{self, Bytes, Packed};
use crate::shelf::{Shelf, product};
use crate::weights::Source;
use crate::worker::{Part, Worker, blocks, room, share};

/// Encoder frames that go through the matrices together: whole parts for [`kernels::kept_pack`].
const BLOCK: usize = 2 * kernels::PACK_FRAMES;
/// The cache of past tokens grows by this many.
const GROWTH: usize = 32;
/// The last layers show best which sound a token stands for.
const LOOKING: usize = 2;

pub struct Decoder {
    pub size: Stack,
    pub vocab: usize,
    eps: f32,
    layers: Vec<Layer>,
    norm: Bytes,
    /// From the last state to one score per token. Row `t` is also what token `t` looks like when it comes in.
    output: Packed,
}

struct Layer {
    self_norm: Bytes,
    self_in: Packed,
    self_q_norm: Bytes,
    self_k_norm: Bytes,
    self_out: Packed,
    cross_norm: Bytes,
    cross_q: Packed,
    cross_q_norm: Bytes,
    cross_k_norm: Bytes,
    /// From encoder frames to the keys and values of the cross-attention.
    memory: Packed,
    cross_out: Packed,
    ffn: FeedForward,
}

/// What the decoder remembers about one clip. All keys are stored turned, one row per dimension, so that a product with
/// a query gives the scores of all positions at once.
pub struct Cache {
    length: usize,
    capacity: usize,
    /// Per layer and key head: `head` rows of `capacity`.
    keys: Vec<f32>,
    /// Per layer and key head: `capacity` rows of `head`.
    values: Vec<f32>,
    rotary: Rotary,
    /// How much the newest tokens looked at every encoder frame: one row for the last one that was certain, and one for every
    /// guess after it.
    look: Vec<f32>,
    /// The latest encoder frame that a token looked at most.
    farthest: usize,
    /// The encoder frame that every written token looked at most.
    frames: Vec<u32>,
}

impl Cache {
    pub fn new(size: &Stack) -> Cache {
        Cache {
            length: 0,
            capacity: 0,
            keys: Vec::new(),
            values: Vec::new(),
            rotary: Rotary::new(size),
            look: Vec::new(),
            farthest: 0,
            frames: Vec::new(),
        }
    }

    pub fn farthest(&self) -> usize {
        self.farthest
    }

    /// Where every token after the prompt was heard.
    pub fn frames(&self) -> &[u32] {
        &self.frames
    }

    /// Bytes for the keys and values of that many tokens.
    pub fn bytes(tokens: usize, size: &Stack) -> usize {
        4 * 2 * size.layers * size.kv_heads * size.head * tokens
    }

    /// Bytes for the tokens so far, and for some more.
    pub fn memory(&self) -> usize {
        4 * (self.keys.len() + self.values.len())
    }

    /// Forgets the text.
    pub fn clear(&mut self) {
        (self.length, self.farthest) = (0, 0);
        self.frames.clear();
    }

    /// Ends a step: only the first `right` of its guesses were right. What is remembered of the others lies behind the end, and
    /// the next tokens write over it. Returns the frame that each certain token looked at most.
    pub fn accept(&mut self, right: usize, frames: usize) -> Vec<usize> {
        self.length += right;
        let looks = self.look.chunks_exact(frames.max(1)).take(1 + right);
        let places: Vec<usize> = looks.map(largest).collect();
        self.farthest = places.iter().fold(self.farthest, |a, &b| a.max(b));
        self.frames.extend(places.iter().map(|&f| f as u32));
        self.look.clear();
        places
    }

    /// Forgets all but the first `tokens`, and where they looked.
    pub fn turn_back(&mut self, tokens: usize) {
        // One frame is noted for every token that is remembered, so as many go.
        let gone = self.length.saturating_sub(tokens);
        self.frames.truncate(self.frames.len().saturating_sub(gone));
        (self.length, self.farthest) = (self.length - gone, 0);
    }

    fn reserve(&mut self, tokens: usize, size: &Stack) {
        self.rotary.reserve(tokens);
        if tokens <= self.capacity {
            return;
        }
        let (old, new) = (self.capacity, tokens.next_multiple_of(GROWTH));
        let (length, all) = (self.length, size.layers * size.kv_heads * size.head * new);
        // Rows of `from` values become rows of `to`. The first `used` of them count.
        let grow = |rows: &mut Vec<f32>, from: usize, to: usize, used: usize| {
            let mut wide = vec![0.; all];
            for (to, from) in wide.chunks_exact_mut(to).zip(rows.chunks_exact(from.max(1))) {
                to[..used].copy_from_slice(&from[..used]);
            }
            *rows = wide;
        };
        // One after the other, so that only one of them is there twice for a moment.
        grow(&mut self.keys, old, new, length);
        grow(&mut self.values, old * size.head, new * size.head, length * size.head);
        self.capacity = new;
    }
}

/// One text that is being written.
pub struct Sequence<'a> {
    /// Tokens the decoder has not seen yet.
    pub tokens: &'a [u32],
    /// How many of them, at the end, are only guesses. At least one is not.
    pub guesses: usize,
    /// What [`Decoder::begin`] wrote for its clip.
    pub memory: &'a [f32],
    /// Its encoder frames.
    pub frames: usize,
    pub cache: &'a mut Cache,
}

impl Decoder {
    pub fn load(source: &impl Source) -> Result<Decoder> {
        let config = source.config();
        let size = config.decoder.clone();
        let layers = (0..size.layers).map(|i| Layer::load(source, i, &size, config.encoder.width));
        Ok(Decoder {
            eps: config.eps,
            vocab: config.vocab,
            layers: layers.collect::<Result<_>>()?,
            norm: source.vector("dec.norm", size.width)?,
            output: source.matrix("dec.output", config.vocab, size.width)?,
            size,
        })
    }

    /// Values that `begin` writes for `t` encoder frames.
    pub fn space(&self, t: usize) -> usize {
        self.layers.len() * self.size.heads * kernels::kept_len(t, self.size.head)
    }

    /// What a step reads from memory: everything but the matrices that [`Decoder::begin`] needs.
    pub fn weights(&self) -> usize {
        let of = |l: &Layer| {
            let small = [&l.self_in, &l.self_out, &l.cross_q, &l.cross_out];
            let all = small.into_iter().chain(l.ffn.weights());
            all.map(|w| w.bytes().len()).sum::<usize>()
        };
        self.layers.iter().map(of).sum::<usize>() + self.output.bytes().len()
    }

    /// What of that always stays in memory: the matrices around the attention. [`Decoder::fit`] can leave out all others.
    pub fn attention(&self) -> usize {
        let others = self.layers.iter().flat_map(|l| l.ffn.weights()).chain([&self.output]);
        self.weights() - others.map(|w| w.bytes().len()).sum::<usize>()
    }

    /// Leaves as much on the disk that a step needs at most `room` bytes for weights, if that is possible.
    pub fn fit(&self, room: usize, shelf: &mut Shelf) {
        for layer in &self.layers {
            layer.memory.bytes().release();
        }
        let missing = self.weights().saturating_sub(room);
        let by_use: Vec<&Packed> = self
            .layers
            .iter()
            .flat_map(|l| l.ffn.weights())
            .chain([&self.output])
            .collect();
        let first: Vec<&Packed> = by_use.iter().rev().copied().collect();
        shelf.leave(&first, &by_use, missing);
    }

    /// Starts a clip: prepares the keys and values of its encoder frames once for all tokens. `memory` gets them for every
    /// layer and head.
    pub fn begin(&self, encoded: &[f32], memory: &mut [f32], workers: &mut [Worker]) {
        let head = self.size.head;
        let width = self.size.heads * head;
        let from = self.layers[0].memory.cols();
        let t = encoded.len() / from;
        let size = kernels::kept_len(t, head);
        let layers = self.layers.len();
        share(
            workers,
            layers,
            self.size.heads * size,
            [memory],
            |worker, range, [memory]| {
                let most = blocks(0..t, BLOCK).map(|b| b.len()).max().unwrap_or(0);
                for (layer, memory) in self.layers[range]
                    .iter()
                    .zip(memory.chunks_exact_mut(self.size.heads * size))
                {
                    // Rows of keys and then values, for all heads. A block goes where it belongs before the next one is made.
                    let (both, k) = room(&mut worker.space, (2 * most + 1) * width).split_at_mut(2 * most * width);
                    for b in blocks(0..t, BLOCK) {
                        let encoded = &encoded[b.start * from..b.end * from];
                        let both = &mut both[..b.len() * 2 * width];
                        kernels::matmul(&layer.memory, encoded, b.len(), None, both, &mut worker.scratch);
                        for both in both.chunks_exact_mut(2 * width) {
                            kernels::rms_norm(&both[..width], layer.cross_k_norm.as_f32(), self.eps, k);
                            both[..width].copy_from_slice(k);
                        }
                        for (at, packed) in (0..width).step_by(head).zip(memory.chunks_exact_mut(size)) {
                            let (k, v) = (&both[at..], &both[width + at..]);
                            kernels::kept_pack(k, 2 * width, v, 2 * width, b.clone(), t, head, packed);
                        }
                    }
                }
                worker.lap(Part::DecoderMemory);
            },
        );
    }

    /// Adds the new tokens of every sequence and writes what may follow: `vocab` scores for the last token that is certain, and as
    /// many for every guess after it. [`Cache::accept`] has to be called before the next step.
    ///
    /// A step is limited by reading the weights from memory. Several sequences in one step read them once, and as no row of a
    /// product depends on the other rows, each gets the same scores as alone.
    pub fn step(&self, sequences: &mut [Sequence], logits: &mut [f32], w: &mut Worker, mut shelf: Option<&mut Shelf>) {
        let (size, n) = (&self.size, sequences.iter().map(|s| s.tokens.len()).sum::<usize>());
        let width = size.width;
        let mut x = vec![0.; n * width];
        let tokens = sequences.iter().flat_map(|s| s.tokens);
        for (&token, x) in tokens.zip(x.chunks_exact_mut(width)) {
            match &mut shelf {
                Some(shelf) => shelf.row(&self.output, token as usize, x),
                None => self.output.row(token as usize, x),
            }
        }
        for s in sequences.iter_mut() {
            s.cache.reserve(s.cache.length + s.tokens.len(), size);
        }

        for (i, layer) in self.layers.iter().enumerate() {
            self.look_back(layer, i, &mut x, sequences, w);
            w.lap(Part::DecoderSelf);
            self.listen(layer, i, &mut x, sequences, w);
            w.lap(Part::DecoderCross);
            let from = shelf.as_deref_mut();
            layer.ffn.add(&mut x, self.eps, &mut w.space, &mut w.scratch, from);
            w.lap(Part::DecoderFeedForward);
            if let Some(trace) = &mut w.trace {
                trace.put(&format!("dec.layer{i}.out"), width, sequences[0].cache.length, &x);
            }
        }

        // Only the last token of each sequence says something new, and the guesses after it.
        let count: usize = sequences.iter().map(|s| 1 + s.guesses).sum();
        let (last, h) = room(&mut w.space, 2 * count * width).split_at_mut(count * width);
        let (mut end, mut free) = (0, &mut last[..]);
        for s in sequences.iter_mut() {
            end += s.tokens.len();
            let from = &x[(end - 1 - s.guesses) * width..end * width];
            let to = free.split_off_mut(..from.len()).expect("one row for each");
            to.copy_from_slice(from);
            s.cache.length += s.tokens.len() - s.guesses;
        }
        kernels::rms_norm(last, self.norm.as_f32(), self.eps, h);
        product(&self.output, h, count, None, logits, &mut w.scratch, shelf);
        w.lap(Part::DecoderOutput);
        if let Some(trace) = &mut w.trace {
            trace.put("dec.logits", self.vocab, sequences[0].cache.length - 1, logits);
        }
    }

    /// Self-attention over all tokens so far, with fewer key heads than query heads.
    fn look_back(&self, layer: &Layer, i: usize, x: &mut [f32], sequences: &mut [Sequence], w: &mut Worker) {
        let size = &self.size;
        let (width, head) = (size.width, size.head);
        let (q_width, kv_width) = (size.heads * head, size.kv_heads * head);
        let all_width = q_width + 2 * kv_width;
        let n = x.len() / width;
        let most = sequences
            .iter()
            .map(|s| s.tokens.len() * (s.cache.length + s.tokens.len()));
        let most = most.max().unwrap_or(0);
        let space = room(&mut w.space, n * (width + all_width + q_width) + kv_width + most);
        let (h, space) = space.split_at_mut(n * width);
        let (all, space) = space.split_at_mut(n * all_width);
        let (q, space) = space.split_at_mut(n * q_width);
        let (k, scores) = space.split_at_mut(kv_width);
        kernels::rms_norm(x, layer.self_norm.as_f32(), self.eps, h);
        kernels::matmul(&layer.self_in, h, n, None, all, &mut w.scratch);

        let mut rows = all.chunks_exact(all_width).zip(q.chunks_exact_mut(q_width));
        for s in sequences.iter_mut() {
            let (past, stride) = (s.cache.length, s.cache.capacity);
            let place = i * kv_width * stride..(i + 1) * kv_width * stride;
            let (keys, values) = (&mut s.cache.keys[place.clone()], &mut s.cache.values[place]);
            for (t, (all, q)) in (past..past + s.tokens.len()).zip(rows.by_ref()) {
                let (raw_q, kv) = all.split_at(q_width);
                let (raw_k, v) = kv.split_at(kv_width);
                kernels::rms_norm(raw_q, layer.self_q_norm.as_f32(), self.eps, q);
                kernels::rms_norm(raw_k, layer.self_k_norm.as_f32(), self.eps, k);
                s.cache.rotary.turn(t, q);
                s.cache.rotary.turn(t, k);
                for (d, &k) in k.iter().enumerate() {
                    keys[d * stride + t] = k;
                }
                for (j, v) in v.chunks_exact(head).enumerate() {
                    values[(j * stride + t) * head..][..head].copy_from_slice(v);
                }
            }
        }

        let (shared, mut row) = (size.heads / size.kv_heads, 0);
        for s in sequences.iter() {
            let (n, past, stride) = (s.tokens.len(), s.cache.length, s.cache.capacity);
            let (total, layer) = (past + n, i * kv_width * stride);
            let scores = &mut scores[..n * total];
            for j in 0..size.heads {
                let block = layer + j / shared * head * stride;
                let (keys, values) = (&s.cache.keys[block..], &s.cache.values[block..]);
                let at = row * q_width + j * head;
                kernels::gemm_f32(
                    n,
                    total,
                    head,
                    &q[at..],
                    q_width,
                    keys,
                    stride,
                    scores,
                    total,
                    &mut w.scratch,
                );
                for (t, scores) in scores.chunks_exact_mut(total).enumerate() {
                    // A token sees itself and what came before it.
                    let (seen, later) = scores.split_at_mut(past + t + 1);
                    kernels::softmax_rows(seen, past + t + 1);
                    later.fill(0.);
                }
                // Queries, keys and values are all stored elsewhere by now, so the sums can go where they came from.
                let out = &mut all[at..];
                kernels::gemm_f32(
                    n,
                    head,
                    total,
                    scores,
                    total,
                    values,
                    head,
                    out,
                    q_width,
                    &mut w.scratch,
                );
            }
            row += n;
        }
        kernels::matmul(&layer.self_out, &all[..n * q_width], n, None, h, &mut w.scratch);
        kernels::add_scaled(x, h, 1.);
    }

    /// Cross-attention: every token looks at the encoder frames of its own clip.
    fn listen(&self, layer: &Layer, i: usize, x: &mut [f32], sequences: &mut [Sequence], w: &mut Worker) {
        let (width, head) = (self.size.width, self.size.head);
        let heads = self.size.heads * head;
        let n = x.len() / width;
        let space = room(&mut w.space, n * (width + 2 * heads));
        let (h, space) = space.split_at_mut(n * width);
        let (raw, q) = space.split_at_mut(n * heads);
        kernels::rms_norm(x, layer.cross_norm.as_f32(), self.eps, h);
        kernels::matmul(&layer.cross_q, h, n, None, raw, &mut w.scratch);
        kernels::rms_norm(raw, layer.cross_q_norm.as_f32(), self.eps, q);
        let looking = i + LOOKING >= self.layers.len();
        let mut row = 0;
        for s in sequences {
            let (n, t) = (s.tokens.len(), s.frames);
            let size = kernels::kept_len(t, head);
            let memory = &s.memory[i * self.size.heads * size..];
            s.cache.look.resize((1 + s.guesses) * t, 0.);
            for (at, packed) in (0..heads).step_by(head).zip(memory.chunks_exact(size)) {
                let seen = looking.then_some(&mut s.cache.look[..]);
                let q = &mut q[row * heads + at..];
                kernels::kept_attention(packed, t, head, q, heads, n, seen, &mut w.scratch);
            }
            row += n;
        }
        kernels::matmul(&layer.cross_out, q, n, None, h, &mut w.scratch);
        kernels::add_scaled(x, h, 1.);
    }
}

impl Layer {
    fn load(source: &impl Source, i: usize, size: &Stack, encoder: usize) -> Result<Layer> {
        let name = |part: &str| format!("dec.{i}.{part}");
        let (d, q, kv) = (size.width, size.heads * size.head, size.kv_heads * size.head);
        Ok(Layer {
            self_norm: source.vector(&name("self.norm"), d)?,
            self_in: source.matrix(&name("self.in"), q + 2 * kv, d)?,
            self_q_norm: source.vector(&name("self.q_norm"), size.head)?,
            self_k_norm: source.vector(&name("self.k_norm"), size.head)?,
            self_out: source.matrix(&name("self.out"), d, q)?,
            cross_norm: source.vector(&name("cross.norm"), d)?,
            cross_q: source.matrix(&name("cross.q"), q, d)?,
            cross_q_norm: source.vector(&name("cross.q_norm"), size.head)?,
            cross_k_norm: source.vector(&name("cross.k_norm"), size.head)?,
            memory: source.matrix(&name("cross.memory"), 2 * q, encoder)?,
            cross_out: source.matrix(&name("cross.out"), d, q)?,
            ffn: FeedForward::load(source, &name("ffn"), size, false)?,
        })
    }
}

/// The place of the largest value, the first one if there are several.
pub fn largest(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::tests::Random;
    use crate::kernels::Scratch;

    /// However the frames are cut into blocks, the keys and values are those of all frames at once. The lengths are those around
    /// which the last block changes its size.
    #[test]
    fn the_memory_does_not_depend_on_blocks() {
        let decoder = Decoder::load(&Random::new()).unwrap();
        let (head, width) = (decoder.size.head, decoder.size.heads * decoder.size.head);
        for t in [1, 2, 15, 31, 32, 33, 39, 40, 41, 64, 71, 72, 73, 90] {
            let from = decoder.layers[0].memory.cols();
            let encoded = Random::numbers("encoded", t * from);
            let mut got = vec![f32::NAN; decoder.space(t)];
            // Both with fresh workers, whose space has to grow, and with fewer layers for each.
            for threads in [1, 3] {
                let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::default()).collect();
                got.fill(f32::NAN);
                decoder.begin(&encoded, &mut got, &mut workers);
                let size = kernels::kept_len(t, head);
                let mut want = vec![f32::NAN; size];
                for (i, layer) in decoder.layers.iter().enumerate() {
                    let (mut both, mut k) = (vec![0.; 2 * t * width], vec![0.; t * width]);
                    kernels::matmul(&layer.memory, &encoded, t, None, &mut both, &mut Scratch::new());
                    for (both, k) in both.chunks_exact(2 * width).zip(k.chunks_exact_mut(width)) {
                        kernels::rms_norm(&both[..width], layer.cross_k_norm.as_f32(), decoder.eps, k);
                    }
                    for j in 0..decoder.size.heads {
                        let (k, v) = (&k[j * head..], &both[width + j * head..]);
                        kernels::kept_pack(k, width, v, 2 * width, 0..t, t, head, &mut want);
                        let at = (i * decoder.size.heads + j) * size;
                        let same = want
                            .iter()
                            .zip(&got[at..at + size])
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "{t} frames, layer {i}, head {j}, {threads} threads");
                    }
                }
            }
        }
    }
}

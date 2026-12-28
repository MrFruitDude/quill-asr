//! Encoder frames to tokens, one step after the other.
use crate::Result;
use crate::config::Stack;
use crate::encoder::{FeedForward, Rotary};
use crate::kernels::{self, Bytes, Packed};
use crate::weights::{Source, widen};
use crate::worker::{Part, Worker, blocks, room, share};

/// Encoder frames that go through the matrices together.
const BLOCK: usize = 32;
/// The cache of past tokens grows by this many.
const GROWTH: usize = 64;

pub struct Decoder {
    pub size: Stack,
    pub vocab: usize,
    eps: f32,
    layers: Vec<Layer>,
    norm: Bytes,
    /// One row of 16-bit floats per token.
    embedding: Bytes,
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
}

impl Cache {
    pub fn new(size: &Stack) -> Cache {
        Cache {
            length: 0,
            capacity: 0,
            keys: Vec::new(),
            values: Vec::new(),
            rotary: Rotary::new(size),
        }
    }

    pub fn length(&self) -> usize {
        self.length
    }

    /// Forgets everything after the first `length` tokens.
    pub fn cut(&mut self, length: usize) {
        self.length = self.length.min(length);
    }

    fn reserve(&mut self, tokens: usize, size: &Stack) {
        self.rotary.reserve(tokens);
        if tokens <= self.capacity {
            return;
        }
        let (old, new) = (self.capacity, tokens.next_multiple_of(GROWTH));
        let heads = size.layers * size.kv_heads;
        let mut keys = vec![0.; heads * size.head * new];
        for (to, from) in keys.chunks_exact_mut(new).zip(self.keys.chunks_exact(old.max(1))) {
            to[..self.length].copy_from_slice(&from[..self.length]);
        }
        let mut values = vec![0.; heads * size.head * new];
        for (to, from) in values
            .chunks_exact_mut(new * size.head)
            .zip(self.values.chunks_exact((old * size.head).max(1)))
        {
            to[..self.length * size.head].copy_from_slice(&from[..self.length * size.head]);
        }
        (self.keys, self.values, self.capacity) = (keys, values, new);
    }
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
            embedding: source.embedding()?,
            output: source.matrix("dec.output", config.vocab, size.width)?,
            size,
        })
    }

    /// Values that `begin` writes for `t` encoder frames.
    pub fn space(&self, t: usize) -> usize {
        self.layers.len() * 2 * self.size.heads * self.size.head * t
    }

    /// Starts a clip: computes the keys and values of its encoder frames once for all tokens. `memory` gets, per layer,
    /// the keys (`heads * head` rows of `t`) and the values (`t` rows of `heads * head`).
    pub fn begin(&self, encoded: &[f32], memory: &mut [f32], workers: &mut [Worker]) {
        let width = self.size.heads * self.size.head;
        let from = self.layers[0].memory.cols();
        let t = encoded.len() / from;
        share(
            workers,
            self.layers.len(),
            2 * width * t,
            [memory],
            |worker, range, [memory]| {
                for (i, memory) in range.zip(memory.chunks_exact_mut((2 * width * t).max(1))) {
                    let layer = &self.layers[i];
                    let (keys, values) = memory.split_at_mut(width * t);
                    let (both, k) = room(&mut worker.space, BLOCK * 2 * width + width).split_at_mut(BLOCK * 2 * width);
                    for b in blocks(0..t, BLOCK) {
                        let both = &mut both[..b.len() * 2 * width];
                        let encoded = &encoded[b.start * from..b.end * from];
                        kernels::matmul(&layer.memory, encoded, b.len(), None, both, &mut worker.scratch);
                        for (n, both) in b.zip(both.chunks_exact(2 * width)) {
                            kernels::rms_norm(&both[..width], layer.cross_k_norm.as_f32(), self.eps, k);
                            for (d, &k) in k.iter().enumerate() {
                                keys[d * t + n] = k;
                            }
                            values[n * width..][..width].copy_from_slice(&both[width..]);
                        }
                    }
                }
                worker.lap(Part::DecoderMemory);
            },
        );
    }

    /// Adds `tokens` to the sequence and writes what may follow the last `logits.len() / vocab` of them.
    pub fn step(&self, tokens: &[u32], memory: &[f32], cache: &mut Cache, logits: &mut [f32], w: &mut Worker) {
        let (size, n) = (&self.size, tokens.len());
        let (width, head) = (size.width, size.head);
        let all_heads = size.heads * head;
        let (past, total) = (cache.length, cache.length + n);
        cache.reserve(total, size);
        let mut x = Vec::with_capacity(n * width);
        let rows = self.embedding.as_u16();
        for &token in tokens {
            x.extend(rows[token as usize * width..][..width].iter().map(|&v| widen(v)));
        }

        for (i, layer) in self.layers.iter().enumerate() {
            self.look_back(layer, i, &mut x, past, cache, w);
            w.lap(Part::DecoderSelf);

            // Cross-attention.
            let t = memory.len() / self.space(1);
            let space = room(&mut w.space, n * (width + 2 * all_heads + t));
            let (h, space) = space.split_at_mut(n * width);
            let (raw, space) = space.split_at_mut(n * all_heads);
            let (q, scores) = space.split_at_mut(n * all_heads);
            kernels::rms_norm(&x, layer.cross_norm.as_f32(), self.eps, h);
            kernels::matmul(&layer.cross_q, h, n, None, raw, &mut w.scratch);
            kernels::rms_norm(raw, layer.cross_q_norm.as_f32(), self.eps, q);
            let (keys, values) = memory[i * 2 * all_heads * t..][..2 * all_heads * t].split_at(all_heads * t);
            for at in (0..all_heads).step_by(head) {
                kernels::gemm_f32(
                    n,
                    t,
                    head,
                    &q[at..],
                    all_heads,
                    &keys[at * t..],
                    t,
                    scores,
                    t,
                    &mut w.scratch,
                );
                kernels::softmax_rows(scores, t);
                let (values, out) = (&values[at..], &mut raw[at..]);
                kernels::gemm_f32(n, head, t, scores, t, values, all_heads, out, all_heads, &mut w.scratch);
            }
            kernels::matmul(&layer.cross_out, raw, n, None, h, &mut w.scratch);
            kernels::add_scaled(&mut x, h, 1.);
            w.lap(Part::DecoderCross);

            layer.ffn.add(&mut x, self.eps, &mut w.space, &mut w.scratch);
            w.lap(Part::DecoderFeedForward);
            if let Some(trace) = &mut w.trace {
                trace.put(&format!("dec.layer{i}.out"), width, past, &x);
            }
        }
        cache.length = total;

        let wanted = logits.len() / self.vocab;
        let last = &x[(n - wanted) * width..];
        let h = room(&mut w.space, last.len());
        kernels::rms_norm(last, self.norm.as_f32(), self.eps, h);
        kernels::matmul(&self.output, h, wanted, None, logits, &mut w.scratch);
        w.lap(Part::DecoderOutput);
        if let Some(trace) = &mut w.trace {
            trace.put("dec.logits", self.vocab, total - wanted, logits);
        }
    }

    /// Self-attention over all tokens so far, with fewer key heads than query heads.
    fn look_back(&self, layer: &Layer, i: usize, x: &mut [f32], past: usize, cache: &mut Cache, w: &mut Worker) {
        let size = &self.size;
        let (width, head, room_for) = (size.width, size.head, cache.capacity);
        let (q_width, kv_width) = (size.heads * head, size.kv_heads * head);
        let all_width = q_width + 2 * kv_width;
        let n = x.len() / width;
        let total = past + n;
        let space = room(&mut w.space, n * (width + all_width + q_width + total) + kv_width);
        let (h, space) = space.split_at_mut(n * width);
        let (all, space) = space.split_at_mut(n * all_width);
        let (q, space) = space.split_at_mut(n * q_width);
        let (k, scores) = space.split_at_mut(kv_width);
        kernels::rms_norm(x, layer.self_norm.as_f32(), self.eps, h);
        kernels::matmul(&layer.self_in, h, n, None, all, &mut w.scratch);

        let place = i * kv_width * room_for..(i + 1) * kv_width * room_for;
        let (keys, values) = (&mut cache.keys[place.clone()], &mut cache.values[place]);
        for (t, (all, q)) in all.chunks_exact(all_width).zip(q.chunks_exact_mut(q_width)).enumerate() {
            let (raw_q, kv) = all.split_at(q_width);
            let (raw_k, v) = kv.split_at(kv_width);
            kernels::rms_norm(raw_q, layer.self_q_norm.as_f32(), self.eps, q);
            kernels::rms_norm(raw_k, layer.self_k_norm.as_f32(), self.eps, k);
            cache.rotary.turn(past + t, q);
            cache.rotary.turn(past + t, k);
            for (d, &k) in k.iter().enumerate() {
                keys[d * room_for + past + t] = k;
            }
            for (j, v) in v.chunks_exact(head).enumerate() {
                values[(j * room_for + past + t) * head..][..head].copy_from_slice(v);
            }
        }

        let shared = size.heads / size.kv_heads;
        for j in 0..size.heads {
            let block = j / shared * head * room_for;
            let (keys, values) = (&keys[block..], &values[block..]);
            kernels::gemm_f32(
                n,
                total,
                head,
                &q[j * head..],
                q_width,
                keys,
                room_for,
                scores,
                total,
                &mut w.scratch,
            );
            for (t, row) in scores.chunks_exact_mut(total).enumerate() {
                // A token sees itself and what came before it.
                let (seen, later) = row.split_at_mut(past + t + 1);
                kernels::softmax_rows(seen, past + t + 1);
                later.fill(0.);
            }
            let out = &mut all[j * head..];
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
        kernels::matmul(&layer.self_out, &all[..n * q_width], n, None, h, &mut w.scratch);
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

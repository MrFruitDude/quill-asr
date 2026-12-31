//! Finished frames to tokens. Every frame gives one token or none (token 0). What the scores depend on besides the frame is only the
//! last three tokens.
use super::config::{CONTEXT, Config};
use crate::Result;
use crate::kernels::{self, Bytes, Packed, Scratch, plain};
use crate::team::{Team, split};
use crate::weights::{Linear, Tensors};
use crate::worker::{Part, Worker, room};
use std::collections::HashMap;

/// Inputs of one output in the convolution over the last tokens.
const GROUP: usize = 4;
/// Frames whose scores are computed together. Most give no token, so what comes after the first that does is rarely lost.
const AHEAD: usize = 4;

pub struct Transducer {
    embedding: Packed,
    conv: Bytes,
    frame: Linear,
    text: Linear,
    output: Linear,
}

/// A token and the frame that gave it.
pub type Token = (u32, usize);

/// The last tokens. Before the first one there are none, only a 0.
type Last = [Option<u32>; CONTEXT];
const START: Last = [None, None, Some(0)];

fn after([_, a, b]: Last, token: u32) -> Last {
    [a, b, Some(token)]
}

/// What was already computed for some last tokens. The same ones come back all the time.
#[derive(Default)]
struct Said {
    place: HashMap<Last, usize>,
    rows: Vec<f32>,
}

/// One of several texts that are followed at the same time.
#[derive(Clone)]
struct Path {
    /// The logarithm of its probability.
    score: f32,
    last: Last,
    /// Where its last tokens are in [`Said`].
    said: usize,
    /// Its last token in the list of all tokens of all paths, and how many it has.
    end: Option<usize>,
    count: usize,
    /// Stands for all its tokens in a comparison.
    hash: u64,
}

impl Transducer {
    pub fn load(source: &impl Tensors, config: &Config) -> Result<Transducer> {
        let (width, joiner) = (config.decoder, config.joiner);
        Ok(Transducer {
            embedding: source.matrix("dec.embedding", config.vocab, width)?,
            conv: source.vector("dec.conv", CONTEXT * width * GROUP)?,
            frame: source.linear_with_bias("join.enc", joiner, config.width())?,
            text: source.linear_with_bias("join.dec", joiner, width)?,
            output: source.linear_with_bias("join.out", config.vocab, joiner)?,
        })
    }

    /// Gives the pages of its weights back to the system, if they lie in a mapped file.
    pub fn release(&self) {
        let last = self.output.bias.as_ref();
        if let Some(all) = last.and_then(|last| self.embedding.bytes().reach(last)) {
            all.release();
        }
    }

    /// The tokens for finished frames. With `beam` 1 the most likely one of every frame, otherwise so many texts are followed.
    pub fn run(&self, frames: &[f32], beam: usize, team: &mut Team, workers: &mut [Worker]) -> Vec<Token> {
        let (width, joiner) = (self.frame.weight.cols(), self.frame.weight.rows());
        let mut encoded = vec![0.; frames.len() / width * joiner];
        let ranges = team.ranges(frames.len() / width);
        let parts = split(&ranges, joiner, &mut encoded);
        let parts = parts.into_iter().zip(ranges).zip(workers.iter_mut());
        team.each(parts.collect(), |_, ((part, range), worker)| {
            worker.start();
            let frames = &frames[range.start * width..range.end * width];
            self.frame.run(frames, part, &mut worker.scratch);
            worker.lap(Part::DecoderMemory);
        });
        let w = &mut workers[0];
        w.start();
        let tokens = match beam {
            0 | 1 => self.greedy(&encoded, w),
            _ => self.follow(&encoded, beam, w),
        };
        w.steps[1] += tokens.len();
        w.lap(Part::DecoderOutput);
        tokens
    }

    /// What the last tokens add to the scores.
    fn predict(&self, last: Last, out: &mut [f32], scratch: &mut Scratch) {
        let width = self.embedding.cols();
        let (mut row, mut h) = (vec![0.; width], vec![0.; width]);
        let conv = self.conv.as_f32().chunks_exact(width * GROUP);
        for (token, conv) in last.into_iter().zip(conv) {
            let Some(token) = token else { continue };
            self.embedding.row(token as usize, &mut row);
            for (o, (h, weights)) in h.iter_mut().zip(conv.as_chunks::<GROUP>().0).enumerate() {
                let inputs = &row[o / GROUP * GROUP..][..GROUP];
                *h += weights.iter().zip(inputs).map(|(w, x)| w * x).sum::<f32>();
            }
        }
        h.iter_mut().for_each(|h| *h = h.max(0.));
        self.text.run(&h, out, scratch);
    }

    /// The place of these tokens in `said`, where they are computed if they are new.
    fn look_up(&self, last: Last, said: &mut Said, scratch: &mut Scratch) -> usize {
        let joiner = self.text.weight.rows();
        let new = said.place.len();
        let place = *said.place.entry(last).or_insert(new);
        if place == new {
            said.rows.resize((new + 1) * joiner, 0.);
            self.predict(last, &mut said.rows[new * joiner..], scratch);
        }
        place
    }

    fn greedy(&self, encoded: &[f32], w: &mut Worker) -> Vec<Token> {
        let (joiner, vocab) = (self.output.weight.cols(), self.output.weight.rows());
        let t = encoded.len() / joiner;
        let (mut last, mut said) = (START, Said::default());
        let mut place = self.look_up(last, &mut said, &mut w.scratch);
        let (mut tokens, mut at) = (Vec::new(), 0);
        while at < t {
            let n = AHEAD.min(t - at);
            let (h, scores) = room(&mut w.space, n * (joiner + vocab)).split_at_mut(n * joiner);
            let text = &said.rows[place * joiner..][..joiner];
            let frames = encoded[at * joiner..].chunks_exact(joiner);
            for (h, frame) in h.chunks_exact_mut(joiner).zip(frames) {
                plain::tanh_sum(frame, text, h);
            }
            self.output.run(h, scores, &mut w.scratch);
            w.steps[0] += 1;
            let best = scores.chunks_exact(vocab).map(crate::decoder::largest);
            let Some((i, token)) = best.enumerate().find(|&(_, token)| token != 0) else {
                at += n;
                continue;
            };
            tokens.push((token as u32, at + i));
            at += i + 1;
            last = after(last, token as u32);
            place = self.look_up(last, &mut said, &mut w.scratch);
        }
        tokens
    }

    /// After every frame the `beam` most likely paths go on. Two that have become the same text count together. In the end the one with
    /// the highest score per token wins, where every text counts three tokens more than it has.
    fn follow(&self, encoded: &[f32], beam: usize, w: &mut Worker) -> Vec<Token> {
        let (joiner, vocab) = (self.output.weight.cols(), self.output.weight.rows());
        let mut said = Said::default();
        let mut paths = vec![Path {
            score: 0.,
            last: START,
            said: self.look_up(START, &mut said, &mut w.scratch),
            end: None,
            count: 0,
            hash: 0,
        }];
        // Every token with the frame that gave it and the one before it in its path.
        let mut all: Vec<(Token, Option<usize>)> = Vec::new();
        let mut rows: Vec<usize> = Vec::with_capacity(beam);
        // The best ones so far, in order: score, path, token.
        let mut best: Vec<(f32, usize, usize)> = Vec::with_capacity(beam + 1);
        for (at, frame) in encoded.chunks_exact(joiner).enumerate() {
            // Paths with the same last tokens get the same scores.
            rows.clear();
            for path in &paths {
                if !rows.contains(&path.said) {
                    rows.push(path.said);
                }
            }
            let n = rows.len();
            let (h, scores) = room(&mut w.space, n * joiner + (n + 1) * vocab).split_at_mut(n * joiner);
            let (scores, powers) = scores.split_at_mut(n * vocab);
            for (h, &said_at) in h.chunks_exact_mut(joiner).zip(&rows) {
                plain::tanh_sum(frame, &said.rows[said_at * joiner..][..joiner], h);
            }
            self.output.run(h, scores, &mut w.scratch);
            w.steps[0] += 1;
            for scores in scores.chunks_exact_mut(vocab) {
                // Minus the logarithm of the sum of all powers: then they are logarithms of probabilities.
                let top = scores[crate::decoder::largest(scores)];
                powers.iter_mut().zip(&*scores).for_each(|(p, s)| *p = s - top);
                kernels::exp(powers);
                let whole = top + powers.iter().sum::<f32>().ln();
                scores.iter_mut().for_each(|s| *s -= whole);
            }
            best.clear();
            for (p, path) in paths.iter().enumerate() {
                let row = rows.iter().position(|&r| r == path.said).unwrap_or(0);
                for (token, score) in scores[row * vocab..][..vocab].iter().enumerate() {
                    let score = path.score + score;
                    if best.len() == beam && best.last().is_some_and(|&(least, ..)| score <= least) {
                        continue;
                    }
                    let place = best.partition_point(|&(other, ..)| other >= score);
                    best.insert(place, (score, p, token));
                    best.truncate(beam);
                }
            }
            let mut next: Vec<Path> = Vec::with_capacity(beam);
            for &(score, p, token) in &best {
                let mut path = Path {
                    score,
                    ..paths[p].clone()
                };
                if token != 0 {
                    let token = token as u32;
                    path.last = after(path.last, token);
                    path.count += 1;
                    path.hash = (path.hash ^ u64::from(token))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left(23);
                }
                let same = |other: &&mut Path| (other.hash, other.count) == (path.hash, path.count);
                if let Some(other) = next.iter_mut().find(same) {
                    let (high, low) = (other.score.max(score), other.score.min(score));
                    other.score = high + (low - high).exp().ln_1p();
                    continue;
                }
                if token != 0 {
                    all.push(((token as u32, at), path.end));
                    path.end = Some(all.len() - 1);
                    path.said = self.look_up(path.last, &mut said, &mut w.scratch);
                }
                next.push(path);
            }
            paths = next;
        }
        let worth = |path: &Path| path.score / (path.count + CONTEXT) as f32;
        let mut end = paths
            .iter()
            .reduce(|a, b| if worth(b) > worth(a) { b } else { a })
            .and_then(|p| p.end);
        let mut tokens = Vec::new();
        while let Some((token, before)) = end.map(|end| all[end]) {
            tokens.push(token);
            end = before;
        }
        tokens.reverse();
        tokens
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The same search as simply as possible: whole texts, everything computed anew, all candidates sorted.
    pub fn simple(net: &Transducer, encoded: &[f32], beam: usize) -> Vec<u32> {
        let (joiner, vocab) = (net.output.weight.cols(), net.output.weight.rows());
        let mut scratch = Scratch::new();
        let mut paths = vec![(Vec::<u32>::new(), 0f64)];
        for frame in encoded.chunks_exact(joiner) {
            let mut all = Vec::new();
            for (tokens, score) in &paths {
                let last = tokens.iter().fold(START, |last, &token| after(last, token));
                let (mut text, mut h, mut scores) = (vec![0.; joiner], vec![0.; joiner], vec![0.; vocab]);
                net.predict(last, &mut text, &mut scratch);
                plain::tanh_sum(frame, &text, &mut h);
                net.output.run(&h, &mut scores, &mut scratch);
                let whole = scores.iter().map(|&s| f64::from(s).exp()).sum::<f64>().ln();
                for (token, &s) in scores.iter().enumerate() {
                    let more = (token != 0).then_some(token as u32);
                    let tokens: Vec<u32> = tokens.iter().copied().chain(more).collect();
                    all.push((tokens, score + f64::from(s) - whole));
                }
            }
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            all.truncate(beam);
            paths.clear();
            for (tokens, score) in all {
                match paths.iter_mut().find(|p| p.0 == tokens) {
                    Some(same) => same.1 = (same.1.exp() + score.exp()).ln(),
                    None => paths.push((tokens, score)),
                }
            }
        }
        let worth = |p: &(Vec<u32>, f64)| p.1 / (p.0.len() + 3) as f64;
        paths
            .into_iter()
            .max_by(|a, b| worth(a).total_cmp(&worth(b)))
            .unwrap()
            .0
    }

    /// Called with a small random network by the tests of the whole model.
    pub fn check(net: &Transducer, numbers: &dyn Fn(&str, usize) -> Vec<f32>) {
        let joiner = net.output.weight.cols();
        let (mut worker, mut differ) = (Worker::default(), 0);
        for clip in 0..20 {
            let encoded = numbers(&format!("clip {clip}"), (5 + clip) * joiner);
            let tokens = |tokens: Vec<Token>| tokens.into_iter().map(|t| t.0).collect::<Vec<_>>();
            let greedy = net.greedy(&encoded, &mut worker);
            assert!(greedy.is_sorted_by(|a, b| a.1 < b.1));
            let greedy = tokens(greedy);
            assert_eq!(greedy, tokens(net.follow(&encoded, 1, &mut worker)), "clip {clip}");
            assert_eq!(greedy, simple(net, &encoded, 1), "clip {clip}");
            for beam in [2, 4, 9] {
                let got = net.follow(&encoded, beam, &mut worker);
                assert!(got.is_sorted_by(|a, b| a.1 < b.1));
                let got = tokens(got);
                assert_eq!(got, simple(net, &encoded, beam), "clip {clip}, beam {beam}");
                differ += usize::from(got != greedy);
            }
        }
        assert!(differ > 0, "the beam never found anything else");
    }
}

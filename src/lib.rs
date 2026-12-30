//! Quill: speech to text with Cohere Transcribe 2 on a plain CPU.
#![deny(unsafe_code)]

pub mod audio;
mod chunk;
pub mod config;
mod decoder;
mod encoder;
mod guess;
#[allow(unsafe_code)]
pub mod kernels;
pub mod live;
mod mel;
mod pack;
mod runaway;
mod tokenizer;
pub mod weights;
mod worker;

pub use worker::{PARTS, Part, Profile, Trace, Worker};
use worker::{fresh, room};

use audio::Wav;
use config::Config;
use decoder::{Cache, Sequence, largest};
use encoder::{Input, Past};
use guess::Guesses;
use kernels::Format;
use pack::{ModelFile, Recorder};
use runaway::Watch;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use weights::{Checkpoint, Source};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The network and its vocabulary. It never changes, so any number of threads can use one.
pub struct Model {
    config: Config,
    mel: mel::Mel,
    encoder: encoder::Encoder,
    decoder: decoder::Decoder,
    tokenizer: tokenizer::Tokenizer,
}

impl Model {
    /// Opens a file made by [`Model::pack`], and uses it in place. The folder of the published checkpoint (then with
    /// `format`) and a portable file work too, but are packed into this process's own memory every time.
    pub fn open(path: &Path, format: Format) -> Result<Model> {
        if ModelFile::is_one(path) {
            Model::load(&ModelFile::open(path)?)
        } else {
            Model::load(&Checkpoint::open(path, format)?)
        }
    }

    /// Writes one file for this kind of CPU, from a folder or a portable file.
    pub fn pack(from: &Path, format: Format, to: &Path) -> Result<()> {
        // A file in use must not change, so the new one is finished first and then takes its name.
        let unfinished = to.with_extension("unfinished");
        fn record(source: &impl Source, to: &Path) -> Result<()> {
            let recorder = Recorder::new(source, to)?;
            Model::load(&recorder)?;
            recorder.finish()
        }
        if ModelFile::is_one(from) {
            record(&ModelFile::open(from)?, &unfinished)?;
        } else {
            record(&Checkpoint::open(from, format)?, &unfinished)?;
        }
        Ok(std::fs::rename(unfinished, to)?)
    }

    fn load(source: &impl Source) -> Result<Model> {
        let config = source.config().clone();
        Ok(Model {
            mel: mel::Mel::new(config.mels),
            encoder: encoder::Encoder::load(source)?,
            decoder: decoder::Decoder::load(source)?,
            tokenizer: source.tokenizer()?,
            config,
        })
    }

    /// Takes the weights of every encoder layer out of this process as soon as the layer has run. Then only the decoder's stay
    /// resident, a fifth of all. The next clip gets the others back from the system's cache. The texts are the same.
    ///
    /// The weights are pages of a file, which the system drops by itself when memory is short. So this does not make a computer
    /// with little memory faster. It is for limits and alarms that count resident pages. Linux only, and only with a file made by
    /// [`Model::pack`]: macOS keeps the pages.
    pub fn keep_small(&mut self) {
        self.encoder.small = true;
    }

    /// The tokens every text starts with.
    fn prompt(&self, request: &Request) -> Result<Vec<u32>> {
        let mode = if request.clean { "<|clean|>" } else { "<|verbatim|>" };
        let language = format!("<|{}|>", request.language.as_deref().unwrap_or("unklang"));
        let pieces = [
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            mode,
            &language,
        ];
        let find = |piece: &&str| {
            let found = self.tokenizer.find(piece);
            found.ok_or_else(|| format!("the model does not know {piece}").into())
        };
        pieces.iter().map(find).collect()
    }
}

/// How to write down what is heard.
#[derive(Clone, Default)]
pub struct Request {
    /// Two letters, or `None` to let the model find out.
    pub language: Option<String>,
    /// Leave out hesitations and repetitions.
    pub clean: bool,
}

impl Request {
    /// Joins the texts of the parts of a long recording or turn.
    pub fn join(&self, parts: &[String]) -> String {
        tokenizer::join(parts, self.spaced())
    }

    /// Whether this language has spaces between words, if the language is known.
    fn spaced(&self) -> Option<bool> {
        self.language.as_deref().map(|l| l != "ja" && l != "zh")
    }
}

pub struct Transcript {
    pub text: String,
    /// For every piece of at most 35 s: all tokens, with the prompt and the end.
    pub tokens: Vec<Vec<u32>>,
    pub seconds: f64,
    /// Live: how often a text had to be made again because it had missed something.
    pub alarms: live::Alarms,
}

/// For work that nobody will stop.
static NEVER: AtomicBool = AtomicBool::new(false);

/// How many pieces of a long recording are written at the same time, unless [`Session::together`] says something else.
const TOGETHER: usize = 4;
/// Tokens that are guessed and checked in one step, so that it has 8 rows. More rows are hardly cheaper, and a mistake wastes more.
const GUESSES: usize = 7;

/// The working memory for one clip at a time. Keep it for the next clip.
pub struct Session<'a> {
    model: &'a Model,
    pub workers: Vec<Worker>,
    /// Finished clips: neighbouring frames at least this similar (cosine) share their feed-forward in the encoder.
    pub share: Option<f32>,
    /// Finished clips: how many pieces of a long recording are written at the same time, at least 1. More need more memory, and
    /// less time, because they read the decoder's weights together. The texts are the same.
    pub together: usize,
    /// Where something close to the text is known, at most this many tokens of it are checked in one step. 0 for one token after
    /// the other. The texts are the same with any number.
    pub guesses: usize,
    rotary: encoder::Rotary,
    /// One for a short clip, up to `together` for a long one.
    pieces: Vec<Piece>,
    logits: Vec<f32>,
}

/// At most 35 s of sound on its way to text.
struct Piece {
    /// One block for everything whose size follows from the length of the piece. First it holds the samples and the features,
    /// then the encoder's buffers, and at last what the decoder keeps of the encoded frames.
    arena: Vec<f32>,
    /// How many values that are, and for how many frames.
    memory: usize,
    frames: usize,
    cache: Cache,
    /// While a step runs, the last `guessed` of them are only guesses.
    tokens: Vec<u32>,
    guessed: usize,
    guesses: Guesses,
    /// Tokens the decoder has seen.
    seen: usize,
    done: bool,
    watch: Watch,
    /// After a runaway: how much of the text stayed, and the token that may not follow there.
    not: Option<(usize, u32)>,
    /// It stops at this many tokens at the latest.
    limit: usize,
}

impl Piece {
    /// Piece `i`, with nothing in it.
    fn fresh<'p>(pieces: &'p mut Vec<Piece>, i: usize, model: &Model) -> &'p mut Piece {
        if i == pieces.len() {
            pieces.push(Piece {
                arena: Vec::new(),
                memory: 0,
                frames: 0,
                cache: Cache::new(&model.config.decoder),
                tokens: Vec::new(),
                guessed: 0,
                guesses: Guesses::default(),
                seen: 0,
                done: true,
                watch: Watch::default(),
                not: None,
                limit: 0,
            });
        }
        let piece = &mut pieces[i];
        (piece.seen, piece.done, piece.limit) = (0, true, model.config.max_tokens);
        (piece.guesses, piece.guessed, piece.not) = (Guesses::default(), 0, None);
        piece.watch.clear();
        piece.cache.clear();
        piece
    }

    /// Puts guesses behind the text. The last token that is allowed needs none after it.
    fn guess(&mut self) {
        let room = self.limit.saturating_sub(self.tokens.len() + 1);
        let guesses = self.guesses.next(room);
        self.guessed = guesses.len();
        self.tokens.extend_from_slice(guesses);
    }

    /// Goes through the scores after the last certain token and after every guess, up to the first guess that is wrong. Returns
    /// how many tokens that gave.
    fn check(&mut self, scores: &[f32], vocab: usize, end: u32) -> usize {
        let known = self.tokens.len() - self.guessed;
        let mut right = 0;
        for scores in scores.chunks_exact(vocab) {
            let at = known + right;
            let next = match self.not {
                Some((place, token)) if place == at => {
                    let mut others = scores.to_vec();
                    others[token as usize] = f32::NEG_INFINITY;
                    largest(&others) as u32
                }
                _ => largest(scores) as u32,
            };
            self.done = next == end || at + 1 >= self.limit;
            if self.done || self.tokens.get(at) != Some(&next) {
                self.tokens.truncate(at);
                self.tokens.push(next);
                break;
            }
            right += 1;
        }
        let places = self.cache.accept(right, self.frames);
        for (i, place) in places.into_iter().enumerate() {
            if let Some(phrase) = self.watch.see(&self.tokens[..=known + i], place, self.frames) {
                self.turn_back(phrase, end);
                return i + 1;
            }
        }
        self.guesses.learn(self.guessed, right);
        self.guesses.see(&self.tokens[known..]);
        (self.seen, self.guessed) = (known + right, 0);
        right + 1
    }

    /// Out of a runaway: the phrase stays once, and the text goes on with the next best token after it. If it runs away again, or
    /// if there is no phrase, the sound can not be understood, and the text ends where the first runaway began.
    fn turn_back(&mut self, phrase: Range<usize>, end: u32) {
        let lost = self.not.is_some() || phrase.is_empty();
        let (stay, _) = *self.not.get_or_insert((phrase.end, self.tokens[phrase.start]));
        self.tokens.truncate(stay);
        if lost {
            self.tokens.push(end);
        }
        // What stays is read again in one step.
        (self.seen, self.guessed, self.guesses, self.done) = (0, 0, Guesses::default(), lost);
        self.cache.clear();
        self.watch.clear();
    }
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model, threads: usize) -> Session<'a> {
        Session {
            model,
            workers: (0..threads.max(1)).map(|_| Worker::default()).collect(),
            share: None,
            together: TOGETHER,
            guesses: GUESSES,
            rotary: encoder::Rotary::new(&model.config.encoder),
            pieces: Vec::new(),
            logits: Vec::new(),
        }
    }

    pub fn transcribe(&mut self, wav: &mut Wav, request: &Request) -> Result<Transcript> {
        self.transcribe_like(wav, request, &[])
    }

    /// The same text in less time, if `likely` is close to it: for every piece the tokens after the prompt, from another run or
    /// from anywhere else. Pieces without any are written as always.
    pub fn transcribe_like(&mut self, wav: &mut Wav, request: &Request, likely: &[Vec<u32>]) -> Result<Transcript> {
        let prompt = self.model.prompt(request)?;
        let (mut at, mut texts, mut tokens) = (0, Vec::new(), Vec::new());
        while at < wav.len {
            let mut count = 0;
            while at < wav.len && count < self.together.max(1) {
                at += self.listen(count, wav, at, &prompt)?;
                let likely = likely.get(tokens.len() + count).cloned();
                self.pieces[count].guesses = Guesses::new(likely, self.guesses);
                count += 1;
            }
            self.write(count, &NEVER);
            for piece in &mut self.pieces[..count] {
                texts.push(self.model.tokenizer.decode(&piece.tokens));
                tokens.push(std::mem::take(&mut piece.tokens));
            }
        }
        Ok(Transcript {
            text: request.join(&texts),
            tokens,
            seconds: wav.len as f64 / audio::RATE as f64,
            alarms: live::Alarms::default(),
        })
    }

    /// Encodes at most 35 s from sample `at` on, as piece `i`. Returns how many samples that were.
    fn listen(&mut self, i: usize, wav: &mut Wav, at: usize, prompt: &[u32]) -> Result<usize> {
        let (model, workers) = (self.model, &mut self.workers);
        let (mels, width) = (model.config.mels, model.config.encoder.width);
        let piece = Piece::fresh(&mut self.pieces, i, model);
        piece.tokens = prompt.to_vec();

        let mut taken = (wav.len - at).min(chunk::LONGEST);
        let longest = mel::frames(taken);
        let t = encoder::frames(longest);
        let size = model.encoder.space(t, longest).max(model.decoder.space(t)).max(taken);
        let arena = fresh(&mut piece.arena, size);

        workers[0].start();
        wav.read(at, &mut arena[..taken])?;
        if wav.len - at > taken {
            taken = chunk::cut(&arena[..taken]);
        }
        let frames = mel::frames(taken);
        // The deviation of a single frame does not exist.
        if frames < 2 {
            return Ok(taken);
        }
        // The samples lie where the first layer will write its results. Nobody needs them by then.
        let t = encoder::frames(frames);
        let (samples, features) = arena.split_at_mut(model.encoder.features(t));
        let features = &mut features[..frames * mels];
        model.mel.run(&mut samples[..taken], features);
        workers[0].lap(Part::Mel);
        if let Some(trace) = &mut workers[0].trace {
            trace.put("mel", mels, 0, features);
        }
        let (input, layers) = (Input::Mel(frames), 0..model.encoder.size.layers);
        let rotary = &mut self.rotary;
        model
            .encoder
            .run(input, layers, self.share, None, rotary, arena, workers, &NEVER);

        // A copy for a moment is a tenth of the decoder's memory. Without it every piece would keep its frames to the end.
        let encoded = arena[..t * width].to_vec();
        // The encoder needed three to four times as much working space as the decoder does. A live call goes back and forth between
        // the two all the time, so there it stays.
        workers.iter_mut().for_each(|w| w.space = Vec::new());
        let size = model.decoder.space(t);
        model.decoder.begin(&encoded, &mut arena[..size], workers);
        (piece.memory, piece.frames, piece.done) = (size, t, false);
        Ok(taken)
    }

    /// Runs layers over `count` rows of features, which `fill` writes. Returns one row for every frame that is not final yet.
    fn encode(
        &mut self,
        count: usize,
        fill: impl FnOnce(&mut [f32]),
        layers: Range<usize>,
        past: Option<(&mut Past, usize)>,
        stop: &AtomicBool,
    ) -> Option<&[f32]> {
        let (model, workers) = (self.model, &mut self.workers);
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        let skip = past.as_ref().map_or(0, |(p, _)| p.frames() - p.first());
        let new = encoder::frames(count) - skip;
        let arena = fresh(&mut piece.arena, model.encoder.space(new, count));
        workers[0].start();
        fill(&mut arena[model.encoder.features(new)..][..count * model.config.mels]);
        workers[0].lap(Part::Mel);
        let (input, rotary) = (Input::Mel(count), &mut self.rotary);
        let whole = model
            .encoder
            .run(input, layers, None, past, rotary, arena, workers, stop);
        if whole {
            Some(&arena[..new * model.config.encoder.width])
        } else {
            None
        }
    }

    /// Goes on with layers from the rows `x` that the layers before gave.
    fn climb(
        &mut self,
        x: &[f32],
        layers: Range<usize>,
        past: Option<(&mut Past, usize)>,
        stop: &AtomicBool,
    ) -> Option<&[f32]> {
        let model = self.model;
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        let t = x.len() / model.config.encoder.width;
        let arena = fresh(&mut piece.arena, model.encoder.space(t, 0));
        arena[..x.len()].copy_from_slice(x);
        let (rotary, workers) = (&mut self.rotary, &mut self.workers);
        let whole = model
            .encoder
            .run(Input::Ready(t), layers, None, past, rotary, arena, workers, stop);
        if whole { Some(&arena[..x.len()]) } else { None }
    }

    /// Goes on writing after `tokens` about encoder frames, which are given back to the system before the first word. Returns
    /// all tokens and the latest frame that one of the new ones looked at most, or nothing if it was stopped. It writes at most
    /// `most` new ones. The guesses have seen what there is of the text.
    fn answer(
        &mut self,
        encoded: Vec<f32>,
        tokens: Vec<u32>,
        guesses: Guesses,
        most: usize,
        stop: &AtomicBool,
    ) -> Option<(Vec<u32>, usize)> {
        let model = self.model;
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        piece.frames = encoded.len() / model.config.encoder.width;
        piece.guesses = guesses;
        let size = model.decoder.space(piece.frames);
        self.workers[0].start();
        let memory = fresh(&mut piece.arena, size);
        model.decoder.begin(&encoded, memory, &mut self.workers);
        drop(encoded);
        piece.limit = piece.limit.min(tokens.len().saturating_add(most));
        (piece.memory, piece.tokens, piece.done) = (size, tokens, false);
        if !self.write(1, stop) {
            return None;
        }
        let piece = &mut self.pieces[0];
        Some((std::mem::take(&mut piece.tokens), piece.cache.farthest()))
    }

    /// Writes the texts of the first `count` pieces. Returns false if it was stopped.
    fn write(&mut self, count: usize, stop: &AtomicBool) -> bool {
        let (config, vocab) = (&self.model.config, self.model.config.vocab);
        let pieces = &mut self.pieces[..count];
        self.workers[0].start();
        loop {
            pieces.iter_mut().filter(|p| !p.done).for_each(Piece::guess);
            let mut sequences: Vec<Sequence> = pieces
                .iter_mut()
                .filter(|p| !p.done)
                .map(|p| Sequence {
                    tokens: &p.tokens[p.seen..],
                    guesses: p.guessed,
                    memory: &p.arena[..p.memory],
                    frames: p.frames,
                    cache: &mut p.cache,
                })
                .collect();
            if sequences.is_empty() {
                return true;
            }
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            let rows: usize = sequences.iter().map(|s| 1 + s.guesses).sum();
            let mut logits = room(&mut self.logits, rows * vocab);
            self.model.decoder.step(&mut sequences, logits, &mut self.workers[0]);
            self.workers[0].steps[0] += 1;
            for p in pieces.iter_mut().filter(|p| !p.done) {
                let scores = logits.split_off_mut(..(1 + p.guessed) * vocab);
                let written = p.check(scores.expect("rows for each"), vocab, config.end_token);
                self.workers[0].steps[1] += written;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::tests::Random;

    const VOCAB: usize = 40;
    const PROMPT: [u32; 3] = [5, 6, 7];

    /// A small model that writes nonsense, but always the same.
    fn model(format: Format) -> Model {
        let mut source = Random::new();
        source.1 = format;
        let config = &mut source.0;
        (config.vocab, config.max_tokens) = (VOCAB, 48);
        config.decoder = config::Stack {
            layers: 3,
            width: 32,
            inner: 48,
            heads: 4,
            kv_heads: 2,
            head: 16,
            theta: 1e4,
        };
        Model {
            mel: mel::Mel::new(config.mels),
            encoder: encoder::Encoder::load(&source).unwrap(),
            decoder: decoder::Decoder::load(&source).unwrap(),
            tokenizer: tokenizer::Tokenizer::new((0..VOCAB).map(|_| "a"), 5),
            config: source.0,
        }
    }

    /// Encoder frames that no encoder has made.
    fn frames(clip: usize) -> Vec<f32> {
        Random::numbers(&format!("clip {clip}"), (9 + 5 * clip) * 16)
    }

    /// Texts that are more or less like `text`, down to not at all.
    fn likely(text: &[u32]) -> Vec<Vec<u32>> {
        let other = |t: u32| (t + 1) % VOCAB as u32;
        let every = |n: usize, f: &dyn Fn(u32) -> Vec<u32>| -> Vec<u32> {
            let change = |(i, &t)| if i % n == n - 1 { f(t) } else { vec![t] };
            text.iter().enumerate().flat_map(change).collect()
        };
        vec![
            text.to_vec(),
            text[..text.len() / 2].to_vec(),
            [text, &[9; 30]].concat(),
            [text, text].concat(),
            every(5, &|t| vec![other(t)]),
            every(4, &|_| vec![]),
            every(6, &|t| vec![t, t]),
            every(3, &|_| vec![3]),
            every(1, &|t| vec![other(t)]),
            text.iter().rev().copied().collect(),
            vec![3; 20],
        ]
    }

    #[test]
    fn guesses_never_change_a_text() {
        let mut lengths = Vec::new();
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let model = model(format);
            let mut session = Session::new(&model, 1);
            for clip in 0..12 {
                let encoded = frames(clip);
                for most in [usize::MAX, 1, 2, 9] {
                    let mut answer = |guesses| {
                        session.workers[0].steps = [0; 2];
                        let answer = session.answer(encoded.clone(), PROMPT.to_vec(), guesses, most, &NEVER);
                        // What a runaway wrote is counted, but not in the text.
                        let whole = session.pieces[0].not.is_none();
                        (answer.unwrap(), session.workers[0].steps, whole)
                    };
                    let (want, [steps, written], whole) = answer(Guesses::default());
                    let text = &want.0[PROMPT.len()..];
                    assert!(!whole || steps == written && written == text.len());
                    lengths.push(text.len());
                    for (i, likely) in likely(text).into_iter().enumerate() {
                        for ahead in [0, 1, 3, 7, 60] {
                            let (got, [steps, written], _) = answer(Guesses::new([likely.clone()], ahead));
                            let what = format!("{format:?}, clip {clip}, at most {most}, guess {i}, {ahead} ahead");
                            assert_eq!(got, want, "{what}");
                            assert!(!whole || written == text.len(), "{what}");
                            if whole && i == 0 && ahead == 7 {
                                assert_eq!(steps, text.len().div_ceil(8), "{what}");
                            }
                        }
                    }
                }
            }
        }
        // Some texts end by themselves, and some are cut off.
        let longest = 48 - PROMPT.len();
        println!("lengths {lengths:?}");
        assert!(lengths.contains(&longest) && lengths.iter().any(|&n| n > 9 && n < longest));
    }

    #[test]
    fn a_text_that_runs_away_ends_the_same_with_guesses() {
        let mut runaways = 0;
        for format in [Format::F32, Format::Q4] {
            let mut model = model(format);
            model.config.max_tokens = 400;
            let mut session = Session::new(&model, 1);
            for clip in 0..12 {
                let mut answer = |guesses| {
                    let answer = session.answer(frames(clip), PROMPT.to_vec(), guesses, usize::MAX, &NEVER);
                    (answer.unwrap(), session.pieces[0].not)
                };
                let want = answer(Guesses::default());
                runaways += usize::from(want.1.is_some());
                let text = &want.0.0[PROMPT.len()..];
                // A guess that itself never ends.
                let endless = [&text[..text.len() / 2], &[text[text.len() / 2]; 300]].concat();
                for likely in likely(text).into_iter().chain([endless]) {
                    for ahead in [1, 3, 7, 60] {
                        let got = answer(Guesses::new([likely.clone()], ahead));
                        assert_eq!(got, want, "{format:?}, clip {clip}, {ahead} ahead");
                    }
                }
            }
        }
        println!("{runaways} of 24 texts ran away");
        assert!(runaways > 0);
    }

    #[test]
    fn pieces_with_and_without_guesses_go_together() {
        let model = model(Format::Q4);
        let mut session = Session::new(&model, 1);
        let mut alone = |clip| session.answer(frames(clip), PROMPT.to_vec(), Guesses::default(), 40, &NEVER);
        let want: Vec<_> = (0..3).map(|clip| alone(clip).unwrap()).collect();
        for (i, want) in want.iter().enumerate() {
            let encoded = frames(i);
            let piece = Piece::fresh(&mut session.pieces, i, &model);
            piece.frames = encoded.len() / 16;
            let size = model.decoder.space(piece.frames);
            let memory = room(&mut piece.arena, size);
            model.decoder.begin(&encoded, memory, &mut session.workers);
            (piece.memory, piece.tokens, piece.done) = (size, PROMPT.to_vec(), false);
            piece.limit = PROMPT.len() + 40;
            // Good ones, none and bad ones.
            let likely = [want.0[PROMPT.len()..].to_vec(), vec![], vec![11; 30]];
            piece.guesses = Guesses::new([likely[i].clone()], 5);
        }
        assert!(session.write(3, &NEVER));
        for (piece, want) in session.pieces.iter().zip(&want) {
            assert_eq!((&piece.tokens, piece.cache.farthest()), (&want.0, want.1));
        }
    }
}

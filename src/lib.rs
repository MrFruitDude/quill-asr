//! Quill: speech to text with Cohere Transcribe 2 on a plain CPU.
#![deny(unsafe_code)]

pub mod audio;
mod chunk;
pub mod config;
mod decoder;
mod encoder;
#[allow(unsafe_code)]
pub mod kernels;
pub mod live;
mod mel;
mod pack;
mod tokenizer;
pub mod weights;
mod worker;

pub use worker::{PARTS, Part, Profile, Trace, Worker};
use worker::{fresh, room};

use audio::Wav;
use config::Config;
use decoder::{Cache, Sequence, largest};
use encoder::{Input, Past};
use kernels::Format;
use pack::{ModelFile, Recorder};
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

/// The working memory for one clip at a time. Keep it for the next clip.
pub struct Session<'a> {
    model: &'a Model,
    pub workers: Vec<Worker>,
    /// Finished clips: neighbouring frames at least this similar (cosine) share their feed-forward in the encoder.
    pub share: Option<f32>,
    /// Finished clips: how many pieces of a long recording are written at the same time, at least 1. More need more memory, and
    /// less time, because they read the decoder's weights together. The texts are the same.
    pub together: usize,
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
    tokens: Vec<u32>,
    /// Tokens the decoder has seen.
    seen: usize,
    done: bool,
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
                seen: 0,
                done: true,
                limit: 0,
            });
        }
        let piece = &mut pieces[i];
        (piece.seen, piece.done, piece.limit) = (0, true, model.config.max_tokens);
        piece.cache.clear();
        piece
    }
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model, threads: usize) -> Session<'a> {
        Session {
            model,
            workers: (0..threads.max(1)).map(|_| Worker::default()).collect(),
            share: None,
            together: TOGETHER,
            rotary: encoder::Rotary::new(&model.config.encoder),
            pieces: Vec::new(),
            logits: Vec::new(),
        }
    }

    pub fn transcribe(&mut self, wav: &mut Wav, request: &Request) -> Result<Transcript> {
        let prompt = self.model.prompt(request)?;
        let (mut at, mut texts, mut tokens) = (0, Vec::new(), Vec::new());
        while at < wav.len {
            let mut count = 0;
            while at < wav.len && count < self.together.max(1) {
                at += self.listen(count, wav, at, &prompt)?;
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
    /// `most` new ones.
    fn answer(
        &mut self,
        encoded: Vec<f32>,
        tokens: Vec<u32>,
        most: usize,
        stop: &AtomicBool,
    ) -> Option<(Vec<u32>, usize)> {
        let model = self.model;
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        piece.frames = encoded.len() / model.config.encoder.width;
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
            let mut sequences: Vec<Sequence> = pieces
                .iter_mut()
                .filter(|p| !p.done)
                .map(|p| Sequence {
                    tokens: &p.tokens[p.seen..],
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
            let logits = room(&mut self.logits, sequences.len() * vocab);
            self.model.decoder.step(&mut sequences, logits, &mut self.workers[0]);
            for (p, logits) in pieces.iter_mut().filter(|p| !p.done).zip(logits.chunks_exact(vocab)) {
                p.seen = p.tokens.len();
                let next = largest(logits) as u32;
                p.tokens.push(next);
                p.done = next == config.end_token || p.tokens.len() >= p.limit;
            }
        }
    }
}

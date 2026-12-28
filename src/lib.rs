//! Quill: speech to text with Cohere Transcribe 2 on a plain CPU.
#![deny(unsafe_code)]

pub mod audio;
mod chunk;
pub mod config;
mod decoder;
mod encoder;
#[allow(unsafe_code)]
pub mod kernels;
mod mel;
mod pack;
mod tokenizer;
pub mod weights;
mod worker;

use worker::room;
pub use worker::{PARTS, Part, Profile, Trace, Worker};

use audio::Wav;
use config::Config;
use decoder::{Cache, Sequence};
use kernels::Format;
use pack::{ModelFile, Recorder};
use std::ops::Range;
use std::path::Path;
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
}

/// How to write down what is heard.
#[derive(Clone, Default)]
pub struct Request {
    /// Two letters, or `None` to let the model find out.
    pub language: Option<String>,
    /// Leave out hesitations and repetitions.
    pub clean: bool,
}

pub struct Transcript {
    pub text: String,
    /// For every piece of at most 35 s: all tokens, with the prompt and the end.
    pub tokens: Vec<Vec<u32>>,
    pub seconds: f64,
}

/// How many pieces of a long recording are written at the same time.
const TOGETHER: usize = 4;

/// The working memory for one clip at a time. Keep it for the next clip.
pub struct Session<'a> {
    model: &'a Model,
    pub workers: Vec<Worker>,
    rotary: encoder::Rotary,
    /// One for a short clip, up to [`TOGETHER`] for a long one.
    pieces: Vec<Piece>,
    logits: Vec<f32>,
}

/// At most 35 s of sound on its way to text.
struct Piece {
    /// One block for everything whose size follows from the length of the piece. First it holds the encoder's buffers, the
    /// features and the samples. Then only the encoded frames are still needed, and what the decoder keeps of them takes
    /// the rest.
    arena: Vec<f32>,
    /// Where that is.
    memory: Range<usize>,
    cache: Cache,
    tokens: Vec<u32>,
    /// Tokens the decoder has seen.
    seen: usize,
    done: bool,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model, threads: usize) -> Session<'a> {
        Session {
            model,
            workers: (0..threads.max(1)).map(|_| Worker::default()).collect(),
            rotary: encoder::Rotary::new(&model.config.encoder),
            pieces: Vec::new(),
            logits: Vec::new(),
        }
    }

    pub fn transcribe(&mut self, wav: &mut Wav, request: &Request) -> Result<Transcript> {
        let prompt = self.prompt(request)?;
        let (mut at, mut texts, mut tokens) = (0, Vec::new(), Vec::new());
        while at < wav.len {
            let mut count = 0;
            while at < wav.len && count < TOGETHER {
                at += self.listen(count, wav, at, &prompt)?;
                count += 1;
            }
            self.write(count);
            for piece in &mut self.pieces[..count] {
                texts.push(self.model.tokenizer.decode(&piece.tokens));
                tokens.push(std::mem::take(&mut piece.tokens));
            }
        }
        let spaced = request.language.as_deref().map(|l| l != "ja" && l != "zh");
        Ok(Transcript {
            text: tokenizer::join(&texts, spaced),
            tokens,
            seconds: wav.len as f64 / audio::RATE as f64,
        })
    }

    fn prompt(&self, request: &Request) -> Result<Vec<u32>> {
        let mode = if request.clean { "<|clean|>" } else { "<|verbatim|>" };
        let language = format!("<|{}|>", request.language.as_deref().unwrap_or("unklang"));
        [
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            mode,
            &language,
        ]
        .iter()
        .map(|piece| {
            let found = self.model.tokenizer.find(piece);
            found.ok_or_else(|| format!("the model does not know {piece}").into())
        })
        .collect()
    }

    /// Encodes at most 35 s from sample `at` on, as piece `i`. Returns how many samples that were.
    fn listen(&mut self, i: usize, wav: &mut Wav, at: usize, prompt: &[u32]) -> Result<usize> {
        let (model, workers) = (self.model, &mut self.workers);
        let (mels, width) = (model.config.mels, model.config.encoder.width);
        if i == self.pieces.len() {
            self.pieces.push(Piece {
                arena: Vec::new(),
                memory: 0..0,
                cache: Cache::new(&model.config.decoder),
                tokens: Vec::new(),
                seen: 0,
                done: true,
            });
        }
        let piece = &mut self.pieces[i];
        piece.tokens = prompt.to_vec();
        (piece.seen, piece.done) = (0, true);
        piece.cache.cut(0);

        let mut taken = (wav.len - at).min(chunk::LONGEST);
        let longest = mel::frames(taken);
        let t = encoder::frames(longest);
        let work = model.encoder.space(t);
        let size = (work + longest * mels + taken).max(t * width + model.decoder.space(t));
        let arena = room(&mut piece.arena, size);

        workers[0].start();
        let (work, rest) = arena.split_at_mut(work);
        let (features, samples) = rest.split_at_mut(longest * mels);
        let samples = &mut samples[..taken];
        wav.read(at, samples)?;
        if wav.len - at > taken {
            taken = chunk::cut(samples);
        }
        let frames = mel::frames(taken);
        // The deviation of a single frame does not exist.
        if frames < 2 {
            return Ok(taken);
        }
        let features = &mut features[..frames * mels];
        model.mel.run(&mut samples[..taken], features);
        workers[0].lap(Part::Mel);
        if let Some(trace) = &mut workers[0].trace {
            trace.put("mel", mels, 0, features);
        }
        model.encoder.run(features, &mut self.rotary, work, workers);

        let t = encoder::frames(frames);
        let (encoded, memory) = arena.split_at_mut(t * width);
        let size = model.decoder.space(t);
        model.decoder.begin(encoded, &mut memory[..size], workers);
        (piece.memory, piece.done) = (t * width..t * width + size, false);
        Ok(taken)
    }

    /// Writes the texts of the first `count` pieces.
    fn write(&mut self, count: usize) {
        let (config, vocab) = (&self.model.config, self.model.config.vocab);
        let pieces = &mut self.pieces[..count];
        self.workers[0].start();
        loop {
            let mut sequences: Vec<Sequence> = pieces
                .iter_mut()
                .filter(|p| !p.done)
                .map(|p| Sequence {
                    tokens: &p.tokens[p.seen..],
                    memory: &p.arena[p.memory.clone()],
                    cache: &mut p.cache,
                })
                .collect();
            if sequences.is_empty() {
                return;
            }
            let logits = room(&mut self.logits, sequences.len() * vocab);
            self.model.decoder.step(&mut sequences, logits, &mut self.workers[0]);
            for (p, logits) in pieces.iter_mut().filter(|p| !p.done).zip(logits.chunks_exact(vocab)) {
                p.seen = p.tokens.len();
                let next = largest(logits);
                p.tokens.push(next);
                p.done = next == config.end_token || p.tokens.len() == config.max_tokens;
            }
        }
    }
}

/// The place of the largest value, the first one if there are several.
fn largest(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

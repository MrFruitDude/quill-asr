//! A second, much smaller kind of model: an offline Zipformer transducer such as SpeedASR-v1-65M (English, 65 million weights).
//!
//! It shares the files, the kernels and the threads' working space with the Cohere models, and nothing of their networks. It hears a
//! whole recording at once, so it is not for live calls.
mod checkpoint;
mod config;
mod encoder;
mod features;
mod search;
mod subsampling;
mod text;
mod times;

use crate::audio::{RATE, Wav};
use crate::kernels::Format;
use crate::pack::{self, ModelFile, Recorder, Settings};
use crate::team::Team;
use crate::tokenizer::Tokenizer;
use crate::weights::Tensors;
use crate::worker::{Part, Worker, fresh};
use crate::{Heard, Result, Transcript, chunk, finished};
use checkpoint::Checkpoint;
use config::Config;
use std::path::Path;

/// More texts than this are never followed at the same time.
pub const WIDEST: usize = 64;
/// Longer recordings are cut at the quietest place in the last 5 s of every 30 s.
const LONGEST: usize = 30 * RATE;
const EARLIEST: usize = 25 * RATE;
/// Shorter ones get silence at the end, as in the training.
const SHORTEST: usize = RATE;

impl Settings for Config {
    fn read(text: &str) -> Result<Config> {
        Config::parse(text)
    }
}

impl Settings for serde_json::Value {
    fn read(text: &str) -> Result<serde_json::Value> {
        Ok(serde_json::from_str(text)?)
    }
}

/// Whether a file or folder holds a model of this kind.
pub fn is_one(path: &Path) -> bool {
    Checkpoint::is_one(path)
        || pack::is_one(path)
            && ModelFile::<serde_json::Value>::open(path).is_ok_and(|file| Config::is_one(file.settings()))
}

/// The network and its vocabulary. It never changes, so any number of threads can use one.
pub struct Model {
    config: Config,
    features: features::Features,
    encoder: encoder::Encoder,
    transducer: search::Transducer,
    tokenizer: Tokenizer,
}

impl Model {
    /// Opens a file made by [`Model::pack`], and uses it in place. The published folder (then with `format`) and a portable file work
    /// too, but are packed into this process's own memory every time.
    pub fn open(path: &Path, format: Format) -> Result<Model> {
        if pack::is_one(path) {
            let file = ModelFile::<Config>::open(path)?;
            Model::load(&file, file.settings())
        } else {
            let folder = Checkpoint::open(path, format)?;
            Model::load(&folder, folder.config())
        }
    }

    /// Writes one file for this kind of CPU, from a folder or a portable file.
    pub fn pack(from: &Path, format: Format, to: &Path) -> Result<()> {
        fn record(source: &impl Tensors, config: &Config, to: &Path) -> Result<()> {
            let recorder = Recorder::new(source, to)?;
            Model::load(&recorder, config)?;
            recorder.finish()
        }
        if pack::is_one(from) {
            let file = ModelFile::<Config>::open(from)?;
            finished(to, |to| record(&file, file.settings(), to))
        } else {
            let folder = Checkpoint::open(from, format)?;
            finished(to, |to| record(&folder, folder.config(), to))
        }
    }

    fn load(source: &impl Tensors, config: &Config) -> Result<Model> {
        let model = Model {
            features: features::Features::new(config.bands),
            encoder: encoder::Encoder::load(source, config)?,
            transducer: search::Transducer::load(source, config)?,
            tokenizer: source.tokenizer()?,
            config: config.clone(),
        };
        // Otherwise a token could have no text.
        let tokens = model.tokenizer.len();
        if tokens != config.vocab {
            return Err(format!("the file has {tokens} tokens, not {}", config.vocab).into());
        }
        Ok(model)
    }
}

/// The working memory for one clip at a time. Keep it for the next clip.
pub struct Session<'a> {
    model: &'a Model,
    pub workers: Vec<Worker>,
    /// So many texts are followed at the same time. At most [`WIDEST`]. With 1 every frame gives its most likely token: a little
    /// faster, with more mistakes.
    pub beam: usize,
    /// How many layers stay in memory if there is a limit, see [`Session::limit_memory`].
    kept: Option<usize>,
    team: Team,
    samples: Vec<f32>,
    mel: Vec<f32>,
    space: encoder::Space,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model, threads: usize) -> Session<'a> {
        let threads = threads.max(1);
        Session {
            model,
            workers: (0..threads).map(|_| Worker::default()).collect(),
            beam: 4,
            kept: None,
            team: Team::new(threads),
            samples: Vec::new(),
            mel: Vec::new(),
            space: encoder::Space::default(),
        }
    }

    /// From now on works in at most `bytes` of memory, all of it counted: code, buffers, and the pages of the weights file. As many layers stay
    /// as fit. The weights of the others go back to the system after use and come again from its cache or the disk, and buffers are freed as
    /// soon as nobody needs them. The texts are the same. The model has to be a file made by [`Model::pack`].
    pub fn limit_memory(&mut self, bytes: usize) -> Result<()> {
        let longest = encoder::early_frames(features::frames(LONGEST));
        let threads = self.workers.len();
        let fit = self.model.encoder.fit(bytes, longest, threads);
        let fit = fit.ok_or("a limit for the memory needs a file made with --pack")?;
        self.kept = fit.map_err(|least| {
            format!(
                "this model needs at least {} with {threads} {}",
                least.div_ceil(1 << 20),
                if threads == 1 { "thread" } else { "threads" }
            )
        })?;
        Ok(())
    }

    pub fn transcribe(&mut self, wav: &mut Wav) -> Result<Transcript> {
        let (mut at, mut words, mut tokens) = (0, Vec::new(), Vec::new());
        let seconds = |samples: usize| samples as f64 / RATE as f64;
        let most = wav.len.clamp(SHORTEST, LONGEST);
        self.space.longest = encoder::early_frames(features::frames(most));
        while at < wav.len {
            let mut taken = (wav.len - at).min(LONGEST);
            let size = taken.max(SHORTEST);
            let samples = fresh(&mut self.samples, size);
            wav.read(at, &mut samples[..taken])?;
            samples[taken..].fill(0.);
            if wav.len - at > taken {
                taken = EARLIEST + chunk::quietest(&samples[EARLIEST..]);
            }
            let quiet = times::quiet(&samples[..taken]);
            let written = self.piece(taken.max(SHORTEST));
            let new = text::write(written.iter().map(|t| t.0), &self.model.tokenizer);
            words.extend(times::place(new, &written, &quiet, seconds(at), seconds(taken)));
            tokens.push(written.iter().map(|t| t.0).collect());
            at += taken;
        }
        let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        Ok(Transcript {
            text: text.clone(),
            tokens,
            seconds: seconds(wav.len),
            alarms: Default::default(),
            heard: Some(Heard {
                text,
                words,
                ..Default::default()
            }),
        })
    }

    /// The tokens of the first `count` samples.
    fn piece(&mut self, count: usize) -> Vec<search::Token> {
        let (model, bands) = (self.model, self.model.config.bands);
        let (samples, workers) = (&self.samples[..count], &mut self.workers);
        let t = features::frames(count);
        let mel = fresh(&mut self.mel, t * bands);
        encoder::share(&mut self.team, workers, t, [(&mut *mel, bands)], |w, range, [mel]| {
            model.features.run(samples, range.clone(), mel);
            w.lap(Part::Mel);
            if let Some(trace) = &mut w.trace {
                trace.put("mel", bands, range.start, mel);
            }
        });
        if self.kept.is_some() {
            self.samples = Vec::new();
        }
        let (mel, space) = (&mut self.mel, &mut self.space);
        let frames = model.encoder.run(mel, t, self.kept, space, &mut self.team, workers);
        let tokens = model
            .transducer
            .run(frames, self.beam.min(WIDEST), &mut self.team, workers);
        if self.kept.is_some() {
            space.free();
            workers.iter_mut().for_each(|w| w.space = Vec::new());
            model.transducer.release();
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Bytes, Packed};

    /// Random weights that are always the same.
    struct Random(Config, Format);

    fn numbers(name: &str, count: usize, most: f32) -> Vec<f32> {
        let seed = |s: u32, b: u8| s.wrapping_mul(31).wrapping_add(b.into());
        let mut seed = name.bytes().fold(7, seed);
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 16) as f32 / 32768. - 1.) * most
        };
        (0..count).map(|_| next()).collect()
    }

    impl Tensors for Random {
        fn config_json(&self) -> String {
            config::tests::tiny()
        }

        fn tokenizer(&self) -> Result<Tokenizer> {
            let pieces = [
                "<blk>",
                "<sos/eos>",
                "<.>",
                "<,>",
                "<?>",
                "<cap>",
                "<upp>",
                "<unk>",
                "\u{2581}",
            ];
            Ok(Tokenizer::new(pieces.into_iter().chain(["\u{2581}so", "s"]), 2))
        }

        fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
            let w = numbers(name, rows * cols, 2. / (cols as f32).sqrt());
            Ok(Packed::from_f32(&w, rows, cols, self.1))
        }

        fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
            // Scales have to be positive, and the parts of a mean add up to about one.
            let values = numbers(name, len, 0.3);
            let one = name.ends_with("scale") || name.ends_with("bypass") || name.ends_with("middle");
            let shift = if one || name.ends_with("join") { 0.6 } else { 0. };
            let mean = name.ends_with("down").then_some(1. / len as f32);
            Ok(Bytes::from_f32(
                values.iter().map(|v| mean.unwrap_or(v + shift)).collect(),
            ))
        }
    }

    fn model(format: Format) -> Model {
        let source = Random(Config::parse(&config::tests::tiny()).unwrap(), format);
        Model::load(&source, &source.0).unwrap()
    }

    fn sound(count: usize) -> Vec<f32> {
        numbers("sound", count, 0.4)
    }

    /// Finished frames and tokens.
    fn run(session: &mut Session, sound: &[f32]) -> (Vec<f32>, Vec<search::Token>) {
        fresh(&mut session.samples, sound.len())[..sound.len()].copy_from_slice(sound);
        let tokens = session.piece(sound.len());
        let bands = session.model.config.bands;
        let (model, count) = (session.model, features::frames(sound.len()));
        let mut mel = vec![0.; count * bands];
        model.features.run(sound, 0..count, &mut mel);
        let frames = model.encoder.run(
            &mut mel,
            count,
            session.kept,
            &mut session.space,
            &mut session.team,
            &mut session.workers,
        );
        (frames.to_vec(), tokens)
    }

    #[test]
    fn threads_and_clips_before_change_nothing() {
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let model = model(format);
            let mut one = Session::new(&model, 1);
            let mut sessions = [2, 3, 7].map(|threads| Session::new(&model, threads));
            // Longer and shorter than the one before, and with every remainder of the slower stacks.
            for count in [16_000, 41_000, 16_320, 16_640, 30_960, 17_280, 17_600] {
                let sound = sound(count);
                let want = run(&mut one, &sound);
                assert_eq!(want.0.len(), encoder::frames(features::frames(count)) * 32);
                assert!(want.0.iter().all(|x| x.is_finite()));
                assert!(
                    run(&mut Session::new(&model, 1), &sound) == want,
                    "{format:?}, {count}, fresh"
                );
                for session in &mut sessions {
                    let same = run(session, &sound) == want;
                    assert!(same, "{format:?}, {count}, {} threads", session.workers.len());
                }
            }
        }
    }

    #[test]
    fn the_search_finds_what_a_simple_one_finds() {
        for format in [Format::F32, Format::Q4] {
            search::tests::check(&model(format).transducer, &|name, count| numbers(name, count, 1.5));
        }
    }

    #[test]
    fn a_packed_file_gives_the_same() {
        let name = |what: &str| std::env::temp_dir().join(format!("quill-test-{}-{what}", std::process::id()));
        let path = name("small");
        let sound = sound(30_000);
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let source = Random(Config::parse(&config::tests::tiny()).unwrap(), format);
            let recorder = Recorder::new(&source, &path).unwrap();
            Model::load(&recorder, &source.0).unwrap();
            recorder.finish().unwrap();
            assert!(is_one(&path) && !is_one(&name("nothing")));
            let packed = Model::open(&path, format).unwrap();
            std::fs::remove_file(&path).unwrap();
            let want = run(&mut Session::new(&model(format), 1), &sound);
            assert!(run(&mut Session::new(&packed, 1), &sound) == want, "{format:?}");
            // Whatever is given back comes again, also for the next clip and with several threads.
            assert!(Session::new(&model(format), 1).limit_memory(usize::MAX).is_err());
            for threads in [1, 3] {
                let mut limited = Session::new(&packed, threads);
                assert!(limited.limit_memory(1 << 20).is_err());
                // The least it names is enough, and one byte less is not.
                let fit = |bytes| packed.encoder.fit(bytes, 1500, threads).unwrap();
                let least = fit(1 << 20).unwrap_err();
                assert!(fit(least).is_ok() && fit(least - 1).is_err());
                assert_eq!(fit(usize::MAX), Ok(None));
                // This model is far smaller than what every process takes, so its limits are tried directly.
                for kept in [Some(0), Some(1), Some(3), Some(4), None] {
                    limited.kept = kept;
                    for _ in 0..2 {
                        assert!(
                            run(&mut limited, &sound) == want,
                            "{format:?}, {threads} threads, {kept:?} layers stay"
                        );
                    }
                }
            }
        }
    }
}

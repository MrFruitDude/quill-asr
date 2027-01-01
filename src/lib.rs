//! Quill: speech to text with Cohere Transcribe 2 on a plain CPU.
#![deny(unsafe_code)]

pub mod audio;
mod chunk;
pub mod config;
mod decoder;
pub mod delivery;
mod encoder;
mod guess;
#[allow(unsafe_code)]
pub mod kernels;
pub mod live;
mod mel;
mod pack;
mod runaway;
mod shelf;
mod shrink;
pub mod small;
pub mod sounds;
#[allow(unsafe_code)]
mod team;
mod tokenizer;
pub mod weights;
mod worker;

pub use worker::{PARTS, Part, Profile, Trace, Worker};
use worker::{fresh, room};

use audio::Wav;
use config::Config;
use decoder::{Cache, Sequence, largest};
use delivery::{Phrase, Signal};
use encoder::{Input, Past};
use guess::Guesses;
use kernels::{Disk, Format};
use pack::{ModelFile, Recorder};
use runaway::{Runaway, Watch};
use shelf::Shelf;
use sounds::{FRAME, Sound};
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizer::Tokenizer;
use weights::{Checkpoint, Source};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The network and its vocabulary. It never changes, so any number of threads can use one.
pub struct Model {
    config: Config,
    mel: mel::Mel,
    encoder: encoder::Encoder,
    decoder: decoder::Decoder,
    tokenizer: tokenizer::Tokenizer,
    /// The file, if its weights are used in place.
    file: Option<File>,
}

/// A file in use must not change, so the new one is written beside it and then takes its name. A failure leaves nothing behind.
fn finished(to: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let unfinished = to.with_extension("unfinished");
    let done = write(&unfinished).and_then(|()| Ok(std::fs::rename(&unfinished, to)?));
    if done.is_err() {
        let _ = std::fs::remove_file(&unfinished);
    }
    done
}

impl Model {
    /// Opens a file made by [`Model::pack`], and uses it in place. The folder of the published checkpoint (then with
    /// `format`) and a portable file work too, but are packed into this process's own memory every time.
    pub fn open(path: &Path, format: Format) -> Result<Model> {
        if pack::is_one(path) {
            let file = ModelFile::<Config>::open(path)?;
            let mut model = Model::load(&file)?;
            model.file = file.into_file();
            Ok(model)
        } else {
            Model::load(&Checkpoint::open(path, format)?)
        }
    }

    /// Writes one file for this kind of CPU, from a folder or a portable file.
    pub fn pack(from: &Path, format: Format, to: &Path) -> Result<()> {
        fn record(source: &impl Source, to: &Path) -> Result<()> {
            let recorder = Recorder::new(source, to)?;
            Model::load(&recorder)?;
            recorder.finish()
        }
        if pack::is_one(from) {
            let from = ModelFile::<Config>::open(from)?;
            finished(to, |to| record(&from, to))
        } else {
            let from = Checkpoint::open(from, format)?;
            finished(to, |to| record(&from, to))
        }
    }

    /// Writes a portable file as small as it goes, for keeping and for sending. [`Model::open`] and [`Model::pack`] take it as well, and
    /// [`Model::restore`] gives back the same file, byte for byte; this is checked before the small one gets its name. `say` hears
    /// what every part of it took: name, bytes before and after.
    pub fn shrink(from: &Path, to: &Path, say: impl FnMut(&str, usize, usize)) -> Result<()> {
        let plain = kernels::Bytes::map(&std::fs::File::open(from)?)?;
        let small = shrink::shrink(plain.as_slice(), say)?;
        let mut again = std::io::Cursor::new(Vec::with_capacity(plain.len()));
        shrink::Shrunk::open(kernels::Bytes::from_slice(&small))?.restore(&mut again)?;
        if again.into_inner() != plain.as_slice() {
            return Err("this file cannot be made smaller: something in it is not described by its header".into());
        }
        finished(to, |to| Ok(std::fs::write(to, small)?))
    }

    /// Writes the portable file that a small one was made from.
    pub fn restore(from: &Path, to: &Path) -> Result<()> {
        let small = shrink::Shrunk::open(kernels::Bytes::map(&std::fs::File::open(from)?)?)?;
        finished(to, |to| small.restore(&mut std::fs::File::create(to)?))
    }

    fn load(source: &impl Source) -> Result<Model> {
        let config = source.config().clone();
        Ok(Model {
            mel: mel::Mel::new(config.mels),
            encoder: encoder::Encoder::load(source)?,
            decoder: decoder::Decoder::load(source)?,
            tokenizer: source.tokenizer()?,
            file: None,
            config,
        })
    }

    /// Whether a network for sounds was made for this encoder.
    pub fn fits(&self, reader: &sounds::Reader) -> bool {
        let size = &self.config.encoder;
        reader.inputs() == size.width && reader.layers.iter().all(|l| (1..=size.layers).contains(l))
    }

    /// Whether a live call has the layers it reads in time: those of the lower half.
    pub fn fits_live(&self, reader: &sounds::Reader) -> bool {
        self.fits(reader) && reader.layers.iter().all(|&l| l <= self.encoder.lower())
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
    /// The text with tags, and what was heard when. Only if [`Session::sounds`] or [`Session::delivery`] is set. The small model always
    /// gives the words, and nothing else.
    pub heard: Option<Heard>,
}

/// What a recording holds besides its words.
#[derive(Default)]
pub struct Heard {
    /// The same text, with a tag such as `[laughs]` where a sound was.
    pub text: String,
    pub words: Vec<Word>,
    pub sounds: Vec<Sound>,
    pub phrases: Vec<Phrase>,
}

/// A word and when it was heard, in seconds, to about a tenth. In Chinese and Japanese it is a token.
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// For work that nobody will stop.
static NEVER: AtomicBool = AtomicBool::new(false);

/// How many pieces of a long recording are written at the same time. More need more memory, and less time, because they read the
/// decoder's weights together. The texts are the same with any number.
const TOGETHER: usize = 4;
/// What a process takes besides weights, sound and text: its code, small buffers and what the system keeps about it.
const OWN: usize = 4 << 20;
/// What has to be left over before a third layer of the encoder is read ahead.
const SPARE: usize = 3 << 20;
/// More pages than this from the disk in one step are a sign that too much was to stay.
const SOME_READS: u64 = 8;
/// So many bytes fewer stay then.
const LESS: usize = 2 << 20;
/// For 35 s of speech this many tokens are enough, nearly always.
const USUAL: usize = 128;
/// Tokens that are guessed and checked in one step, so that it has 8 rows. More rows are hardly cheaper, and a mistake wastes more.
const GUESSES: usize = 7;
/// Tokens in a long word, and in a long phrase.
const WORD: usize = 8;
const ROUND: usize = 16;

/// Takes what [`Session::states`] finds: the start of a piece in seconds, the layer, and its rows.
pub type Rows<'a> = dyn FnMut(f64, usize, &[f32]) -> Result<()> + 'a;

/// The working memory for one clip at a time. Keep it for the next clip.
pub struct Session<'a> {
    model: &'a Model,
    pub workers: Vec<Worker>,
    /// Finished clips: neighbouring frames at least this similar (cosine) share their feed-forward in the encoder.
    pub share: Option<f32>,
    /// Where something close to the text is known, at most this many tokens of it are checked in one step. 0 for one token after
    /// the other. The texts are the same with any number.
    pub guesses: usize,
    /// Finished clips: a second network that hears laughs and other sounds. The texts are the same with and without it.
    pub sounds: Option<&'a sounds::Reader>,
    /// Finished clips: also measure how everything was said. The texts are the same with and without it.
    pub delivery: bool,
    signal: Signal,
    rotary: encoder::Rotary,
    /// One for a short clip, up to [`TOGETHER`] for a long one.
    pieces: Vec<Piece>,
    logits: Vec<f32>,
    limit: Option<Limit>,
}

/// For work in little memory.
struct Limit {
    bytes: usize,
    shelf: Shelf,
    /// Bytes that turned out to be missing: the system had taken away weights that were to stay.
    missing: usize,
    /// None of that was found out during this text.
    calm: bool,
    /// See [`shelf::page_reads`], and whether the next step may read, because the weights that stay have to come in first.
    reads: u64,
    loading: bool,
    /// What sound and text took when the shelf was last planned.
    used: Option<usize>,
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
    sounds: Vec<Sound>,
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
                sounds: Vec::new(),
            });
        }
        let piece = &mut pieces[i];
        piece.sounds.clear();
        (piece.seen, piece.done, piece.limit) = (0, true, model.config.max_tokens);
        (piece.guesses, piece.guessed, piece.not) = (Guesses::default(), 0, None);
        piece.watch.clear(false);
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
    fn check(&mut self, scores: &[f32], vocab: usize, tokenizer: &Tokenizer, end: u32) -> usize {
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
            if let Some(runaway) = self.watch.see(&self.tokens[..=known + i], place, self.frames) {
                self.turn_back(runaway, tokenizer, end);
                return i + 1;
            }
        }
        self.guesses.learn(self.guessed, right);
        self.guesses.see(&self.tokens[known..]);
        (self.seen, self.guessed) = (known + right, 0);
        right + 1
    }

    /// Out of a runaway: one round stays, and the text goes on with the next best token after it. If it runs away again, or if there
    /// are no rounds, the sound can not be understood, and the text ends where the first runaway began.
    fn turn_back(&mut self, runaway: Runaway, tokenizer: &Tokenizer, end: u32) {
        let lost = self.not.is_some() || matches!(runaway, Runaway::Lost(_));
        let (stay, _) = *self.not.get_or_insert_with(|| {
            let stay = between_words(&self.tokens, self.watch.first(), runaway, tokenizer);
            (stay, self.tokens[stay])
        });
        self.tokens.truncate(stay);
        if lost {
            self.tokens.push(end);
        }
        // The last token that stays is read again, for what may follow it.
        (self.seen, self.guessed, self.guesses, self.done) = (stay - 1, 0, Guesses::default(), lost);
        self.cache.turn_back(stay - 1);
        self.watch.clear(true);
    }
}

/// Words are said one after the other, but for a few tokens, often the first of a text, the decoder looks somewhere else, such as at the
/// end of the sound. The longest row of starts that never falls stays. Every other word gets the start of the next one that stays, or
/// of the last one.
fn mend(starts: &mut [f64]) {
    // For every length of a row the place of its last word, which is as early as possible, and for every word the one before it.
    let (mut ends, mut before) = (Vec::<usize>::new(), vec![None; starts.len()]);
    for i in 0..starts.len() {
        let length = ends.partition_point(|&e| starts[e] <= starts[i]);
        before[i] = length.checked_sub(1).map(|l| ends[l]);
        match ends.get_mut(length) {
            Some(end) => *end = i,
            None => ends.push(i),
        }
    }
    let Some(&last) = ends.last() else { return };
    let (mut stays, mut next) = (Some(last), starts[last]);
    for i in (0..starts.len()).rev() {
        if stays == Some(i) {
            (stays, next) = (before[i], starts[i]);
        }
        starts[i] = next;
    }
}

/// How many tokens stay after a runaway, so that the text ends neither in the middle of a word nor, if possible, of a phrase. The
/// tokens before `first` stay in any case.
fn between_words(tokens: &[u32], first: usize, runaway: Runaway, tokenizer: &Tokenizer) -> usize {
    let after_sign = |&at: &usize| tokenizer.ends_phrase(tokens[at - 1]);
    let between = |at: &usize| tokenizer.starts_word(tokens[*at]) || after_sign(at);
    match runaway {
        // The last new token often is the first word of the second round, only without its capital. So a comma right before it counts.
        Runaway::Round(at) => {
            let end = (at + ROUND).min(tokens.len());
            let sign = ((at - 1).max(first + 1)..end).find(after_sign);
            sign.or_else(|| (at..end).find(between)).unwrap_or(at)
        }
        Runaway::Lost(at) => {
            let near = at.saturating_sub(WORD).max(first).max(1)..=at;
            near.rev().find(between).unwrap_or(at)
        }
    }
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model, threads: usize) -> Session<'a> {
        Session {
            model,
            workers: (0..threads.max(1)).map(|_| Worker::default()).collect(),
            share: None,
            guesses: GUESSES,
            sounds: None,
            delivery: false,
            signal: Signal::default(),
            rotary: encoder::Rotary::new(&model.config.encoder),
            pieces: Vec::new(),
            logits: Vec::new(),
            limit: None,
        }
    }

    /// From now on works in about `bytes` of memory, counted as a system with a hard limit counts: with the pages of the weights
    /// file that this process brings into memory. The texts are the same.
    ///
    /// Encoder layers are then read from the disk for every piece of sound, one ahead of the arithmetic, and forgotten again. If the
    /// decoder does not fit either, a part of it is read again for every token, so the time depends on the disk. The model has to be
    /// a file made by [`Model::pack`]. It is read even if another process holds it in the system's cache.
    ///
    /// For finished clips. What a live [`live::Call`] keeps is not counted, and it would read all weights again every two seconds.
    ///
    /// With less than [`Session::least_memory`] it takes what it needs.
    pub fn limit_memory(&mut self, bytes: usize) -> Result<()> {
        let file = self.model.file.as_ref();
        let file = file.ok_or("a limit for the memory needs a file made with --pack")?;
        self.limit = Some(Limit {
            bytes,
            shelf: Shelf::new(Arc::new(Disk::new(file)?)),
            missing: 0,
            calm: true,
            reads: 0,
            loading: true,
            used: None,
        });
        Ok(())
    }

    /// The least that makes sense for [`Session::limit_memory`], for 35 s of sound: two layers of the encoder with all that its
    /// threads work in, or later the part of the decoder that always stays. Nothing if the model is not a mapped file.
    pub fn least_memory(&self) -> Option<usize> {
        self.model.file.as_ref()?;
        let (encoder, decoder) = (&self.model.encoder, &self.model.decoder);
        let count = mel::frames(chunk::LONGEST);
        let t = encoder::frames(count);
        // Several threads are counted as 16, because more than one was only tried with room for all.
        let threads = if self.workers.len() > 1 {
            self.workers.len().max(16)
        } else {
            1
        };
        let hearing = 2 * encoder.layer() + 4 * encoder.space(t, count) + encoder.working(threads, t);
        let writing = decoder.attention() + 4 * decoder.space(t) + Cache::bytes(96, &decoder.size) + shelf::READING;
        // Smaller limits than this were never tried.
        Some((OWN + hearing.max(writing)).max(32 << 20))
    }

    /// How many pieces of a long recording can be written at the same time, with the whole decoder in memory if possible.
    fn together(&self) -> usize {
        let Some(limit) = &self.limit else { return TOGETHER };
        let (decoder, longest) = (&self.model.decoder, encoder::frames(mel::frames(chunk::LONGEST)));
        let piece = 4 * decoder.space(longest) + Cache::bytes(USUAL, &decoder.size);
        let left = limit.bytes.saturating_sub(OWN + decoder.weights());
        (left / piece).clamp(1, TOGETHER)
    }

    /// Before the encoder writes piece `i`, `t` frames, into `space` values: gives back what this piece and those after it took for the last
    /// text, and decides whether there is room to read ahead.
    fn clear_room(&mut self, i: usize, t: usize, space: usize) {
        let Some(limit) = &mut self.limit else { return };
        for piece in self.pieces.iter_mut().skip(i) {
            (piece.arena, piece.cache) = (Vec::new(), Cache::new(&self.model.config.decoder));
        }
        self.logits = Vec::new();
        let others = self.pieces.iter().map(|p| 4 * p.arena.len() + p.cache.memory());
        let used = OWN + self.model.encoder.working(self.workers.len(), t) + 4 * space + others.sum::<usize>();
        // The third one only saves waiting for the disk, so it has to fit well.
        let three = used + 3 * self.model.encoder.layer() + SPARE <= limit.bytes;
        limit.shelf.layers = if three { 3 } else { 2 };
    }

    /// Leaves as much of the decoder on the disk as sound and text do not leave room for.
    fn make_room(&mut self) {
        let Some(limit) = &mut self.limit else { return };
        let pieces = self.pieces.iter().map(|p| 4 * p.arena.len() + p.cache.memory());
        let used = pieces.sum::<usize>() + 4 * self.logits.len();
        if limit.used != Some(used) {
            let room = limit.bytes.saturating_sub(OWN + limit.missing + used);
            self.model.decoder.fit(room, &mut limit.shelf);
            (limit.used, limit.loading) = (Some(used), true);
        }
    }

    /// After a step of the decoder. Weights that stay are read once. If pages come from the disk again after that, the system needs
    /// more memory than was thought, and one page pushes out the next in every step. Then a little less stays, at least for this
    /// text and the next.
    fn learn_room(&mut self) {
        let Some(limit) = &mut self.limit else { return };
        let reads = shelf::page_reads();
        let again = !limit.loading && reads > limit.reads + SOME_READS;
        (limit.reads, limit.loading) = (reads, false);
        if again && limit.missing < self.model.decoder.weights() {
            limit.missing += LESS;
            (limit.used, limit.calm) = (None, false);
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
        let (mut starts, mut tagged, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        let mut heard = (self.sounds.is_some() || self.delivery).then(Heard::default);
        self.signal = Signal::default();
        while at < wav.len {
            let mut count = 0;
            starts.clear();
            while at < wav.len && count < self.together() {
                starts.push(at as f64 / audio::RATE as f64);
                at += self.listen(count, wav, at, &prompt)?;
                let likely = likely.get(tokens.len() + count).cloned();
                self.pieces[count].guesses = Guesses::new(likely, self.guesses);
                count += 1;
            }
            self.write(count, &NEVER);
            for (piece, start) in self.pieces[..count].iter_mut().zip(&starts) {
                texts.push(self.model.tokenizer.decode(&piece.tokens));
                if let (Some(heard), Some(text)) = (&mut heard, texts.last()) {
                    let written = &piece.tokens[prompt.len().min(piece.tokens.len())..];
                    let words = self.model.tokenizer.words(text, written, request.spaced());
                    let end = start + piece.frames as f64 * FRAME;
                    let time = |token: usize| {
                        let frame = piece.cache.frames().get(token);
                        // The decoder looks a frame into the word.
                        frame.map_or(end, |&f| start + f64::from(f.saturating_sub(1)) * FRAME)
                    };
                    let mut begin: Vec<f64> = words.iter().map(|w| time(w.1)).collect();
                    mend(&mut begin);
                    tagged.push(words.iter().zip(&begin).map(|(w, &s)| (w.0, s)).collect::<Vec<_>>());
                    heard.words.extend((0..words.len()).map(|i| {
                        let (at, first) = words[i];
                        let (next, after) = words.get(i + 1).copied().unwrap_or((text.len(), written.len()));
                        // The last token of a word is heard near its end.
                        let last = time((after.max(first + 1) - 1).min(written.len().saturating_sub(1)));
                        let (start, following) = (begin[i], begin.get(i + 1).copied().unwrap_or(end));
                        Word {
                            text: text[at..next].trim().to_owned(),
                            start,
                            end: last.min(following).max(start) + FRAME,
                        }
                    }));
                    ends.push((heard.sounds.len(), end));
                    heard.sounds.append(&mut piece.sounds);
                }
                tokens.push(std::mem::take(&mut piece.tokens));
            }
        }
        if let Some(heard) = &mut heard {
            if self.delivery {
                let english = request.language.as_deref() == Some("en");
                heard.phrases = delivery::phrases(&mut heard.words, &self.signal, english);
            }
            let mut last = 0.;
            let tagged: Vec<String> = (0..texts.len())
                .map(|i| {
                    let (first, end) = ends[i];
                    let next = ends.get(i + 1).map_or(heard.sounds.len(), |e| e.0);
                    let mut tags: Vec<(f64, &str)> = heard.sounds[first..next]
                        .iter()
                        .map(|s| (s.start, s.tag.as_str()))
                        .collect();
                    let range = std::mem::replace(&mut last, end)..end;
                    for phrase in heard.phrases.iter().filter(|p| range.contains(&p.start)) {
                        tags.extend(phrase.manner.iter().map(|m| (phrase.start, *m)));
                    }
                    tags.sort_by(|a, b| a.0.total_cmp(&b.0));
                    sounds::with_tags(&texts[i], &tagged[i], &tags)
                })
                .collect();
            heard.text = request.join(&tagged);
        }
        Ok(Transcript {
            heard,
            text: request.join(&texts),
            tokens,
            seconds: wav.len as f64 / audio::RATE as f64,
            alarms: live::Alarms::default(),
        })
    }

    /// Values in one row of the encoder.
    pub fn width(&self) -> usize {
        self.model.config.encoder.width
    }

    /// What the encoder has after some layers (in rising order, from 1 on), for every piece of a recording: its start in seconds, the
    /// layer, and one row for every frame. Nothing after the last of these layers is computed. The rows are what the next layer gets.
    /// Only those of the model's very last layer have been through the encoder's final norm. This is what a network for sounds is
    /// trained on.
    pub fn states(&mut self, wav: &mut Wav, layers: &[usize], out: &mut Rows<'_>) -> Result<()> {
        let model = self.model;
        let (mels, width) = (model.config.mels, model.config.encoder.width);
        let known = |l: &usize| (1..=model.encoder.size.layers).contains(l);
        if layers.is_empty() || !layers.is_sorted_by(|a, b| a < b) || !layers.iter().all(known) {
            return Err("the layers are not in order, or not in this model".into());
        }
        let mut at = 0;
        while at < wav.len {
            let mut taken = (wav.len - at).min(chunk::LONGEST);
            let longest = mel::frames(taken);
            let size = model.encoder.space(encoder::frames(longest), longest).max(taken);
            let arena = fresh(&mut Piece::fresh(&mut self.pieces, 0, model).arena, size);
            wav.read(at, &mut arena[..taken])?;
            if wav.len - at > taken {
                taken = chunk::cut(&arena[..taken]);
            }
            let frames = mel::frames(taken);
            if frames >= 2 {
                let t = encoder::frames(frames);
                let (samples, features) = arena.split_at_mut(model.encoder.features(t));
                model.mel.run(&mut samples[..taken], &mut features[..frames * mels]);
                let (mut input, mut below) = (Input::Mel(frames), 0);
                for &layer in layers {
                    let (rotary, workers) = (&mut self.rotary, &mut self.workers);
                    model
                        .encoder
                        .run(input, below..layer, None, None, rotary, arena, workers, None, &NEVER);
                    (input, below) = (Input::Ready(t), layer);
                    out(at as f64 / audio::RATE as f64, layer, &arena[..t * width])?;
                }
            }
            at += taken;
        }
        Ok(())
    }

    /// Encodes at most 35 s from sample `at` on, as piece `i`. Returns how many samples that were.
    fn listen(&mut self, i: usize, wav: &mut Wav, at: usize, prompt: &[u32]) -> Result<usize> {
        let model = self.model;
        let (mels, width) = (model.config.mels, model.config.encoder.width);
        let mut taken = (wav.len - at).min(chunk::LONGEST);
        let longest = mel::frames(taken);
        let t = encoder::frames(longest);
        let mut size = model.encoder.space(t, longest).max(taken);
        self.clear_room(i, t, size);
        // One block for both, unless every page counts.
        if self.limit.is_none() {
            size = size.max(model.decoder.space(t));
        }
        let workers = &mut self.workers;
        let piece = Piece::fresh(&mut self.pieces, i, model);
        piece.tokens = prompt.to_vec();
        let arena = fresh(&mut piece.arena, size);

        workers[0].start();
        wav.read(at, &mut arena[..taken])?;
        if wav.len - at > taken {
            taken = chunk::cut(&arena[..taken]);
        }
        let frames = mel::frames(taken);
        // The deviation of a single frame does not exist.
        if frames < 2 {
            piece.frames = 0;
            return Ok(taken);
        }
        // The samples lie where the first layer will write its results. Nobody needs them by then.
        let t = encoder::frames(frames);
        if self.delivery {
            self.signal.add(&arena[..taken]);
        }
        let (samples, features) = arena.split_at_mut(model.encoder.features(t));
        let features = &mut features[..frames * mels];
        model.mel.run(&mut samples[..taken], features);
        workers[0].lap(Part::Mel);
        if let Some(trace) = &mut workers[0].trace {
            trace.put("mel", mels, 0, features);
        }
        let (mut input, mut layers) = (Input::Mel(frames), 0..model.encoder.size.layers);
        let rotary = &mut self.rotary;
        let seconds = at as f64 / audio::RATE as f64;
        // The sounds are read between layers. The encoder goes on from the same rows, as in a live call.
        let mut sum = Vec::new();
        for (i, &layer) in self.sounds.iter().flat_map(|r| r.layers.iter().enumerate()) {
            let below = layers.start..layer;
            let shelf = self.limit.as_mut().map(|l| &mut l.shelf);
            model
                .encoder
                .run(input, below, self.share, None, rotary, arena, workers, shelf, &NEVER);
            (input, layers) = (Input::Ready(t), layer..layers.end);
            if let Some(reader) = self.sounds {
                workers[0].start();
                reader.take(i, &arena[..t * width], &mut sum, &mut workers[0].scratch);
                workers[0].lap(Part::Sounds);
            }
        }
        if !layers.is_empty() {
            let shelf = self.limit.as_mut().map(|l| &mut l.shelf);
            model
                .encoder
                .run(input, layers, self.share, None, rotary, arena, workers, shelf, &NEVER);
        }
        if let Some(reader) = self.sounds {
            workers[0].start();
            piece.sounds = reader.hear(sum, seconds, &mut workers[0].scratch);
            workers[0].lap(Part::Sounds);
        }

        // A copy for a moment is a tenth of the decoder's memory. Without it every piece would keep its frames to the end.
        let encoded = arena[..t * width].to_vec();
        // The encoder needed three to four times as much working space as the decoder does. A live call goes back and forth between
        // the two all the time, so there it stays.
        workers.iter_mut().for_each(|w| w.space = Vec::new());
        if self.limit.is_some() {
            piece.arena = Vec::new();
        }
        let size = model.decoder.space(t);
        model.decoder.begin(&encoded, fresh(&mut piece.arena, size), workers);
        // The text is written by one thread. What the others worked in is of no use to it.
        if self.limit.is_some() {
            for w in workers.iter_mut().skip(1) {
                (w.space, w.scratch) = (Vec::new(), Default::default());
            }
        }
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
        let model = self.model;
        let skip = past.as_ref().map_or(0, |(p, _)| p.frames() - p.first());
        let new = encoder::frames(count) - skip;
        self.clear_room(0, new, model.encoder.space(new, count));
        let workers = &mut self.workers;
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        let arena = fresh(&mut piece.arena, model.encoder.space(new, count));
        workers[0].start();
        fill(&mut arena[model.encoder.features(new)..][..count * model.config.mels]);
        workers[0].lap(Part::Mel);
        let (input, rotary) = (Input::Mel(count), &mut self.rotary);
        let shelf = self.limit.as_mut().map(|l| &mut l.shelf);
        let whole = model
            .encoder
            .run(input, layers, None, past, rotary, arena, workers, shelf, stop);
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
        let t = x.len() / model.config.encoder.width;
        self.clear_room(0, t, model.encoder.space(t, 0));
        let piece = Piece::fresh(&mut self.pieces, 0, model);
        let arena = fresh(&mut piece.arena, model.encoder.space(t, 0));
        arena[..x.len()].copy_from_slice(x);
        let (rotary, workers) = (&mut self.rotary, &mut self.workers);
        let shelf = self.limit.as_mut().map(|l| &mut l.shelf);
        let whole = model
            .encoder
            .run(Input::Ready(t), layers, None, past, rotary, arena, workers, shelf, stop);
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
        self.workers[0].start();
        // The encoder has planned something else since the last text.
        if let Some(limit) = &mut self.limit {
            // Perhaps somebody else needed the memory for a while. After a text without trouble a little more stays again.
            if limit.calm {
                limit.missing = limit.missing.saturating_sub(LESS);
            }
            (limit.used, limit.calm) = (None, true);
        }
        let mut first = true;
        loop {
            if !std::mem::take(&mut first) {
                self.learn_room();
            }
            self.make_room();
            let pieces = &mut self.pieces[..count];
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
            let shelf = self.limit.as_mut().map(|l| &mut l.shelf);
            self.model
                .decoder
                .step(&mut sequences, logits, &mut self.workers[0], shelf);
            self.workers[0].steps[0] += 1;
            for p in pieces.iter_mut().filter(|p| !p.done) {
                let scores = logits.split_off_mut(..(1 + p.guessed) * vocab);
                let written = p.check(
                    scores.expect("rows for each"),
                    vocab,
                    &self.model.tokenizer,
                    config.end_token,
                );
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
        Model::load(&source(format)).unwrap()
    }

    fn source(format: Format) -> Random {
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
        source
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
    fn a_failure_leaves_no_file_and_the_old_one_in_place() {
        let path = std::env::temp_dir().join(format!("quill-test-{}-finished.quill", std::process::id()));
        let there = || std::fs::read(&path).unwrap();
        finished(&path, |to| Ok(std::fs::write(to, "good")?)).unwrap();
        assert!(there() == b"good");
        let half = |to: &Path| -> Result<()> {
            std::fs::write(to, "half")?;
            Err("the disk is full".into())
        };
        assert!(finished(&path, half).is_err());
        assert!(there() == b"good");
        assert!(!path.with_extension("unfinished").exists());
        std::fs::remove_file(&path).unwrap();
    }

    /// Whatever stays on the disk, frames and texts are those of a model in memory, bit for bit.
    #[test]
    fn a_limit_for_the_memory_changes_nothing() {
        let path = std::env::temp_dir().join(format!("quill-test-{}-limit", std::process::id()));
        for format in [Format::F32, Format::Q8, Format::Q4] {
            let mut source = source(format);
            // Enough rows for several pieces that can be cut.
            source.0.vocab = 1000;
            let recorder = Recorder::new(&source, &path).unwrap();
            Model::load(&recorder).unwrap();
            recorder.finish().unwrap();
            let model = Model::open(&path, format).unwrap();
            std::fs::remove_file(&path).unwrap();
            let decoder = model.decoder.weights();
            for threads in [1, 3] {
                let mut plain = Session::new(&model, threads);
                let mut small = Session::new(&model, threads);
                // From nothing up to all of the decoder stays in memory.
                let some = (0..8).map(|i| OWN + i * decoder / 4);
                let limits = some.chain([0, usize::MAX]);
                for limit in limits {
                    small.limit_memory(limit).unwrap();
                    for clip in 0..3 {
                        let count = 100 + 90 * clip;
                        let mels = Random::numbers(&format!("mel {clip}"), count * 16);
                        let encode = |session: &mut Session| {
                            let fill = |to: &mut [f32]| to.copy_from_slice(&mels);
                            session.encode(count, fill, 0..3, None, &NEVER).unwrap().to_vec()
                        };
                        let (want, got) = (encode(&mut plain), encode(&mut small));
                        assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()));
                        let write = |session: &mut Session, ahead| {
                            let guesses = Guesses::new([vec![5; 20]], ahead);
                            session
                                .answer(want.clone(), PROMPT.to_vec(), guesses, 50, &NEVER)
                                .unwrap()
                        };
                        for ahead in [0, 7] {
                            assert_eq!(
                                write(&mut plain, ahead),
                                write(&mut small, ahead),
                                "{format:?}, {limit}"
                            );
                        }
                    }
                }
            }
        }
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
    fn a_runaway_is_cut_between_phrases() {
        let pieces = ["<s>", "▁Do", "▁not", ",", "▁do", "▁sat", "isf", "y", "好"];
        let tokenizer = Tokenizer::new(pieces.into_iter(), 1);
        let cut = |tokens: &[u32], runaway| between_words(tokens, 1, runaway, &tokenizer);
        // Do not, do not, do not: the last new token is "do".
        assert_eq!(cut(&[0, 1, 2, 3, 4, 2, 3, 4, 2, 3], Runaway::Round(5)), 4);
        // not, do satisfy, do satisfy,
        assert_eq!(cut(&[0, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 3], Runaway::Round(7)), 8);
        // not satisfy satisfy satisfy
        assert_eq!(cut(&[0, 2, 5, 6, 7, 5, 6, 7, 5, 6, 7], Runaway::Round(5)), 5);
        // Nothing to go by: one round stays.
        assert_eq!(cut(&[0, 8, 8, 8, 8], Runaway::Round(2)), 2);
        // No rounds: back to the last word that is whole, but not behind what was there before.
        assert_eq!(cut(&[0, 1, 5, 6, 7, 6, 6], Runaway::Lost(4)), 2);
        assert_eq!(
            between_words(&[0, 1, 5, 6, 7, 6, 6], 3, Runaway::Lost(4), &tokenizer),
            4
        );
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
    fn words_with_impossible_times_get_those_of_their_neighbours() {
        let mended = |starts: &[f64]| {
            let mut starts = starts.to_vec();
            mend(&mut starts);
            starts
        };
        assert_eq!(mended(&[5.68, 0.56, 0.8, 0.96]), [0.56, 0.56, 0.8, 0.96]);
        assert_eq!(mended(&[1., 2., 9., 3., 3., 4.]), [1., 2., 3., 3., 3., 4.]);
        assert_eq!(mended(&[1., 2., 3., 0.]), [1., 2., 3., 3.]);
        assert_eq!(mended(&[1., 1., 2.]), [1., 1., 2.]);
        assert_eq!(mended(&[7.]), [7.]);
        assert!(mended(&[]).is_empty());
        // A laugh in the middle stays there, although the first word seems to come last.
        let (text, places) = ("But that was not all.", [0, 4, 9, 13, 17]);
        let starts = mended(&[5.68, 0.56, 0.8, 0.96, 1.2]);
        let words: Vec<(usize, f64)> = places.into_iter().zip(starts).collect();
        let tagged = sounds::with_tags(text, &words, &[(0.9, "laughs")]);
        assert_eq!(tagged, "But that was [laughs] not all.");
        // Every other way to choose the words that stay keeps no more of them.
        let mut seed = 5_u32;
        for _ in 0..200 {
            let starts: Vec<f64> = (0..9)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    f64::from(seed >> 29)
                })
                .collect();
            let rises = |v: &[f64]| v.is_sorted();
            let chosen = |set: u32| -> Vec<f64> { (0..9).filter(|i| set >> i & 1 == 1).map(|i| starts[i]).collect() };
            let most = (0..1 << 9).map(chosen).filter(|v| rises(v)).map(|v| v.len()).max();
            let after = mended(&starts);
            let same = after.iter().zip(&starts).filter(|(a, b)| a == b).count();
            assert!(rises(&after) && Some(same) >= most, "{starts:?} {after:?}");
            assert!(after.iter().all(|a| starts.contains(a)));
        }
    }

    /// Every token has the frame that the decoder looks at when it is asked for exactly this place in the text again, also after a
    /// runaway, when a part of the text was taken back.
    #[test]
    fn words_keep_their_times_after_a_runaway() {
        let (mut after, mut wrong) = (0, 0);
        for format in [Format::F32, Format::Q4] {
            let model = model(format);
            let (mut session, mut again) = (Session::new(&model, 1), Session::new(&model, 1));
            for clip in 0..12 {
                // The text of a random model rarely goes on after a runaway, so an ordinary one is told that it ran away.
                let text = session.answer(frames(clip), PROMPT.to_vec(), Guesses::default(), 30, &NEVER);
                let text = text.unwrap().0;
                let written = text.len() - PROMPT.len();
                if written < 9 {
                    continue;
                }
                let piece = &mut session.pieces[0];
                (piece.tokens, piece.limit) = (text, PROMPT.len() + 40);
                let round = Runaway::Round(PROMPT.len() + written / 3);
                piece.turn_back(round, &model.tokenizer, model.config.end_token);
                let (stay, _) = piece.not.unwrap();
                assert!(session.write(1, &NEVER));
                let (text, noted) = (&session.pieces[0].tokens, session.pieces[0].cache.frames());
                assert_eq!(noted.len(), text.len() - PROMPT.len(), "{format:?}, clip {clip}");
                for (at, &noted) in (PROMPT.len()..).zip(noted) {
                    let before = text[..at].to_vec();
                    again
                        .answer(frames(clip), before, Guesses::default(), 1, &NEVER)
                        .unwrap();
                    after += usize::from(at >= stay);
                    wrong += usize::from(again.pieces[0].cache.frames()[0] != noted);
                }
            }
        }
        println!("{after} tokens after a runaway, {wrong} with a wrong frame");
        assert!(after > 50 && wrong == 0, "{after} {wrong}");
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

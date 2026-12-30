//! Text while somebody is still speaking.
//!
//! A turn is what is said between two end-of-turn marks. While it lasts, the encoder works in steps. A step computes all
//! frames that are still open, and those with enough sound behind them become final.
//!
//! - **The final text.** The lower half of the layers can work that way without harm. The upper half needs the whole turn. So
//!   its input is kept for every final frame, and when the speaker pauses, the upper half runs over the whole turn
//!   ([`Call::job`]). That can start before anybody knows that the turn is over. If the text ends although there is speech
//!   that it never looked at, it is thrown away, and a full pass over the turn replaces it ([`Call::next_job`]).
//! - **Quiet at the edges**, only with [`Steps::trim`]. A turn begins with its first sound, and the final text ends with the last
//!   speech. If that gives no text although somebody spoke, a full pass over everything follows.
//! - **Early words.** They come from steps through all layers ([`Call::early`]). After a pause in a long turn the upper half
//!   and the text start afresh. What was said before then comes from a pass over the turn so far, like a final text.
//!
//! - **Sounds**, only with [`Call::listen_for`]. A small second network reads what the lower half gives in every step, and in the
//!   steps for a final text. So a laugh is known about a second after it, or in the pause that follows ([`Call::sounds`]).
//!
//! Each of these texts is close to the one before it, so the decoder gets the last ones as guesses ([`crate::guess`]). That makes it
//! faster and changes nothing else.
//!
//! A [`Call`] holds only what one conversation has to remember. The working memory is in a [`Session`], which any number of
//! calls on the same thread can share. The rules and numbers are those of the simulator that the measurements were made with.
use crate::audio::RATE;
use crate::encoder::{self, MELS, Past};
use crate::guess::Guesses;
use crate::mel::{self, Level};
use crate::sounds::{Reader, Sound};
use crate::worker::{Part, Worker};
use crate::{Model, NEVER, Request, Result, Session, chunk, tokenizer};
use std::ops::Range;
use std::sync::atomic::AtomicBool;

/// How time is cut, in frames of 80 ms.
#[derive(Clone, Copy, Debug)]
pub struct Steps {
    /// This many frames become final at once.
    pub block: usize,
    /// Frames after them that have to be heard first.
    pub ahead: usize,
    /// Whether anybody wants early words.
    pub words: bool,
    /// They also come every so many frames in between, without anything becoming final. 0 for never.
    pub peek: usize,
    /// Early words start afresh in a pause once they go back this far. 0 for never.
    pub stretch: usize,
    /// Take the final text from a full pass over the turn, as for a finished clip.
    pub whole: bool,
    /// A pause has to last this many steps of 10 ms before the final text is prepared. Shorter ones are mostly within a sentence.
    pub pause: usize,
    /// Leave out the quiet before the first sound of a turn and after its last speech.
    pub trim: bool,
}

impl Steps {
    fn onset(&self) -> Option<Onset> {
        self.trim.then(Onset::default)
    }
}

impl Default for Steps {
    fn default() -> Steps {
        Steps {
            block: 24,
            ahead: 12,
            words: true,
            peek: 24,
            stretch: 100,
            whole: false,
            pause: 40,
            trim: false,
        }
    }
}

/// Nothing becomes final before this many steps of 10 ms with speech: the level of a silent start is not that of the turn.
const CLEAR: usize = 200;
/// A text that ends while this many frames with speech were never looked at is wrong.
const UNHEARD: u16 = 15;
/// So is one with more tokens than this for every second of speech, and this many on top.
const MOST: usize = 10;
/// A look is worth its price if at least this share of the new sound is speech.
const NEWS: f32 = 0.15;
/// A turn begins with the first step of 10 ms that is this many dB above the quietest so far. The model takes the level of a turn
/// from all of it, so quiet around the speech does harm. Too early costs nothing, too late costs a word.
const SOUND: f64 = 4.;
/// Steps of quiet before the turn that are kept, in case the text comes out empty without them.
const LEAD: usize = 200;
/// Early words start afresh after this many quiet steps of 10 ms.
const REST: usize = 50;
/// If nobody pauses until they go back twice as far as they should, they do so at the quietest of this many last frames.
const LATEST: usize = 50;

/// What a listener could read by now, from the start of the turn on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Early {
    /// Two passes in a row agreed on this. It only changes when a better text of the turn so far takes its place: after a
    /// pause in a long turn, and at the end.
    pub settled: String,
    /// The rest, which may still change. It follows `settled` directly and brings its own space.
    pub open: String,
}

pub struct Call<'a> {
    model: &'a Model,
    prompt: Vec<u32>,
    spaced: Option<bool>,
    steps: Steps,

    /// Listens for the first sound of a turn, if the quiet before it is left out. Until then there is no turn.
    onset: Option<Onset>,
    /// The quiet before the turn, `quiet` samples of it, and then the first samples of the turn.
    lead: Vec<f32>,
    quiet: usize,
    /// Listens to everything, the quiet before the turn included.
    all: Pauses,
    /// Sound from sample `start` of the turn on: only what is still needed.
    samples: Vec<f32>,
    start: usize,
    /// Samples of the turn so far.
    heard: usize,
    /// Logarithms of the energy, one row per 10 ms, for every frame that is completely heard.
    energy: Vec<f32>,
    pauses: Pauses,
    /// No band has ever changed: digital silence.
    flat: bool,
    /// Final texts of the parts of a turn that was too long for one pass.
    parts: Vec<String>,
    /// The text of everything up to a pause that still lasts.
    ready: Option<Vec<u32>>,
    /// The last text of everything up to some pause, and whether it knows more than the last early words. Only good for guesses.
    passed: Vec<u32>,
    newer: bool,
    pub alarms: Alarms,
    /// What to do after the last alarm.
    next: Pass,

    /// One for all of the lower half, or several if somebody has to read what lies between its layers.
    lower: Vec<Past>,
    /// What the lower half gave for every final frame.
    middle: Vec<f32>,

    upper: Past,
    /// The frame where the early words last started afresh, and the encoder's output for final and open frames since then.
    begun: usize,
    encoded: Vec<f32>,
    open: Vec<f32>,
    /// Frames that the last step saw.
    seen: usize,
    /// The text from before that.
    said: Vec<u32>,
    /// A pause that was long enough to start afresh in is over, and nobody had the time.
    missed: Option<Fresh>,
    /// What the last pass wrote, and how much of it is settled.
    tokens: Vec<u32>,
    settled: usize,

    ears: Option<Ears<'a>>,
    /// Samples since the last turn ended, and the sounds of the parts that are done.
    pushed: usize,
    sounds: Vec<Sound>,
    /// The turn is over, and nothing has come in since.
    over: bool,
}

/// Listens for laughs and other sounds in what the lower half gives. No frame is read twice once nothing can change it any more.
struct Ears<'a> {
    reader: &'a Reader,
    /// What [`Reader::take`] made of the final frames from number `from` on. Older ones are not needed any more.
    sums: Vec<f32>,
    from: usize,
    /// What [`Reader::read`] gave: for the frames that nothing can change, and for those after them.
    sure: Vec<f32>,
    open: Vec<f32>,
}

impl Ears<'_> {
    /// Takes in rows for all frames that were not final yet, the first `keep` of which are so now.
    fn hear(&mut self, rows: &[f32], keep: usize, w: &mut Worker) {
        let (width, count, reach) = (self.reader.width(), self.reader.count(), self.reader.reach());
        let known = self.sure.len() / count;
        let last = self.from + self.sums.len() / width + rows.len() / width;
        // The text of an earlier part of the turn needs a look that tells nothing new.
        if keep == 0 && last < known + self.open.len() / count {
            return;
        }
        self.sums.extend_from_slice(&rows[..keep * width]);
        let all = [&self.sums[..], &rows[keep * width..]].concat();
        let read = self.reader.read(all, &mut w.scratch);
        // The first rows only stand there for those after them.
        let read = &read[(known - self.from) * count..];
        let last = self.from + self.sums.len() / width;
        let now = last.saturating_sub(reach).max(known);
        let (sure, open) = read.split_at((now - known) * count);
        self.sure.extend_from_slice(sure);
        self.open = open.to_vec();
        let from = now.saturating_sub(reach);
        self.sums.drain(..(from - self.from) * width);
        self.from = from;
    }

    /// The sounds in the first `frames` of the turn, which began at second `start`.
    fn sounds(&self, frames: usize, start: f64) -> Vec<Sound> {
        let mut p = [&self.sure[..], &self.open].concat();
        p.truncate(frames.saturating_mul(self.reader.count()));
        self.reader.find(&p, start)
    }

    fn clear(&mut self) {
        (self.sums, self.sure, self.open) = (Vec::new(), Vec::new(), Vec::new());
        self.from = 0;
    }
}

/// Early words start afresh at `frame`.
struct Fresh {
    frame: usize,
    /// The text up to there, if it is known.
    tokens: Option<Vec<u32>>,
    /// Somebody is speaking, and has been since `frame`.
    speaking: bool,
}

/// How often a text from the upper half alone was wrong and a full pass had to replace it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Alarms {
    /// It ended although there was speech that it had never looked at.
    pub unheard: usize,
    /// It said more than anybody can say in that time.
    pub too_much: usize,
    /// There was no text although somebody spoke, so the quiet at the edges was heard too. This is not one of [`Alarms::all`].
    pub empty: usize,
}

impl Alarms {
    fn count(&mut self, alarm: Alarm) {
        match alarm {
            Alarm::Unheard => self.unheard += 1,
            Alarm::TooMuch => self.too_much += 1,
            Alarm::Empty => self.empty += 1,
        }
    }

    /// Those since `before`.
    pub fn since(self, before: Alarms) -> Alarms {
        Alarms {
            unheard: self.unheard - before.unheard,
            too_much: self.too_much - before.too_much,
            empty: self.empty - before.empty,
        }
    }

    pub fn all(self) -> usize {
        self.unheard + self.too_much
    }
}

#[derive(Clone, Copy)]
enum Alarm {
    Unheard,
    TooMuch,
    Empty,
}

/// Ways to a final text. Each is the answer to an alarm of the ones before it.
#[derive(Clone, Copy, PartialEq)]
enum Pass {
    /// The lower half is there already.
    Upper,
    /// Everything, as for a finished clip.
    Full,
    /// The same, with the quiet at the edges.
    Uncut,
}

/// Where a text ends.
#[derive(Clone, Copy)]
enum Until {
    /// Before this sample of the turn.
    Sample(usize),
    /// Before this row of the energy.
    Row(usize),
}

/// The work for a final text, separate from the call, so that another thread can do it while the call goes on listening.
pub struct Job {
    work: Work,
    prompt: Vec<u32>,
    /// Texts that should be close.
    likely: [Vec<u32>; 2],
    heard: usize,
    /// For every frame, how many frames with speech come after it.
    after: Vec<u16>,
    /// More tokens than this cannot be right.
    most: usize,
    /// Somebody spoke, so there should be a text, and there is still another way to it.
    expected: bool,
}

enum Work {
    /// Nothing was heard.
    Nothing,
    /// The upper half, over what the lower half gave for all frames.
    Upper(Vec<f32>),
    /// Everything, over these rows of energy.
    Whole(Vec<f32>),
}

/// The result of a [`Job`].
pub struct Done {
    tokens: Vec<u32>,
    heard: usize,
    alarm: Option<Alarm>,
}

impl Job {
    /// Returns nothing if `stop` was set before the end, for example because the speaker went on.
    pub fn run(self, session: &mut Session, stop: &AtomicBool) -> Option<Done> {
        let model = session.model;
        let (lower, all) = (model.encoder.lower(), model.encoder.size.layers);
        let mut done = Done {
            tokens: Vec::new(),
            heard: self.heard,
            alarm: None,
        };
        let encoded = match &self.work {
            Work::Nothing => return Some(done),
            Work::Upper(middle) => session.climb(middle, lower..all, None, stop)?.to_vec(),
            Work::Whole(energy) => {
                let count = energy.len() / model.config.mels;
                listen(session, energy, 0..count, 0..all, None, stop)?
            }
        };
        if let Some(trace) = &mut session.workers[0].trace {
            let width = model.encoder.size.width;
            if let Work::Upper(middle) = &self.work {
                trace.put("live.middle", width, 0, middle);
            }
            trace.put("live.encoded", width, 0, &encoded);
        }
        let partly = matches!(self.work, Work::Upper(_));
        // The words need only the encoded frames.
        drop(self.work);
        // One token more than allowed is enough to know.
        let most = if partly { self.most + 1 } else { usize::MAX };
        let guesses = Guesses::new(self.likely, session.guesses);
        let (tokens, farthest) = session.answer(encoded, self.prompt.clone(), guesses, most, stop)?;
        done.tokens = strip(tokens, self.prompt.len(), model.config.end_token);
        let unheard = self.after.get(farthest).copied().unwrap_or(0);
        if partly && done.tokens.len() > self.most {
            done.alarm = Some(Alarm::TooMuch);
        } else if partly && unheard >= UNHEARD {
            done.alarm = Some(Alarm::Unheard);
        } else if self.expected && model.tokenizer.decode(&done.tokens).is_empty() {
            done.alarm = Some(Alarm::Empty);
        }
        Some(done)
    }
}

/// Runs layers over rows `range` of the energy, at the level of everything up to the end of `range`.
fn listen(
    session: &mut Session,
    energy: &[f32],
    range: Range<usize>,
    layers: Range<usize>,
    past: Option<(&mut Past, usize)>,
    stop: &AtomicBool,
) -> Option<Vec<f32>> {
    let bands = session.model.config.mels;
    let (from, to) = (range.start * bands, range.end * bands);
    let fill = |features: &mut [f32]| {
        features.copy_from_slice(&energy[from..to]);
        let mut level = Level::new(bands);
        level.add(&energy[..to]);
        level.apply(features);
    };
    Some(session.encode(range.len(), fill, layers, past, stop)?.to_vec())
}

/// Runs the lower half over all frames up to row `to` of the energy that are not final yet, and makes the first `keep` final. The
/// result is the same with and without `ears`.
fn climb_half(
    session: &mut Session,
    energy: &[f32],
    to: usize,
    lower: &mut [Past],
    keep: usize,
    ears: &mut Option<Ears>,
    stop: &AtomicBool,
) -> Option<Vec<f32>> {
    let (rows, mut x, mut sum) = (lower[0].first() * MELS..to, Vec::new(), Vec::new());
    for (i, past) in lower.iter_mut().enumerate() {
        let layers = past.layers();
        x = match i {
            0 => listen(session, energy, rows.clone(), layers, Some((past, keep)), stop)?,
            _ => session.climb(&x, layers, Some((past, keep)), stop)?.to_vec(),
        };
        if let Some(ears) = ears
            && i < ears.reader.layers.len()
        {
            let w = &mut session.workers[0];
            w.start();
            ears.reader.take(i, &x, &mut sum, &mut w.scratch);
            w.lap(Part::Sounds);
        }
    }
    if let Some(ears) = ears {
        let w = &mut session.workers[0];
        w.start();
        ears.hear(&sum, keep, w);
        w.lap(Part::Sounds);
    }
    Some(x)
}

impl<'a> Call<'a> {
    pub fn new(model: &'a Model, request: &Request, steps: Steps) -> Result<Call<'a>> {
        if steps.block == 0 || steps.block > Past::MOST {
            return Err(format!("a block has 1 to {} frames", Past::MOST).into());
        }
        let size = &model.encoder.size;
        let lower = model.encoder.lower();
        Ok(Call {
            model,
            prompt: model.prompt(request)?,
            spaced: request.spaced(),
            steps,
            onset: steps.onset(),
            lead: Vec::new(),
            quiet: 0,
            all: Pauses::new(steps.pause),
            samples: Vec::new(),
            start: 0,
            heard: 0,
            energy: Vec::new(),
            pauses: Pauses::new(steps.pause),
            flat: true,
            parts: Vec::new(),
            ready: None,
            passed: Vec::new(),
            newer: false,
            alarms: Alarms::default(),
            next: Pass::Full,
            lower: vec![Past::new(size, 0..lower)],
            middle: Vec::new(),
            upper: Past::new(size, lower..size.layers),
            begun: 0,
            encoded: Vec::new(),
            open: Vec::new(),
            seen: 0,
            said: Vec::new(),
            missed: None,
            tokens: Vec::new(),
            settled: 0,
            ears: None,
            pushed: 0,
            sounds: Vec::new(),
            over: false,
        })
    }

    /// Also listens for laughs and other sounds from now on. Only before anything has come in. The texts stay the same.
    pub fn listen_for(&mut self, reader: &'a Reader) -> Result<()> {
        let end = self.model.encoder.lower();
        if !self.model.fits_live(reader) {
            return Err("this network for sounds reads layers that a live call does not have in time".into());
        }
        let mut ends = [&reader.layers[..], &[end]].concat();
        ends.dedup();
        let starts = std::iter::once(0).chain(ends.iter().copied());
        let size = &self.model.encoder.size;
        self.lower = starts.zip(&ends).map(|(a, &b)| Past::new(size, a..b)).collect();
        self.ears = Some(Ears {
            reader,
            sums: Vec::new(),
            from: 0,
            sure: Vec::new(),
            open: Vec::new(),
        });
        Ok(())
    }

    /// The sounds of the turn so far, in seconds since the last turn ended. After [`Call::finish`] they are those of the turn that is
    /// over, until more sound comes in. The last ones may still change, like early words. A long turn is cut after 30 to 35 s: a sound across
    /// the cut stays one, but one that is too short on both sides is lost.
    pub fn sounds(&self) -> Vec<Sound> {
        let mut all = self.sounds.clone();
        if let Some(ears) = &self.ears {
            ears.reader.join(&mut all, self.heard_in(usize::MAX));
        }
        all
    }

    /// Those in the first `frames` of the part that is not done.
    fn heard_in(&self, frames: usize) -> Vec<Sound> {
        let start = (self.pushed - self.heard) as f64 / RATE as f64;
        self.ears.as_ref().map_or(Vec::new(), |e| e.sounds(frames, start))
    }

    /// Takes in new sound (16,000 samples per second, -1 to 1). This is cheap. Returns true if the speaker has just paused:
    /// a good moment for a [`Call::job`].
    pub fn push(&mut self, samples: &[f32]) -> bool {
        self.begin();
        self.pushed += samples.len();
        self.all.resumed(samples);
        let Some(onset) = &mut self.onset else {
            return self.hear(samples);
        };
        let Some((quiet, mut lead)) = onset.push(samples) else {
            return false;
        };
        let turn = lead.split_off(quiet);
        (self.onset, self.lead, self.quiet) = (None, lead, quiet);
        self.hear(&turn)
    }

    /// Forgets the sounds of the last turn, if a new one begins with this.
    fn begin(&mut self) {
        if std::mem::take(&mut self.over) {
            self.pushed = 0;
            self.sounds.clear();
        }
    }

    /// Sound of the turn itself.
    fn hear(&mut self, samples: &[f32]) -> bool {
        if self.quiet > 0 {
            let missing = (self.quiet + EDGE).saturating_sub(self.lead.len());
            self.lead.extend(samples.iter().take(missing));
        }
        self.samples.extend_from_slice(samples);
        self.heard += samples.len();
        let bands = self.model.config.mels;
        let (done, whole) = (self.energy.len() / bands, complete(self.heard));
        if whole > done {
            let mut rows = std::mem::take(&mut self.energy);
            if rows.capacity() < whole * bands {
                // For another second. Doubling would leave up to half of it unused.
                rows.reserve_exact((whole + RATE / mel::HOP) * bands - rows.len());
            }
            rows.resize(whole * bands, 0.);
            self.log_energy(self.heard, done..whole, &mut rows[done * bands..]);
            let changed = |row: &[f32]| row.iter().zip(&rows).any(|(a, b)| (a - b).abs() > 1e-3);
            self.flat = self.flat && !rows[done * bands..].chunks_exact(bands).any(changed);
            self.energy = rows;
        }
        let mut paused = false;
        for &x in samples {
            match self.pauses.next(x) {
                Some(Change::Paused) => paused = true,
                Some(Change::Speaking(quiet)) => {
                    paused = false;
                    let tokens = self.ready.take();
                    if quiet >= REST && self.stale() {
                        let frame = (self.pauses.loud.len() - 1 - quiet / 2) / MELS;
                        self.missed = Some(Fresh {
                            frame,
                            tokens,
                            speaking: false,
                        });
                    }
                }
                None => {}
            }
        }
        // Up to 30 s only the edge of the next frame is needed, and the last frames before the end of the speech: they are computed
        // again as if the sound ended there. After that the turn may have to be cut, anywhere, and the last frame before a cut is
        // computed again.
        let next = (whole * mel::HOP).min(chunk::EARLIEST - mel::HOP);
        let needed = next
            .saturating_sub(mel::REACH + 1)
            .min(self.end().saturating_sub(2 * mel::REACH + mel::HOP));
        if needed > self.start {
            self.samples.drain(..needed - self.start);
            self.start = needed;
        }
        paused
    }

    /// The pause that [`Call::push`] has reported still lasts.
    pub fn in_pause(&self) -> bool {
        self.pauses.quiet >= self.pauses.least
    }

    /// The energy of frames `range`, as if the turn ended at sample `end`.
    fn log_energy(&self, end: usize, range: Range<usize>, out: &mut [f32]) {
        let first = (range.start * mel::HOP).saturating_sub(mel::REACH).max(self.start);
        let last = (range.end * mel::HOP + mel::REACH).min(end).max(first);
        let mut part = self.samples[first - self.start..last - self.start].to_vec();
        let before = first.checked_sub(self.start + 1).map(|i| self.samples[i]);
        mel::emphasize(&mut part, before);
        self.model.mel.log_energy(&part, first, range, out);
    }

    /// The energy of all frames of the first `end` samples. The last frames look beyond the end, where there is silence.
    fn energy_until(&self, end: usize) -> Vec<f32> {
        let bands = self.model.config.mels;
        let count = mel::frames(end);
        let same = complete(end).min(count).min(self.energy.len() / bands);
        let mut rows = self.energy[..same * bands].to_vec();
        rows.resize(count * bands, 0.);
        self.log_energy(end, same..count, &mut rows[same * bands..]);
        rows
    }

    /// The work for a text of what these rows of energy hold, from the start of the turn on.
    fn job_for(&mut self, energy: Vec<f32>, pass: Pass, session: &mut Session, stop: &AtomicBool) -> Option<Job> {
        let count = energy.len() / self.model.config.mels;
        let cut = self.quiet > 0 || count < mel::frames(self.heard);
        let (t, width) = (encoder::frames(count), self.model.encoder.size.width);
        // The deviation of a single frame does not exist, and that of digital silence is zero: the features would be noise.
        let work = if count < 2 || self.flat {
            Work::Nothing
        } else if pass != Pass::Upper {
            Work::Whole(energy)
        } else {
            let known = t.min(self.lower[0].frames());
            let mut middle = Vec::with_capacity(t * width);
            middle.extend_from_slice(&self.middle[..known * width]);
            if known < t {
                let (lower, ears) = (&mut self.lower, &mut self.ears);
                middle.extend(climb_half(session, &energy, count, lower, 0, ears, stop)?);
            }
            Work::Upper(middle)
        };
        Some(Job {
            work,
            prompt: self.prompt.clone(),
            likely: self.likely(),
            heard: self.heard,
            after: self.pauses.speech_after(count),
            most: MOST + MOST * self.pauses.speech(count) / 100,
            expected: self.steps.trim && pass != Pass::Uncut && cut && self.all.heard,
        })
    }

    /// What the turn so far says, as far as anybody knows, the newest text first.
    fn likely(&self) -> [Vec<u32>; 2] {
        let mut both = [self.passed.clone(), [&self.said[..], &self.tokens].concat()];
        if !self.newer {
            both.reverse();
        }
        both
    }

    /// Where the final text ends. Without the quiet that is with the last speech. If there was none, whoever spoke was too soft for us.
    fn end(&self) -> usize {
        match self.steps.trim && self.pauses.heard {
            true => (self.pauses.loud.len() - self.pauses.quiet) * Pauses::STEP,
            false => self.heard,
        }
    }

    /// The first way to a final text.
    fn first(&self) -> Pass {
        if self.steps.whole { Pass::Full } else { Pass::Upper }
    }

    /// Everything for the final text of the turn so far. This runs the lower half for the frames that are still open, 3 s at
    /// most. The rest is in the job. Give its result back with [`Call::keep`]. Returns nothing if `stop` was set.
    pub fn job(&mut self, session: &mut Session, stop: &AtomicBool) -> Option<Job> {
        self.job_for(self.energy_until(self.end()), self.first(), session, stop)
    }

    /// The next way to the final text, after [`Call::keep`] has returned false.
    pub fn next_job(&mut self, session: &mut Session) -> Option<Job> {
        let energy = match self.next {
            Pass::Uncut => self.uncut(self.energy_until(self.heard)),
            _ => self.energy_until(self.end()),
        };
        self.job_for(energy, self.next, session, &NEVER)
    }

    /// Puts the quiet before the turn in front of the energy of its frames, unless that is more than one pass can take.
    fn uncut(&self, energy: Vec<f32>) -> Vec<f32> {
        if self.quiet + energy.len() / self.model.config.mels * mel::HOP > chunk::LONGEST {
            return energy;
        }
        with_quiet(&self.model.mel, self.model.config.mels, &self.lead, self.quiet, energy)
    }

    /// Notes an alarm and what has to follow.
    fn alarmed(&mut self, alarm: Alarm) {
        self.alarms.count(alarm);
        self.next = match alarm {
            Alarm::Unheard | Alarm::TooMuch => Pass::Full,
            Alarm::Empty => Pass::Uncut,
        };
    }

    /// Keeps a finished job in case the turn ends in this pause. If the speaker has gone on, it is dropped. Returns false if the
    /// text is wrong and a [`Call::next_job`] should take its place. That happens twice at most.
    pub fn keep(&mut self, done: Done) -> bool {
        (self.passed, self.newer) = (done.tokens.clone(), true);
        if let Some(alarm) = done.alarm {
            self.alarmed(alarm);
            return false;
        }
        if self.pauses.quiet_since(self.heard - done.heard) {
            self.ready = Some(done.tokens);
        }
        true
    }

    /// True when the turn is longer than one pass can take. Then call [`Call::cut`].
    pub fn too_long(&self) -> bool {
        self.heard > chunk::LONGEST
    }

    /// Settles the text of the first 30 to 35 s, up to a quiet place. The call goes on with the rest.
    pub fn cut(&mut self, session: &mut Session) {
        let from = chunk::EARLIEST - self.start;
        let end = chunk::EARLIEST + chunk::quietest(&self.samples[from..from + chunk::LONGEST - chunk::EARLIEST]);
        let tokens = self.pass(Until::Sample(end), false, session);
        self.last_sounds(end, session);
        let rest = self.samples.split_off(end - self.start);
        self.clear();
        self.parts.push(self.model.tokenizer.decode(&tokens));
        // The recording goes on in the middle of speech, so there is nothing to wait for.
        self.hear(&rest);
    }

    /// The turn is over: its final text. The call is ready for the next turn.
    pub fn finish(&mut self, session: &mut Session) -> String {
        // It may be a turn in which nothing came.
        self.begin();
        while self.too_long() {
            self.cut(session);
        }
        let last = match self.ready.take() {
            Some(tokens) => tokens,
            None => self.pass(Until::Sample(self.end()), true, session),
        };
        self.last_sounds(self.heard, session);
        self.over = true;
        self.clear();
        self.onset = self.steps.onset();
        let mut parts = std::mem::take(&mut self.parts);
        parts.push(self.model.tokenizer.decode(&last));
        tokenizer::join(&parts, self.spaced)
    }

    /// Keeps the sounds of the turn up to this sample.
    fn last_sounds(&mut self, end: usize, session: &mut Session) {
        let Some(reader) = self.ears.as_ref().map(|e| e.reader) else {
            return;
        };
        let count = mel::frames(end);
        let frames = encoder::frames(count);
        // Nobody has needed the lower half for the last frames if the text came from a full pass.
        if self.steps.whole && count >= 2 && !self.flat && frames > self.lower[0].frames() {
            let energy = self.energy_until(end);
            let (lower, ears) = (&mut self.lower, &mut self.ears);
            climb_half(session, &energy, count, lower, 0, ears, &NEVER);
        }
        let last = self.heard_in(frames);
        reader.join(&mut self.sounds, last);
    }

    /// The text of the turn up to there, at once and in every way it takes. `last` if the turn ends there.
    fn pass(&mut self, until: Until, last: bool, session: &mut Session) -> Vec<u32> {
        let mut pass = self.first();
        loop {
            // Made anew for every way, because a second one is rare and a copy would be there all the time.
            let end = if pass == Pass::Uncut && last {
                Until::Sample(self.heard)
            } else {
                until
            };
            let mut energy = match end {
                Until::Sample(end) => self.energy_until(end),
                Until::Row(rows) => self.energy[..rows * self.model.config.mels].to_vec(),
            };
            if pass == Pass::Uncut {
                energy = self.uncut(energy);
            }
            let done = self
                .job_for(energy, pass, session, &NEVER)
                .and_then(|job| job.run(session, &NEVER));
            let Some(done) = done else { return Vec::new() };
            (self.passed, self.newer) = (done.tokens.clone(), true);
            let Some(alarm) = done.alarm else {
                return done.tokens;
            };
            self.alarmed(alarm);
            pass = self.next;
        }
    }

    /// Forgets the sound, but not the texts of parts that are done.
    fn clear(&mut self) {
        self.samples.clear();
        (self.start, self.heard, self.seen) = (0, 0, 0);
        self.energy = Vec::new();
        self.pauses = Pauses::new(self.steps.pause);
        self.all = Pauses::new(self.steps.pause);
        (self.lead, self.quiet) = (Vec::new(), 0);
        self.flat = true;
        self.ready = None;
        self.passed.clear();
        self.lower.iter_mut().for_each(Past::release);
        self.ears.iter_mut().for_each(Ears::clear);
        self.middle = Vec::new();
        self.said.clear();
        self.missed = None;
        self.refresh(0);
        self.upper.release();
    }

    /// Starts the early words afresh at `frame`.
    fn refresh(&mut self, frame: usize) {
        self.upper.restart(frame);
        self.begun = frame;
        self.encoded = Vec::new();
        self.open = Vec::new();
        self.tokens.clear();
        self.settled = 0;
    }

    /// Encoder frames whose sound is complete.
    fn there(&self) -> usize {
        self.energy.len() / self.model.config.mels / MELS
    }

    /// The next step: frames it sees, and how many of them become final.
    fn next(&self) -> Option<(usize, usize)> {
        if self.flat {
            return None;
        }
        let (there, first, block) = (self.there(), self.lower[0].frames(), self.steps.block);
        // The first block waits for clear speech. Its end does not depend on when somebody looks, so the final text does not.
        let keep = match first {
            0 => self
                .pauses
                .clear
                .map(|steps| steps.div_ceil(MELS).max(block).next_multiple_of(block)),
            _ => Some(block),
        };
        if let Some(keep) = keep
            && there >= first + keep + self.steps.ahead
        {
            return Some((first + keep + self.steps.ahead, keep));
        }
        let last = self.seen.max(first);
        let new = self.pauses.loud.get(self.seen * MELS..).unwrap_or_default();
        let speech = new.iter().filter(|&&l| l).count() as f32;
        let peek = self.steps.peek > 0 && there >= last + self.steps.peek && speech > NEWS * new.len() as f32;
        // Of several looks that are due, only the last one tells something new.
        (self.steps.words && peek).then_some((there, 0))
    }

    /// Steps of 10 ms with speech since the early words last started afresh.
    fn speech(&self) -> usize {
        let new = self.pauses.loud.get(self.begun * MELS..).unwrap_or_default();
        new.iter().filter(|&&l| l).count()
    }

    /// The early words go back far enough to start afresh in the next pause. They need its text, so whoever prepares it should
    /// finish even if the speaker goes on.
    pub fn stale(&self) -> bool {
        let stretch = self.steps.stretch;
        self.steps.words && stretch > 0 && self.there() >= self.begun + stretch && self.speech() > 0
    }

    /// Whether the early words should start afresh now.
    fn tired(&self) -> bool {
        let long = self.there() >= self.begun + 2 * self.steps.stretch;
        self.missed.is_some() || (self.stale() && (long || self.pauses.quiet >= REST))
    }

    /// Where they do so.
    fn fresh(&mut self) -> Fresh {
        if let Some(missed) = self.missed.take() {
            return missed;
        }
        let there = self.there();
        if self.pauses.quiet >= REST {
            let middle = (self.pauses.loud.len() - self.pauses.quiet / 2) / MELS;
            let (frame, tokens) = (middle.min(there), self.ready.clone());
            return Fresh {
                frame,
                tokens,
                speaking: false,
            };
        }
        let size = MELS * self.model.config.mels;
        let power = |f: &usize| -> f32 { self.energy[f * size..][..size].iter().map(|e| e.exp()).sum() };
        let quietest = (there - LATEST.min(there - self.begun)..there).min_by(|a, b| power(a).total_cmp(&power(b)));
        Fresh {
            frame: quietest.unwrap_or(there),
            tokens: None,
            speaking: true,
        }
    }

    /// Whether [`Call::early`], or [`Call::advance`] without early words, has something to do.
    pub fn due(&self) -> bool {
        self.next().is_some() || self.tired()
    }

    /// The lower half over all frames up to `seen`. The first `keep` new ones become final.
    fn step(&mut self, seen: usize, keep: usize, session: &mut Session) -> Option<Vec<f32>> {
        let (lower, ears) = (&mut self.lower, &mut self.ears);
        let open = climb_half(session, &self.energy, seen * MELS, lower, keep, ears, &NEVER)?;
        let width = self.model.encoder.size.width;
        self.middle.reserve_exact(keep * width);
        self.middle.extend_from_slice(&open[..keep * width]);
        self.seen = seen;
        Some(open)
    }

    /// Goes on with the work for the final text, for a listener who does not need early words. Returns false if there was
    /// nothing to do. [`Call::early`] does this too.
    pub fn advance(&mut self, session: &mut Session) -> bool {
        match self.next() {
            Some((seen, keep)) if keep > 0 => self.step(seen, keep, session).is_some(),
            _ => false,
        }
    }

    /// Early words, if enough new sound has come in since the last time.
    pub fn early(&mut self, session: &mut Session) -> Option<Early> {
        let width = self.model.encoder.size.width;
        let (lower, all) = (self.model.encoder.lower(), self.model.encoder.size.layers);
        let (mut changed, mut look) = (false, false);
        if self.tired() {
            // The upper half has nothing more to do for the old stretch.
            while self.advance(session) {}
            let Fresh {
                frame,
                tokens,
                speaking,
            } = self.fresh();
            self.said = match tokens {
                Some(tokens) => tokens,
                None => self.pass(Until::Row(frame * MELS), false, session),
            };
            self.refresh(frame);
            // What was said since then has been on the screen already.
            (changed, look) = (true, speaking && self.there() > self.lower[0].frames());
        }
        let mut stepped = false;
        while let Some((seen, keep)) = self.next().or_else(|| look.then(|| (self.there(), 0))) {
            look = false;
            let first = self.lower[0].frames();
            let mut rows = self.step(seen, keep, session)?;
            // The upper half has its own start. That may be later than the open frames, or earlier.
            let from = self.upper.frames();
            self.open.clear();
            if seen > from {
                let kept = (first + keep).saturating_sub(from);
                if from < first {
                    rows = [&self.middle[from * width..first * width], &rows].concat();
                }
                let skip = from.saturating_sub(first) * width;
                let past = Some((&mut self.upper, kept));
                let x = session.climb(&rows[skip..], lower..all, past, &NEVER)?;
                self.encoded.reserve_exact(kept * width);
                self.encoded.extend_from_slice(&x[..kept * width]);
                self.open.extend_from_slice(&x[kept * width..]);
            }
            stepped = true;
        }
        // Nothing can be written about a pause.
        if stepped && self.speech() > 0 && self.encoded.len() + self.open.len() > 0 {
            self.rewrite(session)?;
        }
        if !stepped && !changed {
            return None;
        }

        let decode = |tokens: &[u32]| self.model.tokenizer.decode(tokens);
        let whole = decode(&self.tokens);
        let mut settled = decode(&self.tokens[..self.settled]);
        // Half of a character may stand at the border. Then the last word is not settled after all.
        if !whole.starts_with(&settled) {
            settled.clear();
        }
        let mut parts = [&self.parts[..], &[decode(&self.said), settled]].concat();
        let settled = tokenizer::join(&parts, self.spaced);
        *parts.last_mut()? = whole;
        let text = tokenizer::join(&parts, self.spaced);
        Some(Early {
            open: text.strip_prefix(&settled).unwrap_or_default().to_owned(),
            settled,
        })
    }

    /// Writes the early words again. What is settled is only read, in one go.
    fn rewrite(&mut self, session: &mut Session) -> Option<()> {
        let mut tokens = self.prompt.clone();
        tokens.extend_from_slice(&self.tokens[..self.settled]);
        // One token more than anybody can say is enough to know.
        let most = MOST + MOST * self.speech() / 100;
        let new = (most + 1).saturating_sub(self.settled);
        let mut guesses = Guesses::new(self.likely(), session.guesses);
        guesses.see(&self.said);
        guesses.see(&self.tokens[..self.settled]);
        let encoded = [&self.encoded[..], &self.open].concat();
        let (tokens, _) = session.answer(encoded, tokens, guesses, new, &NEVER)?;
        let tokens = strip(tokens, self.prompt.len(), self.model.config.end_token);
        if tokens.len() > most {
            // It goes round in circles. The last text is better.
            return Some(());
        }
        let starts = |token| self.spaced == Some(false) || self.model.tokenizer.starts_word(token);
        self.settled = agreed(&self.tokens, &tokens, self.settled, starts);
        (self.tokens, self.newer) = (tokens, false);
        Some(())
    }

    /// Bytes this call holds on to.
    pub fn memory(&self) -> usize {
        let floats = [
            &self.samples,
            &self.lead,
            &self.energy,
            &self.middle,
            &self.encoded,
            &self.open,
        ];
        let floats: usize = floats.iter().map(|v| v.capacity()).sum();
        let ears = |e: &Ears| e.sums.capacity() + e.sure.capacity() + e.open.capacity();
        let floats = floats + self.ears.as_ref().map_or(0, ears);
        4 * floats + self.lower.iter().map(Past::memory).sum::<usize>() + self.upper.memory()
    }
}

/// Frames of 10 ms whose sound is complete: frame t needs the 200 samples after sample 160 t.
fn complete(samples: usize) -> usize {
    (samples + mel::HOP).saturating_sub(mel::REACH) / mel::HOP
}

/// How many tokens of `new` are the same as in `old`, in whole words, but not fewer than `least`: the last token they share may
/// be the beginning of a word that goes on differently.
fn agreed(old: &[u32], new: &[u32], least: usize, starts_word: impl Fn(u32) -> bool) -> usize {
    let same = new.iter().zip(old).take_while(|(a, b)| a == b).count();
    let whole = |&n: &usize| new.get(n).is_some_and(|&t| starts_word(t));
    (least..=same).rev().find(whole).unwrap_or(least)
}

/// This many samples of the turn reach into its first two frames, and into those only: without the quiet before it they differ.
const EDGE: usize = mel::HOP + mel::REACH;

/// The energy of a turn with the quiet before it. `lead` holds `quiet` samples of that, whole steps, and [`EDGE`] of the turn.
fn with_quiet(mel: &mel::Mel, bands: usize, lead: &[f32], quiet: usize, energy: Vec<f32>) -> Vec<f32> {
    if quiet == 0 || lead.len() < quiet + EDGE || energy.len() < 2 * bands {
        return energy;
    }
    let mut lead = lead.to_vec();
    mel::emphasize(&mut lead, None);
    let count = quiet / mel::HOP + 2;
    let mut rows = vec![0.; count * bands];
    mel.log_energy(&lead, 0, 0..count, &mut rows);
    rows.extend_from_slice(&energy[2 * bands..]);
    rows
}

/// Only the tokens after the prompt, without the end.
fn strip(mut tokens: Vec<u32>, prompt: usize, end: u32) -> Vec<u32> {
    if tokens.last() == Some(&end) {
        tokens.pop();
    }
    tokens.split_off(prompt)
}

/// Waits for the first sound of a turn.
#[derive(Default)]
struct Onset {
    /// Sound that no step has used yet, and up to [`LEAD`] steps before it.
    samples: Vec<f32>,
    /// Steps of 10 ms in `samples` that are measured.
    steps: usize,
    level: Level10,
    floor: Option<f64>,
}

impl Onset {
    /// Once something was heard: all samples it still has, and how many of them came before that.
    fn push(&mut self, samples: &[f32]) -> Option<(usize, Vec<f32>)> {
        self.samples.extend_from_slice(samples);
        while self.samples.len() >= (self.steps + 1) * Pauses::STEP {
            let step = &self.samples[self.steps * Pauses::STEP..][..Pauses::STEP];
            let level = step.iter().find_map(|&x| self.level.next(x))?;
            let floor = self.floor.map_or(level, |f| f.min(level));
            self.floor = Some(floor);
            if level > floor + SOUND {
                self.forget();
                return Some((self.steps * Pauses::STEP, std::mem::take(&mut self.samples)));
            }
            self.steps += 1;
        }
        self.forget();
        None
    }

    /// Drops what lies too far back.
    fn forget(&mut self) {
        let old = self.steps.saturating_sub(LEAD);
        self.samples.drain(..old * Pauses::STEP);
        self.steps -= old;
    }
}

/// Tells when somebody goes on after a pause, as a [`Call`] does, but without one.
pub struct Ear {
    onset: Option<Onset>,
    pauses: Pauses,
}

impl Ear {
    /// For one turn.
    pub fn new(steps: &Steps) -> Ear {
        Ear {
            onset: steps.onset(),
            pauses: Pauses::new(steps.pause),
        }
    }

    /// Takes in new sound. Returns true if somebody began to speak again.
    pub fn resumed(&mut self, samples: &[f32]) -> bool {
        let Some(onset) = &mut self.onset else {
            return self.pauses.resumed(samples);
        };
        let Some((quiet, sound)) = onset.push(samples) else {
            return false;
        };
        self.onset = None;
        self.pauses.resumed(&sound[quiet..])
    }
}

/// The energy of every step of 10 ms in dB, as the mean of this step and the two before it.
#[derive(Default)]
struct Level10 {
    sum: f64,
    count: usize,
    last: Option<[f64; 2]>,
}

impl Level10 {
    fn next(&mut self, x: f32) -> Option<f64> {
        self.sum += f64::from(x) * f64::from(x);
        self.count += 1;
        if self.count < Pauses::STEP {
            return None;
        }
        let level = 10. * (self.sum / Pauses::STEP as f64 + 1e-9).log10();
        (self.sum, self.count) = (0., 0);
        let [one, two] = self.last.unwrap_or([level; 2]);
        self.last = Some([level, one]);
        Some((level + one + two) / 3.)
    }
}

/// Tells speech from pauses by the energy of every 10 ms, against a slowly falling level of speech and a slowly rising one of
/// noise.
struct Pauses {
    level: Level10,
    peak: f64,
    floor: Option<f64>,
    /// Quiet steps of 10 ms in a row, and how many of them make a pause.
    quiet: usize,
    least: usize,
    /// There was speech.
    heard: bool,
    /// Steps until there was enough speech to know its level.
    clear: Option<usize>,
    /// For every step, whether it was speech.
    loud: Vec<bool>,
}

enum Change {
    Paused,
    /// After this many quiet steps of 10 ms.
    Speaking(usize),
}

impl Pauses {
    const STEP: usize = RATE / 100;

    fn new(least: usize) -> Pauses {
        Pauses {
            least,
            level: Level10::default(),
            peak: -90.,
            floor: None,
            quiet: 0,
            heard: false,
            clear: None,
            loud: Vec::new(),
        }
    }

    fn next(&mut self, x: f32) -> Option<Change> {
        let smooth = self.level.next(x)?;
        self.peak = smooth.max(self.peak - 0.03);
        let floor = self.floor.map_or(smooth, |f| smooth.min(f + 0.02));
        self.floor = Some(floor);
        let mut line = (floor + (0.35 * (self.peak - floor)).max(6.)).min(self.peak - 15.);
        if !self.heard {
            // The noise of a silent start is not speech.
            line = line.max(floor + 10.);
        }
        self.loud.push(smooth >= line);
        if self.clear.is_none() && self.speech(self.loud.len()) >= CLEAR {
            self.clear = Some(self.loud.len());
        }
        if smooth < line {
            self.quiet += 1;
            (self.quiet == self.least && self.heard).then_some(Change::Paused)
        } else {
            let quiet = std::mem::take(&mut self.quiet);
            self.heard = true;
            (quiet > 0).then_some(Change::Speaking(quiet))
        }
    }

    /// Takes in new sound. Returns true if somebody began to speak again.
    fn resumed(&mut self, samples: &[f32]) -> bool {
        // Only a call needs to know every step.
        self.loud.clear();
        let mut resumed = false;
        for &x in samples {
            resumed |= matches!(self.next(x), Some(Change::Speaking(_)));
        }
        resumed
    }

    /// Steps with speech among the first `count`.
    fn speech(&self, count: usize) -> usize {
        self.loud.iter().take(count).filter(|&&l| l).count()
    }

    /// For every encoder frame of the first `count` steps: how many frames with speech come after it.
    fn speech_after(&self, count: usize) -> Vec<u16> {
        let steps = &self.loud[..count.min(self.loud.len())];
        let speech = |s: &[bool]| 2 * s.iter().filter(|&&l| l).count() >= s.len();
        let mut after: Vec<u16> = steps.chunks(MELS).map(|s| speech(s).into()).collect();
        let mut sum = 0;
        for a in after.iter_mut().rev() {
            (*a, sum) = (sum, sum + *a);
        }
        after
    }

    /// Nobody has spoken in the last `samples`, and the pause was noticed before that.
    fn quiet_since(&self, samples: usize) -> bool {
        self.quiet >= self.least + samples / Pauses::STEP
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::tests::Random;

    /// Speech is noise at one level here, a pause noise at another.
    fn noise(seconds: f32, size: f32, seed: &mut u32) -> Vec<f32> {
        (0..(seconds * RATE as f32) as usize)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((*seed >> 16) as f32 / 32768. - 1.) * size
            })
            .collect()
    }

    #[test]
    fn a_pause_is_noticed_after_a_fifth_of_a_second() {
        let mut seed = 1;
        let sound = [(1., 0.001), (2., 0.2), (1., 0.001), (1., 0.2)].map(|(s, size)| noise(s, size, &mut seed));
        let mut pauses = Pauses::new(20);
        let mut found = Vec::new();
        for (i, &x) in sound.concat().iter().enumerate() {
            match pauses.next(x) {
                Some(Change::Paused) => found.push((true, i as f32 / RATE as f32)),
                Some(Change::Speaking(_)) => found.push((false, i as f32 / RATE as f32)),
                None => {}
            }
        }
        // The quiet start is not a pause, because nobody has spoken yet.
        let paused: Vec<f32> = found.iter().filter(|f| f.0).map(|f| f.1).collect();
        assert_eq!(paused.len(), 1, "{found:?}");
        assert!((3.2..3.25).contains(&paused[0]), "{found:?}");
        let back = found.iter().find(|f| !f.0 && f.1 > paused[0]).unwrap();
        assert!((4.0..4.05).contains(&back.1), "{found:?}");

        // 12.5 frames of silence, 25 of speech, 12.5 of silence, 12.5 of speech.
        let after = pauses.speech_after(500);
        assert_eq!(after.len(), 63);
        assert!((36..=39).contains(&after[2]), "{after:?}");
        assert!((11..=13).contains(&after[45]), "{after:?}");
        assert_eq!(after[62], 0);
        // Two seconds of speech are complete just before the pause.
        assert!(
            pauses.clear.is_some_and(|c| (295..=302).contains(&c)),
            "{:?}",
            pauses.clear
        );
        assert!(!pauses.loud[..99].contains(&true));
        assert!(after.is_sorted_by(|a, b| a >= b));
    }

    /// However the frames come in, the sounds are those of one look at everything.
    #[test]
    fn sounds_do_not_depend_on_the_steps() {
        const T: usize = 90;
        let reader = Reader::made_up(&[1, 2], 7);
        let (width, reach, mut w) = (reader.width(), reader.reach(), Worker::default());
        let rows: Vec<f32> = (0..T * width).map(|i| ((i * 37) % 101) as f32 / 50. - 1.).collect();
        let want = reader.read(rows.clone(), &mut w.scratch);
        let close = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        // How many frames become final in every step, and how many are seen beyond them.
        for steps in [
            &[(0, 5), (24, 12), (0, 24), (24, 12), (0, 20), (24, 18)][..],
            &[(3, 0); 30],
            &[(0, 90)],
        ] {
            let mut ears = Ears {
                reader: &reader,
                sums: Vec::new(),
                from: 0,
                sure: Vec::new(),
                open: Vec::new(),
            };
            let mut first = 0;
            for &(keep, more) in steps {
                let end = first + keep + more;
                ears.hear(&rows[first * width..end * width], keep, &mut w);
                first += keep;
                let sure = ears.sure.len() / reader.count();
                assert_eq!(sure, first.saturating_sub(reach));
                assert!(close(&ears.sure, &want[..ears.sure.len()]));
                assert!(ears.sums.len() / width <= 2 * reach);
                // The open ones are those of a recording that ends here.
                let now = reader.read(rows[..end * width].to_vec(), &mut w.scratch);
                assert!(close(&ears.open, &now[ears.sure.len()..]));
            }
            // A look at less than what is known already changes nothing.
            let before = ears.open.clone();
            ears.hear(
                &rows[first * width..(first + 1).min(T - 1).max(first) * width],
                0,
                &mut w,
            );
            assert!(close(&ears.open, &before));
            let found = ears.sounds(usize::MAX, 2.);
            let all = reader.find(&want, 2.);
            assert_eq!(found.len(), all.len());
            assert!(
                !all.is_empty()
                    && found
                        .iter()
                        .zip(&all)
                        .all(|(a, b)| (a.start, a.end) == (b.start, b.end))
            );
            assert!(ears.sounds(0, 0.).is_empty());
        }
    }

    /// With a network that always hears something, the sounds show from where to where it has listened.
    #[test]
    fn sounds_belong_to_their_turn() {
        let mut source = Random::new();
        source.0.max_tokens = 48;
        let mut model = Model::load(&source).unwrap();
        let tokens = [
            "a",
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            "<|unklang|>",
        ];
        let others = std::iter::repeat_n("b", model.config.vocab - tokens.len());
        model.tokenizer = tokenizer::Tokenizer::new(tokens.into_iter().chain(others), tokens.len());
        let reader = Reader::always(&[1], model.config.encoder.width);
        let mut session = Session::new(&model, 1);
        let mut seed = 11;
        for trim in [false, true] {
            let steps = Steps {
                trim,
                ..Steps::default()
            };
            let mut call = Call::new(&model, &Request::default(), steps).unwrap();
            call.listen_for(&reader).unwrap();
            let mut turn = |parts: &[(f32, f32)]| {
                for &(seconds, size) in parts {
                    for packet in noise(seconds, size, &mut seed).chunks(1600) {
                        call.push(packet);
                        if call.too_long() {
                            call.cut(&mut session);
                        }
                        call.early(&mut session);
                    }
                }
                call.finish(&mut session);
                let sounds = call.sounds();
                assert!(sounds.is_sorted_by(|a, b| a.start <= b.start));
                sounds.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>()
            };
            let near = |a: f64, b: f64| (a - b).abs() < 0.2;
            // Without the quiet before the first sound, a turn begins where it gets louder.
            let first = |quiet: f64| if trim { quiet } else { 0. };
            let one = turn(&[(0.5, 0.0005), (3.5, 0.2)]);
            assert!(
                !one.is_empty() && one.iter().all(|s| near(s.0, first(0.5)) && near(s.1, 4.)),
                "{one:?}"
            );
            // An end without a turn before it has no sounds, also not those of the last turn.
            assert!(turn(&[]).is_empty() && turn(&[]).is_empty());
            // The time counts from the end of the last turn, also if the quiet before the first sound is left out.
            let quiet = turn(&[(3., 0.0005), (4., 0.2)]);
            assert!(
                !quiet.is_empty() && quiet.iter().all(|s| near(s.0, first(3.)) && near(s.1, 7.)),
                "{quiet:?}"
            );
            // A long turn is cut somewhere from 30 to 35 s. Each of the two kinds goes on across the cut.
            let long = turn(&[(0.5, 0.0005), (40.5, 0.2)]);
            assert!(
                long.len() == 2 && long.iter().all(|s| near(s.0, first(0.5)) && near(s.1, 41.)),
                "{long:?}"
            );
        }
    }

    #[test]
    fn only_whole_words_are_settled() {
        // Even tokens start a word.
        let starts = |t: u32| t.is_multiple_of(2);
        assert_eq!(agreed(&[2, 4, 5, 6], &[2, 4, 5, 8], 0, starts), 3);
        // The word 4 5 may go on.
        assert_eq!(agreed(&[2, 4, 5, 6], &[2, 4, 5, 7], 0, starts), 1);
        assert_eq!(agreed(&[2, 4, 5], &[2, 4, 5], 0, starts), 1);
        // What is settled stays settled.
        assert_eq!(agreed(&[2, 4, 5], &[2, 4, 5], 2, starts), 2);
        assert_eq!(agreed(&[], &[2, 4], 0, starts), 0);
    }

    /// Pushes sound in packets. Returns how many samples came before the first sound, and that everything after them was kept.
    fn onset(sound: &[f32], packet: usize) -> usize {
        let mut onset = Onset::default();
        for (i, part) in sound.chunks(packet).enumerate() {
            if let Some((quiet, kept)) = onset.push(part) {
                let end = (i * packet + packet).min(sound.len());
                assert_eq!(kept, sound[end - kept.len()..end]);
                assert!(quiet <= LEAD * Pauses::STEP);
                return end - kept.len() + quiet;
            }
            assert!(onset.samples.len() < (LEAD + 1) * Pauses::STEP);
        }
        panic!("nothing heard");
    }

    #[test]
    fn a_turn_begins_with_its_first_sound() {
        let mut seed = 3;
        let sound = [noise(3., 0.0005, &mut seed), noise(1., 0.05, &mut seed)].concat();
        // The size of the packets makes no difference.
        for packet in [37, 1600, sound.len()] {
            assert_eq!(onset(&sound, packet), 3 * RATE);
        }
    }

    #[test]
    fn a_word_that_starts_at_the_end_of_a_packet_is_whole() {
        const PACKET: usize = RATE / 10;
        let mut seed = 5;
        for early in [1, 2, 8, 16, 48, 80, 159, 160, 161, 320] {
            let (mut sound, start) = (noise(1.5, 0.0005, &mut seed), 5 * PACKET - early);
            let word = noise(0.3, 0.2, &mut seed);
            sound[start..start + word.len()].copy_from_slice(&word);
            let at = onset(&sound, PACKET);
            // Less than half a millisecond may be missing, and not more than one step is too much.
            assert!(
                at < start + 8 && at + Pauses::STEP > start,
                "{early} samples: at {at}, not {start}"
            );
            assert_eq!(at, onset(&sound, sound.len()));
        }
    }

    #[test]
    fn the_quiet_before_a_turn_comes_back() {
        let bands = 128;
        let mel = mel::Mel::new(bands);
        let mut seed = 7;
        let sound = [noise(0.5, 0.0005, &mut seed), noise(1., 0.05, &mut seed)].concat();
        let energy = |sound: &[f32]| {
            let mut sound = sound.to_vec();
            mel::emphasize(&mut sound, None);
            let count = mel::frames(sound.len());
            let mut rows = vec![0.; count * bands];
            mel.log_energy(&sound, 0, 0..count, &mut rows);
            rows
        };
        let quiet = 50 * Pauses::STEP;
        let turn = energy(&sound[quiet..]);
        let all = energy(&sound);
        assert!(with_quiet(&mel, bands, &sound[..quiet + EDGE], quiet, turn.clone()) == all);
        assert!(turn[..2 * bands] != all[50 * bands..52 * bands] && turn[2 * bands..] == all[52 * bands..]);
        // Too little of the turn, or no quiet at all: nothing to put in front.
        assert!(with_quiet(&mel, bands, &sound[..quiet], quiet, turn.clone()) == turn);
        assert!(with_quiet(&mel, bands, &[], 0, turn.clone()) == turn);
    }

    #[test]
    fn frames_are_complete_when_their_window_is() {
        for t in 0..5 {
            let end = t * mel::HOP + mel::REACH;
            assert_eq!(complete(end), t + 1);
            assert_eq!(complete(end - 1), t);
        }
        assert_eq!(complete(0), 0);
    }
}

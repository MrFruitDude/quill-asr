//! Text while somebody is still speaking.
//!
//! A turn is what is said between two end-of-turn marks. While it lasts, the encoder works in steps. A step computes all
//! frames that are still open, and those with enough sound behind them become final.
//!
//! - **The final text.** The lower half of the layers can work that way without harm. The upper half needs the whole turn. So
//!   its input is kept for every final frame, and when the speaker pauses, the upper half runs over the whole turn
//!   ([`Call::job`]). That can start before anybody knows that the turn is over. If the text ends although there is speech
//!   that it never looked at, it is thrown away, and a full pass over the turn replaces it ([`Call::whole_job`]).
//! - **Early words.** They come from steps through all layers ([`Call::early`]). After a pause in a long turn the upper half
//!   and the text start afresh.
//!
//! A [`Call`] holds only what one conversation has to remember. The working memory is in a [`Session`], which any number of
//! calls on the same thread can share. The rules and numbers are those of the simulator that the measurements were made with.
use crate::audio::RATE;
use crate::encoder::{self, MELS, Past};
use crate::mel::{self, Level};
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
/// Early words start afresh after this many quiet steps of 10 ms.
const REST: usize = 30;

/// What a listener could read by now, from the start of the turn on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Early {
    /// Two passes in a row agreed on this. It does not change until the final text.
    pub settled: String,
    /// The rest, which may still change. It follows `settled` directly and brings its own space.
    pub open: String,
}

pub struct Call<'a> {
    model: &'a Model,
    prompt: Vec<u32>,
    spaced: Option<bool>,
    steps: Steps,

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
    pub alarms: Alarms,

    lower: Past,
    /// What the lower half gave for every final frame.
    middle: Vec<f32>,

    upper: Past,
    /// The frame where the early words last started afresh, and the encoder's output for final and open frames since then.
    begun: usize,
    encoded: Vec<f32>,
    open: Vec<f32>,
    /// Frames that the last step saw.
    seen: usize,
    /// Early words from before that.
    said: Vec<String>,
    /// What the last pass wrote, and how much of it is settled.
    tokens: Vec<u32>,
    settled: usize,
}

/// How often a text from the upper half alone was wrong and a full pass had to replace it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Alarms {
    /// It ended although there was speech that it had never looked at.
    pub unheard: usize,
    /// It said more than anybody can say in that time.
    pub too_much: usize,
}

impl Alarms {
    fn count(&mut self, alarm: Alarm) {
        match alarm {
            Alarm::Unheard => self.unheard += 1,
            Alarm::TooMuch => self.too_much += 1,
        }
    }

    /// Those since `before`.
    pub fn since(self, before: Alarms) -> Alarms {
        Alarms {
            unheard: self.unheard - before.unheard,
            too_much: self.too_much - before.too_much,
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
}

/// The work for a final text, separate from the call, so that another thread can do it while the call goes on listening.
pub struct Job {
    work: Work,
    prompt: Vec<u32>,
    heard: usize,
    /// For every frame, how many frames with speech come after it.
    after: Vec<u16>,
    /// More tokens than this cannot be right.
    most: usize,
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
        // One token more than allowed is enough to know.
        let most = if partly { self.most + 1 } else { usize::MAX };
        let (tokens, farthest) = session.answer(&[&encoded], self.prompt.clone(), most, stop)?;
        done.tokens = strip(tokens, self.prompt.len(), model.config.end_token);
        let unheard = self.after.get(farthest).copied().unwrap_or(0);
        if partly && done.tokens.len() > self.most {
            done.alarm = Some(Alarm::TooMuch);
        } else if partly && unheard >= UNHEARD {
            done.alarm = Some(Alarm::Unheard);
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
            samples: Vec::new(),
            start: 0,
            heard: 0,
            energy: Vec::new(),
            pauses: Pauses::new(steps.pause),
            flat: true,
            parts: Vec::new(),
            ready: None,
            alarms: Alarms::default(),
            lower: Past::new(size, 0..lower),
            middle: Vec::new(),
            upper: Past::new(size, lower..size.layers),
            begun: 0,
            encoded: Vec::new(),
            open: Vec::new(),
            seen: 0,
            said: Vec::new(),
            tokens: Vec::new(),
            settled: 0,
        })
    }

    /// Takes in new sound (16,000 samples per second, -1 to 1). This is cheap. Returns true if the speaker has just paused:
    /// a good moment for a [`Call::job`].
    pub fn push(&mut self, samples: &[f32]) -> bool {
        self.samples.extend_from_slice(samples);
        self.heard += samples.len();
        let bands = self.model.config.mels;
        let (done, whole) = (self.energy.len() / bands, complete(self.heard));
        if whole > done {
            let mut rows = std::mem::take(&mut self.energy);
            rows.resize(whole * bands, 0.);
            self.log_energy(self.heard, done..whole, &mut rows[done * bands..]);
            let changed = |row: &[f32]| row.iter().zip(&rows).any(|(a, b)| (a - b).abs() > 1e-3);
            self.flat = self.flat && !rows[done * bands..].chunks_exact(bands).any(changed);
            self.energy = rows;
        }
        // Up to 30 s only the edge of the next frame is needed. After that the turn may have to be cut, anywhere, and the last
        // frame before a cut is computed again.
        let next = (whole * mel::HOP).min(chunk::EARLIEST - mel::HOP);
        let needed = next.saturating_sub(mel::REACH + 1);
        if needed > self.start {
            self.samples.drain(..needed - self.start);
            self.start = needed;
        }

        let mut paused = false;
        for &x in samples {
            match self.pauses.next(x) {
                Some(Change::Paused) => paused = true,
                Some(Change::Speaking) => {
                    (paused, self.ready) = (false, None);
                }
                None => {}
            }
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

    fn job_until(&mut self, end: usize, whole: bool, session: &mut Session, stop: &AtomicBool) -> Option<Job> {
        let energy = self.energy_until(end);
        let count = mel::frames(end);
        let (t, width) = (encoder::frames(count), self.model.encoder.size.width);
        // The deviation of a single frame does not exist, and that of digital silence is zero: the features would be noise.
        let work = if count < 2 || self.flat {
            Work::Nothing
        } else if whole {
            Work::Whole(energy)
        } else {
            let known = t.min(self.lower.frames());
            let mut middle = Vec::with_capacity(t * width);
            middle.extend_from_slice(&self.middle[..known * width]);
            if known < t {
                let (rows, layers) = (self.lower.first() * MELS..count, 0..self.model.encoder.lower());
                let past = Some((&mut self.lower, 0));
                middle.extend(listen(session, &energy, rows, layers, past, stop)?);
            }
            Work::Upper(middle)
        };
        Some(Job {
            work,
            prompt: self.prompt.clone(),
            heard: end,
            after: self.pauses.speech_after(count),
            most: MOST + MOST * self.pauses.speech(count) / 100,
        })
    }

    /// Everything for the final text of the turn so far. This runs the lower half for the frames that are still open, 3 s at
    /// most. The rest is in the job. Give its result back with [`Call::keep`]. Returns nothing if `stop` was set.
    pub fn job(&mut self, session: &mut Session, stop: &AtomicBool) -> Option<Job> {
        self.job_until(self.heard, self.steps.whole, session, stop)
    }

    /// The same as a full pass, as for a finished clip.
    pub fn whole_job(&mut self, session: &mut Session) -> Option<Job> {
        self.job_until(self.heard, true, session, &NEVER)
    }

    /// Keeps a finished job in case the turn ends in this pause. If the speaker has gone on, it is dropped. Returns false if the
    /// text is wrong and a [`Call::whole_job`] should take its place.
    pub fn keep(&mut self, done: Done) -> bool {
        if let Some(alarm) = done.alarm {
            self.alarms.count(alarm);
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
        let text = self.pass(end, session);
        let rest = self.samples.split_off(end - self.start);
        self.clear();
        self.parts.push(text);
        self.push(&rest);
    }

    /// The turn is over: its final text. The call is ready for the next turn.
    pub fn finish(&mut self, session: &mut Session) -> String {
        while self.too_long() {
            self.cut(session);
        }
        let last = match self.ready.take() {
            Some(tokens) => self.model.tokenizer.decode(&tokens),
            None => self.pass(self.heard, session),
        };
        self.clear();
        let mut parts = std::mem::take(&mut self.parts);
        parts.push(last);
        tokenizer::join(&parts, self.spaced)
    }

    fn pass(&mut self, end: usize, session: &mut Session) -> String {
        let whole = self.steps.whole;
        let mut run = |whole, session: &mut Session| self.job_until(end, whole, session, &NEVER)?.run(session, &NEVER);
        let mut done = run(whole, session);
        if let Some(alarm) = done.as_ref().and_then(|d| d.alarm) {
            done = run(true, session);
            self.alarms.count(alarm);
        }
        done.map_or(String::new(), |d| self.model.tokenizer.decode(&d.tokens))
    }

    /// Forgets the sound, but not the texts of parts that are done.
    fn clear(&mut self) {
        self.samples.clear();
        (self.start, self.heard, self.seen) = (0, 0, 0);
        self.energy = Vec::new();
        self.pauses = Pauses::new(self.steps.pause);
        self.flat = true;
        self.ready = None;
        self.lower.restart(0);
        self.middle = Vec::new();
        self.said.clear();
        self.refresh(0);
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
        let (there, first, block) = (self.there(), self.lower.frames(), self.steps.block);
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
        let look = peek || (self.resting() && there > last && speech > 0.);
        (self.steps.words && look).then_some((there, 0))
    }

    /// The early words go back far enough, and nobody is speaking.
    fn resting(&self) -> bool {
        self.steps.words
            && self.steps.stretch > 0
            && self.there() >= self.begun + self.steps.stretch
            && self.pauses.quiet >= REST
    }

    /// Whether [`Call::early`], or [`Call::advance`] without early words, has something to do.
    pub fn due(&self) -> bool {
        self.next().is_some() || self.resting()
    }

    /// The lower half over all frames up to `seen`. The first `keep` new ones become final.
    fn step(&mut self, seen: usize, keep: usize, session: &mut Session) -> Option<Vec<f32>> {
        let (rows, layers) = (self.lower.first() * MELS..seen * MELS, 0..self.model.encoder.lower());
        let open = listen(
            session,
            &self.energy,
            rows,
            layers,
            Some((&mut self.lower, keep)),
            &NEVER,
        )?;
        let width = self.model.encoder.size.width;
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
        // Steps without early words have gone on without the upper half.
        if self.upper.frames() < self.lower.frames() {
            self.refresh(self.lower.frames());
        }
        let resting = self.resting();
        let mut stepped = false;
        while let Some((seen, keep)) = self.next() {
            let first = self.lower.frames();
            let open = self.step(seen, keep, session)?;
            // After a fresh start the upper half may begin later than the open frames.
            let from = self.upper.frames();
            self.open.clear();
            if seen > from {
                let kept = (first + keep).saturating_sub(from);
                let past = Some((&mut self.upper, kept));
                let x = session.climb(&open[(from - first) * width..], lower..all, past, &NEVER)?;
                self.encoded.extend_from_slice(&x[..kept * width]);
                self.open.extend_from_slice(&x[kept * width..]);
            }
            stepped = true;
        }
        if !stepped && !resting {
            return None;
        }
        if stepped && self.encoded.len() + self.open.len() > 0 {
            self.rewrite(session)?;
        }

        let decode = |tokens: &[u32]| self.model.tokenizer.decode(tokens);
        let whole = decode(&self.tokens);
        let mut settled = match resting {
            true => whole.clone(),
            false => decode(&self.tokens[..self.settled]),
        };
        // Half of a character may stand at the border. Then the last word is not settled after all.
        if !whole.starts_with(&settled) {
            settled.clear();
        }
        let mut parts = [&self.parts[..], &self.said[..], &[settled]].concat();
        let settled = tokenizer::join(&parts, self.spaced);
        *parts.last_mut()? = whole.clone();
        let text = tokenizer::join(&parts, self.spaced);
        if resting {
            self.said.push(whole);
            // Somewhere in the pause, but not before what the lower half can still give.
            let middle = self.there() - self.pauses.quiet / 2 / MELS;
            self.refresh(middle.max(self.lower.frames()));
        }
        Some(Early {
            open: text.strip_prefix(&settled).unwrap_or_default().to_owned(),
            settled,
        })
    }

    /// Writes the early words again. What is settled is only read, in one go.
    fn rewrite(&mut self, session: &mut Session) -> Option<()> {
        let mut tokens = self.prompt.clone();
        tokens.extend_from_slice(&self.tokens[..self.settled]);
        let (tokens, _) = session.answer(&[&self.encoded, &self.open], tokens, usize::MAX, &NEVER)?;
        let tokens = strip(tokens, self.prompt.len(), self.model.config.end_token);
        let same = tokens.iter().zip(&self.tokens).take_while(|(a, b)| a == b).count();
        // The last token they share may be the beginning of a word that goes on differently.
        self.settled = self.settled.max(same.saturating_sub(1));
        self.tokens = tokens;
        Some(())
    }

    /// Bytes this call holds on to.
    pub fn memory(&self) -> usize {
        let floats = [&self.samples, &self.energy, &self.middle, &self.encoded, &self.open];
        let floats: usize = floats.iter().map(|v| v.capacity()).sum();
        4 * floats + self.lower.memory() + self.upper.memory()
    }
}

/// Frames of 10 ms whose sound is complete: frame t needs the 200 samples after sample 160 t.
fn complete(samples: usize) -> usize {
    (samples + mel::HOP).saturating_sub(mel::REACH) / mel::HOP
}

/// Only the tokens after the prompt, without the end.
fn strip(mut tokens: Vec<u32>, prompt: usize, end: u32) -> Vec<u32> {
    if tokens.last() == Some(&end) {
        tokens.pop();
    }
    tokens.split_off(prompt)
}

/// Tells speech from pauses by the energy of every 10 ms, against a slowly falling level of speech and a slowly rising one of
/// noise.
pub struct Pauses {
    sum: f64,
    count: usize,
    /// The levels of the last two steps, the newest first.
    last: Option<[f64; 2]>,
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
    Speaking,
}

impl Pauses {
    const STEP: usize = RATE / 100;

    pub fn new(least: usize) -> Pauses {
        Pauses {
            least,
            sum: 0.,
            count: 0,
            last: None,
            peak: -90.,
            floor: None,
            quiet: 0,
            heard: false,
            clear: None,
            loud: Vec::new(),
        }
    }

    fn next(&mut self, x: f32) -> Option<Change> {
        self.sum += f64::from(x) * f64::from(x);
        self.count += 1;
        if self.count < Pauses::STEP {
            return None;
        }
        let level = 10. * (self.sum / Pauses::STEP as f64 + 1e-9).log10();
        (self.sum, self.count) = (0., 0);
        let [one, two] = self.last.unwrap_or([level; 2]);
        self.last = Some([level, one]);
        let smooth = (level + one + two) / 3.;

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
            let changed = self.quiet > 0;
            (self.quiet, self.heard) = (0, true);
            changed.then_some(Change::Speaking)
        }
    }

    /// Takes in new sound. Returns true if somebody began to speak again.
    pub fn resumed(&mut self, samples: &[f32]) -> bool {
        // Only the calls themselves need to know every step.
        self.loud.clear();
        let mut resumed = false;
        for &x in samples {
            resumed |= matches!(self.next(x), Some(Change::Speaking));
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
                Some(Change::Speaking) => found.push((false, i as f32 / RATE as f32)),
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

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
    /// Early words also come every so many frames in between, without anything becoming final. 0 for never.
    pub peek: usize,
    /// Early words start afresh in a pause once they go back this far. 0 for never.
    pub stretch: usize,
    /// Take the final text from a full pass over the turn, as for a finished clip.
    pub whole: bool,
}

impl Default for Steps {
    fn default() -> Steps {
        Steps {
            block: 24,
            ahead: 12,
            peek: 12,
            stretch: 100,
            whole: false,
        }
    }
}

/// Nothing becomes final before this many steps of 10 ms with speech: the level of a silent start is not that of the turn.
const CLEAR: usize = 200;
/// A text that ends while this many frames with speech were never looked at is wrong.
const UNHEARD: u16 = 15;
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
    /// Final texts of the parts of a turn that was too long for one pass.
    parts: Vec<String>,
    /// The text of everything up to a pause that still lasts.
    ready: Option<Vec<u32>>,
    /// How often a text had to be thrown away because it missed something.
    pub alarms: usize,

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

/// The work for a final text, separate from the call, so that another thread can do it while the call goes on listening.
pub struct Job {
    work: Work,
    prompt: Vec<u32>,
    heard: usize,
    /// For every frame, how many frames with speech come after it.
    after: Vec<u16>,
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
    missed: bool,
}

impl Job {
    /// Returns nothing if `stop` was set before the end, for example because the speaker went on.
    pub fn run(self, session: &mut Session, stop: &AtomicBool) -> Option<Done> {
        let model = session.model;
        let (lower, all) = (model.encoder.lower(), model.encoder.size.layers);
        let mut done = Done {
            tokens: Vec::new(),
            heard: self.heard,
            missed: false,
        };
        let encoded = match &self.work {
            Work::Nothing => return Some(done),
            Work::Upper(middle) => session.climb(middle, lower..all, None, stop)?.to_vec(),
            Work::Whole(energy) => {
                let count = energy.len() / model.config.mels;
                listen(session, energy, 0..count, 0..all, None, stop)?
            }
        };
        let (tokens, farthest) = session.answer(&[&encoded], self.prompt.clone(), stop)?;
        done.tokens = strip(tokens, self.prompt.len(), model.config.end_token);
        let unheard = self.after.get(farthest).copied().unwrap_or(0);
        done.missed = matches!(self.work, Work::Upper(_)) && unheard >= UNHEARD;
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
            pauses: Pauses::default(),
            parts: Vec::new(),
            ready: None,
            alarms: 0,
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

    /// Nobody has spoken for 0.2 s.
    pub fn in_pause(&self) -> bool {
        self.pauses.quiet >= Pauses::LEAST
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

    fn job_until(&mut self, end: usize, whole: bool, session: &mut Session) -> Job {
        let energy = self.energy_until(end);
        let count = mel::frames(end);
        let (t, width) = (encoder::frames(count), self.model.encoder.size.width);
        // The deviation of a single frame does not exist.
        let work = if count < 2 {
            Work::Nothing
        } else if whole {
            Work::Whole(energy)
        } else {
            let known = t.min(self.lower.frames());
            let mut middle = Vec::with_capacity(t * width);
            middle.extend_from_slice(&self.middle[..known * width]);
            if known < t {
                let (rows, layers) = (self.lower.first() * MELS..count, 0..self.model.encoder.lower());
                let open = listen(session, &energy, rows, layers, Some((&mut self.lower, 0)), &NEVER);
                middle.extend(open.unwrap_or_default());
            }
            Work::Upper(middle)
        };
        Job {
            work,
            prompt: self.prompt.clone(),
            heard: end,
            after: self.pauses.speech_after(count),
        }
    }

    /// Everything for the final text of the turn so far. This runs the lower half for the frames that are still open, 3 s at
    /// most. The rest is in the job. Give its result back with [`Call::keep`].
    pub fn job(&mut self, session: &mut Session) -> Job {
        self.job_until(self.heard, self.steps.whole, session)
    }

    /// The same as a full pass, as for a finished clip.
    pub fn whole_job(&mut self, session: &mut Session) -> Job {
        self.job_until(self.heard, true, session)
    }

    /// Keeps a finished job in case the turn ends in this pause. If the speaker has gone on, it is dropped. Returns false if the
    /// text missed something and a [`Call::whole_job`] should take its place.
    pub fn keep(&mut self, done: Done) -> bool {
        if done.missed {
            self.alarms += 1;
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
        let mut done = self.job_until(end, self.steps.whole, session).run(session, &NEVER);
        if done.as_ref().is_some_and(|d| d.missed) {
            self.alarms += 1;
            done = self.job_until(end, true, session).run(session, &NEVER);
        }
        done.map_or(String::new(), |d| self.model.tokenizer.decode(&d.tokens))
    }

    /// Forgets the sound, but not the texts of parts that are done.
    fn clear(&mut self) {
        self.samples.clear();
        (self.start, self.heard, self.seen) = (0, 0, 0);
        self.energy = Vec::new();
        self.pauses = Pauses::default();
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
        let (there, first) = (self.there(), self.lower.frames());
        let (full, last) = (first + self.steps.block + self.steps.ahead, self.seen.max(first));
        let peek = self.steps.peek > 0 && there >= last + self.steps.peek;
        if there >= full && self.pauses.speech() >= CLEAR {
            Some((full, self.steps.block))
        } else if peek || (self.resting() && there > last) {
            // Of several looks that are due, only the last one tells something new.
            Some((there, 0))
        } else {
            None
        }
    }

    /// The early words go back far enough, and nobody is speaking.
    fn resting(&self) -> bool {
        self.steps.stretch > 0 && self.there() >= self.begun + self.steps.stretch && self.pauses.quiet >= REST
    }

    /// Whether [`Call::early`] has something to do.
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
        let (tokens, _) = session.answer(&[&self.encoded, &self.open], tokens, &NEVER)?;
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
    last: [f64; 2],
    peak: f64,
    floor: Option<f64>,
    /// Quiet steps of 10 ms in a row.
    quiet: usize,
    /// There was speech since the last pause.
    heard: bool,
    /// For every step, whether it was speech.
    loud: Vec<bool>,
}

enum Change {
    Paused,
    Speaking,
}

impl Default for Pauses {
    fn default() -> Pauses {
        Pauses {
            sum: 0.,
            count: 0,
            last: [0.; 2],
            peak: -90.,
            floor: None,
            quiet: 0,
            heard: false,
            loud: Vec::new(),
        }
    }
}

impl Pauses {
    /// A pause is noticed after 0.2 s.
    const LEAST: usize = 20;
    const STEP: usize = RATE / 100;

    fn next(&mut self, x: f32) -> Option<Change> {
        self.sum += f64::from(x) * f64::from(x);
        self.count += 1;
        if self.count < Pauses::STEP {
            return None;
        }
        let level = 10. * (self.sum / Pauses::STEP as f64 + 1e-9).log10();
        (self.sum, self.count) = (0., 0);
        let smooth = (level + self.last[0] + self.last[1]) / 3.;
        self.last = [level, self.last[0]];

        self.peak = smooth.max(self.peak - 0.03);
        let floor = self.floor.map_or(smooth, |f| smooth.min(f + 0.02));
        self.floor = Some(floor);
        let line = (floor + (0.35 * (self.peak - floor)).max(6.)).min(self.peak - 15.);
        self.loud.push(smooth >= line);
        if smooth < line {
            self.quiet += 1;
            (self.quiet == Pauses::LEAST && self.heard).then_some(Change::Paused)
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

    /// Steps with speech so far.
    fn speech(&self) -> usize {
        self.loud.iter().filter(|&&l| l).count()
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
        self.quiet >= Pauses::LEAST + samples / Pauses::STEP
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
        let mut pauses = Pauses::default();
        let mut found = Vec::new();
        for (i, &x) in sound.concat().iter().enumerate() {
            match pauses.next(x) {
                Some(Change::Paused) => found.push((true, i as f32 / RATE as f32)),
                Some(Change::Speaking) => found.push((false, i as f32 / RATE as f32)),
                None => {}
            }
        }
        // The first steps of a turn look loud, as in the simulator, so a quiet start counts as a pause too.
        let paused: Vec<f32> = found.iter().filter(|f| f.0 && f.1 > 1.).map(|f| f.1).collect();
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

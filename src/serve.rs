//! Live calls over standard input and output, any number at once in one process.
//!
//! Input: frames with a header of three 32-bit numbers, little-endian (call, kind, bytes), and then the bytes. Kind 0 is sound
//! (16-bit samples, 16 kHz, mono), 1 the end of a turn, 2 the end of a call. Output: one line of JSON per event, `ready` once
//! the model is loaded, `partial` with the whole text of the turn so far, and `final` exactly once per turn.
use quill::audio::RATE;
use quill::live::{Alarms, Call, Pauses, Steps};
use quill::{Model, Request, Result, Session};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, TryRecvError, channel};

enum Event {
    /// The flag is set when the speaker goes on after a pause.
    Sound(Vec<f32>, Arc<AtomicBool>),
    TurnEnd,
    CallEnd,
}

struct Line<'a> {
    call: Call<'a>,
    turn: usize,
    /// The speaker has paused and nobody has prepared the final text yet.
    paused: bool,
    resumed: Arc<AtomicBool>,
    /// The last early words that were sent.
    shown: String,
    /// Alarms up to the end of the last turn.
    alarms: Alarms,
}

/// `steady` is for tests: do all work that is due after every packet, however fast they come, as if there were always time.
pub fn serve(model: &Model, session: &mut Session, request: &Request, steps: Steps, steady: bool) -> Result<()> {
    say(&json!({"ready": true}))?;
    let (sender, events) = channel();
    let reader = std::thread::spawn(move || read(&sender, steps.pause));
    let mut lines: BTreeMap<u32, Line> = BTreeMap::new();
    // The call that last had its turn with early words.
    let mut last = 0u32;
    loop {
        // While there is work that can wait, only look whether something has come in.
        let event = match lines.values().any(Line::busy) {
            true => match events.try_recv() {
                Ok(event) => Some(event),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => break,
            },
            false => match events.recv() {
                Ok(event) => Some(event),
                Err(_) => break,
            },
        };
        match event {
            Some((id, event)) => {
                handle(id, event, model, session, request, steps, &mut lines)?;
                while steady && lines.values().any(Line::busy) {
                    work(&mut lines, &mut last, steps.words, session)?;
                }
            }
            None => work(&mut lines, &mut last, steps.words, session)?,
        }
    }
    reader.join().map_err(|_| "reading failed")?
}

impl Line<'_> {
    /// There is something to do before more sound comes in.
    fn busy(&self) -> bool {
        self.paused || self.call.too_long() || self.call.due()
    }
}

/// One piece of the work that can wait. First what a final text will need.
fn work(lines: &mut BTreeMap<u32, Line>, last: &mut u32, words: bool, session: &mut Session) -> Result<()> {
    if let Some(line) = lines.values_mut().find(|l| l.call.too_long()) {
        line.call.cut(session);
        return Ok(());
    }
    if let Some(line) = lines.values_mut().find(|l| l.paused) {
        prepare(line, session);
        return Ok(());
    }
    // For early words the calls take turns.
    let mut due = lines.iter().filter(|(_, l)| l.call.due()).map(|(&id, _)| id);
    let Some(first) = due.next() else { return Ok(()) };
    let id = if first > *last {
        first
    } else {
        due.find(|id| id > last).unwrap_or(first)
    };
    *last = id;
    let Some(line) = lines.get_mut(&id) else { return Ok(()) };
    if !words {
        line.call.advance(session);
    } else if let Some(early) = line.call.early(session) {
        let text = early.settled.clone() + &early.open;
        if text != line.shown {
            say(&json!({"call": id, "turn": line.turn, "kind": "partial", "text": text, "settled": early.settled}))?;
            line.shown = text;
        }
    }
    Ok(())
}

fn handle<'a>(
    id: u32,
    event: Event,
    model: &'a Model,
    session: &mut Session,
    request: &Request,
    steps: Steps,
    lines: &mut BTreeMap<u32, Line<'a>>,
) -> Result<()> {
    if let std::collections::btree_map::Entry::Vacant(place) = lines.entry(id) {
        place.insert(Line {
            call: Call::new(model, request, steps)?,
            turn: 0,
            paused: false,
            resumed: Arc::default(),
            shown: String::new(),
            alarms: Alarms::default(),
        });
    }
    let Some(line) = lines.get_mut(&id) else { return Ok(()) };
    match event {
        Event::Sound(samples, resumed) => {
            line.resumed = resumed;
            line.paused = line.call.push(&samples) || (line.paused && line.call.in_pause());
        }
        Event::TurnEnd => {
            let text = line.call.finish(session);
            let alarms = line.call.alarms.since(line.alarms);
            line.alarms = line.call.alarms;
            say(
                &json!({"call": id, "turn": line.turn, "kind": "final", "text": text, "alarms": alarms.all(),
                "unheard": alarms.unheard, "too_much": alarms.too_much}),
            )?;
            line.turn += 1;
            line.paused = false;
            line.shown.clear();
        }
        Event::CallEnd => {
            lines.remove(&id);
        }
    }
    Ok(())
}

/// Prepares the final text in a pause, until it is ready or the speaker goes on.
fn prepare(line: &mut Line, session: &mut Session) {
    line.paused = false;
    // Early words that start afresh need this text even if the speaker goes on.
    let resumed = match line.call.stale() {
        true => Arc::default(),
        false => line.resumed.clone(),
    };
    let done = line
        .call
        .job(session, &resumed)
        .and_then(|job| job.run(session, &resumed));
    if done.is_some_and(|done| !line.call.keep(done))
        && let Some(done) = line.call.whole_job(session).and_then(|job| job.run(session, &resumed))
    {
        line.call.keep(done);
    }
}

fn say(line: &serde_json::Value) -> Result<()> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}")?;
    Ok(out.flush()?)
}

/// Reads frames until the input ends. It also listens for speech after a pause, so that work which has become useless stops at
/// once, even while its packets still wait.
fn read(events: &Sender<(u32, Event)>, pause: usize) -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut calls: BTreeMap<u32, (Pauses, Arc<AtomicBool>)> = BTreeMap::new();
    let mut head = [0; 12];
    loop {
        match input.read_exact(&mut head) {
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            other => other?,
        }
        let [id, kind, bytes] = [0, 4, 8].map(|i| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]));
        if bytes as usize > 60 * 2 * RATE {
            return Err(format!("a frame of {bytes} bytes").into());
        }
        let mut data = vec![0; bytes as usize];
        input.read_exact(&mut data)?;
        let event = match kind {
            0 => {
                let samples = data.as_chunks::<2>().0;
                let samples: Vec<f32> = samples
                    .iter()
                    .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.)
                    .collect();
                let fresh = || (Pauses::new(pause), Arc::default());
                let (pauses, flag) = calls.entry(id).or_insert_with(fresh);
                if pauses.resumed(&samples) {
                    // Whoever still works for the pause before this keeps the old flag, and everything later gets a new one.
                    flag.store(true, Ordering::Relaxed);
                    *flag = Arc::default();
                }
                Event::Sound(samples, flag.clone())
            }
            1 => {
                calls.remove(&id);
                Event::TurnEnd
            }
            2 => {
                calls.remove(&id);
                Event::CallEnd
            }
            _ => return Err(format!("a frame of kind {kind}").into()),
        };
        if events.send((id, event)).is_err() {
            return Ok(());
        }
    }
}

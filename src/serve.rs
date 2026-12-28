//! Live calls over standard input and output, any number at once in one process.
//!
//! Input: frames with a header of three 32-bit numbers, little-endian (call, kind, bytes), and then the bytes. Kind 0 is sound
//! (16-bit samples, 16 kHz, mono), 1 the end of a turn, 2 the end of a call. Output: one line of JSON per event, `ready` once
//! the model is loaded, `partial` with the whole text of the turn so far, and `final` exactly once per turn.
use quill::audio::RATE;
use quill::live::{Call, Pauses, Steps};
use quill::{Model, Request, Result, Session};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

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
}

pub fn serve(model: &Model, session: &mut Session, request: &Request, steps: Steps) -> Result<()> {
    say(&json!({"ready": true}))?;
    let (sender, events) = channel();
    let reader = std::thread::spawn(move || read(&sender));
    let mut lines: BTreeMap<u32, Line> = BTreeMap::new();
    let mut last = 0u32;
    while let Some((id, event)) = next(
        &events,
        lines.values().any(|l| l.paused || l.call.too_long() || l.call.due()),
    ) {
        if let Some(event) = event {
            handle(id, event, model, session, request, steps, &mut lines)?;
            continue;
        }
        // Nothing new has come in: time for the work that can wait. First what a final text will need.
        if let Some(line) = lines.values_mut().find(|l| l.call.too_long()) {
            line.call.cut(session);
        } else if let Some(line) = lines.values_mut().find(|l| l.paused) {
            prepare(line, session);
        } else {
            // The calls take turns.
            let due = |l: &Line| l.call.due();
            let id = lines
                .range(last.saturating_add(1)..)
                .chain(lines.range(..=last))
                .find(|(_, l)| due(l))
                .map(|(&id, _)| id);
            let Some(id) = id else { continue };
            last = id;
            if let Some(line) = lines.get_mut(&id)
                && let Some(early) = line.call.early(session)
            {
                say(
                    &json!({"call": id, "turn": line.turn, "kind": "partial", "text": early.settled.clone() + &early.open, "settled": early.settled}),
                )?;
            }
        }
    }
    reader.join().map_err(|_| "reading failed")?
}

/// The next event, or `None` for the event if there is none and `work` can be done meanwhile. Ends when the input has ended.
fn next(events: &Receiver<(u32, Event)>, work: bool) -> Option<(u32, Option<Event>)> {
    if work {
        match events.try_recv() {
            Ok((id, event)) => Some((id, Some(event))),
            Err(std::sync::mpsc::TryRecvError::Empty) => Some((0, None)),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
        }
    } else {
        events.recv().ok().map(|(id, event)| (id, Some(event)))
    }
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
            say(&json!({"call": id, "turn": line.turn, "kind": "final", "text": text}))?;
            line.turn += 1;
            line.paused = false;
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
    let job = line.call.job(session);
    let Some(done) = job.run(session, &line.resumed) else {
        return;
    };
    if !line.call.keep(done) {
        let job = line.call.whole_job(session);
        if let Some(done) = job.run(session, &line.resumed) {
            line.call.keep(done);
        }
    }
}

fn say(line: &serde_json::Value) -> Result<()> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}")?;
    Ok(out.flush()?)
}

/// Reads frames until the input ends. It also listens for speech after a pause, so that work which has become useless stops at
/// once, even while its packets still wait.
fn read(events: &Sender<(u32, Event)>) -> Result<()> {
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
                let (pauses, flag) = calls.entry(id).or_default();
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

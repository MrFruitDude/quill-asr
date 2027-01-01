mod serve;

use quill::audio::{RATE, Wav};
use quill::kernels::Format;
use quill::live::{Call, Steps};
use quill::sounds::{Reader, Sound};
use quill::{Heard, Model, PARTS, Profile, Request, Result, Session, Trace, Transcript, Word, Worker, small};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const USAGE: &str = "\
usage: quill --model FILE_OR_FOLDER [options] clip.wav ...
       quill --model FOLDER --bits 8 --pack FILE     writes a file that loads at once and is shared by processes
       quill --model PORTABLE --shrink FILE          the same portable file in fewer bytes; --pack and --model take it too
       quill --model SMALL --restore FILE            and back, byte for byte

  --language en     two letters, or auto (default), for the clips after it
  --clean           leave out hesitations and repetitions in the clips after it
  --verbatim        write down everything again (default)
  --threads 1       threads for the encoder
  --bits 32         32, 8 or 4 bits per weight, for a folder
  --share 0.80      similar neighbouring frames share their feed-forward: less work, slightly other texts (not live)
  --memory 64       run in about so many MiB, weights included: they are read from the disk when they are needed, and what fits
                    stays. The same texts. Needs a file from --pack (not live). The Nano model needs at least 32, or 44 with
                    several threads, and takes more time below about 55 (long recordings: 90). The small model needs 36 on
                    Linux, and about one more for every further thread. It takes no more time from 74 on. Other systems do not give
                    memory back at once, so there it needs all of that
  --beam 4          the small model: follow so many texts at once. 1 is a little faster and makes more mistakes
  --json            one line of JSON per clip
  --sounds FILE     on trial, made for meetings: also hear laughs and coughs, and put [laughs] and [coughs] between the words. FILE
                    holds the small network for it. With --json: the sounds and the words with their times. Live calls: only the
                    sounds, and only with --json. The words do not change
  --delivery        finished clips: also measure how it was said, and put tags such as [whispers], [louder] or [slower] before a
                    phrase. With --json: loudness, pitch, speed and pauses of every phrase
  --states 3,6:DIR  write what the encoder has after these layers to DIR, a file per clip, instead of a text (tools/sounds)
  --live            play the clips as calls, in packets of 0.1 s. With --json also the early words.
                    Without clips: serve calls over standard input and output (src/serve.rs)
  --wait            live: begin the final text only when the clip is over, not in every pause
  --steady          serving calls: do all work after every packet, however fast they come (for tests)
  --early 1.92      live: early words every 0.96 or 1.92 s of speech, or off
  --pause 0.4       live: seconds a pause has to last before the final text is prepared
  --whole           live: take the final text from a full pass over the turn
  --trim            live: leave out the quiet before the first sound of a turn and after its last speech (a trial)
  --guesses 7       live: check up to so many tokens of the text so far in one step. 0 is slower and gives the same texts
  --steps 24,12,24,100  live, in frames of 80 ms: how many become final at once, how many are heard after them, how often
                    early words come in between, and how far they go back before they start afresh in a pause
  --profile         print the CPU time of every part
  --trace FILE      write values inside the network for the first clip (one thread)";

struct Options {
    model: PathBuf,
    threads: usize,
    share: Option<f32>,
    memory: Option<usize>,
    beam: Option<usize>,
    format: Format,
    json: bool,
    live: bool,
    wait: bool,
    steady: bool,
    steps: Steps,
    guesses: Option<usize>,
    profile: bool,
    trace: Option<PathBuf>,
    pack: Option<PathBuf>,
    shrink: Option<PathBuf>,
    restore: Option<PathBuf>,
    sounds: Option<PathBuf>,
    delivery: bool,
    states: Option<(Vec<usize>, PathBuf)>,
    clips: Vec<(PathBuf, Request)>,
    /// The last one given, for calls that are served.
    request: Request,
}

fn options() -> Result<Options> {
    let mut o = Options {
        model: PathBuf::new(),
        threads: 1,
        share: None,
        memory: None,
        beam: None,
        format: Format::F32,
        json: false,
        live: false,
        wait: false,
        steady: false,
        steps: Steps::default(),
        guesses: None,
        profile: false,
        trace: None,
        pack: None,
        shrink: None,
        restore: None,
        sounds: None,
        delivery: false,
        states: None,
        clips: Vec::new(),
        request: Request::default(),
    };
    let mut request = Request::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" => o.model = value()?.into(),
            "--language" => request.language = Some(value()?).filter(|l| l != "auto"),
            "--clean" => request.clean = true,
            "--verbatim" => request.clean = false,
            "--threads" => o.threads = value()?.parse()?,
            "--bits" => {
                o.format = match value()?.as_str() {
                    "32" => Format::F32,
                    "8" => Format::Q8,
                    "4" => Format::Q4,
                    other => return Err(format!("{other} bits are not supported").into()),
                }
            }
            "--share" => o.share = Some(value()?.parse()?),
            "--memory" => o.memory = Some(value()?.parse()?),
            "--beam" => o.beam = Some(value()?.parse()?),
            "--json" => o.json = true,
            "--sounds" => o.sounds = Some(value()?.into()),
            "--delivery" => o.delivery = true,
            "--states" => {
                let text = value()?;
                let (layers, folder) = text
                    .split_once(':')
                    .ok_or("--states needs layers and a folder, such as 3,6:DIR")?;
                let layers: std::result::Result<_, _> = layers.split(',').map(str::parse).collect();
                o.states = Some((layers?, folder.into()));
            }
            "--live" => o.live = true,
            "--wait" => o.wait = true,
            "--steady" => o.steady = true,
            "--whole" => o.steps.whole = true,
            "--trim" => o.steps.trim = true,
            "--early" => {
                (o.steps.words, o.steps.peek) = match value()?.as_str() {
                    "off" => (false, 0),
                    "1.92" => (true, 24),
                    "0.96" => (true, 12),
                    other => return Err(format!("--early {other}: only 0.96, 1.92 or off").into()),
                };
            }
            "--pause" => o.steps.pause = (value()?.parse::<f64>()? * 100.).round() as usize,
            "--guesses" => o.guesses = Some(value()?.parse()?),
            "--steps" => {
                let numbers = value()?;
                let numbers: Vec<usize> = numbers
                    .split(',')
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?;
                let [block, ahead, peek, stretch] = numbers[..] else {
                    return Err("--steps needs four numbers, such as 24,12,12,100".into());
                };
                o.steps = Steps {
                    block,
                    ahead,
                    peek,
                    stretch,
                    ..o.steps
                };
            }
            "--profile" => o.profile = true,
            "--pack" => o.pack = Some(value()?.into()),
            "--shrink" => o.shrink = Some(value()?.into()),
            "--restore" => o.restore = Some(value()?.into()),
            "--trace" => o.trace = Some(value()?.into()),
            "--help" | "-h" => return Err(USAGE.into()),
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n\n{USAGE}").into()),
            _ => o.clips.push((arg.into(), request.clone())),
        }
    }
    if o.model.as_os_str().is_empty()
        || (o.clips.is_empty() && [&o.pack, &o.shrink, &o.restore].iter().all(|f| f.is_none()) && !o.live)
    {
        return Err(USAGE.into());
    }
    if o.live && o.memory.is_some() {
        return Err("--memory is only for finished clips: a live call needs all weights every two seconds".into());
    }
    if let Some((_, folder)) = &o.states {
        if o.memory.is_some() {
            return Err("--states does not keep to --memory: use it without".into());
        }
        let mut files = std::collections::BTreeSet::new();
        for (clip, _) in &o.clips {
            if !files.insert(states_file(clip, folder)?) {
                return Err(format!(
                    "{}: --states would write the file of another clip again",
                    clip.display()
                )
                .into());
            }
        }
    }
    if let Some(memory) = o.memory
        && memory > usize::MAX >> 20
    {
        return Err(format!("--memory {memory} is too much: it counts in MiB").into());
    }
    o.request = request;
    Ok(o)
}

fn run() -> Result<()> {
    let o = options()?;
    // Live calls ask for the same blocks all the time, and getting them anew from the system costs them time.
    if !o.live {
        quill::kernels::return_large_blocks();
    }
    if let Some(file) = &o.shrink {
        return Model::shrink(&o.model, file, |name, before, after| {
            if o.profile {
                println!(
                    "{name:24} {before:>11} -> {after:>10}  {:.3} of 4",
                    4. * after as f64 / before.max(1) as f64
                );
            }
        });
    }
    if let Some(file) = &o.restore {
        return Model::restore(&o.model, file);
    }
    if small::is_one(&o.model) {
        return run_small(&o);
    }
    if o.beam.is_some() {
        return Err("--beam is only for the small model".into());
    }
    if let Some(file) = &o.pack {
        return Model::pack(&o.model, o.format, file);
    }
    let start = Instant::now();
    let model = Model::open(&o.model, o.format)?;
    let sounds = o.sounds.as_deref().map(Reader::open).transpose()?;
    if sounds.as_ref().is_some_and(|r| !model.fits(r)) {
        return Err("the file for sounds was made for another model".into());
    }
    if o.live && sounds.as_ref().is_some_and(|r| !model.fits_live(r)) {
        return Err("this file for sounds reads layers that a live call does not have in time".into());
    }
    let loaded = start.elapsed().as_secs_f64();
    let mut session = Session::new(&model, if o.trace.is_some() { 1 } else { o.threads });
    if o.profile {
        session
            .workers
            .iter_mut()
            .for_each(|w| w.profile = Some(Profile::new()));
    }
    if o.trace.is_some() {
        session.workers[0].trace = Some(Trace::default());
    }
    if o.live && o.share.is_some() {
        return Err("--share is only for finished clips".into());
    }
    if o.live && o.delivery {
        return Err("--delivery is only for finished clips so far".into());
    }
    (session.sounds, session.delivery) = (sounds.as_ref(), o.delivery);
    session.share = o.share;
    if let Some(memory) = o.memory {
        let least = session.least_memory().map_or(0, |bytes| (bytes + (1 << 19)) >> 20);
        if memory < least {
            let threads = o.threads.max(1);
            return Err(format!("--memory {memory}: this model needs at least {least} with {threads} threads").into());
        }
        session.limit_memory(memory << 20)?;
    }
    session.guesses = o.guesses.unwrap_or(session.guesses);
    if o.live && o.clips.is_empty() {
        serve::serve(&model, &mut session, &o.request, o.steps, o.steady)?;
    }
    let (mut seconds, mut failed) = (0., false);
    if let Some((layers, folder)) = &o.states {
        for (path, _) in &o.clips {
            states(&mut session, path, layers, folder).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        return Ok(());
    }
    for (path, request) in &o.clips {
        let clip = Wav::open(path).and_then(|mut wav| match o.live {
            true => live(&o, &model, &mut session, path, &mut wav, request),
            false => session.transcribe(&mut wav, request),
        });
        let clip = match clip {
            Ok(clip) => clip,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                failed = true;
                continue;
            }
        };
        seconds += clip.seconds;
        if o.json {
            let mut line = serde_json::json!({
                "file": path, "text": clip.text, "seconds": clip.seconds, "tokens": clip.tokens, "alarms": clip.alarms.all(),
                "unheard": clip.alarms.unheard, "too_much": clip.alarms.too_much, "empty": clip.alarms.empty,
            });
            if let Some(heard) = &clip.heard {
                line["sounds"] = heard.sounds.iter().map(Sound::to_json).collect();
                // A live call does not say where in the text they were.
                if !o.live {
                    line["tagged"] = heard.text.as_str().into();
                    line["words"] = words(heard);
                }
                let phrases = heard.phrases.iter().map(|p| {
                    serde_json::json!({
                        "start": round(p.start), "end": round(p.end), "words": [p.words.start, p.words.end], "manner": p.manner,
                        "level": round(p.level), "louder": round(p.louder), "pitch": round(p.pitch), "higher": round(p.higher),
                        "lively": round(p.lively), "brighter": round(p.brighter), "speed": round(p.speed), "faster": round(p.faster), "voiced": round(p.voiced),
                        "paused": round(p.paused), "before": round(p.before), "hesitations": p.hesitations,
                    })
                });
                if o.delivery {
                    line["phrases"] = phrases.collect();
                }
            }
            println!("{line}");
        } else {
            println!("{}", clip.heard.as_ref().map_or(&clip.text, |h| &h.text));
        }
        if let (Some(file), Some(trace)) = (&o.trace, session.workers[0].trace.take()) {
            std::fs::write(file, trace.to_safetensors())?;
        }
    }
    if o.profile {
        report(&session.workers, loaded, seconds);
    }
    if failed {
        Err("some clips failed".into())
    } else {
        Ok(())
    }
}

/// The CPU time of every part.
fn report(workers: &[Worker], loaded: f64, seconds: f64) {
    let sums = PARTS.map(|part| {
        let spent = workers
            .iter()
            .flat_map(|w| &w.profile)
            .map(|p| p.seconds[part as usize]);
        spent.sum::<f64>()
    });
    // Digital silence costs nothing at all, and nothing cannot be divided by.
    let all = sums.iter().sum::<f64>().max(1e-9);
    eprintln!("loading took {loaded:.2} s. CPU time for {seconds:.1} s of audio:");
    for (part, spent) in PARTS.iter().zip(sums) {
        let share = 100. * spent / all;
        eprintln!("  {:<20} {spent:8.3} s {share:5.1} %", format!("{part:?}"));
    }
    eprintln!("  {:<20} {all:8.3} s, {:.2} times real time", "all", seconds / all);
    let [steps, tokens] = workers[0].steps;
    eprintln!("  the decoder wrote {tokens} tokens in {steps} steps");
    let [left, rows] = workers[0].rows;
    if rows > 0 {
        eprintln!("  feed-forward rows left: {:.1} %", 100. * left as f64 / rows as f64);
    }
}

/// To a hundredth.
fn round(x: f64) -> f64 {
    (x * 100.).round() / 100.
}

/// Every word with its start and end in seconds.
fn words(heard: &Heard) -> serde_json::Value {
    let word = |w: &Word| serde_json::json!({"text": w.text, "start": round(w.start), "end": round(w.end)});
    heard.words.iter().map(word).collect()
}

/// The same for the small model, which has fewer options.
fn run_small(o: &Options) -> Result<()> {
    if o.live || o.sounds.is_some() || o.delivery || o.states.is_some() || o.share.is_some() {
        return Err(
            "this model only writes finished clips: no --live, --sounds, --delivery, --states or --share".into(),
        );
    }
    // What it cannot follow is refused, not passed over: a text in another language would be nonsense.
    let requests = o.clips.iter().map(|c| &c.1).chain([&o.request]);
    for request in requests {
        if let Some(language) = request.language.as_deref().filter(|&l| l != "en") {
            return Err(format!("--language {language}: this model knows only English").into());
        }
        if request.clean {
            return Err("this model cannot leave out hesitations: no --clean".into());
        }
    }
    if o.guesses.is_some() {
        return Err("this model writes without guesses: no --guesses".into());
    }
    let beams = 1..=small::WIDEST;
    if let Some(beam) = o.beam.filter(|b| !beams.contains(b)) {
        return Err(format!("--beam {beam}: only {} to {}", beams.start(), beams.end()).into());
    }
    if let Some(file) = &o.pack {
        return small::Model::pack(&o.model, o.format, file);
    }
    let start = Instant::now();
    let model = small::Model::open(&o.model, o.format)?;
    let loaded = start.elapsed().as_secs_f64();
    let mut session = small::Session::new(&model, if o.trace.is_some() { 1 } else { o.threads });
    session.beam = o.beam.unwrap_or(session.beam);
    if let Some(memory) = o.memory {
        session
            .limit_memory(memory << 20)
            .map_err(|e| format!("--memory {memory}: {e}"))?;
    }
    if o.profile {
        session
            .workers
            .iter_mut()
            .for_each(|w| w.profile = Some(Profile::new()));
    }
    if o.trace.is_some() {
        session.workers[0].trace = Some(Trace::default());
    }
    let (mut seconds, mut failed) = (0., false);
    for (path, _) in &o.clips {
        let clip = match Wav::open(path).and_then(|mut wav| session.transcribe(&mut wav)) {
            Ok(clip) => clip,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                failed = true;
                continue;
            }
        };
        seconds += clip.seconds;
        if o.json {
            let line = serde_json::json!({
                "file": path, "text": clip.text, "seconds": clip.seconds, "tokens": clip.tokens, "words": clip.heard.as_ref().map(words),
            });
            println!("{line}");
        } else {
            println!("{}", clip.text);
        }
        if let (Some(file), Some(trace)) = (&o.trace, session.workers[0].trace.take()) {
            std::fs::write(file, trace.to_safetensors())?;
        }
    }
    if o.profile {
        report(&session.workers, loaded, seconds);
    }
    if failed {
        Err("some clips failed".into())
    } else {
        Ok(())
    }
}

fn states_file(clip: &Path, folder: &Path) -> Result<PathBuf> {
    let name = clip.file_stem().ok_or("a clip without a name")?;
    Ok(folder.join(name).with_extension("states"))
}

/// Writes one file for a clip, `NAME.states`: for every piece and layer all rows one after the other, in half precision. The line on
/// standard output says how many frames each piece has and when it starts.
fn states(session: &mut Session, path: &Path, layers: &[usize], folder: &Path) -> Result<()> {
    let mut wav = Wav::open(path)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(states_file(path, folder)?)?);
    let (mut pieces, mut half) = (Vec::new(), Vec::new());
    session.states(&mut wav, layers, &mut |start, layer, rows| {
        half.resize(rows.len(), 0);
        quill::kernels::f32_to_f16(rows, &mut half);
        let bytes: Vec<u8> = half.iter().flat_map(|h: &u16| h.to_le_bytes()).collect();
        std::io::Write::write_all(&mut file, &bytes)?;
        if layer == layers[0] {
            pieces.push((start, rows.len()));
        }
        Ok(())
    })?;
    std::io::Write::flush(&mut file)?;
    let size = session.width();
    let pieces: Vec<_> = pieces
        .iter()
        .map(|&(start, n)| serde_json::json!([start, n / size]))
        .collect();
    let line = serde_json::json!({
        "file": path, "seconds": wav.len as f64 / RATE as f64, "layers": layers, "width": size, "pieces": pieces,
    });
    println!("{line}");
    Ok(())
}

/// Plays a clip as if somebody were speaking right now, but as fast as the computer can.
fn live(
    o: &Options,
    model: &Model,
    session: &mut Session,
    path: &Path,
    wav: &mut Wav,
    request: &Request,
) -> Result<Transcript> {
    const PACKET: usize = RATE / 10;
    let mut call = Call::new(model, request, o.steps)?;
    if let Some(reader) = session.sounds {
        call.listen_for(reader)?;
    }
    let (mut packet, mut most) = (vec![0.; PACKET], 0);
    for at in (0..wav.len).step_by(PACKET) {
        let packet = &mut packet[..PACKET.min(wav.len - at)];
        wav.read(at, packet)?;
        let paused = call.push(packet);
        most = most.max(call.memory());
        if call.too_long() {
            call.cut(session);
        } else if paused && !o.wait {
            prepare(&mut call, session);
        }
        let early = o.json && o.steps.words;
        while !early && call.advance(session) {}
        if early && let Some(early) = call.early(session) {
            let seconds = (at + packet.len()) as f64 / RATE as f64;
            let mut line = serde_json::json!({
                "file": path, "at": seconds, "settled": early.settled, "open": early.open,
            });
            if session.sounds.is_some() {
                line["sounds"] = call.sounds().iter().map(Sound::to_json).collect();
            }
            println!("{line}");
        }
    }
    let text = call.finish(session);
    if o.profile {
        let most = most as f64 / 1e6;
        eprintln!(
            "{}: the call held at most {most:.1} MB, {} alarms",
            path.display(),
            call.alarms.all()
        );
    }
    let heard = session.sounds.map(|_| Heard {
        text: text.clone(),
        sounds: call.sounds(),
        ..Heard::default()
    });
    Ok(Transcript {
        text,
        tokens: Vec::new(),
        seconds: wav.len as f64 / RATE as f64,
        alarms: call.alarms,
        heard,
    })
}

/// Prepares the final text in a pause.
fn prepare(call: &mut Call, session: &mut Session) {
    let never = AtomicBool::new(false);
    let mut done = call.job(session, &never).and_then(|job| job.run(session, &never));
    while let Some(now) = done
        && !call.keep(now)
    {
        done = call.next_job(session).and_then(|job| job.run(session, &never));
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

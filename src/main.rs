use quill::audio::Wav;
use quill::kernels::Format;
use quill::{Model, PARTS, Profile, Request, Result, Session, Trace};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
usage: quill --model FILE_OR_FOLDER [options] clip.wav ...
       quill --model FOLDER --bits 8 --pack FILE     writes a file that loads at once and is shared by processes

  --language en     two letters, or auto (default), for the clips after it
  --clean           leave out hesitations and repetitions in the clips after it
  --verbatim        write down everything again (default)
  --threads 1       threads for the encoder
  --bits 32         32, 8 or 4 bits per weight, for a folder
  --json            one line of JSON per clip
  --profile         print the CPU time of every part
  --trace FILE      write values inside the network for the first clip (one thread)";

struct Options {
    model: PathBuf,
    threads: usize,
    format: Format,
    json: bool,
    profile: bool,
    trace: Option<PathBuf>,
    pack: Option<PathBuf>,
    clips: Vec<(PathBuf, Request)>,
}

fn options() -> Result<Options> {
    let mut o = Options {
        model: PathBuf::new(),
        threads: 1,
        format: Format::F32,
        json: false,
        profile: false,
        trace: None,
        pack: None,
        clips: Vec::new(),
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
            "--json" => o.json = true,
            "--profile" => o.profile = true,
            "--pack" => o.pack = Some(value()?.into()),
            "--trace" => o.trace = Some(value()?.into()),
            "--help" | "-h" => return Err(USAGE.into()),
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n\n{USAGE}").into()),
            _ => o.clips.push((arg.into(), request.clone())),
        }
    }
    if o.model.as_os_str().is_empty() || (o.clips.is_empty() && o.pack.is_none()) {
        return Err(USAGE.into());
    }
    Ok(o)
}

fn run() -> Result<()> {
    let o = options()?;
    if let Some(file) = &o.pack {
        return Model::pack(&o.model, o.format, file);
    }
    let start = Instant::now();
    let model = Model::open(&o.model, o.format)?;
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
    let (mut seconds, mut failed) = (0., false);
    for (path, request) in &o.clips {
        let clip = Wav::open(path).and_then(|mut wav| session.transcribe(&mut wav, request));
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
            let line = serde_json::json!({
                "file": path, "text": clip.text, "seconds": clip.seconds, "tokens": clip.tokens,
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
        let sums = PARTS.map(|part| {
            let spent = session
                .workers
                .iter()
                .flat_map(|w| &w.profile)
                .map(|p| p.seconds[part as usize]);
            spent.sum::<f64>()
        });
        let all: f64 = sums.iter().sum();
        eprintln!("loading took {loaded:.2} s. CPU time for {seconds:.1} s of audio:");
        for (part, spent) in PARTS.iter().zip(sums) {
            let share = 100. * spent / all;
            eprintln!("  {:<20} {spent:8.3} s {share:5.1} %", format!("{part:?}"));
        }
        eprintln!("  {:<20} {all:8.3} s, {:.2} times real time", "all", seconds / all);
    }
    if failed {
        Err("some clips failed".into())
    } else {
        Ok(())
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

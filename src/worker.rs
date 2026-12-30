//! What one thread owns, and how frames are shared out among threads.
use crate::kernels::Scratch;
use cpu_time::ThreadTime;
use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Duration;

/// The parts of the work that `--profile` tells apart.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Mel,
    Subsampling,
    FeedForward,
    AttentionIn,
    Attention,
    AttentionOut,
    Convolution,
    DecoderMemory,
    DecoderSelf,
    DecoderCross,
    DecoderFeedForward,
    DecoderOutput,
    Sounds,
}

pub const PARTS: [Part; 13] = [
    Part::Mel,
    Part::Subsampling,
    Part::FeedForward,
    Part::AttentionIn,
    Part::Attention,
    Part::AttentionOut,
    Part::Convolution,
    Part::DecoderMemory,
    Part::DecoderSelf,
    Part::DecoderCross,
    Part::DecoderFeedForward,
    Part::DecoderOutput,
    Part::Sounds,
];

#[derive(Default)]
pub struct Worker {
    pub scratch: Scratch,
    /// Working space that grows to the largest block and stays.
    pub space: Vec<f32>,
    pub profile: Option<Profile>,
    pub trace: Option<Trace>,
    /// Rows that went through the feed-forward when frames share them, and rows there were.
    pub rows: [usize; 2],
    /// Steps of the decoder, and the tokens they gave.
    pub steps: [usize; 2],
}

impl Worker {
    /// Books the time since the last call on `part`. Without `--profile` this does nothing.
    pub fn lap(&mut self, part: Part) {
        if let Some(p) = &mut self.profile {
            let now = clock();
            p.seconds[part as usize] += now.saturating_sub(p.last).as_secs_f64();
            p.last = now;
        }
    }

    /// Starts the clock on the thread that is about to work. What came before is not counted.
    pub fn start(&mut self) {
        if let Some(p) = &mut self.profile {
            p.last = clock();
        }
    }
}

/// CPU time of this thread.
fn clock() -> Duration {
    ThreadTime::now().as_duration()
}

pub struct Profile {
    last: Duration,
    pub seconds: [f64; PARTS.len()],
}

impl Profile {
    pub fn new() -> Profile {
        Profile {
            last: Duration::ZERO,
            seconds: [0.; PARTS.len()],
        }
    }
}

impl Default for Profile {
    fn default() -> Self {
        Profile::new()
    }
}

/// Copies of values inside the network, to compare with the reference. For tests only.
#[derive(Default)]
pub struct Trace {
    pub tensors: BTreeMap<String, (usize, Vec<f32>)>,
}

impl Trace {
    /// Keeps `data`, which are rows of `width` values starting at row `from`.
    pub fn put(&mut self, name: &str, width: usize, from: usize, data: &[f32]) {
        let (_, all) = self.tensors.entry(name.to_owned()).or_insert((width, Vec::new()));
        let end = from * width + data.len();
        if all.len() < end {
            all.resize(end, 0.);
        }
        all[from * width..end].copy_from_slice(data);
    }

    /// The same layout as the golden files.
    pub fn to_safetensors(&self) -> Vec<u8> {
        let (mut index, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, (width, values)) in &self.tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            index.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": [values.len() / width, width], "data_offsets": [start, data.len()]}),
            );
        }
        let header = serde_json::Value::Object(index).to_string();
        [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat()
    }
}

/// Splits the frames evenly and lets every worker do its share. `buffers` hold `width` values per frame, and each worker
/// gets its own part of each. One worker runs right here, without a new thread.
pub fn share<const N: usize>(
    workers: &mut [Worker],
    frames: usize,
    width: usize,
    buffers: [&mut [f32]; N],
    work: impl Fn(&mut Worker, Range<usize>, [&mut [f32]; N]) + Sync,
) {
    let count = workers.len().min(frames).max(1);
    let run = |worker: &mut Worker, range: Range<usize>, parts: [&mut [f32]; N]| {
        worker.start();
        work(worker, range, parts);
    };
    if count == 1 {
        return run(&mut workers[0], 0..frames, buffers);
    }
    let mut rest = buffers;
    std::thread::scope(|scope| {
        for (i, worker) in workers[..count].iter_mut().enumerate() {
            let range = i * frames / count..(i + 1) * frames / count;
            let parts = rest
                .each_mut()
                .map(|b| b.split_off_mut(..range.len() * width).expect("too small"));
            let run = &run;
            if i + 1 < count {
                scope.spawn(move || run(worker, range, parts));
            } else {
                run(worker, range, parts);
            }
        }
    });
}

/// `range` in pieces of `size`. Up to a quarter more goes with the last piece, because the kernels are slow with a few rows.
pub fn blocks(range: Range<usize>, size: usize) -> impl Iterator<Item = Range<usize>> {
    let mut start = range.start;
    std::iter::from_fn(move || {
        let left = range.end.saturating_sub(start);
        let piece = start..start + if left <= size + size / 4 { left } else { size };
        start = piece.end;
        (!piece.is_empty()).then_some(piece)
    })
}

/// The first `size` values of `space`, which grows if it has to.
/// It grows to exactly that size, and what was in it stays.
pub fn room(space: &mut Vec<f32>, size: usize) -> &mut [f32] {
    if space.len() < size {
        // Large blocks of zeros come from the system without being written, so what is never used takes up nothing.
        let mut larger = vec![0.; size];
        larger[..space.len()].copy_from_slice(space);
        *space = larger;
    }
    &mut space[..size]
}

/// The same for the largest blocks. If this one grows, what was in it is lost, so that old and new never exist together.
pub fn fresh(space: &mut Vec<f32>, size: usize) -> &mut [f32] {
    if space.len() < size {
        *space = Vec::new();
    }
    room(space, size)
}

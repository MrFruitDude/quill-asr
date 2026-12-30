//! Weights that stay on the disk until they are needed, so that a model can run in less memory than its weights take.
//!
//! Encoder layers are read once per piece of sound, each into a buffer that the one before has left. Of the decoder, which needs
//! all of its weights for every token, some matrices are read again for every token, in pieces, and the rest stays in memory.
//! A thread of its own reads ahead, so the arithmetic only waits when the disk is slower. The numbers are the same as always.
use crate::kernels::{self, Bytes, Disk, Packed, Page, Scratch};
use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

/// At most about this many bytes of a matrix are read at once, and an eighth at least. Tests have small matrices.
const PIECE: usize = if cfg!(test) { 8 << 10 } else { 1 << 20 };
/// Buffers for such pieces: one is in use while the other is being filled.
const BUFFERS: usize = 2;

/// What they take.
pub const READING: usize = BUFFERS * (PIECE + PIECE / 16);

pub struct Shelf {
    disk: Arc<Disk>,
    ask: Sender<(Bytes, Vec<Page>)>,
    got: Receiver<(Bytes, Option<Vec<Page>>)>,
    /// What is read, in this order, and whether it starts again after the end.
    order: Vec<Bytes>,
    round: bool,
    /// How many parts were asked for since the start, and how many of them have come.
    asked: usize,
    taken: usize,
    /// Buffers that are free.
    spare: Vec<Vec<Page>>,
    /// Matrices that are not, or not completely, in memory.
    matrices: Vec<Matrix>,
    /// How many encoder layers may exist at the same time: two are in use, and a third one can be read meanwhile.
    pub layers: usize,
    /// For a few rows, and for the results of several rows of inputs.
    page: Vec<Page>,
    part: Vec<f32>,
}

struct Matrix {
    /// Where it is in the file.
    start: usize,
    pieces: Vec<Piece>,
}

struct Piece {
    rows: Range<usize>,
    /// The piece in the mapped file.
    weight: Packed,
    /// It is read every time. Otherwise it is used in place.
    read: bool,
}

impl Shelf {
    pub fn new(disk: Arc<Disk>) -> Shelf {
        let (ask, asked) = channel::<(Bytes, Vec<Page>)>();
        let (give, got) = channel();
        let reader = disk.clone();
        std::thread::spawn(move || {
            for (part, buffer) in asked {
                if give.send(reader.bring(&part, buffer)).is_err() {
                    break;
                }
            }
        });
        Shelf {
            disk,
            ask,
            got,
            order: Vec::new(),
            round: false,
            asked: 0,
            taken: 0,
            spare: Vec::new(),
            matrices: Vec::new(),
            layers: 3,
            page: Vec::new(),
            part: Vec::new(),
        }
    }

    /// From now on [`Shelf::next`] gives these parts, one after the other and `round` after round. Up to `buffers` of them exist
    /// at the same time, those in use included. What was planned before is forgotten.
    pub fn start(&mut self, order: Vec<Bytes>, round: bool, buffers: usize) {
        while self.taken < self.asked {
            let _ = self.got.recv();
            self.taken += 1;
        }
        self.spare.clear();
        self.matrices.clear();
        (self.asked, self.taken) = (0, 0);
        (self.order, self.round) = (order, round);
        for _ in 0..buffers {
            self.ask_for(Vec::new());
        }
    }

    fn ask_for(&mut self, buffer: Vec<Page>) {
        if self.order.is_empty() || (!self.round && self.asked >= self.order.len()) {
            return;
        }
        let part = self.order[self.asked % self.order.len()].clone();
        self.ask.send((part, buffer)).expect("the reading thread never ends");
        self.asked += 1;
    }

    /// The next part. Give it back with [`Shelf::back`] once nobody uses it any more, or the reading stops.
    pub fn next(&mut self) -> Bytes {
        assert!(
            self.taken < self.asked,
            "nothing more is planned, or nothing was given back"
        );
        let (part, buffer) = self.got.recv().expect("the reading thread never ends");
        self.taken += 1;
        self.spare.extend(buffer);
        part
    }

    /// Takes back a part that is no longer needed, and reads another one in its place.
    pub fn back(&mut self, part: Bytes) {
        let buffer = part.into_pages().or_else(|| self.spare.pop());
        self.ask_for(buffer.unwrap_or_default());
    }

    /// Leaves so much of these matrices on the disk, those of the first ones first, that `missing` bytes of memory become free.
    /// `by_use` are all of them in the order in which [`Shelf::product`] will need them, again and again.
    pub fn leave(&mut self, first: &[&Packed], by_use: &[&Packed], missing: usize) {
        // Large pieces cost less per byte, but their buffers take room too, and what they take has to be read as well.
        let size = (missing / 4).clamp(PIECE / 8, PIECE);
        let buffers = if missing > 0 { BUFFERS * (size + size / 16) } else { 0 };
        let (mut left, mut matrices) = (missing + buffers, Vec::new());
        for weight in first {
            if left == 0 {
                break;
            }
            let mut pieces = cut(weight, size);
            for piece in pieces.iter_mut().rev() {
                piece.read = left > 0;
                left = left.saturating_sub(piece.weight.bytes().len());
            }
            let start = weight.bytes().place().start;
            matrices.push(Matrix { start, pieces });
        }
        let place = |m: &Matrix| by_use.iter().position(|w| w.bytes().place().start == m.start);
        matrices.sort_by_key(place);
        let pieces = matrices.iter().flat_map(|m| &m.pieces).filter(|p| p.read);
        let order: Vec<Bytes> = pieces.map(|p| p.weight.bytes().clone()).collect();
        for part in &order {
            part.release();
        }
        self.start(order, true, BUFFERS);
        self.matrices = matrices;
    }

    pub fn holds(&self, weight: &Packed) -> bool {
        self.find(weight).is_none()
    }

    fn find(&self, weight: &Packed) -> Option<usize> {
        let start = weight.bytes().place().start;
        self.matrices.iter().position(|m| m.start == start)
    }

    /// The real weights of one row, as [`Packed::row`].
    pub fn row(&mut self, weight: &Packed, row: usize, out: &mut [f32]) {
        let first = row / kernels::CUT_ROWS * kernels::CUT_ROWS;
        let rows = first..(first + kernels::CUT_ROWS).min(weight.rows());
        let Some(few) = self.find(weight).and_then(|_| weight.cut(rows)) else {
            return weight.row(row, out);
        };
        let (copy, buffer) = self.disk.bring(few.bytes(), std::mem::take(&mut self.page));
        few.over(few.bytes(), &copy).row(row - first, out);
        self.page = buffer.or_else(|| copy.into_pages()).unwrap_or_default();
    }
}

/// How often this process had to wait for a page that was not in memory. Always 0 where the system does not say.
pub fn page_reads() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // The name of the program comes in brackets and can hold anything. The tenth number after it is the one.
    let numbers = stat.rsplit_once(')').map_or("", |(_, rest)| rest);
    numbers
        .split_whitespace()
        .nth(9)
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

/// [`kernels::matmul`] with a matrix that may have been left on the disk.
pub fn product(
    w: &Packed,
    x: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    y: &mut [f32],
    scratch: &mut Scratch,
    shelf: Option<&mut Shelf>,
) {
    let found = shelf.and_then(|s| s.find(w).map(|m| (s, m)));
    let Some((shelf, m)) = found else {
        return kernels::matmul(w, x, n, bias, y, scratch);
    };
    let matrix = std::mem::replace(
        &mut shelf.matrices[m],
        Matrix {
            start: usize::MAX,
            pieces: Vec::new(),
        },
    );
    let mut part = std::mem::take(&mut shelf.part);
    for Piece { rows, weight, read } in &matrix.pieces {
        let bias = bias.map(|b| &b[rows.clone()]);
        let mut multiply = |weight: &Packed| {
            if n == 1 {
                return kernels::matmul(weight, x, n, bias, &mut y[rows.clone()], scratch);
            }
            part.resize(n * rows.len(), 0.);
            kernels::matmul(weight, x, n, bias, &mut part, scratch);
            for (y, part) in y.chunks_exact_mut(w.rows()).zip(part.chunks_exact(rows.len())) {
                y[rows.clone()].copy_from_slice(part);
            }
        };
        if *read {
            let copy = shelf.next();
            multiply(&weight.over(weight.bytes(), &copy));
            shelf.back(copy);
        } else {
            multiply(weight);
        }
    }
    (shelf.matrices[m], shelf.part) = (matrix, part);
}

/// Cuts a matrix into pieces of about `size` bytes, or leaves it whole if this CPU's kernels store it in another way.
fn cut(weight: &Packed, size: usize) -> Vec<Piece> {
    let all = weight.rows();
    let per_row = weight.bytes().len().div_ceil(all.max(1));
    let step = (size / per_row.max(1) / kernels::CUT_ROWS).max(1) * kernels::CUT_ROWS;
    let piece = |start: usize| {
        let rows = start..(start + step).min(all);
        let weight = weight.cut(rows.clone())?;
        let read = false;
        Some(Piece { rows, weight, read })
    };
    let pieces: Option<Vec<Piece>> = (0..all).step_by(step).map(piece).collect();
    pieces.unwrap_or_else(|| {
        let whole = weight.over(weight.bytes(), weight.bytes());
        vec![Piece {
            rows: 0..all,
            weight: whole,
            read: false,
        }]
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn page_reads_are_the_number_that_the_system_calls_so() {
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
        let after = stat.split(')').next_back().unwrap();
        let fields: Vec<&str> = after.split_whitespace().collect();
        // One letter for the state and then many numbers. All faults stand two places before those that had to read.
        assert!(fields.len() > 40 && fields[0].len() == 1);
        let all: u64 = fields[7].parse().unwrap();
        assert!(all > 0 && super::page_reads() <= all);
    }
}

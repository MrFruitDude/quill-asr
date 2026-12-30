//! The number crunching: constant-weight products, attention products, depthwise conv and small vector helpers.
//!
//! One thread per call. CPU features are detected once. `scalar` is the slow, obviously right version; every other backend
//! must give the same bits for `matmul` (all formats) and results within a few ulp for the rest.
//!
//! # Numbers behind the quantized formats
//!
//! Inputs: each row of `x` is cut into blocks of [`X_BLOCK`] = 128. A block with largest magnitude `m` is stored as
//! `q = round_ties_even(x * (127 / m))`, so `q` is in -127..=127, with scale `xs = m / 127`.
//!
//! Weights: each output row is cut into groups of [`w_group`] inputs: 128 for Q4, 32 for Q8. A group holds small integers
//! `w` and one integer scale `sw`; the whole row has one f32 `base`. The real weight is `w * sw * base`.
//!
//! ```text
//! y[o] = bias[o] + base[o] * sum over blocks b of  xs[b] * I[b]
//! I[b] = sum over the groups g of block b of  sw[o][g] * (sum over the inputs j of g of  q[j] * w[o][j])      (exact, i32)
//! ```
//!
//! In f32: `t = 0; for b { t = fma(I[b] as f32, xs[b], t) }; y = fma(t, base, bias)`. Everything inside a block is integer, so
//! backends agree bit for bit whatever order they add in.
//!
//! Limits that keep every step inside its integer type (x86 adds products up in 16 bits, that is where its speed comes from):
//! * Q4: `w` in -8..=7, `|sw| <= 16384`. 16 products of 255 * 8 stay below 32768, so 32 inputs can be added up in 16 bits.
//! * Q8: `w` in -127..=127, `|sw| <= 2048`, and the window rule: with steps of 4 inputs, take steps 2k and 2k+1 of a row; the
//!   positive weights at positions {0,1} of both steps sum to at most 128, the negative ones to at least -128, and the same for
//!   positions {2,3}. Then 255 * 128 stays below 32768. [`quantize`] picks scales that respect it.

mod bytes;
pub mod scalar;

pub use bytes::{Bytes, Disk, Page, return_large_blocks};

#[cfg(target_arch = "x86_64")]
mod amx;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_blocks;
#[cfg(target_arch = "x86_64")]
mod avx2_few;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
pub mod vnni;

#[cfg(target_arch = "aarch64")]
pub mod neon;

#[cfg(test)]
mod tests;

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::OnceLock;

/// Inputs that share one input scale.
pub const X_BLOCK: usize = 128;
/// Keys and values can be prepared in parts of whole multiples of this many frames.
pub const PACK_FRAMES: usize = 16;
/// Every backend but `scalar` stores this many rows of a matrix together, or a whole fraction of them, so a matrix can be cut there.
pub const CUT_ROWS: usize = 96;
/// Largest `|sw|` for each quantized format.
pub const Q4_SW_MAX: i32 = 16384;
pub const Q8_SW_MAX: i32 = 2048;
/// Largest sum of same-signed weights in a Q8 window, see the module text.
pub const Q8_WINDOW_MAX: i32 = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    F32,
    Q8,
    Q4,
}

/// Inputs that share one weight scale (per output). It divides [`X_BLOCK`]. F32 has no scales.
pub const fn w_group(format: Format) -> usize {
    match format {
        Format::Q4 => 128,
        // The AVX2 rule for Q8 costs precision, and small groups win it back.
        Format::Q8 | Format::F32 => 32,
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------------------------------------

/// Zeroed bytes on a 64-byte boundary, for working memory.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: AlignedBuf owns its memory like a Vec<u8> does; there is no shared interior state.
unsafe impl Send for AlignedBuf {}
// SAFETY: `&AlignedBuf` only gives out `&[u8]`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len.max(64), 64).expect("buffer too large");
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(ptr) else {
            handle_alloc_error(layout)
        };
        Self { ptr, layout }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for layout.size() initialized bytes for as long as self lives.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }

    /// Grows (contents are lost) if smaller than `len` bytes, then returns the start.
    pub fn reserve(&mut self, len: usize) -> *mut u8 {
        if self.layout.size() < len {
            *self = AlignedBuf::new(len);
        }
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with exactly this layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// Working memory for one thread. Grows during the first calls, then stays as it is.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub struct Scratch {
    /// Quantized inputs, or packed columns of B in `gemm_f32`.
    pub(crate) x: AlignedBuf,
    /// Input scales.
    pub(crate) xs: AlignedBuf,
    /// One unpacked weight panel.
    pub(crate) panel: AlignedBuf,
    /// Running f32 sums.
    pub(crate) acc: AlignedBuf,
    /// Scores of a block of queries in `attention`.
    pub(crate) scores: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) neon: neon::Buffers,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            x: AlignedBuf::new(0),
            xs: AlignedBuf::new(0),
            panel: AlignedBuf::new(0),
            acc: AlignedBuf::new(0),
            scores: Vec::new(),
            #[cfg(target_arch = "aarch64")]
            neon: neon::Buffers::default(),
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------------------------------------------------------

/// What a CPU family provides. `byte_len`, `pack_f32` and `pack_quantized` decide the private byte layout that `matmul`
/// reads. The free functions below check all sizes before they call in here.
#[allow(clippy::type_complexity)]
pub struct Backend {
    pub name: &'static str,
    /// Quantized products follow the formula above to the last bit. False for a backend that multiplies by f32 group scales:
    /// then the tests allow for rounding.
    pub exact: bool,
    /// Changes whenever the byte layout changes. Stored next to pre-packed files.
    pub layout: &'static str,
    pub byte_len: fn(rows: usize, cols: usize, format: Format) -> usize,
    pub pack_f32: fn(w: &[f32], rows: usize, cols: usize, out: &mut [u8]),
    pub pack_quantized: fn(q: &Quantized, out: &mut [u8]),
    /// Writes the real weights of one output into `out` (cols values).
    pub unpack_row: fn(w: &Packed, row: usize, out: &mut [f32]),
    pub matmul: fn(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], s: &mut Scratch),
    pub gemm_f32: fn(usize, usize, usize, &[f32], usize, &[f32], usize, &mut [f32], usize, &mut Scratch),
    pub depthwise_9: fn(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]),
    pub weighted_sum_9: fn(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]),
    pub silu: fn(x: &mut [f32]),
    pub swiglu: fn(gate: &[f32], up: &[f32], y: &mut [f32]),
    pub glu: fn(x: &[f32], gate: &[f32], y: &mut [f32]),
    pub softmax_rows: fn(x: &mut [f32], cols: usize),
    pub rms_norm: fn(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]),
    pub add_scaled: fn(y: &mut [f32], x: &[f32], scale: f32),
    pub rotate: fn(x: &mut [f32], cos: &[f32], sin: &[f32]),
    /// See [`joins`] and [`feed_forward`]. A backend without that shortcut says no to everything.
    pub joins: fn([&Packed; 2], n: usize) -> bool,
    pub feed_forward: Option<fn([&Packed; 2], &[f32], usize, [Option<&[f32]>; 2], &mut [f32], &mut Scratch)>,
    pub exp: fn(x: &mut [f32]),
    pub log: fn(x: &mut [f32]),
    pub f32_to_f16: fn(from: &[f32], to: &mut [u16]),
    pub f16_to_f32: fn(from: &[u16], to: &mut [f32]),
    pub attention_len: fn(t: usize, head: usize) -> usize,
    /// Frames `part` of `t`: a multiple of [`PACK_FRAMES`] is before them, and they are one too or go up to `t`.
    pub attention_pack: fn(
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        part: Range<usize>,
        t: usize,
        head: usize,
        packed: &mut [f32],
    ),
    pub attention: fn(&[f32], usize, usize, &mut [f32], usize, usize, Option<&mut [f32]>, &mut Scratch),
}

/// Every backend this CPU can run, best first; `scalar` is always last.
pub fn available() -> Vec<&'static Backend> {
    let mut v: Vec<&'static Backend> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        // Behind AVX2, a backend is tested but never chosen on its own.
        let (first, tiles) = (vnni::avx512_is_faster(), vnni::amx_is_faster());
        if tiles {
            v.push(&vnni::AMX);
        }
        if first {
            v.push(&vnni::AVX512);
        }
        if avx2::supported() {
            v.push(&avx2::BACKEND);
        }
        if vnni::avx512_supported() && !first {
            v.push(&vnni::AVX512);
        }
        if amx::supported() && !tiles {
            v.push(&vnni::AMX);
        }
        if vnni::avx_supported() {
            v.push(&vnni::AVX);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        v.push(&neon::BACKEND);
        if neon::matrix_supported() {
            let place = if neon::matrix_first() { 0 } else { 1 };
            v.insert(place, &neon::MATRIX_BACKEND);
        }
    }
    v.push(&scalar::BACKEND);
    v
}

static BEST: OnceLock<&'static Backend> = OnceLock::new();

/// The backend used by the free functions. `QUILL_KERNELS=scalar` (or another name) overrides the choice.
pub fn best() -> &'static Backend {
    BEST.get_or_init(|| choose(None))
}

/// Weights that are packed already decide: takes the best backend of this CPU that reads `layout`, unless one is in use or
/// named in `QUILL_KERNELS`. False if the backend now in use cannot read it.
pub fn best_for(layout: &str) -> bool {
    BEST.get_or_init(|| choose(Some(layout))).layout == layout
}

fn choose(layout: Option<&str>) -> &'static Backend {
    let all = available();
    if let Ok(name) = std::env::var("QUILL_KERNELS") {
        if let Some(b) = all.iter().find(|b| b.name == name) {
            return b;
        }
        eprintln!("QUILL_KERNELS={name} is not available here, using {}", all[0].name);
    }
    // The last one is `scalar`, far too slow to be somebody's wish.
    let fast = &all[..all.len() - 1];
    match layout.and_then(|l| fast.iter().find(|b| b.layout == l)) {
        Some(b) => {
            if b.layout != all[0].layout {
                eprintln!(
                    "the weights are packed for {}. This CPU is faster with {}: pack them again here",
                    b.name, all[0].name
                );
            }
            b
        }
        None => all[0],
    }
}

/// The backend for keys and values that are made once and read many times, as the decoder's from the encoder. With
/// `QUILL_ATTENTION=half` x86 keeps them in half precision: half the memory, slightly other results. ARM does that anyway
/// where it can, for all attention.
fn keeper() -> &'static Backend {
    static KEEPER: OnceLock<&'static Backend> = OnceLock::new();
    KEEPER.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if best().name != "scalar"
            && avx2::half::supported()
            && std::env::var("QUILL_ATTENTION").is_ok_and(|v| v == "half")
        {
            return &avx2::half::BACKEND;
        }
        best()
    })
}

// ---------------------------------------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------------------------------------

/// Weights as integers in plain row-major order: what a model file holds, before packing for one CPU.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantized {
    pub rows: usize,
    pub cols: usize,
    /// `Q8` or `Q4`.
    pub format: Format,
    /// rows x cols, one value per byte in both formats.
    pub w: Vec<i8>,
    /// rows x ceil(cols / w_group(format)).
    pub sw: Vec<i16>,
    /// One per row.
    pub base: Vec<f32>,
}

impl Quantized {
    pub fn groups(&self) -> usize {
        self.cols.div_ceil(w_group(self.format))
    }

    fn zeros(rows: usize, cols: usize, format: Format) -> Quantized {
        Quantized {
            rows,
            cols,
            format,
            w: vec![0; rows * cols],
            sw: vec![0; rows * cols.div_ceil(w_group(format))],
            base: vec![0.0; rows],
        }
    }

    /// From the portable file (`FORMAT.md`): one code per byte and one f32 scale per `group` inputs (a multiple of
    /// [`w_group`], or all of a row).
    ///
    /// The scales become 16-bit multiples of one f32 per row. For Q4 the codes stay as they are and a scale moves by at most
    /// 1/32768 of the largest in its row. For Q8, groups that break the window rule are rounded again with a larger step;
    /// a converter that keeps the rule itself (see [`Quantized::check`]) loses less.
    pub fn from_scaled(
        codes: &[i8],
        scales: &[f32],
        group: usize,
        rows: usize,
        cols: usize,
        format: Format,
    ) -> Quantized {
        scalar::from_scaled(codes, scales, group, rows, cols, format)
    }

    /// The real weights again.
    pub fn dequantize(&self) -> Vec<f32> {
        let g = self.groups();
        let mut out = vec![0.0; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[r * self.cols + c] = self.w[r * self.cols + c] as f32
                    * (self.sw[r * g + c / w_group(self.format)] as f32 * self.base[r]);
            }
        }
        out
    }

    /// Checks sizes and the integer limits in the module text. Packing refuses weights that break them.
    pub fn check(&self) -> Result<(), String> {
        let g = self.groups();
        if self.w.len() != self.rows * self.cols || self.sw.len() != self.rows * g || self.base.len() != self.rows {
            return Err("sizes do not match rows and cols".into());
        }
        let (lo, hi, sw_max) = match self.format {
            Format::Q4 => (-8, 7, Q4_SW_MAX),
            Format::Q8 => (-127, 127, Q8_SW_MAX),
            Format::F32 => return Err("F32 is not a quantized format".into()),
        };
        if let Some(s) = self.sw.iter().find(|s| (**s as i32).abs() > sw_max) {
            return Err(format!("group scale {s} is above {sw_max}"));
        }
        if let Some(w) = self.w.iter().find(|w| (**w as i32) < lo || (**w as i32) > hi) {
            return Err(format!("weight {w} is outside {lo}..={hi}"));
        }
        if self.format == Format::Q8 && self.cols > 0 {
            for (i, group) in self
                .w
                .chunks(self.cols)
                .flat_map(|r| r.chunks(w_group(self.format)))
                .enumerate()
            {
                let m = scalar::q8_window_peak(group);
                if m > Q8_WINDOW_MAX {
                    return Err(format!("group {i} breaks the Q8 window rule: {m} > {Q8_WINDOW_MAX}"));
                }
            }
        }
        Ok(())
    }
}

/// Turns real weights into integers, choosing scales with a small search for the least squared error.
pub fn quantize(w: &[f32], rows: usize, cols: usize, format: Format) -> Quantized {
    scalar::quantize(w, rows, cols, format)
}

/// A weight matrix, already packed for the CPU it runs on. `rows` = outputs, `cols` = inputs.
pub struct Packed {
    rows: usize,
    cols: usize,
    format: Format,
    data: Bytes,
    backend: &'static Backend,
    /// What AVX2 found out about each block of Q4 weights (24 outputs x 128 inputs) when it first used it.
    #[cfg(target_arch = "x86_64")]
    marks: std::sync::Arc<[std::sync::atomic::AtomicU8]>,
}

impl Packed {
    fn new(backend: &'static Backend, rows: usize, cols: usize, format: Format, data: Bytes) -> Packed {
        Packed {
            rows,
            cols,
            format,
            data,
            backend,
            #[cfg(target_arch = "x86_64")]
            marks: match format {
                Format::Q4 => (0..rows.div_ceil(avx2::NR) * cols.div_ceil(X_BLOCK))
                    .map(|_| Default::default())
                    .collect(),
                _ => Default::default(),
            },
        }
    }

    /// `w` is row-major, rows x cols.
    pub fn from_f32(w: &[f32], rows: usize, cols: usize, format: Format) -> Packed {
        Self::from_f32_with(best(), w, rows, cols, format)
    }

    pub fn from_f32_with(backend: &'static Backend, w: &[f32], rows: usize, cols: usize, format: Format) -> Packed {
        assert_eq!(w.len(), rows * cols, "weights are not rows x cols");
        if format != Format::F32 {
            return Self::from_integers_with(backend, &quantize(w, rows, cols, format));
        }
        Self::pack(backend, rows, cols, format, |out| {
            (backend.pack_f32)(w, rows, cols, out)
        })
    }

    /// From the codes and scales of a portable file (`FORMAT.md`). `codes` is row-major with one value per byte, also for Q4.
    /// `scales` holds the same number of values for every row, one for the whole row or one per group of
    /// inputs, a multiple of [`w_group`]; how many inputs share one follows from its length.
    /// [`Quantized::from_scaled`] says what happens to them.
    pub fn from_quantized(codes: &[i8], scales: &[f32], rows: usize, cols: usize, format: Format) -> Packed {
        assert!(rows > 0 && cols > 0 && !scales.is_empty(), "an empty matrix");
        assert!(
            scales.len().is_multiple_of(rows),
            "scales are not the same number for every row"
        );
        let per_row = scales.len() / rows;
        assert!(
            cols.is_multiple_of(per_row),
            "{per_row} scales do not fit {cols} inputs"
        );
        Self::from_integers(&Quantized::from_scaled(
            codes,
            scales,
            cols / per_row,
            rows,
            cols,
            format,
        ))
    }

    /// From integers with 16-bit group scales. Panics if [`Quantized::check`] fails.
    pub fn from_integers(q: &Quantized) -> Packed {
        Self::from_integers_with(best(), q)
    }

    pub fn from_integers_with(backend: &'static Backend, q: &Quantized) -> Packed {
        if let Err(e) = q.check() {
            panic!("bad quantized weights: {e}");
        }
        Self::pack(backend, q.rows, q.cols, q.format, |out| {
            (backend.pack_quantized)(q, out)
        })
    }

    fn pack(backend: &'static Backend, rows: usize, cols: usize, format: Format, f: impl FnOnce(&mut [u8])) -> Packed {
        let len = (backend.byte_len)(rows, cols, format);
        let mut buf = AlignedBuf::new(len);
        f(&mut buf.as_mut_slice()[..len]);
        let data = Bytes::from_slice(&buf.as_slice()[..len]);
        Packed::new(backend, rows, cols, format, data)
    }

    /// A matrix with nothing in it, for somebody who only writes the weights down.
    pub fn none() -> Packed {
        Packed::new(best(), 0, 0, Format::F32, Bytes::from_slice(&[]))
    }

    /// Weights that were packed earlier with the same [`Packed::layout`], used in place from a memory-mapped file.
    /// They must start on a 64-byte boundary.
    pub fn from_bytes(data: Bytes, rows: usize, cols: usize, format: Format) -> Result<Packed, String> {
        let want = Packed::byte_len(rows, cols, format);
        if data.len() != want {
            return Err(format!("{rows} x {cols} {format:?}: {} bytes, not {want}", data.len()));
        }
        if !(data.as_slice().as_ptr() as usize).is_multiple_of(64) {
            return Err(format!("{rows} x {cols} {format:?}: not on a 64-byte boundary"));
        }
        Ok(Packed::new(best(), rows, cols, format, data))
    }

    /// What `from_bytes` expects for this shape on this CPU.
    pub fn byte_len(rows: usize, cols: usize, format: Format) -> usize {
        (best().byte_len)(rows, cols, format)
    }

    /// Names the packing used on this CPU. A packed file made with another layout has to be packed again.
    pub fn layout() -> &'static str {
        best().layout
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// The same bytes with their owner.
    pub fn bytes(&self) -> &Bytes {
        &self.data
    }

    /// The same matrix in `copy`, which holds what `from` holds, see [`Bytes::over`].
    pub fn over(&self, from: &Bytes, copy: &Bytes) -> Packed {
        Packed {
            data: self.data.over(from, copy),
            #[cfg(target_arch = "x86_64")]
            marks: self.marks.clone(),
            ..*self
        }
    }

    /// Some of the rows as a matrix of their own, in the same place. They start at a multiple of [`CUT_ROWS`] and end at one or
    /// with the matrix. `None` if this backend stores the rows in another way.
    pub fn cut(&self, rows: Range<usize>) -> Option<Packed> {
        let ends = rows.end == self.rows || rows.end.is_multiple_of(CUT_ROWS);
        if self.backend.name == scalar::BACKEND.name || !rows.start.is_multiple_of(CUT_ROWS) || !ends {
            return None;
        }
        let place = |rows| (self.backend.byte_len)(rows, self.cols, self.format);
        let data = self.data.part(place(rows.start)..place(rows.end))?;
        Some(Packed::new(self.backend, rows.len(), self.cols, self.format, data))
    }

    /// The real weights of one output, for a token embedding that shares its matrix with the output layer.
    pub fn row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "there is no row {row}");
        assert_eq!(out.len(), self.cols, "out is not one value per input");
        (self.backend.unpack_row)(self, row, out);
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn format(&self) -> Format {
        self.format
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// The interface
// ---------------------------------------------------------------------------------------------------------------------------

/// y = x * W^T + bias. `x` is n x cols, `y` is n x rows, both row-major f32.
/// Every row is quantized on its own, so a result never depends on which other rows share the call.
/// A NaN or infinity in a row makes that row's outputs NaN in the quantized formats.
pub fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], scratch: &mut Scratch) {
    assert_eq!(x.len(), n * w.cols, "x is not n x cols");
    assert_eq!(y.len(), n * w.rows, "y is not n x rows");
    if let Some(b) = bias {
        assert_eq!(b.len(), w.rows, "bias is not one value per output");
    }
    if n == 0 || w.rows == 0 {
        return;
    }
    if w.cols == 0 {
        for y in y.chunks_exact_mut(w.rows) {
            match bias {
                Some(b) => y.copy_from_slice(b),
                None => y.fill(0.0),
            }
        }
        return;
    }
    (w.backend.matmul)(w, x, n, bias, y, scratch)
}

/// Whether [`feed_forward`] can take these matrices (into the hidden units, and out of them) with `n` rows.
pub fn joins([input, output]: [&Packed; 2], n: usize) -> bool {
    std::ptr::eq(input.backend, output.backend)
        && input.rows == 2 * output.cols
        && input.backend.feed_forward.is_some()
        && (input.backend.joins)([input, output], n)
}

/// A whole feed-forward step, y = out(silu(gate) * up), where gate and up are the first and the second half of what `input`
/// makes of x. The same bits as [`matmul`], [`swiglu`] and [`matmul`], but nothing in between is ever written to memory as a
/// whole. Only where [`joins`] says yes.
pub fn feed_forward(
    [input, output]: [&Packed; 2],
    x: &[f32],
    n: usize,
    bias: [Option<&[f32]>; 2],
    y: &mut [f32],
    scratch: &mut Scratch,
) {
    assert!(joins([input, output], n), "no shortcut for these matrices");
    assert_eq!(x.len(), n * input.cols, "x is not n x cols");
    assert_eq!(y.len(), n * output.rows, "y is not n x rows");
    for (b, w) in bias.iter().zip([input, output]) {
        assert!(b.is_none_or(|b| b.len() == w.rows), "bias is not one value per output");
    }
    if let Some(f) = input.backend.feed_forward {
        f([input, output], x, n, bias, y, scratch);
    }
}

/// Plain f32 product for attention, C = A * B, with strides. A: m x k, B: k x n, C: m x n (overwritten).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c: &mut [f32],
    c_stride: usize,
    scratch: &mut Scratch,
) {
    best().gemm_f32(m, n, k, a, a_stride, b, b_stride, c, c_stride, scratch);
}

/// Depthwise conv over time, kernel 9, "same" padding with zeros. `x` and `y` are t x channels. `kernel` is 9 x channels:
/// first the weights of the oldest frame for every channel, last those of the newest.
pub fn depthwise_9(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    best().depthwise_9(x, t, channels, kernel, bias, y);
}

/// y[c] = bias[c] + sum over i of rows[i][c] * kernel[i * channels + c]. One output position of a depthwise conv:
/// 9 frames in the encoder, or 3 x 3 positions in the subsampling.
pub fn weighted_sum_9(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    best().weighted_sum_9(rows, kernel, bias, y);
}

/// x = x * sigmoid(x)
pub fn silu(x: &mut [f32]) {
    (best().silu)(x);
}

/// y = silu(gate) * up
pub fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    best().swiglu(gate, up, y);
}

/// y = x * sigmoid(gate)
pub fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    best().glu(x, gate, y);
}

/// Softmax of every row of `cols` values, in place.
pub fn softmax_rows(x: &mut [f32], cols: usize) {
    best().softmax_rows(x, cols);
}

/// For every row of `weight.len()` values: y = weight * x / sqrt(mean(x^2) + eps).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    best().rms_norm(x, weight, eps, y);
}

/// y += scale * x
pub fn add_scaled(y: &mut [f32], x: &[f32], scale: f32) {
    best().add_scaled(y, x, scale);
}

/// Rotary position, in place, on one head of one frame. `cos` and `sin` hold half as many values as `x`:
/// (a, b) = (first half, second half) becomes (a cos - b sin, b cos + a sin).
pub fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    best().rotate(x, cos, sin);
}

/// Natural exponential, in place.
pub fn exp(x: &mut [f32]) {
    (best().exp)(x);
}

/// Natural logarithm of positive, normal values, in place.
pub fn log(x: &mut [f32]) {
    (best().log)(x);
}

/// To half precision: nearest, ties to even. Too large becomes infinity, NaN stays NaN.
pub fn f32_to_f16(from: &[f32], to: &mut [u16]) {
    best().f32_to_f16(from, to);
}

/// From half precision, exact.
pub fn f16_to_f32(from: &[u16], to: &mut [f32]) {
    best().f16_to_f32(from, to);
}

/// The same functions on a chosen backend. All sizes are checked here, so the unsafe code behind them can rely on them.
impl Backend {
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        a_stride: usize,
        b: &[f32],
        b_stride: usize,
        c: &mut [f32],
        c_stride: usize,
        scratch: &mut Scratch,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        assert!(c_stride >= n && c.len() >= (m - 1) * c_stride + n, "c is too small");
        if k > 0 {
            assert!(a_stride >= k && a.len() >= (m - 1) * a_stride + k, "a is too small");
            assert!(b_stride >= n && b.len() >= (k - 1) * b_stride + n, "b is too small");
        }
        (self.gemm_f32)(m, n, k, a, a_stride, b, b_stride, c, c_stride, scratch);
    }

    pub fn depthwise_9(&self, x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), t * channels, "x is not t x channels");
        assert_eq!(y.len(), t * channels, "y is not t x channels");
        assert_eq!(kernel.len(), 9 * channels, "kernel is not 9 x channels");
        assert_eq!(bias.len(), channels, "bias is not one value per channel");
        (self.depthwise_9)(x, t, channels, kernel, bias, y);
    }

    pub fn weighted_sum_9(&self, rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
        assert!(rows.iter().all(|r| r.len() == y.len()), "rows and y differ in length");
        assert_eq!(kernel.len(), 9 * y.len(), "kernel is not 9 x channels");
        assert_eq!(bias.len(), y.len(), "bias is not one value per channel");
        (self.weighted_sum_9)(rows, kernel, bias, y);
    }

    pub fn swiglu(&self, gate: &[f32], up: &[f32], y: &mut [f32]) {
        assert!(gate.len() == y.len() && up.len() == y.len());
        (self.swiglu)(gate, up, y);
    }

    pub fn glu(&self, x: &[f32], gate: &[f32], y: &mut [f32]) {
        assert!(gate.len() == y.len() && x.len() == y.len());
        (self.glu)(x, gate, y);
    }

    pub fn softmax_rows(&self, x: &mut [f32], cols: usize) {
        if !x.is_empty() {
            assert_eq!(x.len() % cols, 0, "x is not whole rows");
            (self.softmax_rows)(x, cols);
        }
    }

    pub fn rms_norm(&self, x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        if !x.is_empty() {
            assert_eq!(x.len() % weight.len(), 0, "x is not whole rows");
            (self.rms_norm)(x, weight, eps, y);
        }
    }

    pub fn add_scaled(&self, y: &mut [f32], x: &[f32], scale: f32) {
        assert_eq!(x.len(), y.len());
        (self.add_scaled)(y, x, scale);
    }

    pub fn f32_to_f16(&self, from: &[f32], to: &mut [u16]) {
        assert_eq!(from.len(), to.len());
        (self.f32_to_f16)(from, to);
    }

    pub fn f16_to_f32(&self, from: &[u16], to: &mut [f32]) {
        assert_eq!(from.len(), to.len());
        (self.f16_to_f32)(from, to);
    }

    pub fn rotate(&self, x: &mut [f32], cos: &[f32], sin: &[f32]) {
        assert!(cos.len() * 2 == x.len() && sin.len() == cos.len());
        (self.rotate)(x, cos, sin);
    }
}

/// How many f32 values the prepared keys and values of one head need, for `t` frames. It can be more than 2 * t * head.
pub fn attention_len(t: usize, head: usize) -> usize {
    (best().attention_len)(t, head)
}

/// Prepares the keys and values of one head once, for any number of queries. `k` and `v` are t rows of `head` values, not
/// turned, and `packed` has `attention_len(t, head)` values. What is written there belongs to this backend and this run: it is
/// plain data that threads can share, but never goes into a file.
pub fn attention_pack(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    best().attention_pack(k, k_stride, v, v_stride, t, head, packed);
}

/// [`attention_len`] for keys and values that are kept: made once and read many times. They may have another form, so they go
/// only to [`kept_attention`].
pub fn kept_len(t: usize, head: usize) -> usize {
    (keeper().attention_len)(t, head)
}

/// [`attention_pack`] for keys and values that are kept, and for frames `part` of `t` alone, so that nobody has to hold all of
/// them at once. `k` and `v` start with the first frame of the part. It starts at a multiple of [`PACK_FRAMES`], and only the
/// last part may end elsewhere.
#[allow(clippy::too_many_arguments)]
pub fn kept_pack(
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    part: Range<usize>,
    t: usize,
    head: usize,
    packed: &mut [f32],
) {
    keeper().attention_pack_part(k, k_stride, v, v_stride, part, t, head, packed);
}

/// [`attention`] over keys and values that are kept.
#[allow(clippy::too_many_arguments)]
pub fn kept_attention(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    seen: Option<&mut [f32]>,
    scratch: &mut Scratch,
) {
    keeper().attention(packed, t, head, q, q_stride, n, seen, scratch);
}

/// q = softmax(q * k^T) * v for n rows, in place. A row does not depend on the other rows of the call.
/// `seen` (t values for each of the last rows, one row or more) gets their softmax weights added. No rows change nothing; with
/// t = 0 the result is zero.
/// Backends agree within a few units in the last place of the softmax, not bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    packed: &[f32],
    t: usize,
    head: usize,
    q: &mut [f32],
    q_stride: usize,
    n: usize,
    seen: Option<&mut [f32]>,
    scratch: &mut Scratch,
) {
    best().attention(packed, t, head, q, q_stride, n, seen, scratch);
}

impl Backend {
    #[allow(clippy::too_many_arguments)]
    pub fn attention_pack(
        &self,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        t: usize,
        head: usize,
        packed: &mut [f32],
    ) {
        self.attention_pack_part(k, k_stride, v, v_stride, 0..t, t, head, packed);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_pack_part(
        &self,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        part: Range<usize>,
        t: usize,
        head: usize,
        packed: &mut [f32],
    ) {
        assert_eq!(
            packed.len(),
            (self.attention_len)(t, head),
            "packed is not attention_len long"
        );
        assert!(
            part.start <= part.end
                && part.end <= t
                && part.start.is_multiple_of(PACK_FRAMES)
                && (part.end == t || part.end.is_multiple_of(PACK_FRAMES)),
            "{part:?} is not a part of {t} frames"
        );
        let n = part.len();
        if n > 0 {
            assert!(
                k_stride >= head && k.len() >= (n - 1) * k_stride + head,
                "k is too small"
            );
            assert!(
                v_stride >= head && v.len() >= (n - 1) * v_stride + head,
                "v is too small"
            );
        }
        (self.attention_pack)(k, k_stride, v, v_stride, part, t, head, packed);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        packed: &[f32],
        t: usize,
        head: usize,
        q: &mut [f32],
        q_stride: usize,
        n: usize,
        seen: Option<&mut [f32]>,
        scratch: &mut Scratch,
    ) {
        assert_eq!(
            packed.len(),
            (self.attention_len)(t, head),
            "packed is not attention_len long"
        );
        assert!(
            seen.as_ref()
                .is_none_or(|s| s.len() <= n.max(1) * t && (t == 0 || s.len().is_multiple_of(t))),
            "seen is not one value per frame for some of the rows"
        );
        if n > 0 {
            assert!(
                q_stride >= head && q.len() >= (n - 1) * q_stride + head,
                "q is too small"
            );
        }
        (self.attention)(packed, t, head, q, q_stride, n, seen, scratch);
    }
}

/// `seen` holds the last rows of all scores, and `scores` a block of them that `after` more follow (all counted in values). Where
/// the block goes in `seen`, and which part of it. Both are empty if the block comes too early.
pub(crate) fn last_rows(seen: usize, scores: usize, after: usize) -> (Range<usize>, Range<usize>) {
    let end = seen.saturating_sub(after);
    let len = end.min(scores);
    (end - len..end, scores - len..scores)
}

/// Attention made of a backend's own product and softmax: turned keys, then the values.
pub(crate) mod portable {
    use super::{Backend, Range, Scratch, last_rows};

    const BLOCK: usize = 32;

    pub fn len(t: usize, head: usize) -> usize {
        2 * t * head
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        part: Range<usize>,
        t: usize,
        head: usize,
        packed: &mut [f32],
    ) {
        let (keys, values) = packed.split_at_mut(t * head);
        for (i, frame) in part.enumerate() {
            for (d, x) in k[i * k_stride..][..head].iter().enumerate() {
                keys[d * t + frame] = *x;
            }
            values[frame * head..][..head].copy_from_slice(&v[i * v_stride..][..head]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        backend: &Backend,
        packed: &[f32],
        t: usize,
        head: usize,
        q: &mut [f32],
        q_stride: usize,
        n: usize,
        mut seen: Option<&mut [f32]>,
        s: &mut Scratch,
    ) {
        if t == 0 {
            (0..n).for_each(|r| q[r * q_stride..][..head].fill(0.0));
            return;
        }
        let (keys, values) = packed.split_at(t * head);
        let mut scores = std::mem::take(&mut s.scores);
        if scores.len() < BLOCK.min(n) * t {
            scores.resize(BLOCK.min(n) * t, 0.0);
        }
        for first in (0..n).step_by(BLOCK) {
            let m = BLOCK.min(n - first);
            let (q, scores) = (&mut q[first * q_stride..], &mut scores[..m * t]);
            backend.gemm_f32(m, t, head, q, q_stride, keys, t, scores, t, s);
            backend.softmax_rows(scores, t);
            if let Some(seen) = &mut seen {
                let (to, from) = last_rows(seen.len(), scores.len(), (n - first - m) * t);
                backend.add_scaled(&mut seen[to], &scores[from], 1.0);
            }
            backend.gemm_f32(m, head, t, scores, t, values, head, q, q_stride, s);
        }
        s.scores = scores;
    }
}

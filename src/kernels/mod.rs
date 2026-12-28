//! The arithmetic. Everything above this module is plain safe Rust that calls these functions.
//!
//! One thread per call. No allocation after warm-up: buffers live in [`Scratch`]. `scalar` is the slow, obviously right
//! version that every other version is tested against.
//!
//! STUB: the engine wrote this file so that work can start. From the first commit on it belongs to `kernels-x86`.

mod bytes;
mod scalar;

pub use bytes::Bytes;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    F32,
    Q8,
    Q4,
}

/// A weight matrix, already packed for the CPU it runs on. `rows` = outputs, `cols` = inputs.
pub struct Packed {
    rows: usize,
    cols: usize,
    format: Format,
    data: Bytes,
}

impl Packed {
    /// `w` is row-major, rows x cols.
    pub fn from_f32(w: &[f32], rows: usize, cols: usize, format: Format) -> Packed {
        assert_eq!(w.len(), rows * cols);
        match format {
            Format::F32 => Packed {
                rows,
                cols,
                format,
                data: Bytes::from_f32(w.to_vec()),
            },
            Format::Q8 | Format::Q4 => unimplemented!("8 and 4 bits come from kernels-x86"),
        }
    }

    /// Weights that were packed earlier with the same [`Packed::layout`], used in place from a memory-mapped file.
    pub fn from_bytes(data: Bytes, rows: usize, cols: usize, format: Format) -> Result<Packed, String> {
        let want = Packed::byte_len(rows, cols, format);
        if data.len() != want {
            return Err(format!("{rows} x {cols} {format:?}: {} bytes, not {want}", data.len()));
        }
        Ok(Packed {
            rows,
            cols,
            format,
            data,
        })
    }

    /// What `from_bytes` expects for this shape on this CPU.
    pub fn byte_len(rows: usize, cols: usize, format: Format) -> usize {
        match format {
            Format::F32 => rows * cols * 4,
            Format::Q8 | Format::Q4 => unimplemented!("8 and 4 bits come from kernels-x86"),
        }
    }

    /// Names the packing used on this CPU. A packed file made with another layout has to be packed again.
    pub fn layout() -> &'static str {
        "scalar-1"
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.data.as_slice()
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

/// Buffers for the kernels, one per thread. They grow to the largest size asked for and stay.
#[derive(Default)]
pub struct Scratch {}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }
}

/// y = x * W^T + bias. `x` is n x cols, `y` is n x rows, both row-major f32.
/// Every row of `x` is quantized on its own, with one scale per block of inputs, so a result never depends on which other
/// frames share the call.
pub fn matmul(w: &Packed, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32], scratch: &mut Scratch) {
    assert_eq!(x.len(), n * w.cols);
    assert_eq!(y.len(), n * w.rows);
    assert!(bias.is_none_or(|b| b.len() == w.rows));
    let _ = scratch;
    match w.format {
        Format::F32 => scalar::matmul_f32(w.data.as_f32(), w.rows, w.cols, x, bias, y),
        Format::Q8 | Format::Q4 => unimplemented!("8 and 4 bits come from kernels-x86"),
    }
}

/// Plain f32 product for attention, C = A * B, with strides. A: m x k, B: k x n.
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
    let _ = scratch;
    scalar::gemm_f32(m, n, k, a, a_stride, b, b_stride, c, c_stride);
}

/// Depthwise conv over time, kernel 9, "same" padding with zeros. `x` and `y` are t x channels. `kernel` is 9 x channels:
/// first the weights of the oldest frame for every channel, last those of the newest.
pub fn depthwise_9(x: &[f32], t: usize, channels: usize, kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    scalar::depthwise_9(x, t, channels, kernel, bias, y);
}

/// y[c] = bias[c] + sum over i of rows[i][c] * kernel[i * channels + c]. One output position of a depthwise conv:
/// 9 frames in the encoder, or 3 x 3 positions in the subsampling.
pub fn weighted_sum_9(rows: [&[f32]; 9], kernel: &[f32], bias: &[f32], y: &mut [f32]) {
    scalar::weighted_sum_9(rows, kernel, bias, y);
}

/// x = x * sigmoid(x)
pub fn silu(x: &mut [f32]) {
    scalar::silu(x);
}

/// y = silu(gate) * up
pub fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    scalar::swiglu(gate, up, y);
}

/// y = x * sigmoid(gate)
pub fn glu(x: &[f32], gate: &[f32], y: &mut [f32]) {
    scalar::glu(x, gate, y);
}

/// Softmax of every row of `cols` values, in place.
pub fn softmax_rows(x: &mut [f32], cols: usize) {
    scalar::softmax_rows(x, cols);
}

/// For every row of `weight.len()` values: y = weight * x / sqrt(mean(x^2) + eps).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    scalar::rms_norm(x, weight, eps, y);
}

/// y += scale * x
pub fn add_scaled(y: &mut [f32], x: &[f32], scale: f32) {
    scalar::add_scaled(y, x, scale);
}

/// Rotary position, in place, on one head of one frame. `cos` and `sin` hold half as many values as `x`:
/// (a, b) = (first half, second half) becomes (a cos - b sin, b cos + a sin).
pub fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    scalar::rotate(x, cos, sin);
}

/// Natural exponential, in place.
pub fn exp(x: &mut [f32]) {
    scalar::exp(x);
}

/// Natural logarithm of positive values, in place.
pub fn log(x: &mut [f32]) {
    scalar::log(x);
}

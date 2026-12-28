//! Where the numbers come from.
//!
//! The engine does not use the checkpoint's matrices as they are. Matrices that read the same input are stacked into one,
//! and constant factors are multiplied into the weights once instead of into the data every time:
//!
//! | Engine | Checkpoint |
//! |---|---|
//! | `enc.N.ff1.in`, `.ff2.in`, `dec.N.ffn.in` | gate over up |
//! | `enc.N.ff1.out`, `.ff2.out` | half of down, because the layer adds half of the result |
//! | `enc.N.att.in`, `dec.N.self.in` | q over k over v |
//! | `*.q_norm` | divided by the root of the head size, the factor inside the softmax |
//! | `enc.N.conv.depth` | the convolution with its BatchNorm |
//! | `dec.N.cross.memory` | k over v, times the bridge from encoder to decoder |
//! | `sub.out` | columns in the order (frequency, channel), as the data comes |
use crate::Result;
use crate::config::{Config, SUBSAMPLING, TAPS};
use crate::kernels::{Bytes, Format, Packed};
use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// A matrix with its bias.
pub struct Linear {
    pub weight: Packed,
    pub bias: Option<Bytes>,
}

pub trait Source {
    fn config(&self) -> &Config;
    /// The text the config was read from.
    fn config_json(&self) -> String;
    fn tokenizer(&self) -> Result<Tokenizer>;
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed>;
    fn vector(&self, name: &str, len: usize) -> Result<Bytes>;
    /// The token embedding as 16-bit floats, one row per token. Only the pages of the tokens in use are ever read.
    fn embedding(&self) -> Result<Bytes>;

    fn linear(&self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.matrix(name, rows, cols)?,
            bias: None,
        })
    }

    fn linear_with_bias(&self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.matrix(name, rows, cols)?,
            bias: Some(self.vector(&format!("{name}.bias"), rows)?),
        })
    }
}

/// The published checkpoint: a folder with `model.safetensors`, `config.json` and `tokenizer.json`.
pub struct Checkpoint {
    folder: PathBuf,
    config: Config,
    config_json: String,
    data: Bytes,
    index: HashMap<String, (Vec<usize>, usize, usize)>,
    format: Format,
}

impl Checkpoint {
    pub fn open(folder: &Path, format: Format) -> Result<Checkpoint> {
        let config_json = std::fs::read_to_string(folder.join("config.json"))?;
        let data = Bytes::map(&File::open(folder.join("model.safetensors"))?)?;
        let bytes = data.as_slice();
        let length = bytes.first_chunk::<8>().ok_or("model.safetensors is empty")?;
        let start = 8 + u64::from_le_bytes(*length) as usize;
        let header: Value = serde_json::from_slice(bytes.get(8..start).ok_or("model.safetensors is cut short")?)?;
        let mut index = HashMap::new();
        for (name, entry) in header.as_object().ok_or("model.safetensors: no index")? {
            // Everything the text needs is stored as BF16.
            if entry["dtype"] != "BF16" {
                continue;
            }
            let numbers = |v: &Value| -> Option<Vec<usize>> {
                v.as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect()
            };
            let shape = numbers(&entry["shape"]).ok_or("model.safetensors: a tensor without a shape")?;
            let place = numbers(&entry["data_offsets"]).filter(|p| p.len() == 2);
            let place = place.ok_or("model.safetensors: a tensor without a place")?;
            index.insert(name.clone(), (shape, start + place[0], start + place[1]));
        }
        Ok(Checkpoint {
            folder: folder.to_owned(),
            config: Config::parse(&config_json)?,
            config_json,
            data,
            index,
            format,
        })
    }

    fn raw(&self, name: &str, size: usize) -> Result<Bytes> {
        let (shape, start, end) = self.index.get(name).ok_or_else(|| format!("no tensor {name}"))?;
        let bytes = self.data.part(*start..*end).ok_or("model.safetensors is cut short")?;
        if shape.iter().product::<usize>() != size || bytes.len() != 2 * size {
            return Err(format!("{name} has shape {shape:?}, not {size} values").into());
        }
        Ok(bytes)
    }

    fn tensor(&self, name: &str, size: usize) -> Result<Vec<f32>> {
        let bytes = self.raw(name, size)?;
        let pairs = bytes.as_slice().as_chunks::<2>().0;
        Ok(pairs.iter().map(|&b| widen(u16::from_le_bytes(b))).collect())
    }

    /// Several tensors of the same width, one below the other.
    fn stack(&self, prefix: &str, names: &[&str], size: usize) -> Result<Vec<f32>> {
        let mut all = Vec::with_capacity(size);
        let sizes = names.iter().map(|name| {
            let name = format!("{prefix}{name}");
            let shape = self.index.get(&name).map(|t| t.0.iter().product());
            shape.map(|n: usize| (name, n))
        });
        for part in sizes {
            let (name, n) = part.ok_or_else(|| format!("no tensor {prefix}{names:?}"))?;
            all.extend(self.tensor(&name, n)?);
        }
        if all.len() != size {
            return Err(format!("{prefix}{names:?} hold {} values, not {size}", all.len()).into());
        }
        Ok(all)
    }

    /// An engine matrix, row-major.
    pub fn matrix_f32(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let size = rows * cols;
        let (part, prefix) = self.place(name);
        let get = |names: &[&str]| self.stack(&prefix, names, size);
        let halved = |mut w: Vec<f32>| {
            w.iter_mut().for_each(|w| *w *= 0.5);
            w
        };
        match part.as_str() {
            "sub.conv" => get(&["conv.0.weight"]),
            "sub.point1" => get(&["conv.3.weight"]),
            "sub.point2" => get(&["conv.6.weight"]),
            "sub.out" => {
                let w = get(&["out.weight"])?;
                let (channels, bins) = (self.config.sub_channels, self.config.mels / SUBSAMPLING);
                let mut sorted = Vec::with_capacity(size);
                for row in w.chunks_exact(cols) {
                    sorted.extend((0..cols).map(|i| row[i % channels * bins + i / channels]));
                }
                Ok(sorted)
            }
            "enc.ff1.in" => get(&["feed_forward1.gate_proj.weight", "feed_forward1.up_proj.weight"]),
            "enc.ff2.in" => get(&["feed_forward2.gate_proj.weight", "feed_forward2.up_proj.weight"]),
            "enc.ff1.out" => get(&["feed_forward1.down_proj.weight"]).map(halved),
            "enc.ff2.out" => get(&["feed_forward2.down_proj.weight"]).map(halved),
            "enc.att.in" => get(&[
                "self_attn.linear_q.weight",
                "self_attn.linear_k.weight",
                "self_attn.linear_v.weight",
            ]),
            "enc.att.out" => get(&["self_attn.linear_out.weight"]),
            "enc.conv.in" => get(&["conv.pointwise_conv1.weight"]),
            "enc.conv.out" => get(&["conv.pointwise_conv2.weight"]),
            "dec.self.in" => get(&[
                "self_attention.q_proj.weight",
                "self_attention.k_proj.weight",
                "self_attention.v_proj.weight",
            ]),
            "dec.self.out" => get(&["self_attention.o_proj.weight"]),
            "dec.cross.q" => get(&["cross_attention.q_proj.weight"]),
            "dec.cross.out" => get(&["cross_attention.o_proj.weight"]),
            "dec.cross.memory" => {
                let width = self.config.decoder.width;
                let names = ["cross_attention.k_proj.weight", "cross_attention.v_proj.weight"];
                let kv = self.stack(&prefix, &names, rows * width)?;
                let bridge = self.tensor("transf_decoder._decoder.encoder_bridge.weight", width * cols)?;
                Ok(product(&kv, &bridge, width, cols))
            }
            "dec.ffn.in" => get(&["ffn.gate_proj.weight", "ffn.up_proj.weight"]),
            "dec.ffn.out" => get(&["ffn.down_proj.weight"]),
            "dec.output" => self.tensor(EMBEDDING, size),
            _ => Err(format!("no matrix called {name}").into()),
        }
    }

    /// An engine vector.
    pub fn vector_f32(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (part, prefix) = self.place(name);
        let get = |names: &[&str]| self.stack(&prefix, names, len);
        let times = |mut v: Vec<f32>, by: f32| {
            v.iter_mut().for_each(|v| *v *= by);
            v
        };
        let root = |head: usize| 1. / (head as f32).sqrt();
        match part.as_str() {
            "sub.conv.bias" => get(&["conv.0.bias"]),
            "sub.depth1" => get(&["conv.2.weight"]).map(|w| taps_first(&w)),
            "sub.depth1.bias" => get(&["conv.2.bias"]),
            "sub.point1.bias" => get(&["conv.3.bias"]),
            "sub.depth2" => get(&["conv.5.weight"]).map(|w| taps_first(&w)),
            "sub.depth2.bias" => get(&["conv.5.bias"]),
            "sub.point2.bias" => get(&["conv.6.bias"]),
            "sub.out.bias" => get(&["out.bias"]),
            "enc.ff1.norm" => get(&["norm_feed_forward1.weight"]),
            "enc.ff2.norm" => get(&["norm_feed_forward2.weight"]),
            "enc.ff1.in.bias" => get(&["feed_forward1.gate_proj.bias", "feed_forward1.up_proj.bias"]),
            "enc.ff2.in.bias" => get(&["feed_forward2.gate_proj.bias", "feed_forward2.up_proj.bias"]),
            "enc.ff1.out.bias" => get(&["feed_forward1.down_proj.bias"]).map(|b| times(b, 0.5)),
            "enc.ff2.out.bias" => get(&["feed_forward2.down_proj.bias"]).map(|b| times(b, 0.5)),
            "enc.att.norm" => get(&["norm_self_att.weight"]),
            "enc.att.q_norm" => get(&["self_attn.q_norm.weight"]).map(|w| times(w, root(len))),
            "enc.att.k_norm" => get(&["self_attn.k_norm.weight"]),
            "enc.att.out.bias" => get(&["self_attn.linear_out.bias"]),
            "enc.conv.norm" => get(&["norm_conv.weight"]),
            "enc.conv.in.bias" => get(&["conv.pointwise_conv1.bias"]),
            "enc.conv.depth" => {
                let scale = self.batch_scale(&prefix)?;
                let mut w = taps_first(&get(&["conv.depthwise_conv.weight"])?);
                for row in w.chunks_exact_mut(scale.len()) {
                    row.iter_mut().zip(&scale).for_each(|(w, s)| *w *= s);
                }
                Ok(w)
            }
            "enc.conv.depth.bias" => {
                let scale = self.batch_scale(&prefix)?;
                let bias = get(&["conv.depthwise_conv.bias"])?;
                let mean = get(&["conv.batch_norm.running_mean"])?;
                let shift = get(&["conv.batch_norm.bias"])?;
                Ok((0..len).map(|c| (bias[c] - mean[c]) * scale[c] + shift[c]).collect())
            }
            "enc.conv.out.bias" => get(&["conv.pointwise_conv2.bias"]),
            "enc.norm" => self.tensor("encoder.final_norm.weight", len),
            "dec.self.norm" => get(&["self_norm.weight"]),
            "dec.self.q_norm" => get(&["self_attention.q_norm.weight"]).map(|w| times(w, root(len))),
            "dec.self.k_norm" => get(&["self_attention.k_norm.weight"]),
            "dec.cross.norm" => get(&["cross_norm.weight"]),
            "dec.cross.q_norm" => get(&["cross_attention.q_norm.weight"]).map(|w| times(w, root(len))),
            "dec.cross.k_norm" => get(&["cross_attention.k_norm.weight"]),
            "dec.ffn.norm" => get(&["ffn_norm.weight"]),
            "dec.norm" => self.tensor("transf_decoder._decoder.final_norm.weight", len),
            _ => Err(format!("no vector called {name}").into()),
        }
    }

    fn batch_scale(&self, prefix: &str) -> Result<Vec<f32>> {
        let width = self.config.encoder.width;
        let weight = self.stack(prefix, &["conv.batch_norm.weight"], width)?;
        let variance = self.stack(prefix, &["conv.batch_norm.running_var"], width)?;
        Ok(weight
            .iter()
            .zip(variance)
            .map(|(w, v)| w / (v + 1e-5).sqrt())
            .collect())
    }

    /// `enc.3.ff1.in` is part `enc.ff1.in` of the layer whose tensors start with `encoder.layers.3.`.
    fn place(&self, name: &str) -> (String, String) {
        let mut words = name.splitn(3, '.');
        let (stack, layer, rest) = (words.next(), words.next(), words.next());
        let folder = match stack {
            Some("enc") => "encoder.layers",
            Some("dec") => "transf_decoder._decoder.layers",
            _ => "",
        };
        match (stack, layer.map(str::parse::<usize>), rest) {
            (Some(stack), Some(Ok(layer)), Some(rest)) => (format!("{stack}.{rest}"), format!("{folder}.{layer}.")),
            _ => (name.to_owned(), "encoder.pre_encode.".to_owned()),
        }
    }
}

const EMBEDDING: &str = "transf_decoder._decoder.embedding.token_embedding.weight";

impl Source for Checkpoint {
    fn config(&self) -> &Config {
        &self.config
    }

    fn config_json(&self) -> String {
        self.config_json.clone()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_json(&std::fs::read_to_string(self.folder.join("tokenizer.json"))?)
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
        let w = self.matrix_f32(name, rows, cols)?;
        // The first convolution sees 9 inputs. Fewer bits would save nothing there.
        let format = if cols <= TAPS { Format::F32 } else { self.format };
        Ok(Packed::from_f32(&w, rows, cols, format))
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        Ok(Bytes::from_f32(self.vector_f32(name, len)?))
    }

    fn embedding(&self) -> Result<Bytes> {
        let bytes = self.raw(EMBEDDING, self.config.vocab * self.config.decoder.width)?;
        // The checkpoint's header can have an odd length. Then nothing in the file is aligned.
        let aligned = (bytes.as_slice().as_ptr() as usize).is_multiple_of(2);
        Ok(if aligned {
            bytes
        } else {
            Bytes::from_slice(bytes.as_slice())
        })
    }
}

/// BF16 is the upper half of an f32.
pub fn widen(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

/// Channels x 9 to 9 x channels.
fn taps_first(w: &[f32]) -> Vec<f32> {
    let channels = w.len() / TAPS;
    (0..w.len()).map(|i| w[i % channels * TAPS + i / channels]).collect()
}

/// A * B, where A has `inner` columns and B has `cols`.
fn product(a: &[f32], b: &[f32], inner: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() / inner * cols);
    let mut sums = vec![0f64; cols];
    for a in a.chunks_exact(inner) {
        sums.fill(0.);
        for (&a, b) in a.iter().zip(b.chunks_exact(cols)) {
            let a = f64::from(a);
            sums.iter_mut().zip(b).for_each(|(s, &b)| *s += a * f64::from(b));
        }
        out.extend(sums.iter().map(|&s| s as f32));
    }
    out
}

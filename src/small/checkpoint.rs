//! The published weights: a folder with `model.safetensors` (F32, with the names of the training code), `model_config.json` and
//! `tokens.txt`. Here they get the engine's names and orders.
//!
//! | Engine | Checkpoint |
//! |---|---|
//! | `S.L.att.in` (queries, keys, positions), `S.L.att.pos` | `self_attn_weights.in_proj`, `.linear_pos` |
//! | `S.L.ff1.in`, `S.L.ff1.out`, ... `ff3` | `feed_forward1.in_proj`, `.out_proj`, ... |
//! | `S.L.mix.in` (tanh, values, factors), `S.L.mix.out` | `nonlin_attention` |
//! | `S.L.look1`, `look2` | `self_attn1`, `self_attn2` |
//! | `S.L.conv1.in` (value, gate), `.depth`, `.out`, `conv2` | `conv_module1`, `conv_module2` |
//! | `S.L.middle`, `S.L.bypass`, `S.L.norm`, `S.L.norm.scale` | `bypass_mid`, `bypass`, `norm.bias`, e^`norm.log_scale` |
//! | `S.down`, `down` | softmax of `downsample.bias`, `downsample_output.bias` |
//! | `S.join` | `out_combiner.bypass_scale` |
//! | `sub.conv1` to `sub.conv3`, columns (time, frequency, channel) | `encoder_embed.conv.0`, `.4`, `.7` |
//! | `sub.depth`, `sub.point1`, `sub.point2`, `sub.out`, `sub.norm` | `encoder_embed.convnext`, `.out`, `.out_norm` |
//! | `dec.embedding`, `dec.conv`, `join.enc`, `join.dec`, `join.out` | `decoder`, `joiner` |
use super::config::Config;
use crate::Result;
use crate::kernels::{Bytes, Format, Packed};
use crate::tokenizer::Tokenizer;
use crate::weights::Tensors;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct Checkpoint {
    folder: PathBuf,
    config: Config,
    config_json: String,
    data: Bytes,
    /// Shape and place of every tensor.
    index: HashMap<String, (Vec<usize>, usize, usize)>,
    format: Format,
}

impl Checkpoint {
    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn is_one(folder: &Path) -> bool {
        folder.join("model_config.json").is_file()
    }

    pub fn open(folder: &Path, format: Format) -> Result<Checkpoint> {
        let config_json = std::fs::read_to_string(folder.join("model_config.json"))?;
        let data = Bytes::map(&File::open(folder.join("model.safetensors"))?)?;
        let bytes = data.as_slice();
        let length = bytes.first_chunk::<8>().ok_or("model.safetensors is empty")?;
        let start = 8 + u64::from_le_bytes(*length) as usize;
        let header: Value = serde_json::from_slice(bytes.get(8..start).ok_or("model.safetensors is cut short")?)?;
        let mut index = HashMap::new();
        for (name, entry) in header.as_object().ok_or("model.safetensors: no index")? {
            if entry["dtype"] != "F32" {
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

    /// A tensor with its shape. A single number has none.
    fn tensor(&self, name: &str) -> Result<(&[usize], Vec<f32>)> {
        let (shape, start, end) = self.index.get(name).ok_or_else(|| format!("no tensor {name}"))?;
        let bytes = self.data.as_slice().get(*start..*end);
        let values = bytes.ok_or("model.safetensors is cut short")?.as_chunks::<4>().0;
        if shape.iter().product::<usize>() != values.len() {
            return Err(format!("{name} has shape {shape:?}, but {} values", values.len()).into());
        }
        Ok((shape, values.iter().map(|&b| f32::from_le_bytes(b)).collect()))
    }

    /// Any matrix or vector of the engine, row by row.
    pub fn values(&self, name: &str, size: usize) -> Result<Vec<f32>> {
        let (path, change) = self.place(name)?;
        let (shape, values) = self.tensor(&path)?;
        if values.len() != size {
            return Err(format!("{path} has shape {shape:?}, not {size} values").into());
        }
        // The axes in the order they get, and the lengths they have.
        let turned = |shape: [usize; 4], order: [usize; 4]| -> Vec<f32> {
            let step = |axis: usize| shape[axis + 1..].iter().product::<usize>();
            let [a, b, c, d] = order.map(|axis| (shape[axis], step(axis)));
            let mut out = Vec::with_capacity(size);
            for i in (0..size).step_by(shape[order[3]]) {
                let at = i / d.0;
                let from = at / c.0 / b.0 % a.0 * a.1 + at / c.0 % b.0 * b.1 + at % c.0 * c.1;
                out.extend((0..d.0).map(|j| values[from + j * d.1]));
            }
            out
        };
        Ok(match (change, shape) {
            (Change::None, _) => values,
            (Change::Exp, _) => values.iter().map(|x| x.exp()).collect(),
            (Change::Softmax, _) => {
                let sum: f32 = values.iter().map(|x| x.exp()).sum();
                values.iter().map(|x| x.exp() / sum).collect()
            }
            // Output, channel, time, frequency: the channel goes last.
            (Change::ChannelLast, &[o, c, t, f]) => turned([o, c, t, f], [0, 2, 3, 1]),
            // Channel, 1, time, frequency: the channel goes last.
            (Change::DepthLast, &[c, 1, t, f]) => turned([1, c, t, f], [0, 2, 3, 1]),
            (Change::DepthLast, &[c, 1, t]) => turned([1, 1, c, t], [0, 1, 3, 2]),
            // Output, one of its inputs, token: the token goes first.
            (Change::TokenFirst, &[o, i, t]) => turned([1, o, i, t], [0, 3, 1, 2]),
            (Change::Columns(channels), &[rows, cols]) if cols.is_multiple_of(channels) => {
                turned([1, rows, channels, cols / channels], [0, 1, 3, 2])
            }
            _ => return Err(format!("{path} has a shape this program does not know").into()),
        })
    }

    /// The name in the checkpoint, and what has to be done to the values.
    fn place(&self, name: &str) -> Result<(String, Change)> {
        let unknown = || format!("no tensor for {name}");
        let (path, bias) = match name.strip_suffix(".bias") {
            Some(path) => (path, true),
            None => (name, false),
        };
        let kind = if bias { "bias" } else { "weight" };
        let words: Vec<&str> = path.split('.').collect();
        let embed = |rest: &str, change| {
            Ok((
                format!("encoder_embed.{rest}.{kind}"),
                if bias { Change::None } else { change },
            ))
        };
        let whole = |rest: &str, change| Ok((rest.to_owned(), change));
        // The first stack is not wrapped into one that halves the rate.
        let stack = |s: &str| match s {
            "0" => "encoder.encoders.0".to_owned(),
            s => format!("encoder.encoders.{s}.encoder"),
        };
        match words[..] {
            ["sub", "conv1"] => embed("conv.0", Change::ChannelLast),
            ["sub", "conv2"] => embed("conv.4", Change::ChannelLast),
            ["sub", "conv3"] => embed("conv.7", Change::ChannelLast),
            ["sub", "depth"] => embed("convnext.depthwise_conv", Change::DepthLast),
            ["sub", "point1"] => embed("convnext.pointwise_conv1", Change::None),
            ["sub", "point2"] => embed("convnext.pointwise_conv2", Change::None),
            ["sub", "out"] => {
                let (path, _) = self.place("sub.conv3")?;
                let channels = self.index.get(&path).ok_or_else(unknown)?.0[0];
                embed("out", Change::Columns(channels))
            }
            ["sub", "norm"] => whole("encoder_embed.out_norm.bias", Change::None),
            ["sub", "norm", "scale"] => whole("encoder_embed.out_norm.log_scale", Change::Exp),
            ["down"] => whole("encoder.downsample_output.bias", Change::Softmax),
            [s, "down"] => whole(&format!("encoder.encoders.{s}.downsample.bias"), Change::Softmax),
            [s, "join"] => whole(&format!("encoder.encoders.{s}.out_combiner.bypass_scale"), Change::None),
            ["dec", "embedding"] => whole("decoder.embedding.weight", Change::None),
            ["dec", "conv"] => whole("decoder.conv.weight", Change::TokenFirst),
            ["join", part] => {
                let part = match part {
                    "enc" => "encoder_proj",
                    "dec" => "decoder_proj",
                    _ => "output_linear",
                };
                Ok((format!("joiner.{part}.{kind}"), Change::None))
            }
            [s, layer, ref part @ ..] => {
                let layer = format!("{}.layers.{layer}", stack(s));
                let linear = |module: &str| Ok((format!("{layer}.{module}.{kind}"), Change::None));
                let side = |module: &str, side: &str| linear(&format!("{module}.{side}_proj"));
                match *part {
                    ["att", "in"] => linear("self_attn_weights.in_proj"),
                    ["att", "pos"] => linear("self_attn_weights.linear_pos"),
                    ["ff1", end] => side("feed_forward1", end),
                    ["ff2", end] => side("feed_forward2", end),
                    ["ff3", end] => side("feed_forward3", end),
                    ["mix", end] => side("nonlin_attention", end),
                    ["look1", end] => side("self_attn1", end),
                    ["look2", end] => side("self_attn2", end),
                    [conv @ ("conv1" | "conv2"), end] => {
                        let module = conv.replace("conv", "conv_module");
                        match (end, bias) {
                            ("depth", false) => {
                                Ok((format!("{layer}.{module}.depthwise_conv.weight"), Change::DepthLast))
                            }
                            ("depth", true) => linear(&format!("{module}.depthwise_conv")),
                            _ => side(&module, end),
                        }
                    }
                    ["middle"] => whole(&format!("{layer}.bypass_mid.bypass_scale"), Change::None),
                    ["bypass"] => whole(&format!("{layer}.bypass.bypass_scale"), Change::None),
                    ["norm"] => whole(&format!("{layer}.norm.bias"), Change::None),
                    ["norm", "scale"] => whole(&format!("{layer}.norm.log_scale"), Change::Exp),
                    _ => Err(unknown().into()),
                }
            }
            _ => Err(unknown().into()),
        }
    }
}

enum Change {
    None,
    Exp,
    Softmax,
    ChannelLast,
    DepthLast,
    TokenFirst,
    /// The columns are (channel, frequency) with so many channels and become (frequency, channel).
    Columns(usize),
}

impl Tensors for Checkpoint {
    fn config_json(&self) -> String {
        self.config_json.clone()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let text = std::fs::read_to_string(self.folder.join("tokens.txt"))?;
        let mut pieces = Vec::new();
        for line in text.lines() {
            let (piece, id) = line.rsplit_once(' ').ok_or("tokens.txt: a line without a number")?;
            if id.parse() != Ok(pieces.len()) {
                return Err("tokens.txt: the numbers are not in order".into());
            }
            pieces.push(piece);
        }
        if pieces.len() != self.config.vocab {
            return Err(format!("tokens.txt has {} tokens, not {}", pieces.len(), self.config.vocab).into());
        }
        Ok(Tokenizer::new(pieces.into_iter(), 2))
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
        let w = self.values(name, rows * cols)?;
        // The first convolutions, and the matrix that is only used once per layer.
        let exact = name.starts_with("sub.conv") || name.ends_with(".att.pos");
        let format = if exact { Format::F32 } else { self.format };
        Ok(Packed::from_f32(&w, rows, cols, format))
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        Ok(Bytes::from_f32(self.values(name, len)?))
    }
}

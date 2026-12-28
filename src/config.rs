//! The sizes of a model, read from its `config.json`.
use crate::Result;
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub mels: usize,
    pub sub_channels: usize,
    pub encoder: Stack,
    pub decoder: Stack,
    pub vocab: usize,
    pub end_token: u32,
    /// Longest sequence, with the prompt.
    pub max_tokens: usize,
    pub eps: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    pub layers: usize,
    pub width: usize,
    pub inner: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub theta: f32,
}

/// Frames of 10 ms that become one encoder frame.
pub const SUBSAMPLING: usize = 8;
/// Frames the depthwise convolution of the encoder looks at.
pub const TAPS: usize = 9;

impl Config {
    pub fn parse(text: &str) -> Result<Config> {
        let json: Value = serde_json::from_str(text)?;
        let (enc, dec) = (&json["encoder_config"], &json["decoder_config"]);
        let size = |v: &Value, key: &str| -> Result<usize> {
            let n = v[key].as_u64().ok_or_else(|| format!("config.json: no {key}"))?;
            Ok(n as usize)
        };
        let stack = |v: &Value| -> Result<Stack> {
            let (width, heads) = (size(v, "hidden_size")?, size(v, "num_attention_heads")?);
            Ok(Stack {
                layers: size(v, "num_hidden_layers")?,
                width,
                inner: size(v, "intermediate_size")?,
                heads,
                kv_heads: size(v, "num_key_value_heads").unwrap_or(heads),
                head: size(v, "head_dim").unwrap_or(width / heads),
                theta: v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(1e4) as f32,
            })
        };
        // The code is written for these. A model that differs would load and then talk nonsense.
        for (key, want) in [
            ("subsampling_factor", SUBSAMPLING),
            ("conv_kernel_size", TAPS),
            ("subsampling_conv_kernel_size", 3),
            ("subsampling_conv_stride", 2),
        ] {
            if size(enc, key)? != want {
                return Err(format!("config.json: {key} is not {want}").into());
            }
        }
        for v in [enc, dec] {
            if v["hidden_act"] != "silu" || v["rope_parameters"]["rope_type"] != "default" {
                return Err("config.json: an activation or position type this program does not know".into());
            }
        }
        Ok(Config {
            mels: size(enc, "num_mel_bins")?,
            sub_channels: size(enc, "subsampling_conv_channels")?,
            encoder: stack(enc)?,
            decoder: stack(dec)?,
            vocab: size(dec, "vocab_size")?,
            end_token: size(dec, "eos_token_id")? as u32,
            max_tokens: 512,
            eps: enc["rms_norm_eps"].as_f64().ok_or("config.json: no rms_norm_eps")? as f32,
        })
    }
}

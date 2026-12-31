//! The sizes of a model, read from its `model_config.json`.
use crate::Result;
use serde_json::Value;

/// What `model_type` says for this kind of model.
pub const KIND: &str = "offline_zipformer_transducer";
/// Values per head: queries and keys, values, and the part for positions.
pub const QUERY: usize = 32;
pub const VALUE: usize = 12;
pub const PLACE: usize = 4;
/// Values that describe a distance between two frames.
pub const DISTANCE: usize = 48;
/// Tokens the prediction looks back at.
pub const CONTEXT: usize = 3;
/// Larger sizes than these are taken for a damaged file: they would only end in a lack of memory. The published model has 6 stacks of up to
/// 4 layers, width 512 and 1536 hidden values.
const MOST: [(&str, usize); 6] = [
    ("num_encoder_layers", 64),
    ("downsampling_factor", 64),
    ("encoder_dim", 4096),
    ("feedforward_dim", 16_384),
    ("num_heads", 64),
    ("cnn_module_kernel", 255),
];
const STACKS: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub bands: usize,
    pub stacks: Vec<Stack>,
    pub decoder: usize,
    pub joiner: usize,
    pub vocab: usize,
}

/// Layers that work at the same rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    pub layers: usize,
    /// So many frames of 20 ms become one.
    pub step: usize,
    pub width: usize,
    pub inner: usize,
    pub heads: usize,
    /// Frames the depthwise convolutions look at.
    pub taps: usize,
}

impl Stack {
    /// Channels of the attention that only uses the first head.
    pub fn mixed(&self) -> usize {
        self.width / 4 * 3
    }
}

impl Config {
    /// Whether these settings belong to a model of this kind.
    pub fn is_one(json: &Value) -> bool {
        json["model_type"] == KIND
    }

    pub fn parse(text: &str) -> Result<Config> {
        let json: Value = serde_json::from_str(text)?;
        if !Config::is_one(&json) {
            return Err(format!("model_config.json: model_type is not {KIND}").into());
        }
        let args = &json["model_args"];
        let list = |key: &str| -> Result<Vec<usize>> {
            let text = match &args[key] {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let numbers: std::result::Result<Vec<usize>, _> = text.split(',').map(str::parse).collect();
            Ok(numbers.map_err(|_| format!("model_config.json: {key} is {text}"))?)
        };
        // The code is written for these. A model that differs would load and then talk nonsense.
        for (key, want) in [
            ("query_head_dim", QUERY),
            ("value_head_dim", VALUE),
            ("pos_head_dim", PLACE),
            ("pos_dim", DISTANCE),
            ("context_size", CONTEXT),
            ("blank_id", 0),
        ] {
            if list(key)? != [want] {
                return Err(format!("model_config.json: {key} is not {want}").into());
            }
        }
        if args["causal"] != false || args["use_transducer"] != true {
            return Err("model_config.json: not an offline transducer".into());
        }
        let within = |key: &str, values: &[usize], least: usize, most: usize| -> Result<()> {
            match values.iter().find(|v| !(least..=most).contains(v)) {
                Some(v) => Err(format!("model_config.json: {key} is {v}, not {least} to {most}").into()),
                None => Ok(()),
            }
        };
        let mut lists = Vec::new();
        for (key, most) in MOST {
            let values = list(key)?;
            within(key, &values, 1, most)?;
            lists.push(values);
        }
        let count = lists[0].len();
        if count > STACKS || lists.iter().any(|l| l.len() != count) {
            return Err("model_config.json: the stacks do not fit together".into());
        }
        let stacks: Vec<Stack> = (0..count)
            .map(|i| Stack {
                layers: lists[0][i],
                step: lists[1][i],
                width: lists[2][i],
                inner: lists[3][i],
                heads: lists[4][i],
                taps: lists[5][i],
            })
            .collect();
        let odd = |s: &Stack| !s.width.is_multiple_of(4) || !s.inner.is_multiple_of(4) || s.taps.is_multiple_of(2);
        if stacks[0].step != 1 || stacks.iter().any(odd) {
            return Err("model_config.json: sizes this program does not know".into());
        }
        let one = |key: &str, least: usize, most: usize| -> Result<usize> {
            let values = list(key)?;
            within(key, &values, least, most)?;
            match values[..] {
                [value] => Ok(value),
                _ => Err(format!("model_config.json: {key} is not one number").into()),
            }
        };
        let decoder = one("decoder_dim", 4, 4096)?;
        if !decoder.is_multiple_of(4) {
            return Err("model_config.json: sizes this program does not know".into());
        }
        Ok(Config {
            // Two convolutions halve the bands, and something has to be left.
            bands: one("feature_dim", 7, 256)?,
            decoder,
            joiner: one("joiner_dim", 1, 4096)?,
            // Token 0 means that a frame gives none, so there has to be another one.
            vocab: one("vocab_size", 2, 65_536)?,
            stacks,
        })
    }

    /// Channels of a finished frame: those of the widest stack.
    pub fn width(&self) -> usize {
        self.stacks.iter().map(|s| s.width).max().unwrap_or(0)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A model of a few thousand numbers.
    pub fn tiny() -> String {
        serde_json::json!({
            "model_type": KIND,
            "model_args": {
                "num_encoder_layers": "1,2,1", "downsampling_factor": "1,2,4", "encoder_dim": "16,32,24", "feedforward_dim": "16,32,24",
                "num_heads": "2,2,3", "cnn_module_kernel": "7,5,3", "query_head_dim": "32", "value_head_dim": "12",
                "pos_head_dim": "4", "pos_dim": 48, "context_size": 3, "blank_id": 0, "causal": false, "use_transducer": true,
                "feature_dim": 80, "decoder_dim": 16, "joiner_dim": 24, "vocab_size": 11,
            }
        })
        .to_string()
    }

    #[test]
    fn sizes_are_read_and_strangers_refused() {
        let config = Config::parse(&tiny()).unwrap();
        assert_eq!((config.stacks.len(), config.width(), config.vocab), (3, 32, 11));
        assert_eq!(config.stacks[1].mixed(), 24);
        for (from, to) in [
            (r#""32""#, r#""16""#),
            ("false", "true"),
            (r#""7,5,3""#, r#""7,5""#),
            (r#""7,5,3""#, r#""7,4,3""#),
            (KIND, "whisper"),
        ] {
            assert!(Config::parse(&tiny().replace(from, to)).is_err(), "{from}");
        }
        // Sizes of a damaged file: an error, not a crash.
        let huge = "99999999999";
        for (key, value) in [
            ("feature_dim", "80"),
            ("decoder_dim", "16"),
            ("joiner_dim", "24"),
            ("vocab_size", "11"),
            ("num_heads", r#""2,2,3""#),
            ("encoder_dim", r#""16,32,24""#),
            ("feedforward_dim", r#""16,32,24""#),
            ("num_encoder_layers", r#""1,2,1""#),
            ("downsampling_factor", r#""1,2,4""#),
            ("cnn_module_kernel", r#""7,5,3""#),
        ] {
            let from = format!(r#""{key}":{value}"#);
            assert!(tiny().contains(&from), "{from}");
            for number in [
                "0",
                huge,
                "-1",
                "null",
                r#""""#,
                r#""1,2""#,
                r#""0,0,0""#,
                r#""1,99999999999,1""#,
            ] {
                let damaged = tiny().replace(&from, &format!(r#""{key}":{number}"#));
                assert!(Config::parse(&damaged).is_err(), "{key} is {number}");
            }
        }
    }
}

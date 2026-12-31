//! One file with everything the engine needs, laid out for one kind of CPU. It is memory-mapped and used in place: nothing
//! is copied, and all processes that use the file share one copy in memory. FORMAT.md describes it, and also the portable
//! file with the same container, which is made once for all CPUs and turned into a packed one with `quill --pack`.
use crate::Result;
use crate::config::Config;
use crate::kernels::{self, Bytes, Format, Packed};
use crate::shrink::Shrunk;
use crate::tokenizer::Tokenizer;
use crate::weights::{Source, Tensors};
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"QUILL\0\0\x01";
const ALIGN: u64 = 64;
/// Room for the header. Its true length is known only after the last tensor. Nobody reads the zeros behind it, so they take up
/// neither memory nor, on most file systems, any space.
const HEADER: u64 = 512 << 10;

/// The settings of a model, as they stand in its file.
pub trait Settings: Sized {
    fn read(text: &str) -> Result<Self>;
}

impl Settings for Config {
    fn read(text: &str) -> Result<Config> {
        Config::parse(text)
    }
}

pub struct ModelFile<C = Config> {
    config: C,
    portable: bool,
    index: Value,
    data: Data,
    file: File,
}

/// The plain file, or a small one that is unpacked part by part.
enum Data {
    Plain(Bytes),
    Small(Shrunk),
}

/// Whether this is a file of ours.
pub fn is_one(path: &Path) -> bool {
    let mut head = [0; 8];
    let read = File::open(path).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head));
    read.is_ok() && (head == *MAGIC || Shrunk::is_one(&head))
}

impl<C: Settings> ModelFile<C> {
    pub fn open(path: &Path) -> Result<ModelFile<C>> {
        let file = File::open(path)?;
        let all = Bytes::map(&file)?;
        let (head, data) = if Shrunk::is_one(all.as_slice()) {
            let small = Shrunk::open(all)?;
            (small.head()?, Data::Small(small))
        } else {
            (all.clone(), Data::Plain(all))
        };
        let bytes = head.as_slice();
        if bytes.get(..8) != Some(MAGIC) {
            return Err("not a quill file".into());
        }
        let length = bytes
            .get(8..16)
            .and_then(|b| b.first_chunk::<8>())
            .ok_or("the file is cut short")?;
        let end = usize::try_from(u64::from_le_bytes(*length))?.saturating_add(16);
        let index = bytes.get(16..end).ok_or("the file is cut short")?;
        let index: Value = serde_json::from_slice(index)?;
        let portable = index["layout"] == "portable";
        let made = index["layout"].as_str().unwrap_or("unknown");
        // A packed file is used where it lies, and the parts of a small one do not lie where its header says.
        if !portable && matches!(data, Data::Small(_)) {
            return Err("the file is damaged: only portable files have a small form".into());
        }
        if !portable && !kernels::best_for(made) {
            let want = Packed::layout();
            return Err(format!("this file is laid out for {made}, but this CPU needs {want}. Pack it again").into());
        }
        Ok(ModelFile {
            config: C::read(&index["config"].to_string())?,
            portable,
            index,
            data,
            file,
        })
    }

    pub fn settings(&self) -> &C {
        &self.config
    }

    /// The file itself, if its parts can be used as they are.
    pub fn into_file(self) -> Option<File> {
        (!self.portable).then_some(self.file)
    }

    fn bytes(&self, name: &str, kind: &str) -> Result<(Bytes, &Value)> {
        let entry = &self.index["tensors"][name];
        if !kind.is_empty() && entry["type"] != kind {
            return Err(format!("{name} is {}, not {kind}", entry["type"]).into());
        }
        Ok((self.part(name, entry)?, entry))
    }

    fn part(&self, name: &str, entry: &Value) -> Result<Bytes> {
        let number = |key: &str| entry[key].as_u64().map(|n| n as usize);
        let place = number("offset").zip(number("length"));
        let (start, length) = place.ok_or_else(|| format!("no tensor {name} in the file"))?;
        let end = start.checked_add(length).ok_or("a damaged index")?;
        let part = match &self.data {
            Data::Plain(data) => data.part(start..end),
            Data::Small(small) => small.part(start..end)?,
        };
        Ok(part.ok_or_else(|| format!("{name} is cut short"))?)
    }

    /// A matrix of a portable file: whole numbers and one scale per group of inputs, in plain row order.
    fn repack(&self, name: &str, bytes: &Bytes, entry: &Value, shape: [usize; 2], format: Format) -> Result<Packed> {
        let [rows, cols] = shape;
        let bytes = bytes.as_slice();
        let wrong_size = || format!("{name} has the wrong size");
        let codes: Vec<i8> = match format {
            Format::F32 => {
                let w = floats(bytes);
                if w.len() != rows * cols {
                    return Err(wrong_size().into());
                }
                return Ok(Packed::from_f32(&w, rows, cols, format));
            }
            Format::Q8 => bytes.iter().map(|&b| b as i8).collect(),
            // The even column is in the low half.
            Format::Q4 => bytes
                .iter()
                .flat_map(|&b| [(b << 4) as i8 >> 4, b as i8 >> 4])
                .collect(),
        };
        let scales = self.part(name, &entry["scales"])?;
        let scales = match entry["scales"]["type"].as_str() {
            Some("f32") => floats(scales.as_slice()),
            Some("f16") => {
                let halves = scales.as_slice().as_chunks::<2>().0;
                let halves: Vec<u16> = halves.iter().map(|&b| u16::from_le_bytes(b)).collect();
                let mut scales = vec![0.; halves.len()];
                kernels::f16_to_f32(&halves, &mut scales);
                scales
            }
            _ => return Err(format!("{name}: an unknown type of scales").into()),
        };
        let group = entry["group"].as_u64().unwrap_or(0) as usize;
        if group == 0 || codes.len() != rows * cols || scales.len() != rows * cols.div_ceil(group) {
            return Err(wrong_size().into());
        }
        let smallest = if format == Format::Q4 { 128 } else { 32 };
        if group != cols && !group.is_multiple_of(smallest) {
            return Err(format!("{name}: {format:?} needs groups of {smallest}, not {group}").into());
        }
        Ok(Packed::from_quantized(&codes, &scales, group, rows, cols, format))
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

impl Source for ModelFile {
    fn config(&self) -> &Config {
        &self.config
    }
}

impl<C: Settings> Tensors for ModelFile<C> {
    fn config_json(&self) -> String {
        self.index["config"].to_string()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let special = self.index["special"].as_u64().ok_or("no number of special tokens")? as usize;
        let (text, ends) = (self.bytes("vocab.text", "bytes")?.0, self.bytes("vocab.ends", "u32")?.0);
        Tokenizer::from_parts(text, ends, special)
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
        let (bytes, entry) = self.bytes(name, "")?;
        if entry["rows"] != rows || entry["cols"] != cols {
            return Err(format!("{name} is {} x {}, not {rows} x {cols}", entry["rows"], entry["cols"]).into());
        }
        let format = [Format::F32, Format::Q8, Format::Q4]
            .into_iter()
            .find(|f| entry["type"] == format!("{f:?}"))
            .ok_or_else(|| format!("{name} has an unknown type"))?;
        if self.portable {
            return self.repack(name, &bytes, entry, [rows, cols], format);
        }
        Ok(Packed::from_bytes(bytes, rows, cols, format)?)
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        let bytes = self.bytes(name, "f32")?.0;
        if bytes.len() != 4 * len {
            return Err(format!("{name} has {} bytes, not {}", bytes.len(), 4 * len).into());
        }
        if !(bytes.as_slice().as_ptr() as usize).is_multiple_of(4) {
            return Err(format!("{name} does not start at a multiple of 4").into());
        }
        Ok(bytes)
    }
}

/// A source that writes down everything that is asked of it. Loading a model through it makes the file. The matrices of that model
/// are empty, so that never more than one of them is in memory: all together would be as large as the file.
pub struct Recorder<'a, S> {
    source: &'a S,
    file: RefCell<BufWriter<File>>,
    tensors: RefCell<Map<String, Value>>,
    special: RefCell<usize>,
}

impl<'a, S: Tensors> Recorder<'a, S> {
    pub fn new(source: &'a S, path: &Path) -> Result<Recorder<'a, S>> {
        let mut file = BufWriter::new(File::create(path)?);
        file.seek(SeekFrom::Start(HEADER))?;
        Ok(Recorder {
            source,
            file: RefCell::new(file),
            tensors: RefCell::default(),
            special: RefCell::new(0),
        })
    }

    pub fn finish(self) -> Result<()> {
        let mut file = self.file.into_inner();
        let config: Value = serde_json::from_str(&self.source.config_json())?;
        let index = json!({
            "layout": Packed::layout(),
            "config": config,
            "special": self.special.into_inner(),
            "tensors": self.tensors.into_inner(),
        });
        let index = index.to_string();
        if index.len() as u64 > HEADER - 16 {
            return Err("too many tensors for the header".into());
        }
        file.seek(SeekFrom::Start(0))?;
        file.write_all(MAGIC)?;
        file.write_all(&(index.len() as u64).to_le_bytes())?;
        file.write_all(index.as_bytes())?;
        file.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(())
    }

    fn put(&self, name: &str, bytes: &[u8], mut entry: Value) -> Result<()> {
        let mut file = self.file.borrow_mut();
        entry["offset"] = file.stream_position()?.into();
        entry["length"] = bytes.len().into();
        file.write_all(bytes)?;
        let gap = (ALIGN - bytes.len() as u64 % ALIGN) % ALIGN;
        file.write_all(&[0; ALIGN as usize][..gap as usize])?;
        self.tensors.borrow_mut().insert(name.to_owned(), entry);
        Ok(())
    }
}

impl<S: Source> Source for Recorder<'_, S> {
    fn config(&self) -> &Config {
        self.source.config()
    }
}

impl<S: Tensors> Tensors for Recorder<'_, S> {
    fn config_json(&self) -> String {
        self.source.config_json()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let tokenizer = self.source.tokenizer()?;
        self.put("vocab.text", tokenizer.text().as_slice(), json!({"type": "bytes"}))?;
        self.put("vocab.ends", tokenizer.ends().as_slice(), json!({"type": "u32"}))?;
        self.special.replace(tokenizer.special());
        Ok(tokenizer)
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
        let w = self.source.matrix(name, rows, cols)?;
        let kind = format!("{:?}", w.format());
        self.put(name, w.as_bytes(), json!({"type": kind, "rows": rows, "cols": cols}))?;
        Ok(Packed::none())
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        let v = self.source.vector(name, len)?;
        self.put(name, v.as_slice(), json!({"type": "f32"}))?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
        "encoder_config": {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 8,
            "hidden_act": "silu", "rms_norm_eps": 1e-9, "rope_parameters": {"rope_type": "default", "rope_theta": 1e4},
            "conv_kernel_size": 9, "subsampling_factor": 8, "subsampling_conv_channels": 4, "num_mel_bins": 16,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2},
        "decoder_config": {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 8,
            "hidden_act": "silu", "rope_parameters": {"rope_type": "default", "rope_theta": 1e4},
            "vocab_size": 3, "eos_token_id": 2}}"#;

    fn path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("quill-test-{}-{name}", std::process::id()))
    }

    /// A portable file with a 4-bit and an 8-bit matrix, packed, must give the same weights when it is read back.
    #[test]
    fn portable_to_packed_and_back() {
        let codes: Vec<i8> = (0..2 * 128).map(|i| (i % 16) as i8 - 8).collect();
        let nibbles: Vec<u8> = codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0] as u8 & 15) | (c[1] as u8) << 4)
            .collect();
        let small: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
        // Per matrix: inputs that share a scale, and the scales of both rows.
        let four = (128, vec![1f32, -0.5]);
        let eight = (64, vec![1f32, -2., 0.5, 1.]);
        let halves = |scales: &[f32]| -> Vec<u8> {
            let mut halves = vec![0; scales.len()];
            kernels::f32_to_f16(scales, &mut halves);
            halves.iter().flat_map(|h| h.to_le_bytes()).collect()
        };
        let mut data = Vec::new();
        let mut put = |bytes: &[u8]| {
            data.resize(data.len().next_multiple_of(64), 0);
            let at = data.len() + 4096;
            data.extend_from_slice(bytes);
            json!({"offset": at, "length": bytes.len()})
        };
        let mut matrix = |kind: &str, codes: &[u8], (group, scales): &(usize, Vec<f32>)| {
            let (mut entry, mut scales) = (put(codes), put(&halves(scales)));
            scales["type"] = "f16".into();
            for (key, value) in [("type", json!(kind)), ("rows", 2.into()), ("cols", 128.into())] {
                entry[key] = value;
            }
            (entry["group"], entry["scales"]) = ((*group).into(), scales);
            entry
        };
        let (a, b) = (matrix("Q4", &nibbles, &four), matrix("Q8", &small, &eight));
        let vector = put(&[0; 12]);
        let vector = |shift: u64| {
            let offset = vector["offset"].as_u64().unwrap() + shift;
            json!({"type": "f32", "offset": offset, "length": 8})
        };
        let (mut text, mut ends) = (put(b"abc"), put(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]));
        (text["type"], ends["type"]) = ("bytes".into(), "u32".into());
        let config: Value = serde_json::from_str(CONFIG).unwrap();
        let index = json!({"layout": "portable", "config": config, "special": 1,
            "tensors": {"a": a, "b": b, "vocab.text": text, "vocab.ends": ends, "right": vector(0), "between": vector(1)}});
        let mut head = [&MAGIC[..], &4080u64.to_le_bytes(), index.to_string().as_bytes()].concat();
        head.resize(4096, b' ');
        let (from, to) = (path("portable"), path("packed"));
        std::fs::write(&from, [head, data].concat()).unwrap();

        let source = ModelFile::<Config>::open(&from).unwrap();
        assert_eq!(source.vector("right", 2).unwrap().as_f32(), [0., 0.]);
        assert!(source.vector("between", 2).is_err());
        let recorder = Recorder::new(&source, &to).unwrap();
        for name in ["a", "b"] {
            recorder.matrix(name, 2, 128).unwrap();
        }
        recorder.tokenizer().unwrap();
        recorder.finish().unwrap();
        let packed = ModelFile::<Config>::open(&to).unwrap();
        assert_eq!(packed.tokenizer().unwrap().piece(2), "c");
        for (name, (group, scales)) in [("a", four), ("b", eight)] {
            let w = packed.matrix(name, 2, 128).unwrap();
            for r in 0..2 {
                let mut row = [0.; 128];
                w.row(r, &mut row);
                for (c, got) in row.into_iter().enumerate() {
                    let want = f32::from(codes[r * 128 + c]) * scales[(r * 128 + c) / group];
                    assert!((got - want).abs() < 0.02, "{name} {r} {c}: {got}, not {want}");
                }
            }
        }
        // Pages that were given back hold the same when they are read again.
        let [a, b] = ["a", "b"].map(|name| packed.matrix(name, 2, 128).unwrap());
        let both = b.bytes().reach(a.bytes()).unwrap();
        assert!(both.len() >= a.bytes().len() + b.bytes().len());
        let before = both.as_slice().to_vec();
        both.release();
        assert!(both.as_slice() == before);
        assert!(both.reach(&Bytes::from_slice(&before)).is_none());
        std::fs::remove_file(from).unwrap();
        std::fs::remove_file(to).unwrap();
    }
}

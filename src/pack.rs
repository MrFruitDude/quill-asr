//! One file with everything the engine needs, laid out for one kind of CPU. It is memory-mapped and used in place: nothing
//! is copied, and all processes that use the file share one copy in memory. FORMAT.md describes it.
use crate::Result;
use crate::config::Config;
use crate::kernels::{Bytes, Format, Packed};
use crate::tokenizer::Tokenizer;
use crate::weights::Source;
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"QUILL\0\0\x01";
const ALIGN: u64 = 64;
/// Room for the header. Its true length is known only after the last tensor, so the rest is filled with spaces.
const HEADER: u64 = 512 << 10;

pub struct PackedFile {
    config: Config,
    index: Value,
    data: Bytes,
}

impl PackedFile {
    pub fn is_one(path: &Path) -> bool {
        let mut head = [0; 8];
        let read = File::open(path).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head));
        read.is_ok() && head == *MAGIC
    }

    pub fn open(path: &Path) -> Result<PackedFile> {
        let data = Bytes::map(&File::open(path)?)?;
        let bytes = data.as_slice();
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
        if index["layout"] != Packed::layout() {
            let made = index["layout"].as_str().unwrap_or("unknown");
            let want = Packed::layout();
            return Err(format!("this file is laid out for {made}, but this CPU needs {want}. Pack it again").into());
        }
        Ok(PackedFile {
            config: Config::parse(&index["config"].to_string())?,
            index,
            data,
        })
    }

    fn bytes(&self, name: &str, kind: &str) -> Result<(Bytes, &Value)> {
        let entry = &self.index["tensors"][name];
        let number = |key: &str| entry[key].as_u64().map(|n| n as usize);
        let place = number("offset").zip(number("length"));
        let (start, length) = place.ok_or_else(|| format!("no tensor {name} in the file"))?;
        if !kind.is_empty() && entry["type"] != kind {
            return Err(format!("{name} is {}, not {kind}", entry["type"]).into());
        }
        let end = start.checked_add(length).ok_or("a damaged index")?;
        let part = self
            .data
            .part(start..end)
            .ok_or_else(|| format!("{name} is cut short"))?;
        Ok((part, entry))
    }
}

impl Source for PackedFile {
    fn config(&self) -> &Config {
        &self.config
    }

    fn config_json(&self) -> String {
        self.index["config"].to_string()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let special = self.index["special"].as_u64().ok_or("no number of special tokens")? as usize;
        let (text, ends) = (self.bytes("vocab.text", "bytes")?.0, self.bytes("vocab.ends", "u32")?.0);
        let text = std::str::from_utf8(text.as_slice())?;
        let ends = ends
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b));
        Tokenizer::from_parts(text.to_owned(), ends.collect(), special)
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
        Ok(Packed::from_bytes(bytes, rows, cols, format)?)
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        let bytes = self.bytes(name, "f32")?.0;
        if bytes.len() != 4 * len {
            return Err(format!("{name} has {} bytes, not {}", bytes.len(), 4 * len).into());
        }
        Ok(bytes)
    }

    fn embedding(&self) -> Result<Bytes> {
        let bytes = self.bytes("dec.embedding", "bf16")?.0;
        if bytes.len() != 2 * self.config.vocab * self.config.decoder.width {
            return Err("dec.embedding has the wrong size".into());
        }
        Ok(bytes)
    }
}

/// A source that writes down everything that is asked of it. Loading a model through it makes the file.
pub struct Recorder<'a, S> {
    source: &'a S,
    file: RefCell<BufWriter<File>>,
    tensors: RefCell<Map<String, Value>>,
    special: RefCell<usize>,
}

impl<'a, S: Source> Recorder<'a, S> {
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
        let mut index = index.to_string();
        let length = HEADER as usize - 16;
        if index.len() > length {
            return Err("too many tensors for the header".into());
        }
        index.extend(std::iter::repeat_n(' ', length - index.len()));
        file.seek(SeekFrom::Start(0))?;
        file.write_all(MAGIC)?;
        file.write_all(&(length as u64).to_le_bytes())?;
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

    fn config_json(&self) -> String {
        self.source.config_json()
    }

    fn tokenizer(&self) -> Result<Tokenizer> {
        let tokenizer = self.source.tokenizer()?;
        let ends: Vec<u8> = tokenizer.ends().iter().flat_map(|e| e.to_le_bytes()).collect();
        self.put("vocab.text", tokenizer.text().as_bytes(), json!({"type": "bytes"}))?;
        self.put("vocab.ends", &ends, json!({"type": "u32"}))?;
        self.special.replace(tokenizer.special());
        Ok(tokenizer)
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Packed> {
        let w = self.source.matrix(name, rows, cols)?;
        let kind = format!("{:?}", w.format());
        self.put(name, w.as_bytes(), json!({"type": kind, "rows": rows, "cols": cols}))?;
        Ok(w)
    }

    fn vector(&self, name: &str, len: usize) -> Result<Bytes> {
        let v = self.source.vector(name, len)?;
        self.put(name, v.as_slice(), json!({"type": "f32"}))?;
        Ok(v)
    }

    fn embedding(&self) -> Result<Bytes> {
        let v = self.source.embedding()?;
        self.put("dec.embedding", v.as_slice(), json!({"type": "bf16"}))?;
        Ok(v)
    }
}

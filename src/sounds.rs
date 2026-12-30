//! Laughs, coughs and other sounds, heard by a small second network that reads what the encoder has computed anyway.
//!
//! It never touches the words: the encoder and the decoder run as always, and the tags are put between finished words. Its weights
//! are a file of their own (safetensors, F32), so a model file knows nothing of it.
//!
//! Per frame of 80 ms: one row from each of a few encoder layers, a linear step to `width` values, a few convolutions over time whose results are
//! added, and one number for every kind of sound.
use crate::Result;
use crate::kernels::{self, Bytes, Scratch};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// Seconds from one encoder frame to the next.
pub const FRAME: f64 = 0.08;

/// Something that was heard and is not a word.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    pub kind: String,
    /// What stands in the text, without the brackets.
    pub tag: String,
    /// Seconds from the start of the recording.
    pub start: f64,
    pub end: f64,
    /// The highest value the network gave, 0 to 1.
    pub confidence: f32,
}

/// What a kind needs to count as heard.
struct Kind {
    name: String,
    tag: String,
    /// It has to reach `on` once and lasts as long as it stays above `off`.
    on: f32,
    off: f32,
    /// Frames it has to last.
    least: usize,
    /// Pauses of up to so many frames do not end it.
    gap: usize,
}

/// A convolution over time, as one matrix: for every frame the rows of all its taps stand side by side.
struct Taps {
    /// (taps x width) rows of `width`, the order [`kernels::gemm_f32`] wants.
    weight: Vec<f32>,
    bias: Vec<f32>,
    taps: usize,
    dilation: usize,
}

pub struct Reader {
    /// It reads what comes out after so many encoder layers, in rising order.
    pub layers: Vec<usize>,
    /// Values of one frame of one layer.
    inputs: usize,
    width: usize,
    /// For every layer `inputs` rows of `width`.
    first: Vec<f32>,
    first_bias: Vec<f32>,
    taps: Vec<Taps>,
    /// `width` rows, one value per kind.
    last: Vec<f32>,
    last_bias: Vec<f32>,
    kinds: Vec<Kind>,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Reader> {
        Reader::parse(&Bytes::map(&File::open(path)?)?).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    fn parse(data: &Bytes) -> Result<Reader> {
        let bytes = data.as_slice();
        let length = bytes.first_chunk::<8>().ok_or("the file is empty")?;
        let start = usize::try_from(u64::from_le_bytes(*length))?
            .checked_add(8)
            .ok_or("no index")?;
        let header: Value = serde_json::from_slice(bytes.get(8..start).ok_or("the file is cut short")?)?;
        let about = header["__metadata__"]["sounds"]
            .as_str()
            .ok_or("not a file for sounds")?;
        let about: Value = serde_json::from_str(about)?;
        let mut tensors = HashMap::new();
        for (name, entry) in header.as_object().ok_or("no index")? {
            if name == "__metadata__" {
                continue;
            }
            let place = |i: usize| entry["data_offsets"][i].as_u64().map(|n| start + n as usize);
            let (Some(from), Some(to), true) = (place(0), place(1), entry["dtype"] == "F32") else {
                return Err(format!("{name} is not a table of F32").into());
            };
            let values = bytes.get(from..to).ok_or("the file is cut short")?.as_chunks::<4>().0;
            let values: Vec<f32> = values.iter().map(|&b| f32::from_le_bytes(b)).collect();
            tensors.insert(name.as_str(), values);
        }
        let mut take = |name: &str, size: usize| -> Result<Vec<f32>> {
            let values = tensors.remove(name).ok_or_else(|| format!("no tensor {name}"))?;
            if values.len() != size {
                return Err(format!("{name} has {} values, not {size}", values.len()).into());
            }
            Ok(values)
        };
        let number = |v: &Value, name: &str| v[name].as_f64().ok_or_else(|| format!("no {name}"));
        let (inputs, width) = (number(&about, "inputs")? as usize, number(&about, "width")? as usize);
        let list = |name: &str| about[name].as_array().ok_or_else(|| format!("no {name}"));
        let layers = list("layers")?.iter().map(|l| l.as_u64().map(|l| l as usize));
        let layers: Vec<usize> = layers.collect::<Option<_>>().ok_or("a layer without a number")?;
        if layers.is_empty() || !layers.is_sorted_by(|a, b| a < b) {
            return Err("the layers are not in order".into());
        }
        let count = layers.len();
        let mut kinds = Vec::new();
        for k in list("kinds")? {
            let text = |name: &str| k[name].as_str().map(str::to_owned).ok_or("a kind without a name");
            kinds.push(Kind {
                name: text("name")?,
                tag: text("tag")?,
                on: number(k, "on")? as f32,
                off: number(k, "off")? as f32,
                least: number(k, "least")? as usize,
                gap: number(k, "gap")? as usize,
            });
        }
        let mut taps = Vec::new();
        for (i, c) in list("convolutions")?.iter().enumerate() {
            let (n, dilation) = (number(c, "taps")? as usize, number(c, "dilation")? as usize);
            if n % 2 == 0 {
                return Err("a convolution without a middle".into());
            }
            taps.push(Taps {
                weight: take(&format!("conv.{i}"), n * width * width)?,
                bias: take(&format!("conv.{i}.bias"), width)?,
                taps: n,
                dilation,
            });
        }
        Ok(Reader {
            layers,
            inputs,
            width,
            first: take("first", count * inputs * width)?,
            first_bias: take("first.bias", width)?,
            taps,
            last: take("last", width * kinds.len())?,
            last_bias: take("last.bias", kinds.len())?,
            kinds,
        })
    }

    /// How many values a frame has to have.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// How many frames before and after its own a frame depends on.
    pub fn reach(&self) -> usize {
        self.taps.iter().map(|c| c.taps / 2 * c.dilation).sum()
    }

    /// Values in one row of what [`Reader::take`] makes.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Kinds of sounds, which is also the length of a row of [`Reader::read`].
    pub fn count(&self) -> usize {
        self.kinds.len()
    }

    /// Takes in the rows of the layer `self.layers[i]`. `sum` is empty before the first one, and then grows complete.
    pub fn take(&self, i: usize, x: &[f32], sum: &mut Vec<f32>, scratch: &mut Scratch) {
        let part = &self.first[i * self.inputs * self.width..][..self.inputs * self.width];
        if sum.is_empty() {
            *sum = product(x, self.inputs, part, &self.first_bias, scratch);
        } else {
            let more = product(x, self.inputs, part, &vec![0.; self.width], scratch);
            kernels::add_scaled(sum, &more, 1.);
        }
    }

    /// One row for every frame: how sure it is of every kind, 0 to 1.
    pub fn read(&self, mut h: Vec<f32>, scratch: &mut Scratch) -> Vec<f32> {
        let (t, width) = (h.len() / self.width, self.width);
        kernels::silu(&mut h);
        for c in &self.taps {
            let (wide, middle) = (c.taps * width, c.taps / 2);
            let mut rows = vec![0.; t * wide];
            for (at, row) in rows.chunks_exact_mut(wide).enumerate() {
                for (i, to) in row.chunks_exact_mut(width).enumerate() {
                    // Before the start and after the end there is nothing.
                    let from = (at + i * c.dilation).checked_sub(middle * c.dilation);
                    if let Some(from) = from.filter(|&f| f < t) {
                        to.copy_from_slice(&h[from * width..][..width]);
                    }
                }
            }
            let mut y = product(&rows, wide, &c.weight, &c.bias, scratch);
            kernels::silu(&mut y);
            kernels::add_scaled(&mut h, &y, 1.);
        }
        let mut p = product(&h, width, &self.last, &self.last_bias, scratch);
        p.iter_mut().for_each(|p| *p = 1. / (1. + (-*p).exp()));
        p
    }

    /// The sounds in some encoder frames, the first of which is `from` seconds after the start of the recording. `sum` is what
    /// [`Reader::take`] made of all layers.
    pub fn hear(&self, sum: Vec<f32>, from: f64, scratch: &mut Scratch) -> Vec<Sound> {
        self.find(&self.read(sum, scratch), from)
    }

    /// The sounds in rows of [`Reader::read`].
    pub fn find(&self, p: &[f32], from: f64) -> Vec<Sound> {
        let mut sounds = Vec::new();
        for (i, kind) in self.kinds.iter().enumerate() {
            let p: Vec<f32> = p.iter().skip(i).step_by(self.kinds.len()).copied().collect();
            sounds.extend(kind.find(&p).into_iter().map(|(start, end, confidence)| Sound {
                kind: kind.name.clone(),
                tag: kind.tag.clone(),
                start: from + start as f64 * FRAME,
                end: from + end as f64 * FRAME,
                confidence,
            }));
        }
        sounds.sort_by(|a, b| a.start.total_cmp(&b.start));
        sounds
    }
}

impl Reader {
    /// Puts the sounds of the next part of a recording behind those before it. One that goes on across the cut stays one.
    pub fn join(&self, all: &mut Vec<Sound>, next: Vec<Sound>) {
        for sound in next {
            let gap = self.kinds.iter().find(|k| k.name == sound.kind).map_or(0, |k| k.gap);
            // Within a part they are never this close.
            let near = |s: &&mut Sound| sound.start - s.end < (gap as f64 + 0.5) * FRAME;
            let before = all.iter_mut().rev().find(|s| s.kind == sound.kind).filter(near);
            match before {
                Some(last) => {
                    last.end = last.end.max(sound.end);
                    last.confidence = last.confidence.max(sound.confidence);
                }
                None => all.push(sound),
            }
        }
    }
}

impl Sound {
    pub fn to_json(&self) -> Value {
        let round = |x: f64| (x * 100.).round() / 100.;
        let sure = round(self.confidence.into());
        serde_json::json!({"kind": self.kind, "start": round(self.start), "end": round(self.end), "confidence": sure})
    }
}

impl Kind {
    /// Start, end and highest value of everything loud enough.
    fn find(&self, p: &[f32]) -> Vec<(usize, usize, f32)> {
        let mut found: Vec<(usize, usize, f32)> = Vec::new();
        let mut i = 0;
        while i < p.len() {
            if p[i] < self.on {
                i += 1;
                continue;
            }
            let after = found.last().map_or(0, |f| f.1);
            let before = p[after..i].iter().rev().take_while(|&&p| p >= self.off).count();
            let start = i - before;
            let end = i + p[i..].iter().take_while(|&&p| p >= self.off).count().max(1);
            let highest = p[start..end].iter().copied().fold(0., f32::max);
            match found.last_mut() {
                Some(last) if start - last.1 <= self.gap => *last = (last.0, end, last.2.max(highest)),
                _ => found.push((start, end, highest)),
            }
            i = end;
        }
        found.retain(|f| f.1 - f.0 >= self.least);
        found
    }
}

/// x * weight + bias, with `inputs` values in every row of x.
fn product(x: &[f32], inputs: usize, weight: &[f32], bias: &[f32], scratch: &mut Scratch) -> Vec<f32> {
    let (t, n) = (x.len() / inputs, bias.len());
    let mut y = vec![0.; t * n];
    if t > 0 {
        kernels::gemm_f32(t, n, inputs, x, inputs, weight, n, &mut y, n, scratch);
    }
    for y in y.chunks_exact_mut(n) {
        y.iter_mut().zip(bias).for_each(|(y, b)| *y += b);
    }
    y
}

/// Puts tags into a text. `words` are the places where a word begins, as bytes of the text, with the time in seconds. A tag stands
/// before the first word that begins after its time, or at the end. Without the tags the text is exactly the same.
pub fn with_tags(text: &str, words: &[(usize, f64)], tags: &[(f64, &str)]) -> String {
    let mut out = String::with_capacity(text.len() + 12 * tags.len());
    let (mut done, mut word) = (0, 0);
    for &(start, tag) in tags {
        while word < words.len() && words[word].1 < start {
            word += 1;
        }
        let at = words.get(word).map_or(text.len(), |w| w.0);
        out.push_str(&text[done..at]);
        done = at;
        // The same sound twice in one place says no more than once.
        let tag = format!("[{tag}]");
        if out.trim_end().ends_with(&tag) {
            continue;
        }
        if !out.is_empty() && !out.ends_with(char::is_whitespace) {
            out.push(' ');
        }
        out.push_str(&tag);
        if at < text.len() {
            out.push(' ');
        }
    }
    out.push_str(&text[done..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + seed * 91) % 101) as f32 / 101. - 0.5)
            .collect()
    }

    impl Reader {
        /// Two kinds, and weights that mean nothing.
        pub fn made_up(layers: &[usize], inputs: usize) -> Reader {
            let width = 4;
            let taps = |taps, dilation, seed| Taps {
                weight: numbers(taps * width * width, seed),
                bias: numbers(width, seed + 1),
                taps,
                dilation,
            };
            let kind = |name: &str| Kind {
                name: name.into(),
                tag: String::new(),
                on: 0.5,
                off: 0.3,
                least: 1,
                gap: 0,
            };
            Reader {
                layers: layers.to_vec(),
                inputs,
                width,
                first: numbers(layers.len() * inputs * width, 1),
                first_bias: numbers(width, 2),
                taps: vec![taps(5, 1, 3), taps(3, 4, 5)],
                last: numbers(width * 2, 7),
                last_bias: numbers(2, 8),
                kinds: vec![kind("one"), kind("two")],
            }
        }

        /// It hears both kinds in every frame.
        pub fn always(layers: &[usize], inputs: usize) -> Reader {
            let mut reader = Reader::made_up(layers, inputs);
            reader.kinds.iter_mut().for_each(|k| (k.on, k.off) = (0., 0.));
            reader
        }
    }

    #[test]
    fn tags_stand_where_the_sound_was() {
        let text = "That was surprising. Yes.";
        let words = [(0, 0.5), (5, 0.8), (9, 1.6), (21, 4.0)];
        let tagged = |tags: &[(f64, &str)]| with_tags(text, &words, tags);
        assert_eq!(tagged(&[]), text);
        assert_eq!(tagged(&[(1.2, "laughs")]), "That was [laughs] surprising. Yes.");
        assert_eq!(tagged(&[(0.1, "laughs")]), "[laughs] That was surprising. Yes.");
        assert_eq!(tagged(&[(9., "coughs")]), "That was surprising. Yes. [coughs]");
        let both = [(2., "coughs"), (2.5, "laughs"), (3., "laughs")];
        assert_eq!(tagged(&both), "That was surprising. [coughs] [laughs] Yes.");
        assert_eq!(with_tags("", &[], &[(1., "laughs")]), "[laughs]");
        assert_eq!(
            with_tags("東京は晴れ", &[(0, 0.), (9, 1.)], &[(0.5, "laughs")]),
            "東京は [laughs] 晴れ"
        );
    }

    #[test]
    fn a_sound_across_a_cut_is_one() {
        let mut reader = Reader::made_up(&[1], 7);
        reader.kinds[0].gap = 2;
        let sound = |kind: &str, start: f64, end: f64, confidence| Sound {
            kind: kind.into(),
            tag: String::new(),
            start,
            end,
            confidence,
        };
        let mut all = vec![
            sound("one", 1., 2., 0.7),
            sound("one", 31., 32.07, 0.8),
            sound("two", 31.5, 32., 0.9),
        ];
        let next = vec![
            sound("one", 32., 32.5, 0.95),
            sound("two", 32.08, 33., 0.6),
            sound("one", 32.74, 33., 0.6),
        ];
        reader.join(&mut all, next);
        let want = [
            sound("one", 1., 2., 0.7),
            // The second kind allows no pause, the first one two frames.
            sound("one", 31., 32.5, 0.95),
            sound("two", 31.5, 32., 0.9),
            sound("two", 32.08, 33., 0.6),
            sound("one", 32.74, 33., 0.6),
        ];
        assert_eq!(all, want);
        reader.join(&mut all, vec![sound("one", 33.16, 34., 0.5)]);
        assert_eq!((all.len(), all[4].end, all[4].confidence), (5, 34., 0.6));
    }

    #[test]
    fn a_sound_starts_high_and_ends_low() {
        let kind = Kind {
            name: "laugh".into(),
            tag: "laughs".into(),
            on: 0.5,
            off: 0.3,
            least: 2,
            gap: 1,
        };
        let p = [0.1, 0.4, 0.6, 0.4, 0.1, 0.7, 0.1, 0.1, 0.1, 0.9, 0.1, 0.4, 0.4];
        assert_eq!(kind.find(&p), [(1, 6, 0.7)]);
        assert_eq!(kind.find(&[0.5, 0.5]), [(0, 2, 0.5)]);
        assert!(kind.find(&[0.4; 9]).is_empty() && kind.find(&[]).is_empty());
    }

    /// A small network with made-up weights against the same sums written out one by one.
    #[test]
    fn the_products_are_the_plain_sums() {
        let (inputs, width, t) = (7, 4, 23);
        let reader = Reader::made_up(&[1, 2], inputs);
        // Two layers, once one after the other and once side by side.
        let layers = [numbers(t * inputs, 9), numbers(t * inputs, 10)];
        let rows = layers[0].chunks_exact(inputs).zip(layers[1].chunks_exact(inputs));
        let x: Vec<f32> = rows.flat_map(|(a, b)| [a, b].concat()).collect();
        let silu = |x: f32| x / (1. + (-x).exp());
        let plain = |x: &[f32], w: &[f32], b: &[f32], n: usize| -> Vec<f32> {
            let k = w.len() / n;
            let row = |x: &[f32]| -> Vec<f32> {
                (0..n)
                    .map(|c| b[c] + (0..k).map(|i| x[i] * w[i * n + c]).sum::<f32>())
                    .collect()
            };
            x.chunks_exact(k).flat_map(row).collect()
        };
        let mut h: Vec<f32> = plain(&x, &reader.first, &reader.first_bias, width);
        h.iter_mut().for_each(|h| *h = silu(*h));
        for c in &reader.taps {
            let mut y = h.clone();
            for (at, y) in y.iter_mut().enumerate() {
                let (frame, to) = ((at / width) as isize, at % width);
                let mut sum = c.bias[to];
                for tap in 0..c.taps {
                    let from = frame + (tap as isize - (c.taps / 2) as isize) * c.dilation as isize;
                    for i in 0..width {
                        if (0..t as isize).contains(&from) {
                            sum += h[from as usize * width + i] * c.weight[(tap * width + i) * width + to];
                        }
                    }
                }
                *y += silu(sum);
            }
            h = y;
        }
        let want = plain(&h, &reader.last, &reader.last_bias, 2);
        let (mut sum, mut scratch) = (Vec::new(), Scratch::new());
        for (i, x) in layers.iter().enumerate() {
            reader.take(i, x, &mut sum, &mut scratch);
        }
        let got = reader.read(sum, &mut scratch);
        assert_eq!(got.len(), 2 * t);
        for (got, want) in got.iter().zip(want) {
            assert!((got - 1. / (1. + (-want).exp())).abs() < 1e-5);
        }
        assert!(reader.read(Vec::new(), &mut scratch).is_empty());
    }
}

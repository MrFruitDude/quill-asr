//! Token numbers to text. Transcribing never needs the other direction, except for the few words of the prompt.
use crate::Result;
use crate::kernels::Bytes;
use serde_json::Value;

pub struct Tokenizer {
    /// All pieces one after the other in UTF-8, and where each one ends (u32).
    text: Bytes,
    ends: Bytes,
    /// Tokens below this number are special and never printed.
    special: u32,
}

const SPACE: &str = "\u{2581}";

impl Tokenizer {
    pub fn from_json(json: &str) -> Result<Tokenizer> {
        let json: Value = serde_json::from_str(json)?;
        let vocab = json["model"]["vocab"]
            .as_object()
            .ok_or("tokenizer.json: no vocabulary")?;
        let added = json["added_tokens"]
            .as_array()
            .ok_or("tokenizer.json: no special tokens")?;
        let mut pieces = vec![""; vocab.len()];
        for (piece, id) in vocab {
            let id = id.as_u64().ok_or("tokenizer.json: a token without a number")? as usize;
            *pieces.get_mut(id).ok_or("tokenizer.json: numbers with gaps")? = piece;
        }
        if (0..added.len()).any(|i| added[i]["id"].as_u64() != Some(i as u64)) {
            return Err("tokenizer.json: the special tokens are not the first ones".into());
        }
        Ok(Tokenizer::new(pieces.iter().copied(), added.len()))
    }

    pub fn new<'a>(pieces: impl Iterator<Item = &'a str>, special: usize) -> Tokenizer {
        let (mut text, mut ends) = (String::new(), Vec::new());
        for piece in pieces {
            text.push_str(piece);
            ends.extend((text.len() as u32).to_le_bytes());
        }
        Tokenizer {
            text: Bytes::from_slice(text.as_bytes()),
            ends: Bytes::from_slice(&ends),
            special: special as u32,
        }
    }

    /// From the three things [`Tokenizer::text`], [`Tokenizer::ends`] and [`Tokenizer::special`] return. Copies nothing.
    pub fn from_parts(text: Bytes, ends: Bytes, special: usize) -> Result<Tokenizer> {
        let all = std::str::from_utf8(text.as_slice())?;
        let places = ends
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b));
        if !places.clone().all(|e| all.is_char_boundary(e as usize)) || !places.is_sorted() {
            return Err("a damaged vocabulary".into());
        }
        Ok(Tokenizer {
            text,
            ends,
            special: special as u32,
        })
    }

    pub fn text(&self) -> &Bytes {
        &self.text
    }

    pub fn ends(&self) -> &Bytes {
        &self.ends
    }

    pub fn special(&self) -> usize {
        self.special as usize
    }

    fn len(&self) -> usize {
        self.ends.len() / 4
    }

    fn end(&self, id: usize) -> usize {
        u32::from_le_bytes(self.ends.as_slice().as_chunks::<4>().0[id]) as usize
    }

    fn bytes(&self, id: u32) -> &[u8] {
        let id = id as usize;
        let start = if id == 0 { 0 } else { self.end(id - 1) };
        &self.text.as_slice()[start..self.end(id)]
    }

    pub fn piece(&self, id: u32) -> &str {
        // Every piece was checked when the vocabulary was opened.
        std::str::from_utf8(self.bytes(id)).unwrap_or_default()
    }

    /// The token begins with a space, so whatever is before it is complete.
    pub fn starts_word(&self, id: u32) -> bool {
        self.piece(id).starts_with(SPACE)
    }

    /// After this token a new phrase may begin.
    pub fn ends_phrase(&self, id: u32) -> bool {
        self.piece(id).ends_with([
            '.', ',', '!', '?', ';', ':', '…', '。', '、', '，', '！', '？', '؟', '،', '؛', '·',
        ])
    }

    pub fn find(&self, piece: &str) -> Option<u32> {
        (0..self.len() as u32).find(|&id| self.bytes(id) == piece.as_bytes())
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut text = String::new();
        // Rare characters come as single bytes, which only make sense together.
        let mut bytes = Vec::new();
        for &token in tokens.iter().filter(|&&t| t >= self.special) {
            let piece = self.piece(token);
            if let Some(byte) = byte(piece) {
                bytes.push(byte);
                continue;
            }
            text.push_str(&String::from_utf8_lossy(&bytes));
            bytes.clear();
            text.push_str(&piece.replace(SPACE, " "));
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        text.trim().to_owned()
    }
}

/// The value of a piece like `<0xE2>`.
fn byte(piece: &str) -> Option<u8> {
    let digits = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    (digits.len() == 2).then(|| u8::from_str_radix(digits, 16).ok())?
}

/// Joins the texts of the pieces of a long recording. `None` for `spaced` decides by the script.
pub fn join(parts: &[String], spaced: Option<bool>) -> String {
    let parts: Vec<&str> = parts.iter().map(String::as_str).filter(|p| !p.is_empty()).collect();
    let spaced = spaced.unwrap_or_else(|| {
        let letters = || parts.iter().flat_map(|p| p.chars()).filter(|c| c.is_alphabetic());
        2 * letters().filter(|&c| is_chinese_or_japanese(c)).count() <= letters().count()
    });
    parts.join(if spaced { " " } else { "" })
}

fn is_chinese_or_japanese(c: char) -> bool {
    matches!(u32::from(c),
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFF66..=0xFF9F
        | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0x2F800..=0x2FA1F)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_become_characters_and_special_tokens_vanish() {
        let t = Tokenizer::new(["<|en|>", "▁So", "<0xE2>", "<0x82>", "<0xAC>", "▁5"].into_iter(), 1);
        assert_eq!(t.decode(&[0, 1, 5, 2, 3, 4]), "So 5€");
        assert_eq!(t.decode(&[2, 1]), "\u{fffd} So");
        assert_eq!(t.find("▁5"), Some(5));
    }

    #[test]
    fn long_recordings_are_joined_by_script() {
        let parts = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(join(&parts(&["One.", "", "Two."]), None), "One. Two.");
        assert_eq!(join(&parts(&["東京は", "晴れ。"]), None), "東京は晴れ。");
        assert_eq!(join(&parts(&["a", "b"]), Some(false)), "ab");
    }
}

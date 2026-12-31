//! Tokens to text. This model writes small letters, and marks of its own say what to do with the word before them.
use crate::tokenizer::Tokenizer;

/// The signs it knows, as tokens and as they are written.
const SIGNS: [(&str, &str); 5] = [("<,>", ","), ("<.>", "."), ("<?>", "?"), ("<!>", "!"), ("<unk>", "")];

pub fn write(tokens: impl IntoIterator<Item = u32>, tokenizer: &Tokenizer) -> String {
    let pieces: String = tokens.into_iter().map(|t| tokenizer.piece(t)).collect();
    restore(&pieces.replace('\u{2581}', " "))
}

fn restore(text: &str) -> String {
    let mut text = text.to_owned();
    for (token, sign) in SIGNS {
        text = text.replace(token, sign);
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let mark = |word: &str| matches!(word, "<cap>" | "<upp>" | "<mix>");
    let mut out = String::new();
    for (i, word) in words.iter().enumerate().filter(|(_, word)| !mark(word)) {
        let word = match words.get(i + 1) {
            Some(&"<cap>") => capital(word),
            Some(&"<upp>") => word.to_uppercase(),
            _ => (*word).to_owned(),
        };
        let word = without_marks(&word);
        // The model writes signs as words of their own. In a text they follow the word before them.
        let sign = matches!(word.as_str(), "," | "." | "?" | "!");
        if !out.is_empty() && !word.is_empty() && !sign {
            out.push(' ');
        }
        out.push_str(&word);
    }
    out
}

/// The first letter large and the others small.
fn capital(word: &str) -> String {
    let mut letters = word.chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.chain(letters.as_str().to_lowercase().chars()).collect()
}

/// Leaves out whatever else stands in angle brackets.
fn without_marks(word: &str) -> String {
    let (mut out, mut rest) = (String::new(), word);
    while let Some(start) = rest.find('<') {
        match rest[start..].find('>') {
            Some(length) if length > 1 => {
                out.push_str(&rest[..start]);
                rest = &rest[start + length + 1..];
            }
            _ => {
                out.push_str(&rest[..start + 1]);
                rest = &rest[start + 1..];
            }
        }
    }
    out + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_change_the_word_before_them() {
        for (from, to) in [
            (
                " okay <cap> <,> i'm <cap> in the usa <upp> <.>",
                "Okay, I'm in the USA.",
            ),
            (" is it <?> yes <!> <unk> no", "is it? yes! no"),
            (" one <mix> two<odd> <cap>", "one Two"),
            (" élan <cap> 2 < 3 <> x", "Élan 2 < 3 <> x"),
            (" <cap> first", "first"),
            ("", ""),
        ] {
            assert_eq!(restore(from), to);
        }
    }

    #[test]
    fn pieces_become_words() {
        let tokenizer = Tokenizer::new(
            ["<blk>", "\u{2581}hel", "lo", "\u{2581}", "<cap>", "<.>"].into_iter(),
            2,
        );
        assert_eq!(write([1, 2, 3, 4, 3, 5], &tokenizer), "Hello.");
    }
}

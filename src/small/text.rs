//! Tokens to text. This model writes small letters, and marks of its own say what to do with the word before them.
use crate::tokenizer::Tokenizer;

/// What stands for a space in tokens.
const SPACE: char = '\u{2581}';
/// The signs it knows, as tokens and as they are written.
const SIGNS: [(&str, &str); 5] = [("<,>", ","), ("<.>", "."), ("<?>", "?"), ("<!>", "!"), ("<unk>", "")];

/// A word with the signs after it, and the first and the last of the tokens that spell it.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    pub text: String,
    pub first: usize,
    pub last: usize,
}

/// The words of a text. With spaces between them they are the text.
pub fn write(tokens: impl IntoIterator<Item = u32>, tokenizer: &Tokenizer) -> Vec<Written> {
    let mut words: Vec<Written> = Vec::new();
    // Whether the last word goes on.
    let mut open = false;
    for (i, token) in tokens.into_iter().enumerate() {
        let parts = tokenizer.piece(token).split(|c: char| c == SPACE || c.is_whitespace());
        for (n, part) in parts.enumerate() {
            open &= n == 0;
            if part.is_empty() {
                continue;
            }
            match words.last_mut().filter(|_| open) {
                Some(word) => {
                    word.text.push_str(part);
                    // A mark or a sign may come long after the word.
                    if !part.starts_with('<') {
                        word.last = i;
                    }
                }
                None => words.push(Written {
                    text: part.to_owned(),
                    first: i,
                    last: i,
                }),
            }
            open = true;
        }
    }
    restore(words)
}

fn restore(mut words: Vec<Written>) -> Vec<Written> {
    for word in &mut words {
        for (token, sign) in SIGNS {
            word.text = word.text.replace(token, sign);
        }
    }
    words.retain(|word| !word.text.is_empty());
    let mark = |word: &str| matches!(word, "<cap>" | "<upp>" | "<mix>");
    let mut out: Vec<Written> = Vec::new();
    for (i, word) in words.iter().enumerate().filter(|(_, word)| !mark(&word.text)) {
        let text = match words.get(i + 1).map(|next| next.text.as_str()) {
            Some("<cap>") => capital(&word.text),
            Some("<upp>") => word.text.to_uppercase(),
            _ => word.text.clone(),
        };
        let text = without_marks(&text);
        // The model writes signs as words of their own. In a text they follow the word before them.
        let sign = matches!(text.as_str(), "," | "." | "?" | "!");
        match out.last_mut() {
            Some(before) if sign => before.text.push_str(&text),
            _ if text.is_empty() => {}
            _ => out.push(Written { text, ..*word }),
        }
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

    fn joined(words: &[Written]) -> String {
        words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
    }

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
            let words = from.split_whitespace().enumerate().map(|(i, text)| Written {
                text: text.to_owned(),
                first: i,
                last: i,
            });
            assert_eq!(joined(&restore(words.collect())), to);
        }
    }

    #[test]
    fn pieces_become_words() {
        let pieces = ["<blk>", "\u{2581}hel", "lo", "\u{2581}", "<cap>", "<.>", "<mix>"];
        let tokenizer = Tokenizer::new(pieces.into_iter(), 2);
        let words = |tokens: &[u32]| {
            let words = write(tokens.iter().copied(), &tokenizer);
            let places: Vec<_> = words.iter().map(|w| (w.first, w.last)).collect();
            (joined(&words), places)
        };
        assert_eq!(words(&[1, 2, 3, 4, 3, 5]), ("Hello.".into(), vec![(0, 1)]));
        // The space before a word and the marks after it are not its letters.
        assert_eq!(
            words(&[3, 5, 1, 3, 2, 2, 5, 1, 6]),
            (". hel lolo. hel".into(), vec![(1, 1), (2, 2), (4, 5), (7, 7)])
        );
        assert_eq!(words(&[]), (String::new(), Vec::new()));
    }
}

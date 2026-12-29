//! Guesses for the next tokens.
//!
//! A decoder step reads all its weights from memory, whether for one token or for ten. So whoever knows roughly what the text
//! will be hands over several tokens at once. The step then says for each of them what should follow, and those that agree are
//! kept. A row of a product never depends on the other rows, so the text is the one that single steps would have given, however
//! bad the guesses are. Bad ones only cost time.

/// How far from the expected place a token is looked for.
const NEAR: usize = 4;

/// Texts that are probably close to the one being written, the best one first.
#[derive(Default)]
pub struct Guesses {
    texts: Vec<Likely>,
    /// Tokens to guess at once: `most` while they are right, fewer after a mistake.
    reach: usize,
    most: usize,
}

struct Likely {
    tokens: Vec<u32>,
    /// Where the text being written should go on.
    at: usize,
    /// The last token written stands right before that place.
    sure: bool,
}

impl Guesses {
    /// At most `most` tokens at once. 0 for no guesses at all.
    pub fn new(texts: impl IntoIterator<Item = Vec<u32>>, most: usize) -> Guesses {
        let likely = |tokens| Likely {
            tokens,
            at: 0,
            sure: true,
        };
        Guesses {
            texts: texts.into_iter().filter(|t| !t.is_empty()).map(likely).collect(),
            reach: most,
            most,
        }
    }

    /// These tokens were written.
    pub fn see(&mut self, tokens: &[u32]) {
        for text in &mut self.texts {
            tokens.iter().for_each(|&t| text.see(t));
        }
    }

    /// What may come next, up to `room` tokens.
    pub fn next(&self, room: usize) -> &[u32] {
        let Some(text) = self.texts.iter().find(|t| t.sure && t.at < t.tokens.len()) else {
            return &[];
        };
        let rest = &text.tokens[text.at..];
        &rest[..rest.len().min(self.reach).min(room)]
    }

    /// Of `guessed` tokens the first `right` ones were right.
    pub fn learn(&mut self, guessed: usize, right: usize) {
        if guessed > 0 {
            self.reach = match right == guessed {
                true => 2 * self.reach,
                false => right / 2 + 1,
            };
            self.reach = self.reach.min(self.most);
        }
    }
}

impl Likely {
    fn see(&mut self, token: u32) {
        let here = |at: usize| self.tokens.get(at) == Some(&token);
        // A word more or a word less, and the texts go on together.
        let near = (0..=NEAR).flat_map(|d| [Some(self.at + d), self.at.checked_sub(d)]);
        let found = near.flatten().find(|&at| here(at));
        self.sure = found.is_some();
        self.at = found.unwrap_or(self.at).saturating_add(1).min(self.tokens.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_followed_over_small_differences() {
        let mut g = Guesses::new([vec![1, 2, 3, 4, 5, 6, 7, 8]], 3);
        assert_eq!(g.next(9), [1, 2, 3]);
        assert_eq!(g.next(2), [1, 2]);
        g.see(&[1, 2]);
        assert_eq!(g.next(9), [3, 4, 5]);
        // Another token instead of 3: nobody knows how it goes on, until 4 comes.
        g.see(&[30]);
        assert!(g.next(9).is_empty());
        g.see(&[4]);
        assert_eq!(g.next(9), [5, 6, 7]);
        // One token more than expected.
        g.see(&[50, 5]);
        assert_eq!(g.next(9), [6, 7, 8]);
        // One less.
        g.see(&[7]);
        assert_eq!(g.next(9), [8]);
        g.see(&[8, 9, 10]);
        assert!(g.next(9).is_empty());
    }

    #[test]
    fn the_second_text_helps_where_the_first_one_ends() {
        let mut g = Guesses::new([vec![], vec![1, 2, 9], vec![1, 2, 3, 4]], 8);
        g.see(&[1]);
        assert_eq!(g.next(8), [2, 9]);
        g.see(&[2, 3]);
        assert_eq!(g.next(8), [4]);
    }

    #[test]
    fn mistakes_make_guesses_short() {
        let mut g = Guesses::new([vec![1; 100]], 8);
        g.learn(8, 3);
        assert_eq!(g.next(100).len(), 2);
        g.learn(2, 0);
        assert_eq!(g.next(100).len(), 1);
        for want in [2, 4, 8, 8] {
            g.learn(1, 1);
            assert_eq!(g.next(100).len(), want);
        }
        assert!(Guesses::new([vec![1; 100]], 0).next(100).is_empty());
    }
}

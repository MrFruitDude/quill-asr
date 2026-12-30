//! Notices when the decoder repeats itself without end.
//!
//! On rare sounds the model writes one word or phrase again and again until the text may not get any longer. People repeat
//! themselves too, so a repeat alone means nothing. It is a runaway only if nobody could have said that much in the whole
//! recording, and if the decoder has long stopped looking at sound that it had not looked at before.
use std::ops::Range;

/// The longest phrase that is looked for, in tokens.
const PHRASE: usize = 16;
/// Repeated tokens that nobody can say: so many in a second of sound, and so many on top. In 144 hours of meetings nobody
/// repeated more than 6.4 words in a second, or anything more than ten times.
const SPEED: usize = 8;
const MORE: usize = 10;
/// Encoder frames in two seconds.
const FRAMES: usize = 25;
/// So many tokens without a look at new sound. In ordinary texts it is hardly ever more than eight.
const STILL: usize = 32;

/// Follows one text while it is written.
#[derive(Default)]
pub struct Watch {
    /// For every length of a phrase: so many of the last tokens are the same as the ones that long before them.
    same: [usize; PHRASE],
    /// Tokens so far, and how many there were after the last look at new sound.
    seen: usize,
    heard: usize,
    /// The frames that were looked at, one bit for each.
    frames: Vec<u64>,
}

impl Watch {
    pub fn clear(&mut self) {
        (self.same, self.seen, self.heard) = ([0; PHRASE], 0, 0);
        self.frames.clear();
    }

    /// Takes the last one of `tokens`, which was written while the decoder looked most at frame `place` of `frames`. If the text
    /// has run away, returns where the phrase stands for the first time. Some go round without repeating themselves exactly. For
    /// those it is an empty range after the last token with a look at new sound.
    pub fn see(&mut self, tokens: &[u32], place: usize, frames: usize) -> Option<Range<usize>> {
        self.seen += 1;
        let (word, bit) = (place / 64, 1 << (place % 64));
        if self.frames.len() <= word {
            self.frames.resize(word + 1, 0);
        }
        if self.frames[word] & bit == 0 {
            self.frames[word] |= bit;
            self.heard = self.seen;
        }
        let n = tokens.len();
        for (phrase, same) in (1..).zip(&mut self.same) {
            // Only what was written while watching.
            let again = self.seen > phrase && tokens[n - 1] == tokens[n - 1 - phrase];
            *same = if again { *same + 1 } else { 0 };
        }
        let still = self.seen - self.heard;
        if still < STILL {
            return None;
        }
        let long = |tokens: usize| tokens >= STILL && tokens.saturating_sub(MORE) * FRAMES > 2 * SPEED * frames;
        // Without new sound a phrase needs one round to be known as one. By then the tokens may already be too many.
        let phrase = |&same: &usize| long(same) || long(still) && 2 * same >= still;
        match self.same.iter().position(phrase) {
            Some(i) => {
                let start = n - self.same[i] - (i + 1);
                Some(start..start + i + 1)
            }
            None => long(still).then_some(n - still..n - still),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds a text and the frames looked at. Returns after which token it has run away.
    fn watch(text: &[u32], places: &[usize], frames: usize) -> Option<(usize, Range<usize>)> {
        let mut watch = Watch::default();
        (0..text.len()).find_map(|i| Some((i + 1, watch.see(&text[..=i], places[i], frames)?)))
    }

    #[test]
    fn a_phrase_without_end_is_found() {
        // Five seconds. Three words, then "a b" three times with the sound, and on and on without it.
        let text: Vec<u32> = [1, 2, 3].into_iter().chain([7, 8].repeat(200)).collect();
        let places: Vec<usize> = (0..text.len()).map(|i| if i < 8 { 5 * i } else { 0 }).collect();
        // More than 10 + 8 * 4.96 repeated tokens, after the first "a b".
        assert_eq!(watch(&text, &places, 62), Some((3 + 2 + 50, 3..5)));
    }

    #[test]
    fn a_long_phrase_at_one_place_is_still_a_phrase() {
        // One second, sixteen different tokens again and again, and only the first one with new sound.
        let text = (0..16).collect::<Vec<u32>>().repeat(20);
        assert_eq!(watch(&text, &[0; 320], 12), Some((1 + 32, 0..16)));
        assert_eq!(watch(&[7; 320], &[0; 320], 12), Some((1 + 32, 0..1)));
    }

    #[test]
    fn what_people_say_is_left_alone() {
        // Nine a second for four seconds, but always with new sound.
        let text = vec![9; 60];
        let moving: Vec<usize> = (0..60).map(|i| i.min(49)).collect();
        assert_eq!(watch(&text, &moving, 50), None);
        // No new sound, but not more than could be said in half a minute.
        assert_eq!(watch(&[9; 240], &[0; 240], 375), None);
    }

    #[test]
    fn going_round_without_an_exact_repeat_is_found_too() {
        // Two seconds, and new sound only for the first four tokens.
        let text: Vec<u32> = (0..400).map(|i| i * i % 397).collect();
        let places: Vec<usize> = (0..400).map(|i| i.min(3)).collect();
        assert_eq!(watch(&text, &places, 25), Some((4 + 32, 4..4)));
        // In half a minute it could be speech.
        assert_eq!(watch(&text[..240], &places[..240], 375), None);
    }
}

//! Notices when the decoder repeats itself without end.
//!
//! On rare sounds the model writes one word or phrase again and again until the text may not get any longer. People repeat
//! themselves too, so a repeat alone means nothing. It is a runaway only if nobody could have said that much in the whole
//! recording, and if the decoder has long stopped looking at sound that it had not looked at before.
use std::ops::Range;

/// The longest phrase that is looked for, in tokens.
const PHRASE: usize = 16;
/// Repeated tokens that nobody can say: so many in a second of sound, and so many on top. A short phrase has up to seven tokens in
/// some languages. Played again and again, a third faster than it was spoken, such phrases gave up to 13 tokens a second that were
/// written down rightly.
const SPEED: usize = 16;
const MORE: usize = 10;
/// More than this is too much however long the recording is, because much of it may be silence. In 144 hours of meetings nobody
/// said anything more than ten times in a row.
const MOST: usize = 300;
/// The same after a first runaway in the same piece. Otherwise the text could be full before the second one is noticed.
const AGAIN: usize = 100;
/// Encoder frames in two seconds.
const FRAMES: usize = 25;
/// So many tokens without a look at new sound. In ordinary texts it is hardly ever more than eight.
const STILL: usize = 32;

/// Follows one text while it is written.
#[derive(Default)]
pub struct Watch {
    /// For every length of a phrase: so many of the last tokens are the same as the ones that long before them.
    same: [usize; PHRASE],
    /// Where the first token that was watched stands in the text.
    first: usize,
    /// Tokens so far, and how many there were after the last look at new sound.
    seen: usize,
    heard: usize,
    /// The frames that were looked at, one bit for each.
    frames: Vec<u64>,
    again: bool,
}

impl Watch {
    /// Where the first token that was watched stands in the text.
    pub fn first(&self) -> usize {
        self.first
    }

    /// For a new text, or for the same one `again` after a runaway.
    pub fn clear(&mut self, again: bool) {
        (self.same, self.seen, self.heard, self.again) = ([0; PHRASE], 0, 0, again);
        self.frames.clear();
    }

    /// Takes the last one of `tokens`, which was written while the decoder looked most at frame `place` of `frames`. If the text
    /// has run away, returns where the phrase stands for the first time. Some go round without repeating themselves exactly. For
    /// those it is an empty range after the last token with a look at new sound.
    pub fn see(&mut self, tokens: &[u32], place: usize, frames: usize) -> Option<Range<usize>> {
        if self.seen == 0 {
            self.first = tokens.len() - 1;
        }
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
        let most = if self.again { AGAIN } else { MOST };
        let limit = (MORE + 2 * SPEED * frames / FRAMES).clamp(STILL - 1, most);
        let long = |tokens: usize| tokens > limit;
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
        // More than 10 + 16 * 4.96 repeated tokens, after the first "a b".
        assert_eq!(watch(&text, &places, 62), Some((3 + 2 + 90, 3..5)));
        // In half a minute the fixed limit counts.
        assert_eq!(watch(&text, &places, 400), Some((3 + 2 + 301, 3..5)));
    }

    #[test]
    fn the_second_runaway_is_noticed_sooner() {
        let mut watch = Watch::default();
        for (again, most) in [(false, 300), (true, 100), (false, 300)] {
            watch.clear(again);
            let at = (1..400).find(|&n| watch.see(&[9; 400][..n], 0, 437).is_some());
            assert_eq!(at, Some(1 + most + 1));
        }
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
        // 25 a second for four seconds, but always with new sound.
        let moving: Vec<usize> = (0..100).map(|i| i.min(49)).collect();
        assert_eq!(watch(&[9; 80], &moving, 50), None);
        // No new sound, but not more than can be said.
        assert_eq!(watch(&[9; 170], &[0; 170], 125), None);
        assert_eq!(watch(&[9; 301], &[0; 301], 437), None);
    }

    #[test]
    fn going_round_without_an_exact_repeat_is_found_too() {
        // Two seconds, and new sound only for the first four tokens.
        let text: Vec<u32> = (0..400).map(|i| i * i % 397).collect();
        let places: Vec<usize> = (0..400).map(|i| i.min(3)).collect();
        assert_eq!(watch(&text, &places, 25), Some((4 + 43, 4..4)));
        // In half a minute it could be speech.
        assert_eq!(watch(&text[..300], &places[..300], 375), None);
    }
}

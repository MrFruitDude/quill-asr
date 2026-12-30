//! Notices when the decoder repeats itself without end.
//!
//! On rare sounds the model writes one word or phrase again and again until the text may not get any longer. People repeat
//! themselves too, so a repeat alone means nothing. It is a runaway only if nobody could have said that much in the whole
//! recording, and if the decoder has long stopped looking at sound that it had not looked at before.

/// Tokens in which nothing new comes, and that nobody can say: so many in a second of sound, and so many on top. A short phrase
/// has up to seven tokens in some languages. Played again and again, a third faster than it was spoken, such phrases gave up to
/// 13 tokens a second that were written down rightly.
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
/// A new token this far behind the one before it does not end the rounds.
const ALONE: usize = 16;

/// Follows one text while it is written.
#[derive(Default)]
pub struct Watch {
    /// Where the first token that was watched stands in the text.
    first: usize,
    /// Tokens so far, how many there were after the last look at new sound, and after the last token that was not there before.
    seen: usize,
    heard: usize,
    new: usize,
    /// The frames that were looked at, one bit for each.
    frames: Vec<u64>,
    again: bool,
}

/// What a text did that has run away.
#[derive(Debug, PartialEq)]
pub enum Runaway {
    /// It goes round. From this token on nothing new came, so before it stands about one round.
    Round(usize),
    /// It goes on and on with new words, but from this token on without new sound.
    Lost(usize),
}

impl Watch {
    /// Where the first token that was watched stands in the text.
    pub fn first(&self) -> usize {
        self.first
    }

    /// For a new text, or for the same one `again` after a runaway.
    pub fn clear(&mut self, again: bool) {
        (self.seen, self.heard, self.new, self.again) = (0, 0, 0, again);
        self.frames.clear();
    }

    /// Takes the last one of `tokens`, which was written while the decoder looked most at frame `place` of `frames`.
    pub fn see(&mut self, tokens: &[u32], place: usize, frames: usize) -> Option<Runaway> {
        let n = tokens.len();
        if self.seen == 0 {
            self.first = n - 1;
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
        if !tokens[self.first..n - 1].contains(&tokens[n - 1]) {
            self.new = self.seen;
        }
        let (still, old) = (self.seen - self.heard, self.seen - self.new);
        if still < STILL {
            return None;
        }
        let most = if self.again { AGAIN } else { MOST };
        let limit = (MORE + 2 * SPEED * frames / FRAMES).clamp(STILL - 1, most);
        if old.max(still) <= limit {
            return None;
        }
        // The first round is new. Without new sound from its start the tokens may already be too many before all of them are old.
        let at = self.begin(tokens, n - old);
        if old > limit || 2 * (n - at) >= still {
            Some(Runaway::Round(at))
        } else {
            Some(Runaway::Lost(n - still))
        }
    }

    /// Nothing new came from token `at` on. But a single new token may stand in the middle of the rounds. Goes back over such ones, to
    /// where new tokens come close together, as they do in speech.
    fn begin(&self, tokens: &[u32], mut at: usize) -> usize {
        let new = |&i: &usize| !tokens[self.first..i].contains(&tokens[i]);
        while let Some(before) = (self.first..at - 1).rev().find(new)
            && at - 1 - before > ALONE
        {
            at = before + 1;
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds a text and the frames looked at. Returns after which token it has run away.
    fn watch(text: &[u32], places: &[usize], frames: usize) -> Option<(usize, Runaway)> {
        let mut watch = Watch::default();
        (0..text.len()).find_map(|i| Some((i + 1, watch.see(&text[..=i], places[i], frames)?)))
    }

    #[test]
    fn a_phrase_without_end_is_found() {
        // Five seconds. Three words, then "a b" three times with the sound, and on and on without it.
        let text: Vec<u32> = [1, 2, 3].into_iter().chain([7, 8].repeat(200)).collect();
        let places: Vec<usize> = (0..text.len()).map(|i| if i < 8 { 5 * i } else { 0 }).collect();
        // More than 10 + 16 * 4.96 old tokens, after the first "a b".
        assert_eq!(watch(&text, &places, 62), Some((5 + 90, Runaway::Round(5))));
        // In half a minute the fixed limit counts.
        assert_eq!(watch(&text, &places, 400), Some((5 + 301, Runaway::Round(5))));
    }

    #[test]
    fn a_phrase_that_falls_apart_is_one_runaway() {
        // "a b c" 20 times, then "b c" 20 times, then only "c". Two seconds, then eight.
        let text = [[1, 2, 3].repeat(20), [2, 3].repeat(20), vec![3; 100]].concat();
        let places: Vec<usize> = (0..200).map(|i| i.min(2)).collect();
        assert_eq!(watch(&text, &places, 25), Some((3 + 43, Runaway::Round(3))));
        assert_eq!(watch(&text, &places, 100), Some((3 + 139, Runaway::Round(3))));
    }

    #[test]
    fn one_odd_token_does_not_begin_anew() {
        // Two words, "a b" 15 times, "c", and "a b" again without end.
        let text = [vec![1, 2], [7, 8].repeat(15), vec![9], [7, 8].repeat(100)].concat();
        let places: Vec<usize> = (0..text.len()).map(|i| i.min(3)).collect();
        assert_eq!(watch(&text, &places, 25), Some((4 + 43, Runaway::Round(4))));
        // A new word after a few old ones is speech.
        let text = [vec![1, 2, 1, 2, 1, 3], [1, 3].repeat(100)].concat();
        assert_eq!(watch(&text, &places[..206], 25), Some((4 + 43, Runaway::Round(6))));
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
    fn a_long_phrase_at_one_place_still_goes_round() {
        // One second, sixteen different tokens again and again, and only the first one with new sound.
        let text = (0..16).collect::<Vec<u32>>().repeat(20);
        assert_eq!(watch(&text, &[0; 320], 12), Some((1 + 32, Runaway::Round(16))));
        assert_eq!(watch(&[7; 320], &[0; 320], 12), Some((1 + 32, Runaway::Round(1))));
    }

    #[test]
    fn what_people_say_is_left_alone() {
        // 20 a second for four seconds, but always with new sound.
        let moving: Vec<usize> = (0..100).map(|i| i.min(49)).collect();
        assert_eq!(watch(&[9; 80], &moving, 50), None);
        // No new sound, but not more than can be said.
        assert_eq!(watch(&[9; 171], &[0; 171], 125), None);
        assert_eq!(watch(&[9; 301], &[0; 301], 437), None);
    }

    #[test]
    fn new_words_without_new_sound_are_found_too() {
        // Two seconds, and new sound only for the first four tokens.
        let text: Vec<u32> = (0..400).collect();
        let places: Vec<usize> = (0..400).map(|i| i.min(3)).collect();
        assert_eq!(watch(&text, &places, 25), Some((4 + 43, Runaway::Lost(4))));
        // In half a minute it could be speech.
        assert_eq!(watch(&text[..300], &places[..300], 375), None);
    }
}

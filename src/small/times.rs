//! When every word was said.
//!
//! The model gives each token in one frame, which is close to where the token is heard. But words that follow quiet often come too
//! early: the first ones of a recording in its first frames, however long nobody speaks. So words that come in quiet are moved to
//! the speech after it. A noise in the room can be taken for speech. Then they still come too early.
use super::search::Token;
use super::text::Written;
use crate::Word;
use crate::audio::RATE;

/// Seconds from one finished frame to the next.
const FRAME: f64 = 0.04;
/// Seconds from the frame that gives the first token of a word to its start, and from the one that gives its last token to its end.
/// The first is the best fit to the times that a program for aligning found in meetings. The second is a round number: there every
/// word lasts until the next one, so they do not show how long a word before a pause is.
const BEGIN: f64 = 0.08;
const END: f64 = 0.4;

/// Samples in a step, for which it is known whether it is quiet.
const STEP: usize = RATE / 100;
/// Quiet is so many dB below the level that a tenth of the sound nearby reaches, or only a little above its quietest twentieth. Nearby
/// is so many steps before and after, so the words of a soft speaker are not quiet beside those of a loud one. The level is taken
/// anew after every block of steps.
const BELOW: f64 = 16.;
const ABOVE: f64 = 6.;
const NEARBY: usize = 125;
const BLOCK: usize = 10;
/// A sound of fewer steps than this is a click and no speech, if it is quiet for so many steps before and after it.
const SHORT: usize = 10;
const ALONE: usize = 20;
/// Words that come more than so many seconds before the next speech are moved. Soft sounds such as an f begin within that time.
const EARLY: f64 = 0.1;
/// They begin this long before it is loud.
const SOFT: f64 = 0.03;
/// Seconds that a letter takes, if nothing else says how long a moved word is.
const LETTER: f64 = 0.07;

/// For every step of 10 ms whether it is quiet.
pub fn quiet(samples: &[f32]) -> Vec<bool> {
    let level = |step: &[f32; STEP]| {
        let sum: f64 = step.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        10. * (sum / STEP as f64 + 1e-9).log10()
    };
    let levels: Vec<f64> = samples.as_chunks::<STEP>().0.iter().map(level).collect();
    let Some(last) = levels.len().checked_sub(1) else {
        return Vec::new();
    };
    let smooth = |i: usize| (levels[i.saturating_sub(1)] + levels[i] + levels[last.min(i + 1)]) / 3.;
    let smooth: Vec<f64> = (0..=last).map(smooth).collect();
    let (mut quiet, mut nearby) = (Vec::with_capacity(smooth.len()), Vec::new());
    for (i, block) in smooth.chunks(BLOCK).enumerate() {
        let middle = i * BLOCK + BLOCK / 2;
        nearby.clear();
        nearby.extend_from_slice(&smooth[middle.saturating_sub(NEARBY)..=last.min(middle + NEARBY)]);
        nearby.sort_by(f64::total_cmp);
        let end = nearby.len() - 1;
        let line = (nearby[end * 9 / 10] - BELOW).max(nearby[end / 20] + ABOVE);
        quiet.extend(block.iter().map(|&level| level < line));
    }
    without_clicks(&mut quiet);
    quiet
}

/// Short sounds that stand alone become quiet. The ends of the sound count as quiet.
fn without_clicks(quiet: &mut [bool]) {
    let runs: Vec<usize> = quiet.chunk_by(|a, b| a == b).map(<[bool]>::len).collect();
    let long = |run: Option<&usize>| run.is_none_or(|&steps| steps >= ALONE);
    let mut at = 0;
    for (i, &steps) in runs.iter().enumerate() {
        if steps < SHORT && long(i.checked_sub(1).and_then(|i| runs.get(i))) && long(runs.get(i + 1)) {
            quiet[at..at + steps].fill(true);
        }
        at += steps;
    }
}

/// The words of a piece with their times. The piece begins at second `start` and lasts `seconds`.
pub fn place(words: Vec<Written>, tokens: &[Token], quiet: &[bool], start: f64, seconds: f64) -> Vec<Word> {
    let time = |token: usize| tokens[token].1 as f64 * FRAME;
    let mut times: Vec<[f64; 2]> = words
        .iter()
        .map(|w| [time(w.first) + BEGIN, time(w.last) + END])
        .collect();
    let mut i = 0;
    while i < words.len() {
        let step = (times[i][0] / 0.01).round() as usize;
        let silent = quiet.get(step..).unwrap_or_default();
        let speech = match silent.iter().position(|&q| !q) {
            Some(steps) => (step + steps) as f64 * 0.01,
            // Nobody speaks any more.
            None => break,
        };
        if speech - times[i][0] <= EARLY {
            i += 1;
            continue;
        }
        // All words that come before this speech share the time up to the next one, by their length.
        let begin = speech - SOFT;
        let count = times[i..].iter().take_while(|t| t[0] < begin).count().max(1);
        let length = |w: &Written| 1. + w.text.chars().filter(|c| c.is_alphanumeric()).count() as f64;
        let letters: f64 = words[i..i + count].iter().map(length).sum();
        let next = times.get(i + count).map_or(seconds, |t| t[0]);
        let room = (letters * LETTER).min(next - begin).max(0.);
        let mut at = begin;
        for (word, time) in words[i..].iter().zip(&mut times[i..]).take(count) {
            let end = at + room * length(word) / letters;
            *time = [at, end];
            at = end;
        }
        times[i + count - 1][1] += 0.1;
        i += count;
    }
    // A word ends before the next one starts, and the last one with the sound. A short clip may have words in the silence added to it.
    let mut next = seconds;
    for [begin, end] in times.iter_mut().rev() {
        *begin = begin.min(next);
        *end = end.clamp(*begin, next);
        next = *begin;
    }
    let word = |(word, [begin, end]): (Written, [f64; 2])| Word {
        text: word.text,
        start: start + begin,
        end: start + end,
    };
    words.into_iter().zip(times).map(word).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(words: &[(&str, usize, usize)]) -> Vec<Written> {
        let word = |&(text, first, last): &(&str, usize, usize)| Written {
            text: text.to_owned(),
            first,
            last,
        };
        words.iter().map(word).collect()
    }

    /// Times in hundredths of a second.
    fn placed(words: &[(&str, usize, usize)], frames: &[usize], quiet: &[bool], seconds: f64) -> Vec<[i64; 2]> {
        let tokens: Vec<Token> = frames.iter().map(|&f| (1, f)).collect();
        let words = place(written(words), &tokens, quiet, 10., seconds);
        let hundredths = |x: f64| ((x - 10.) * 100.).round() as i64;
        words.iter().map(|w| [w.start, w.end].map(hundredths)).collect()
    }

    /// So many steps each, quiet and loud in turn.
    fn steps(counts: &[usize]) -> Vec<bool> {
        let counts = counts.iter().enumerate();
        counts.flat_map(|(i, &n)| vec![i % 2 == 0; n]).collect()
    }

    #[test]
    fn words_stay_apart_and_within_the_sound() {
        let words = [("one", 0, 1), ("two", 2, 2), ("three", 3, 3), ("four", 4, 4)];
        let times = placed(&words, &[10, 12, 15, 35, 60], &[false; 200], 2.);
        assert_eq!(times, [[48, 68], [68, 100], [148, 180], [200, 200]]);
        assert!(placed(&[], &[], &[], 1.).is_empty());
    }

    #[test]
    fn words_in_quiet_move_to_the_speech_after_it() {
        // Three seconds of quiet before the first word, and the second word in it too.
        let words = [("one", 0, 1), ("other", 2, 2), ("word", 3, 3)];
        let times = placed(&words, &[0, 1, 2, 90], &steps(&[300, 200]), 5.);
        assert_eq!(times, [[297, 325], [325, 368], [368, 400]]);
        // Soft beginnings stay where they are, and so does a word after which nobody speaks.
        let quiet = steps(&[0, 50, 15, 100, 200]);
        let times = placed(&[("so", 0, 0), ("far", 1, 1)], &[12, 50], &quiet, 3.65);
        assert_eq!(times, [[56, 88], [208, 240]]);
        // One word in a pause between two others, and too little room.
        let words = [("a", 0, 0), ("long", 1, 1), ("b", 2, 2)];
        let times = placed(&words, &[2, 10, 41], &steps(&[0, 30, 140, 50]), 2.2);
        assert_eq!(times, [[16, 48], [167, 172], [172, 204]]);
    }

    #[test]
    fn quiet_is_told_from_speech_at_every_level() {
        for (speech, noise) in [(0.3, 0.), (0.3, 0.003), (0.01, 0.0003), (0.3, 0.03)] {
            let sound = |i: usize| {
                let level = if (i / 8000) % 2 == 1 { speech } else { noise };
                if i.is_multiple_of(2) { level } else { -level }
            };
            let quiet = quiet(&(0..32_000).map(sound).collect::<Vec<f32>>());
            assert_eq!(quiet.len(), 200);
            for (i, quiet) in quiet.into_iter().enumerate() {
                // The mean of three steps blurs the edges.
                let edge = (i + 2) % 50 < 4;
                assert!(
                    edge || quiet == (i / 50).is_multiple_of(2),
                    "{speech}, {noise}, step {i}"
                );
            }
        }
        // Without anything louder nearby all of it is quiet.
        assert!(quiet(&[0.1; 16_000]).into_iter().all(|q| q));
        assert!(quiet(&[0.1; 100]).is_empty());
    }

    #[test]
    fn a_soft_speaker_is_heard_beside_a_loud_one_and_clicks_are_not() {
        const NOISE: f32 = 0.0001;
        // Levels and steps. Speech has syllables.
        let speech = |level: f32, syllables: usize| [(level, 15), (NOISE, 5)].repeat(syllables);
        let parts = [
            speech(0.3, 15),
            vec![(NOISE, 50)],
            // 30 dB softer, and then two clicks and a knock.
            speech(0.01, 20),
            vec![(NOISE, 100), (0.3, 1), (NOISE, 30), (0.3, 5), (NOISE, 100)],
            vec![(0.3, 20), (NOISE, 50)],
            speech(0.3, 10),
        ];
        let sound = parts.into_iter().flatten();
        let sound = sound.flat_map(|(level, steps)| vec![level; steps * STEP]);
        let quiet = quiet(&sound.collect::<Vec<f32>>());
        // The longest row of quiet steps.
        let row = |steps: std::ops::Range<usize>| {
            let rows = quiet[steps].chunk_by(|a, b| a == b).filter(|row| row[0]);
            rows.map(<[bool]>::len).max().unwrap_or(0)
        };
        assert!(row(0..300) < 8);
        assert_eq!(row(302..348), 46);
        // Only what is close to the loud speaker is lost.
        assert!(row(450..748) < 8);
        assert_eq!(row(752..984), 232);
        assert_eq!(row(988..1004), 0);
        assert_eq!(row(1008..1054), 46);
        assert!(row(1058..1256) < 8);
    }
}

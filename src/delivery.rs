//! How something was said: loudness, pitch, speed, pauses, whispering. Measured from the samples and the times of the words, with
//! rules and no training. Loud, high and fast are always meant against what was usual in the same recording so far, because
//! microphones, voices and languages differ. With several people on one microphone that is the usual of all of them.
use crate::Word;
use crate::audio::RATE;

/// Seconds between two measurements.
const HOP: f64 = 0.02;
const STEP: usize = RATE / 50;
/// The pitch is looked for in 40 ms, between 62 and 400 Hz: first at a quarter of the rate, then around the best place at half of it.
const WINDOW: usize = 160;
const LAGS: std::ops::RangeInclusive<usize> = 10..=64;
/// From this similarity of neighbouring periods on, 0 to 1, a voice is vibrating.
const VOICED: f32 = 0.55;
/// So many seconds of quiet between two words end a phrase, and so many end a word.
const BREAK: f64 = 0.6;
const GAP: f64 = 0.16;
/// No word lasts longer than this. What comes after it is something else, such as a laugh.
const LONGEST: f64 = 2.;
/// The usual is that of the last phrases with at most so many seconds of speech.
const MEMORY: f64 = 60.;
/// If the middle 80% of the last phrases lie further apart than this many semitones, several people share the microphone. Then
/// nobody's usual is known, and nothing is called loud or quiet.
const VOICES: f64 = 5.;
/// Before so many seconds of speech nothing is called unusual.
const ENOUGH: f64 = 6.;

/// One value per [`HOP`].
#[derive(Default)]
pub struct Signal {
    /// Loudness in dB, 0 for the loudest sine a file can hold.
    level: Vec<f32>,
    /// Hz, or 0 where no voice vibrates.
    pitch: Vec<f32>,
    /// How much of the sound lies high, in dB. Who speaks with more effort sounds brighter, however far the microphone is.
    bright: Vec<f32>,
}

/// A stretch of words without a long pause.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Phrase {
    pub start: f64,
    pub end: f64,
    /// The words of it, as places in the list of all words.
    pub words: std::ops::Range<usize>,
    /// Loudness in dB, and how much louder than usual.
    pub level: f64,
    pub louder: f64,
    /// Pitch in Hz, how many semitones higher than usual, and how many semitones the middle 80% span. 0 without a voice.
    pub pitch: f64,
    pub higher: f64,
    pub lively: f64,
    /// How many dB brighter than usual the voice is, whatever the loudness.
    pub brighter: f64,
    bright: f64,
    /// Syllables per second without the pauses, and how many times the usual.
    pub speed: f64,
    pub faster: f64,
    /// The share of the speech in which the voice vibrates.
    pub voiced: f64,
    /// Seconds without speech inside, and before it.
    pub paused: f64,
    pub before: f64,
    /// Words such as "um", and words that were broken off.
    pub hesitations: usize,
    /// What is worth a tag.
    pub manner: Vec<&'static str>,
}

impl Signal {
    /// Appends the measurements of more samples. Every call starts a new row of windows.
    pub fn add(&mut self, samples: &[f32]) {
        // Every pair of samples becomes one, which also takes out most of what lies above 4 kHz.
        let half: Vec<f32> = samples.as_chunks::<2>().0.iter().map(|p| (p[0] + p[1]) / 2.).collect();
        let quarter: Vec<f32> = half.as_chunks::<2>().0.iter().map(|p| (p[0] + p[1]) / 2.).collect();
        // The last four samples are for the search around the best place.
        let reach = 2 * (WINDOW + LAGS.end()) + 4;
        for at in (0..samples.len() / STEP).map(|i| i * STEP) {
            let here = &samples[at..(at + 2 * STEP).min(samples.len())];
            let power = here.iter().map(|x| x * x).sum::<f32>() / here.len() as f32;
            self.level.push(10. * (2. * power + 1e-10).log10());
            let from = (at / 2).min(half.len().saturating_sub(reach));
            self.pitch.push(match half.get(from..from + reach) {
                Some(x) if power > 1e-7 => pitch(&quarter[from / 2..][..WINDOW + LAGS.end()], x),
                _ => 0.,
            });
            let here = &half[at / 2..(at / 2 + STEP).min(half.len())];
            let steps: f32 = here.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum();
            let all: f32 = here.iter().map(|x| x * x).sum();
            self.bright.push(10. * ((steps + 1e-9) / (all + 1e-9)).log10());
        }
    }

    fn range(&self, start: f64, end: f64) -> std::ops::Range<usize> {
        let at = |s: f64| ((s / HOP).max(0.) as usize).min(self.level.len());
        at(start)..at(end).max(at(start))
    }
}

/// How similar the start of `x` is to what comes `lag` samples later, -1 to 1.
fn alike(x: &[f32], window: usize, lag: usize) -> f32 {
    let dot = |a: &[f32], b: &[f32]| -> f32 {
        let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
        let mut sums = [0.; 8];
        for (a, b) in a.iter().zip(b) {
            for i in 0..8 {
                sums[i] += a[i] * b[i];
            }
        }
        sums.iter().sum()
    };
    let (first, other) = (&x[..window], &x[lag..lag + window]);
    dot(first, other) / (dot(first, first) * dot(other, other)).sqrt().max(1e-9)
}

/// The pitch in Hz, or 0: the shortest shift after which the sound is nearly as similar to itself as after the best one. The same
/// sound comes at a quarter and at half of the rate.
fn pitch(quarter: &[f32], half: &[f32]) -> f32 {
    let centred = |x: &[f32]| -> Vec<f32> {
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        x.iter().map(|x| x - mean).collect()
    };
    let x = centred(quarter);
    let found: Vec<f32> = LAGS.map(|lag| alike(&x, WINDOW, lag)).collect();
    let best = found.iter().copied().fold(0., f32::max);
    if best < VOICED {
        return 0.;
    }
    let peak = |&i: &usize| {
        let left = i.checked_sub(1).map_or(-1., |i| found[i]);
        let right = found.get(i + 1).copied().unwrap_or(-1.);
        found[i] >= 0.88 * best && found[i] >= left && found[i] >= right
    };
    let lag = 2 * (LAGS.start() + (0..found.len()).find(peak).unwrap_or(0));
    let x = centred(half);
    let near: [f32; 7] = std::array::from_fn(|i| alike(&x, 2 * WINDOW, lag + i - 3));
    let i = (1..6).fold(1, |best, i| if near[i] > near[best] { i } else { best });
    // Between the shifts: the top of the parabola through three points.
    let (a, b, c) = (near[i - 1], near[i], near[i + 1]);
    let bend = a - 2. * b + c;
    let more = if bend < 0. {
        (0.5 * (a - c) / bend).clamp(-1., 1.)
    } else {
        0.
    };
    (RATE / 2) as f32 / ((lag + i - 3) as f32 + more)
}

/// The value below which `share` of all lie.
fn part(mut v: Vec<f64>, share: f64) -> f64 {
    if v.is_empty() {
        return 0.;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * share).round() as usize]
}

/// Groups of vowels, or characters where the script writes syllables. Only good for comparing speech of one language.
fn syllables(word: &str) -> usize {
    let (mut count, mut inside, mut letters) = (0, false, false);
    for c in word.chars().flat_map(char::to_lowercase) {
        if u32::from(c) >= 0x3040 && c.is_alphabetic() {
            count += 1;
            inside = false;
        } else {
            let vowel = "aeiouyàáâãäåæèéêëìíîïòóôõöøœùúûüýÿąęıơưăαάεέηήιίϊΐοόυύϋΰωώاويىأإآة".contains(c)
                || (0x1EA0..=0x1EF9).contains(&u32::from(c));
            count += usize::from(vowel && !inside);
            inside = vowel;
        }
        letters |= c.is_alphanumeric();
    }
    count.max(letters.into())
}

/// A sound of thinking, or a word that was broken off, as the model writes them. "Um" is a word in German and Portuguese, and "er"
/// in German, so these count only where the language is known to be English.
fn hesitates(word: &str, english: bool) -> bool {
    let plain: String = word
        .chars()
        .filter(|c| c.is_alphabetic() || *c == '-')
        .flat_map(char::to_lowercase)
        .collect();
    const SOUNDS: [&str; 17] = [
        "uh",
        "uhh",
        "uhm",
        "umm",
        "erm",
        "ehm",
        "hm",
        "hmm",
        "mm",
        "euh",
        "heu",
        "äh",
        "ähm",
        "öh",
        "えー",
        "えっと",
        "呃",
    ];
    (english && ["um", "er"].contains(&plain.as_str()))
        || SOUNDS.contains(&plain.as_str())
        || (plain.len() > 1 && plain.ends_with('-') && !plain.ends_with("--"))
}

/// Lets every word end where it becomes quiet, and returns the words with which a phrase begins, and the end of the last one.
fn settle(words: &mut [Word], signal: &Signal) -> Vec<usize> {
    let level = |share| part(signal.level.iter().map(|&l| f64::from(l)).collect(), share);
    let (floor, loud) = (level(0.1), level(0.95));
    let quiet = (floor + (0.25 * (loud - floor)).max(3.)) as f32;
    let mut starts = vec![0];
    for i in 0..words.len() {
        let start = words[i].start;
        let next = words.get(i + 1).map(|w| w.start);
        let until = next.unwrap_or(f64::MAX).max(start);
        let range = signal.range(start, until);
        // The first quiet stretch that is long enough for the end of a word, and the longest of all.
        let (mut end, mut longest, mut run) = (None, 0, 0);
        for at in range.clone() {
            run = if signal.level[at] < quiet { run + 1 } else { 0 };
            longest = longest.max(run);
            if end.is_none() && run as f64 * HOP >= GAP {
                end = Some((at + 1 - run) as f64 * HOP);
            }
        }
        let most = until.min(start + LONGEST).min(signal.level.len() as f64 * HOP);
        words[i].end = end.unwrap_or(most).min(most).max(start + HOP);
        if next.is_none() || longest as f64 * HOP >= BREAK || until - start > LONGEST {
            starts.push(i + 1);
        }
    }
    starts
}

/// The phrases of a recording and how each was said. The words get better ends on the way.
pub fn phrases(words: &mut [Word], signal: &Signal, english: bool) -> Vec<Phrase> {
    let mut out: Vec<Phrase> = Vec::new();
    let starts = settle(words, signal);
    // Speech is what is clearly louder than the quiet of this recording.
    let quiet = part(signal.level.iter().map(|&l| f64::from(l)).collect(), 0.1);
    for (first, i) in starts.iter().copied().zip(starts.iter().copied().skip(1)) {
        let these = &words[first..i];
        // The time of a word can lie before that of the word before it, where the model looked back.
        let start = these.iter().fold(f64::MAX, |a, w| a.min(w.start));
        let end = these.iter().fold(start, |a, w| a.max(w.end));
        let range = signal.range(start - 0.05, end + 0.05);
        let level: Vec<f64> = signal.level[range.clone()].iter().map(|&l| l.into()).collect();
        let loud = part(level.clone(), 0.9);
        let spoken = |l: f64| l > loud - 25. && l > quiet + 3.;
        let speech: Vec<f64> = level.iter().copied().filter(|&l| spoken(l)).collect();
        let seconds = speech.len() as f64 * HOP;
        let voice = range.zip(&level).filter(|&(i, &l)| signal.pitch[i] > 0. && spoken(l));
        let (tones, bright): (Vec<f64>, Vec<f64>) = voice
            .map(|(i, _)| (12. * f64::from(signal.pitch[i]).log2(), f64::from(signal.bright[i])))
            .unzip();
        let voiced = tones.len() as f64 / speech.len().max(1) as f64;
        let count: usize = these.iter().map(|w| syllables(&w.text)).sum();
        let mut phrase = Phrase {
            start,
            end,
            words: first..i,
            level: part(speech, 0.5),
            lively: part(tones.clone(), 0.9) - part(tones.clone(), 0.1),
            bright: part(bright, 0.5),
            pitch: if tones.is_empty() {
                0.
            } else {
                (part(tones, 0.5) / 12.).exp2()
            },
            speed: count as f64 / seconds.max(0.2),
            voiced,
            paused: (end - start - seconds).max(0.),
            before: (start - out.last().map_or(0., |p| p.end)).max(0.),
            hesitations: these.iter().filter(|w| hesitates(&w.text, english)).count(),
            ..Phrase::default()
        };
        compare(&mut phrase, seconds, &out);
        out.push(phrase);
    }
    out
}

/// Fills in what depends on the phrases before.
fn compare(phrase: &mut Phrase, seconds: f64, before: &[Phrase]) {
    let mut heard = 0.;
    let recent: Vec<&Phrase> = (before.iter().rev())
        .take_while(|p| {
            heard += p.end - p.start - p.paused;
            heard < MEMORY
        })
        .collect();
    let heard: f64 = recent.iter().map(|p| p.end - p.start - p.paused).sum();
    let usual = |f: &dyn Fn(&Phrase) -> f64| part(recent.iter().map(|p| f(p)).filter(|&v| v != 0.).collect(), 0.5);
    let known = heard >= ENOUGH;
    let (level, pitch, speed) = (usual(&|p| p.level), usual(&|p| p.pitch), usual(&|p| p.speed));
    phrase.faster = 1.;
    if known {
        if phrase.level != 0. {
            phrase.louder = phrase.level - level;
        }
        if phrase.bright != 0. {
            phrase.brighter = phrase.bright - usual(&|p| p.bright);
        }
        if phrase.pitch > 0. && pitch > 0. {
            phrase.higher = 12. * (phrase.pitch / pitch).log2();
        }
        if speed > 0. {
            phrase.faster = phrase.speed / speed;
        }
    }
    let tones = || {
        let last = before.iter().rev().filter(|p| p.pitch > 0.).take(12);
        last.map(|p| 12. * p.pitch.log2()).collect::<Vec<_>>()
    };
    let several = tones().len() >= 6 && part(tones(), 0.9) - part(tones(), 0.1) >= VOICES;
    // Short phrases say too little.
    if seconds < 0.8 {
        return;
    }
    if phrase.voiced < 0.12 {
        phrase.manner.push("whispers");
    } else if several {
        // Only the values are given.
    } else if phrase.louder >= 6. {
        phrase.manner.push("louder");
    } else if phrase.louder <= -8. {
        phrase.manner.push("quietly");
    }
    if phrase.words.len() >= 8 && phrase.faster >= 1.6 {
        phrase.manner.push("faster");
    } else if phrase.words.len() >= 8 && phrase.faster <= 0.6 {
        phrase.manner.push("slower");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buzz like that of a voice, or noise like that of a whisper.
    fn sound(seconds: f64, hz: Option<f64>, size: f32) -> Vec<f32> {
        let mut seed = 7_u32;
        (0..(seconds * RATE as f64) as usize)
            .map(|i| {
                let t = i as f64 / RATE as f64;
                match hz {
                    Some(hz) => {
                        (1..8)
                            .map(|k| (std::f64::consts::TAU * hz * t * k as f64).sin() / k as f64)
                            .sum::<f64>() as f32
                            * size
                    }
                    None => {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        ((seed >> 16) as f32 / 32768. - 1.) * size
                    }
                }
            })
            .collect()
    }

    #[test]
    fn the_pitch_of_a_buzz_is_found() {
        for hz in [75., 110., 180., 240., 330.] {
            let mut s = Signal::default();
            s.add(&sound(0.5, Some(hz), 0.1));
            let found = &s.pitch[..20];
            assert!(
                found.iter().all(|&p| (f64::from(p) / hz - 1.).abs() < 0.01),
                "{hz}: {found:?}"
            );
        }
        let mut s = Signal::default();
        s.add(&sound(0.5, None, 0.1));
        assert!(s.pitch.iter().filter(|&&p| p > 0.).count() <= 1);
        s.add(&[0.; 3 * STEP + 5]);
        assert_eq!(s.pitch.len(), 28);
        assert_eq!(s.pitch[25..], [0.; 3]);
    }

    #[test]
    fn a_sine_of_full_size_has_no_decibels() {
        let mut s = Signal::default();
        let sine: Vec<f32> = (0..RATE).map(|i| (i as f32 * 0.2).sin()).collect();
        s.add(&sine);
        assert!(s.level.iter().all(|l| l.abs() < 0.2));
    }

    #[test]
    fn louder_whispered_and_faster_are_noticed() {
        let (mut signal, mut words, mut at) = (Signal::default(), Vec::new(), 0.);
        let mut say = |hz: Option<f64>, size: f32, seconds: f64| {
            signal.add(&sound(seconds, hz, size));
            signal.add(&sound(1., None, 1e-4));
            for i in 0..8 {
                let start = at + seconds * f64::from(i) / 8.;
                words.push(Word {
                    text: "banana".into(),
                    start,
                    end: start + seconds / 8.,
                });
            }
            at += seconds + 1.;
        };
        for _ in 0..4 {
            say(Some(120.), 0.02, 3.);
        }
        say(Some(170.), 0.06, 3.);
        say(None, 0.01, 3.);
        say(Some(120.), 0.02, 1.7);
        say(Some(120.), 0.02, 5.8);
        let p = phrases(&mut words, &signal, true);
        let manner: Vec<_> = p.iter().map(|p| p.manner.as_slice()).collect();
        let none: &[&str] = &[];
        let want: [&[&str]; 8] = [
            none,
            none,
            none,
            none,
            &["louder"],
            &["whispers"],
            &["faster"],
            &["slower"],
        ];
        assert_eq!(manner, want);
        assert!((p[4].louder - 9.5).abs() < 0.5 && (p[4].higher - 6.).abs() < 0.3);
        assert!((p[1].speed - 8.).abs() < 0.6 && (p[1].before - 1.).abs() < 0.1);
        // A buzz is as bright at any size.
        assert!(p[1].brighter.abs() < 0.1 && p[6].brighter.abs() < 0.1 && p[4].brighter > 1.);
        assert_eq!(p[2].words, 16..24);
        // Two people who take turns: the second is higher and louder every time, and that is no news.
        let (mut signal, mut words, mut at) = (Signal::default(), Vec::new(), 0.);
        for i in 0..14 {
            let (hz, size) = if i % 2 == 0 { (110., 0.02) } else { (210., 0.05) };
            signal.add(&sound(2., Some(hz), size));
            signal.add(&sound(1., None, 1e-4));
            words.extend((0..8).map(|k| Word {
                text: "banana".into(),
                start: at + f64::from(k) / 4.,
                end: at + f64::from(k + 1) / 4.,
            }));
            at += 3.;
        }
        let p = phrases(&mut words, &signal, true);
        assert_eq!(p.len(), 14);
        assert!(p[7..].iter().all(|p| p.manner.is_empty()) && p[9].higher > 5.);
        assert!(phrases(&mut [], &signal, true).is_empty());
    }

    #[test]
    fn a_phrase_holds_its_words_even_if_their_times_go_back() {
        let mut spoken = Signal::default();
        for _ in 0..2 {
            spoken.add(&sound(1., Some(120.), 0.02));
            spoken.add(&sound(4., None, 1e-4));
        }
        let mut silent = Signal::default();
        silent.add(&vec![0.; 40 * RATE]);
        for (signal, times) in [
            (&spoken, vec![1.5, 1.2, 0.3, 5.1, 5.6, 0.6, 5.2]),
            (&spoken, vec![5.5, 0.1]),
            (&silent, vec![30., 12., 11.9, 39.9, 0., 0., 20.]),
        ] {
            let word = |&start: &f64| Word {
                text: "banana".into(),
                start,
                end: start,
            };
            let mut words: Vec<Word> = times.iter().map(word).collect();
            let all = phrases(&mut words, signal, true);
            assert_eq!(all.iter().map(|p| p.words.len()).sum::<usize>(), times.len());
            for p in all {
                let inside = |w: &Word| p.start <= w.start && w.start < w.end && w.end <= p.end;
                assert!(words[p.words.clone()].iter().all(inside), "{times:?}: {p:?}");
                assert!(p.before >= 0. && p.paused >= 0. && p.paused <= p.end - p.start, "{p:?}");
                let numbers = [p.level, p.pitch, p.speed, p.lively, p.voiced, p.louder, p.faster];
                assert!(numbers.iter().all(|n| n.is_finite()), "{p:?}");
            }
        }
    }

    #[test]
    fn syllables_and_hesitations() {
        let counts = [
            ("banana", 3),
            ("straight", 1),
            ("Straße,", 2),
            ("東京", 2),
            ("3", 1),
            ("...", 0),
            ("hmm", 1),
        ];
        for (word, count) in counts {
            assert_eq!(syllables(word), count, "{word}");
        }
        for (word, english, other) in [
            ("Um,", true, false),
            ("euh", true, true),
            ("wa-", true, true),
            ("umbrella", false, false),
            ("-", false, false),
        ] {
            assert_eq!(
                (hesitates(word, true), hesitates(word, false)),
                (english, other),
                "{word}"
            );
        }
    }
}

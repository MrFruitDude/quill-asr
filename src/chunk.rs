//! Audio over 35 s is cut at a quiet place in the last 5 s of every 35 s.
use crate::audio::RATE;

pub const LONGEST: usize = 35 * RATE;
const SEARCH: usize = 5 * RATE;
const WINDOW: usize = RATE / 10;

/// Where to cut `samples`, which are the next [`LONGEST`] samples of a longer recording: at the start of the quietest
/// 100 ms. Like the reference, this never looks at the very last window.
pub fn cut(samples: &[f32]) -> usize {
    let start = samples.len() - SEARCH;
    let (mut quietest, mut best) = (f64::INFINITY, start);
    let mut at = start;
    while at + WINDOW < samples.len() {
        let energy: f64 = samples[at..at + WINDOW]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        if energy < quietest {
            (quietest, best) = (energy, at);
        }
        at += WINDOW;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_at_the_first_quietest_window() {
        let mut x = vec![0.5; LONGEST];
        x[LONGEST - SEARCH + 3 * WINDOW..][..WINDOW].fill(0.1);
        x[LONGEST - SEARCH + 7 * WINDOW..][..WINDOW].fill(0.1);
        assert_eq!(cut(&x), LONGEST - SEARCH + 3 * WINDOW);
        x[LONGEST - WINDOW..].fill(0.);
        assert_eq!(cut(&x), LONGEST - SEARCH + 3 * WINDOW);
    }
}

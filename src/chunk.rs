//! Audio over 35 s is cut at a quiet place in the last 5 s of every 35 s.
use crate::audio::RATE;

pub const LONGEST: usize = 35 * RATE;
/// Never cut before this.
pub const EARLIEST: usize = 30 * RATE;
const WINDOW: usize = RATE / 10;

/// Where to cut the next [`LONGEST`] samples of a longer recording.
pub fn cut(samples: &[f32]) -> usize {
    EARLIEST + quietest(&samples[EARLIEST..LONGEST])
}

/// The start of the quietest 100 ms, the first one if there are several. Like the reference, this never looks at the very last
/// window.
pub fn quietest(samples: &[f32]) -> usize {
    let (mut quietest, mut best) = (f64::INFINITY, 0);
    for at in (0..samples.len().saturating_sub(WINDOW)).step_by(WINDOW) {
        let squares = samples[at..at + WINDOW].iter().map(|&x| f64::from(x) * f64::from(x));
        let energy: f64 = squares.sum();
        if energy < quietest {
            (quietest, best) = (energy, at);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_at_the_first_quietest_window() {
        let mut x = vec![0.5; LONGEST];
        x[EARLIEST + 3 * WINDOW..][..WINDOW].fill(0.1);
        x[EARLIEST + 7 * WINDOW..][..WINDOW].fill(0.1);
        assert_eq!(cut(&x), EARLIEST + 3 * WINDOW);
        x[LONGEST - WINDOW..].fill(0.);
        assert_eq!(cut(&x), EARLIEST + 3 * WINDOW);
    }
}

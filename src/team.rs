//! Threads that stay. The small model has about a hundred steps in a tenth of a second where all threads wait for each other, and new
//! threads for every step would take longer than the work.
use std::any::Any;
use std::cell::UnsafeCell;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};

/// A thread that waits looks this often before it goes to sleep: well under a tenth of a millisecond.
const LOOKS: usize = 1500;

type Work = *const (dyn Fn(usize) + Sync);

pub struct Team {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

struct Shared {
    /// What to do in this turn. Written only while no other thread is at work.
    work: UnsafeCell<Option<Work>>,
    /// Goes up when there is work.
    turn: AtomicUsize,
    /// Threads that are not done with it.
    busy: AtomicUsize,
    /// Who waits for them.
    leader: Mutex<Option<Thread>>,
    failure: Mutex<Option<Box<dyn Any + Send>>>,
    end: AtomicBool,
}

// SAFETY: `work` is written by the leader before `turn` goes up and read by the others after they saw that, and the leader waits until
// `busy` is zero before it writes again. What it points to is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above.
unsafe impl Send for Shared {}

fn wait(until: impl Fn() -> bool) {
    let mut looks = 0;
    while !until() {
        if looks < LOOKS {
            looks += 1;
            std::hint::spin_loop();
        } else {
            std::thread::park();
        }
    }
}

impl Team {
    /// `count` threads, the calling one included.
    pub fn new(count: usize) -> Team {
        let shared = Arc::new(Shared {
            work: UnsafeCell::new(None),
            turn: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            leader: Mutex::new(None),
            failure: Mutex::new(None),
            end: AtomicBool::new(false),
        });
        let start = |i: usize| {
            let shared = shared.clone();
            std::thread::spawn(move || shared.serve(i))
        };
        Team {
            threads: (1..count.max(1)).map(start).collect(),
            shared,
        }
    }

    pub fn len(&self) -> usize {
        self.threads.len() + 1
    }

    /// Calls `work` with 0 on this thread and with 1, 2 and so on on the others, and returns when all are done.
    pub fn run(&mut self, work: &(dyn Fn(usize) + Sync)) {
        if self.threads.is_empty() {
            return work(0);
        }
        let shared = &*self.shared;
        *shared.leader.lock().expect("never held in a panic") = Some(std::thread::current());
        // SAFETY: no other thread is at work, because the last turn ended when all were done. The pointer outlives its use: this
        // function does not return, not even by a panic, before `busy` is zero again.
        unsafe {
            let work = std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Work>(work);
            *shared.work.get() = Some(work);
        }
        shared.busy.store(self.threads.len(), Ordering::Relaxed);
        shared.turn.fetch_add(1, Ordering::Release);
        self.threads.iter().for_each(|t| t.thread().unpark());
        let own = catch_unwind(AssertUnwindSafe(|| work(0)));
        wait(|| shared.busy.load(Ordering::Acquire) == 0);
        let other = shared.failure.lock().expect("never held in a panic").take();
        if let Some(failure) = own.err().or(other) {
            resume_unwind(failure);
        }
    }

    /// Thread `i` does part `i`.
    pub fn each<T: Send>(&mut self, parts: Vec<T>, work: impl Fn(usize, T) + Sync) {
        assert!(parts.len() <= self.len(), "more parts than threads");
        let parts: Vec<Mutex<Option<T>>> = parts.into_iter().map(|p| Mutex::new(Some(p))).collect();
        self.run(&|i| {
            let part = parts.get(i).and_then(|p| p.lock().expect("used once").take());
            if let Some(part) = part {
                work(i, part);
            }
        });
    }

    /// `frames` in as many even parts as there are threads.
    pub fn ranges(&self, frames: usize) -> Vec<Range<usize>> {
        let count = self.len().min(frames).max(1);
        (0..count)
            .map(|i| i * frames / count..(i + 1) * frames / count)
            .collect()
    }
}

impl Shared {
    fn serve(&self, i: usize) {
        let mut seen = 0;
        loop {
            wait(|| self.turn.load(Ordering::Acquire) != seen);
            seen = seen.wrapping_add(1);
            if self.end.load(Ordering::Relaxed) {
                return;
            }
            // SAFETY: the leader wrote it before `turn` went up, and waits for this thread before it writes again or lets go of it.
            let work = unsafe { (*self.work.get()).map(|work| &*work) };
            if let Some(work) = work
                && let Err(failure) = catch_unwind(AssertUnwindSafe(|| work(i)))
            {
                *self.failure.lock().expect("never held in a panic") = Some(failure);
            }
            // After the last of them the leader may already go on, so its handle is fetched before.
            let leader = self.leader.lock().expect("never held in a panic").clone();
            if self.busy.fetch_sub(1, Ordering::AcqRel) == 1
                && let Some(leader) = leader
            {
                leader.unpark();
            }
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.end.store(true, Ordering::Relaxed);
        self.shared.turn.fetch_add(1, Ordering::Release);
        for thread in self.threads.drain(..) {
            thread.thread().unpark();
            // It only fails if the thread panicked outside of any work, and then there is nothing left to do.
            let _ = thread.join();
        }
    }
}

/// `data` in pieces, one for every range, with `width` values for each frame.
pub fn split<'a, T>(ranges: &[Range<usize>], width: usize, data: &'a mut [T]) -> Vec<&'a mut [T]> {
    let mut rest = data;
    let part = |r: &Range<usize>| rest.split_off_mut(..r.len() * width).expect("too small");
    ranges.iter().map(part).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everybody_does_every_part_once() {
        for count in [1, 2, 5] {
            let mut team = Team::new(count);
            let mut data = vec![0usize; 3 * 7];
            for round in 1..2000 {
                let ranges = team.ranges(7);
                let parts: Vec<_> = ranges.iter().cloned().zip(split(&ranges, 3, &mut data)).collect();
                team.each(parts, |_, (range, part)| {
                    for (x, frame) in part.as_chunks_mut::<3>().0.iter_mut().zip(range) {
                        x.iter_mut().for_each(|x| *x += frame);
                    }
                });
                if round % 500 == 0 {
                    // Long enough for the others to fall asleep.
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
            assert!(data.iter().enumerate().all(|(i, &x)| x == i / 3 * 1999));
        }
    }

    #[test]
    fn a_failure_reaches_the_caller_and_the_team_goes_on() {
        let mut team = Team::new(3);
        for bad in 0..3 {
            let run = catch_unwind(AssertUnwindSafe(|| team.run(&|i| assert!(i != bad, "part {i}"))));
            assert!(run.is_err());
            let sum = AtomicUsize::new(0);
            team.run(&|i| {
                sum.fetch_add(i, Ordering::Relaxed);
            });
            assert_eq!(sum.into_inner(), 3);
        }
    }
}

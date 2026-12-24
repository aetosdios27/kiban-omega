//! Writing no faster than the disk.
//!
//! When the disk cannot keep up, encoded epochs pile up in memory. There is a limit to
//! that, and whoever runs into it stops until the disk has caught up, which takes a
//! large part of a second. So long before, writes get a price: the time the disk needs
//! for them. Every writer then waits some microseconds now and then, and nobody waits
//! long. It also keeps the time until a write is durable short.

use crate::engine::Shared;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::thread;
use std::time::{Duration, Instant};

/// Writers aim for this much time between encoding and writing an epoch, if the disk is
/// the limit.
const GOAL: f64 = 0.1;
/// A queue this short says nothing about the speed of the disk, and is never a problem.
const FEW: usize = 8 << 20;
/// Longest one write waits for pacing while the session's backlog stays small.
const SLICE: u64 = 2_500;
/// Above this much unpaid pacing debt, wait it down instead of deferring more.
const MAX_DEBT: u64 = 500_000;

/// Separate cache line for the contended pacing clock.
#[repr(align(128))]
struct Due(AtomicU64);

pub(crate) struct Pace {
    base: Instant,
    /// What one first touch costs, in 1/1024 ns. 0 while the disk keeps up.
    price: AtomicU64,
    /// What the disk takes, in bytes per second.
    rate: AtomicU64,
    /// Bytes of log per first touch.
    each: AtomicU64,
    window: Mutex<Window>,
    /// Everything sold so far is paid for at this time, in ns since `base`.
    due: Due,
}
/// A measurement of the disk.
struct Window {
    since: Instant,
    bytes: usize,
    /// There was work left when it began.
    busy: bool,
}

impl Default for Pace {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            base: now,
            price: AtomicU64::new(0),
            rate: AtomicU64::new(1 << 30),
            each: AtomicU64::new(32),
            window: Mutex::new(Window { since: now, bytes: 0, busy: false }),
            due: Due(AtomicU64::new(0)),
        }
    }
}

impl Pace {
    #[inline(always)]
    pub fn limited(&self) -> bool {
        self.price.load(Relaxed) > 0
    }

    /// The log writer has drained its queue and is waiting for the committer.
    /// Never count idle gaps toward disk bandwidth, and immediately unthrottle writers.
    pub fn idle(&self) {
        let mut w = self.window.lock().unwrap();
        w.busy = false;
        w.bytes = 0;
        w.since = Instant::now();
        self.price.store(0, Relaxed);
    }

    /// The log writer has written `bytes`; `queued` more are waiting.
    pub fn wrote(&self, bytes: usize, queued: usize, cap: usize) {
        let mut w = self.window.lock().unwrap();
        w.bytes += bytes;
        let busy = queued > FEW;
        if !busy {
            w.busy = false;
            if queued == 0 {
                self.price.store(0, Relaxed);
            }
        }
        let t = w.since.elapsed().as_secs_f64();
        if t < 0.02 {
            return;
        }
        let (now, old) = (w.bytes as f64 / t, self.rate.load(Relaxed) as f64);
        // An idle disk may be faster than it looks, but not slower.
        let rate = if w.busy && busy { old + (now - old) * (t * 10.0).min(1.0) } else { old.max(now) };
        self.rate.store(rate.max(1e6) as u64, Relaxed);
        *w = Window { since: Instant::now(), bytes: 0, busy };
        // Much of the queue may be an epoch that has just arrived, so no reason to ask for
        // more.
        self.price.fetch_min(self.price_for(queued, cap), Relaxed);
    }

    /// The committer has queued a record of `bytes` for `entries` first touches, behind
    /// `before` bytes.
    pub fn queued(&self, bytes: usize, entries: usize, before: usize, cap: usize) {
        if entries >= 1024 {
            self.each.store((bytes / entries).max(1) as u64, Relaxed);
        }
        self.price.store(self.price_for(before, cap), Relaxed);
    }
    fn price_for(&self, queued: usize, cap: usize) -> u64 {
        let rate = self.rate.load(Relaxed) as f64;
        let goal = (rate * GOAL).max(FEW as f64).min(cap as f64 / 2.0);
        let full = queued as f64 / goal;
        if full < 0.5 {
            return 0;
        }
        let sell = rate * (2.0 - full).clamp(0.25, 1.5);
        (self.each.load(Relaxed) as f64 / sell * 1e9 * 1024.0) as u64 + 1
    }

    /// Pay for `n` first touches, spreading the wait across writes in `SLICE` portions
    /// while debt stays below `MAX_DEBT`. Call while not announced.
    #[cold]
    pub fn pay(&self, n: usize, until: &mut u64, s: &Shared) {
        let price = self.price.load(Relaxed);
        if price == 0 {
            *until = 0;
            return;
        }
        let now = || self.base.elapsed().as_nanos() as u64;
        let t = now();
        if n > 0 {
            let cost = (n as u64).saturating_mul(price) >> 10;
            let mut due = self.due.0.load(Relaxed);
            let mine = loop {
                let next = due.max(t) + cost;
                match self.due.0.compare_exchange_weak(due, next, Relaxed, Relaxed) {
                    Ok(_) => break next,
                    Err(d) => due = d,
                }
            };
            *until = (*until).max(mine);
        }
        let target = (*until).min(t + SLICE);
        while self.limited() && !s.failed() {
            let cur = now();
            let left = (*until).saturating_sub(cur);
            if left == 0 {
                *until = 0;
                return;
            }
            if left <= MAX_DEBT && cur >= target {
                return;
            }
            // Only help encode when debt is already large, so we do not overshoot.
            if left > MAX_DEBT && s.help_gather(false) {
                continue;
            }
            let wait = if left > MAX_DEBT { left - MAX_DEBT } else { target.saturating_sub(cur) };
            // Spin for short waits: yielding can stall for tens of microseconds under
            // load, and sleeping takes some 50 microseconds more than asked for.
            match wait {
                0..5_000 => {
                    for _ in 0..8 {
                        std::hint::spin_loop();
                    }
                }
                5_000..60_000 => thread::yield_now(),
                _ => thread::sleep(Duration::from_nanos((wait - 50_000).min(1_000_000))),
            }
        }
        *until = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draining_releases_writers_and_idle_time_does_not_lower_rate() {
        let pace = Pace::default();
        let cap = 256 << 20;
        let backlog = cap / 2;
        let rate = pace.rate.load(Relaxed);
        pace.queued(1 << 20, 16384, backlog, cap);
        assert!(pace.limited());
        pace.wrote(4096, 0, cap);
        assert!(!pace.limited());

        pace.queued(1 << 20, 16384, backlog, cap);
        assert!(pace.limited());
        pace.window.lock().unwrap().busy = true;
        pace.idle();
        assert!(!pace.limited());
        // Simulate a long wait for the next epoch without sleeping.
        pace.window.lock().unwrap().since -= Duration::from_secs(1);
        pace.wrote(4096, backlog, cap);
        assert_eq!(pace.rate.load(Relaxed), rate);
    }
}

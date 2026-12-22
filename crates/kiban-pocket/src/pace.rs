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

pub(crate) struct Pace {
    base: Instant,
    /// What one first touch costs, in 1/1024 ns. 0 while the disk keeps up.
    price: AtomicU64,
    /// Everything sold so far is paid for at this time, in ns since `base`.
    due: AtomicU64,
    /// What the disk takes, in bytes per second.
    rate: AtomicU64,
    /// Bytes of log per first touch.
    each: AtomicU64,
    window: Mutex<Window>,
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
            due: AtomicU64::new(0),
            rate: AtomicU64::new(1 << 30),
            each: AtomicU64::new(32),
            window: Mutex::new(Window { since: now, bytes: 0, busy: false }),
        }
    }
}

impl Pace {
    #[inline(always)]
    pub fn limited(&self) -> bool {
        self.price.load(Relaxed) > 0
    }

    /// The log writer has written `bytes`; `queued` more are waiting.
    pub fn wrote(&self, bytes: usize, queued: usize, cap: usize) {
        let mut w = self.window.lock().unwrap();
        w.bytes += bytes;
        let t = w.since.elapsed().as_secs_f64();
        if t < 0.02 {
            return;
        }
        let (now, old) = (w.bytes as f64 / t, self.rate.load(Relaxed) as f64);
        let busy = queued > FEW;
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

    /// Pay for `n` first touches. Call while not announced.
    #[cold]
    pub fn pay(&self, n: usize, s: &Shared) {
        let now = || self.base.elapsed().as_nanos() as u64;
        let cost = (n as u64).saturating_mul(self.price.load(Relaxed)) >> 10;
        let mut due = self.due.load(Relaxed);
        let mine = loop {
            let next = due.max(now()) + cost;
            match self.due.compare_exchange_weak(due, next, Relaxed, Relaxed) {
                Ok(_) => break next,
                Err(d) => due = d,
            }
        };
        while self.limited() && !s.failed() {
            let left = mine.saturating_sub(now());
            if left == 0 {
                return;
            }
            if s.help_gather() {
                continue;
            }
            // Sleeping takes some 50 microseconds more than asked for.
            match left {
                0..60_000 => thread::yield_now(),
                _ => thread::sleep(Duration::from_nanos((left - 50_000).min(1_000_000))),
            }
        }
    }
}

//! Out-of-line memory: immutable blocks for values and keys that do not fit a slot.
//!
//! A locator is `[offset/16: 36][len: 28]`. For a key that fits the slot the block is
//! just the value. For a longer key it is a record, `[key len: u32][key][value]`, so
//! a slot's word is always enough to confirm its key.
//!
//! Blocks come in size classes 16, 32, 48, 64, 96, 128, 192, ... A block is reused
//! only within its class, so the arena's footprint is bounded by the sum of the
//! per-class peaks.

use crate::region::Region;
use std::collections::VecDeque;
use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const LEN_BITS: u32 = 28;
const MIN_CHUNK: u64 = 64 << 10;
const MAX_CHUNK: u64 = 1 << 20;
const CLASSES: usize = 50;
/// Longest block, and so the longest value (or key + value + 4).
pub const MAX_BLOCK: usize = (1 << LEN_BITS) - 1;

#[inline(always)]
pub fn len_of(loc: u64) -> usize {
    loc as usize & MAX_BLOCK
}
#[inline(always)]
fn class(len: usize) -> usize {
    let units = len.max(1).div_ceil(16);
    if units == 1 {
        return 0;
    }
    let p = (units - 1).ilog2() as usize;
    2 * p + 1 - (p > 0 && units <= 3 << (p - 1)) as usize
}
#[inline(always)]
const fn block(class: usize) -> u64 {
    match class {
        0 => 16,
        c if c % 2 == 1 => 32 << (c / 2),
        c => 24 << (c / 2),
    }
}
const BLOCK: [u64; CLASSES] = {
    let mut a = [0; CLASSES];
    let mut i = 0;
    while i < CLASSES {
        a[i] = block(i);
        i += 1;
    }
    a
};
/// Memory taken by the block behind `loc`.
#[inline(always)]
pub fn footprint(loc: u64) -> i64 {
    BLOCK[class(len_of(loc))] as i64
}
/// Blocks a session frees when it needs one: all at once could take milliseconds.
const SOME: usize = 512;

/// Blocks of class `c` a session may hoard before it shares them.
const HOARD: [usize; CLASSES] = {
    let mut a = [0; CLASSES];
    let mut i = 0;
    while i < CLASSES {
        let n = (1 << 20) / BLOCK[i] as usize;
        a[i] = if n < 4 { 4 } else if n > 1024 { 1024 } else { n };
        i += 1;
    }
    a
};

pub struct Arena {
    mem: Region,
    next: AtomicU64,
    /// Free blocks any session may take, with their number for a cheap look.
    pool: [(AtomicUsize, Mutex<Vec<u64>>); CLASSES],
    /// Blocks still waiting out readers when their session ended.
    orphans: Mutex<VecDeque<(u64, u64)>>,
}

impl Arena {
    pub fn new(bytes: usize, huge: bool) -> io::Result<Self> {
        assert!(bytes as u64 <= 1 << 40, "arena_bytes above 1 TiB");
        Ok(Self {
            mem: Region::new(bytes, huge)?,
            next: AtomicU64::new(0),
            pool: [const { (AtomicUsize::new(0), Mutex::new(Vec::new())) }; CLASSES],
            orphans: Default::default(),
        })
    }
    // `try_update` is the new name, but it is newer than our `rust-version`.
    #[allow(deprecated)]
    fn grab(&self, bytes: u64) -> Option<u64> {
        let fits = |n: u64| (n + bytes <= self.mem.len() as u64).then_some(n + bytes);
        self.next.fetch_update(Relaxed, Relaxed, fits).ok()
    }
    #[inline(always)]
    pub fn at(&self, loc: u64) -> *mut u8 {
        // SAFETY: locators only come from `Heap::alloc`.
        unsafe { self.mem.ptr().add((loc >> LEN_BITS << 4) as usize) }
    }
    /// The block's bytes.
    ///
    /// # Safety
    /// The caller must be announced in an epoch that keeps `loc` from being reused.
    #[inline(always)]
    pub unsafe fn bytes(&self, loc: u64) -> &[u8] {
        std::slice::from_raw_parts(self.at(loc), len_of(loc))
    }
    /// Key and value of a long-key record.
    ///
    /// # Safety
    /// As [`bytes`](Self::bytes), and `loc` must be such a record.
    #[inline(always)]
    pub unsafe fn record(&self, loc: u64) -> (&[u8], &[u8]) {
        let k = self.at(loc).cast::<u32>().read() as usize;
        std::slice::from_raw_parts(self.at(loc).add(4), len_of(loc) - 4).split_at(k)
    }
    /// Bytes ever taken from the mapping: the high-water mark of the footprint.
    pub fn used(&self) -> u64 {
        self.next.load(Relaxed)
    }
    fn share(&self, c: usize, offs: impl IntoIterator<Item = u64>) {
        let (n, pool) = &self.pool[c];
        let mut p = pool.lock().unwrap();
        p.extend(offs);
        n.store(p.len(), Relaxed);
    }
    /// Free the orphans whose readers are gone.
    pub fn reap_orphans(&self, gathered: u64) {
        let mut q = self.orphans.lock().unwrap();
        // Several sessions feed this queue, so it is not sorted: look at all of it.
        for _ in 0..q.len() {
            let (e, loc) = q.pop_front().unwrap();
            if e < gathered {
                self.share(class(len_of(loc)), [loc >> LEN_BITS]);
            } else {
                q.push_back((e, loc));
            }
        }
    }
}

/// One session's allocator: per-class free lists plus blocks waiting out readers.
pub struct Heap {
    free: [Vec<u64>; CLASSES],
    /// `(next, end, last chunk size)` of the chunk being carved up.
    bump: [(u64, u64, u64); CLASSES],
    retired: VecDeque<(u64, u64)>,
    /// Bytes in `retired`.
    pub waiting: u64,
}
impl Default for Heap {
    fn default() -> Self {
        Self {
            free: [const { Vec::new() }; CLASSES],
            bump: [(0, 0, 0); CLASSES],
            retired: VecDeque::new(),
            waiting: 0,
        }
    }
}

impl Heap {
    /// `gathered` = newest epoch whose readers are gone and whose bytes are logged.
    #[inline]
    pub fn alloc(&mut self, a: &Arena, len: usize, gathered: u64) -> Option<u64> {
        debug_assert!(len <= MAX_BLOCK);
        let c = class(len);
        if let Some(&(e, loc)) = self.retired.front()
            && e < gathered
            && class(len_of(loc)) == c
        {
            self.retired.pop_front();
            self.waiting -= BLOCK[c];
            return Some((loc >> LEN_BITS) << LEN_BITS | len as u64);
        }
        let off = match self.free[c].pop() {
            Some(o) => o,
            None => self.refill(a, c, gathered)?,
        };
        Some(off << LEN_BITS | len as u64)
    }
    #[cold]
    fn refill(&mut self, a: &Arena, c: usize, gathered: u64) -> Option<u64> {
        self.reap(a, gathered, SOME);
        if let Some(o) = self.free[c].pop() {
            return Some(o);
        }
        let (n, pool) = &a.pool[c];
        if n.load(Relaxed) > 0 {
            let mut p = pool.lock().unwrap();
            let keep = p.len().saturating_sub(HOARD[c] / 2);
            self.free[c].extend(p.drain(keep..));
            n.store(p.len(), Relaxed);
            if let Some(o) = self.free[c].pop() {
                return Some(o);
            }
        }
        let (at, end, step) = &mut self.bump[c];
        if *at + BLOCK[c] > *end {
            *step = (*step * 2).clamp(MIN_CHUNK, MAX_CHUNK).max(BLOCK[c]).next_multiple_of(64);
            let Some(got) = a.grab(*step) else {
                // Arena is at its limit: drain every eligible retired block before failing.
                self.reap(a, gathered, usize::MAX);
                if let Some(o) = self.free[c].pop() {
                    return Some(o);
                }
                let (n, pool) = &a.pool[c];
                if n.load(Relaxed) > 0 {
                    let mut p = pool.lock().unwrap();
                    let keep = p.len().saturating_sub(HOARD[c] / 2);
                    self.free[c].extend(p.drain(keep..));
                    n.store(p.len(), Relaxed);
                    return self.free[c].pop();
                }
                return None;
            };
            *at = got;
            *end = *at + *step;
        }
        *at += BLOCK[c];
        Some((*at - BLOCK[c]) >> 4)
    }
    /// Free every retired block whose readers are gone: retired in `r`, a reader in
    /// `r + 1` may still hold it, so `r + 1` must be gathered. At most `max` at a time.
    pub fn reap(&mut self, a: &Arena, gathered: u64, max: usize) -> usize {
        let mut done = 0;
        while done < max {
            let Some(&(_, loc)) = self.retired.front().filter(|r| r.0 < gathered) else { break };
            self.retired.pop_front();
            let c = class(len_of(loc));
            self.waiting -= BLOCK[c];
            self.release_class(a, c, loc >> LEN_BITS);
            done += 1;
        }
        done
    }
    #[inline(always)]
    fn release_class(&mut self, a: &Arena, c: usize, off: u64) {
        self.free[c].push(off);
        // A session that frees more than it allocates must not starve the others.
        if self.free[c].len() > HOARD[c] {
            let keep = HOARD[c] / 2;
            a.share(c, self.free[c].drain(keep..));
        }
    }
    /// Give back a block no other thread can reach.
    #[inline]
    pub fn release(&mut self, a: &Arena, loc: u64) {
        self.release_class(a, class(len_of(loc)), loc >> LEN_BITS);
    }
    #[inline]
    pub fn retire(&mut self, epoch: u64, loc: u64) {
        self.waiting += BLOCK[class(len_of(loc))];
        self.retired.push_back((epoch, loc));
    }
    /// The session is over: hand everything to the others.
    pub fn close(&mut self, a: &Arena) {
        for (c, f) in self.free.iter_mut().enumerate().filter(|(_, f)| !f.is_empty()) {
            a.share(c, f.drain(..));
        }
        if !self.retired.is_empty() {
            a.orphans.lock().unwrap().extend(self.retired.drain(..));
            self.waiting = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classes_are_tight_and_ordered() {
        for len in (0..70_000).chain([MAX_BLOCK - 1, MAX_BLOCK]) {
            let c = class(len);
            assert!(c < CLASSES && block(c) >= len as u64, "{len}");
            assert!(c == 0 || block(c - 1) < len as u64, "{len} fits a smaller class");
        }
        assert!((0..CLASSES).all(|c| block(c).is_multiple_of(16)));
        assert_eq!([64, 4096].map(|l| block(class(l))), [64, 4096]);
    }
}

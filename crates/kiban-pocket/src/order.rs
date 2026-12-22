//! The keys in order, for range scans.
//!
//! The table has no order, and a tree beside it would cost every insert more than the
//! table does. But most writes change a key that exists, and for those the order stays
//! as it is. So only a session that adds a key notes it down, in a log of its own. The
//! logs are sorted into *runs* when somebody scans, or when they get long, and a thread
//! merges runs so that there are never many. All this begins with the first scan, which
//! has to read the whole table; an engine nobody scans pays nothing.
//!
//! The runs hold a superset of the keys: whoever scans looks each key up. For that a key
//! is noted *before* it becomes visible, and removed keys stay until a merge drops them.
//! A merge may do so if it does not find the key and everybody has left the epoch in
//! which it was noted. If it is added again later, it is noted again.

use crate::engine::{Shared, pause, spawn};
use crate::format::{Item, KeyRef};
use crate::pocket::{K_LONG, K_WORD};
use crate::session::{Batch, Found, Session};
use std::cmp::Ordering as Cmp;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Thread};
use std::time::Duration;

/// Keys in the logs from which on the thread sorts them, without waiting for a scan.
const MANY: usize = 8192;
/// Runs up to this long are merged by those who scan, longer ones by the thread.
const SMALL: usize = 4096;

/// A key: its first 8 bytes as a number that sorts like them, its length, and where the
/// rest is, in units of 8 bytes.
#[derive(Clone, Copy)]
struct Head {
    first: u64,
    len: u32,
    at: u32,
}

#[derive(Default)]
pub(crate) struct Keys {
    heads: Vec<Head>,
    rest: Vec<u8>,
}

fn first_of(k: &[u8]) -> u64 {
    let mut b = [0; 8];
    let n = k.len().min(8);
    b[..n].copy_from_slice(&k[..n]);
    u64::from_be_bytes(b)
}
fn rest_of<'a>(rest: &'a [u8], h: &Head) -> &'a [u8] {
    if h.len <= 8 { &[] } else { &rest[h.at as usize * 8..][..h.len as usize - 8] }
}
/// Compare `(first, len, rest)`.
#[inline(always)]
fn order(a: (u64, u32), ra: impl Fn() -> *const [u8], b: (u64, u32), rb: impl Fn() -> *const [u8]) -> Cmp {
    a.0.cmp(&b.0).then_with(|| {
        if a.1 <= 8 || b.1 <= 8 {
            // The same bytes after padding with zeros: then the shorter is a prefix.
            a.1.cmp(&b.1)
        } else {
            // SAFETY: made from references that live as long as the caller's.
            unsafe { (*ra()).cmp(&*rb()) }
        }
    })
}

impl Keys {
    fn push(&mut self, first: u64, len: usize, rest: &[u8]) {
        let at = (self.rest.len() / 8) as u32;
        self.heads.push(Head { first, len: len as u32, at });
        self.rest.extend_from_slice(rest);
        self.rest.resize(self.rest.len().next_multiple_of(8), 0);
    }
    /// Add a key as the table knows it: `word` if it has up to 8 bytes, else `long`.
    /// Returns how many there are now.
    pub fn note(&mut self, kk: u64, word: u64, long: &[u8]) -> usize {
        match kk {
            K_LONG => self.push(first_of(long), long.len(), &long[8..]),
            K_WORD => self.push(word.swap_bytes(), 8, &[]),
            _ => self.push((word & (u64::MAX >> 8)).swap_bytes(), (word >> 56) as usize, &[]),
        }
        self.heads.len()
    }
    fn write(&self, h: &Head, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&h.first.to_be_bytes()[..(h.len as usize).min(8)]);
        out.extend_from_slice(rest_of(&self.rest, h));
    }
    fn cmp(&self, a: &Head, other: &Self, b: &Head) -> Cmp {
        order((a.first, a.len), || rest_of(&self.rest, a), (b.first, b.len), || rest_of(&other.rest, b))
    }
    /// Where keys from `k` on begin.
    fn seek(&self, k: &[u8]) -> usize {
        let (first, len) = (first_of(k), k.len() as u32);
        let rest = k.get(8..).unwrap_or(&[]);
        self.heads.partition_point(|h| order((h.first, h.len), || rest_of(&self.rest, h), (first, len), || rest) == Cmp::Less)
    }
    fn append(&mut self, o: Self) {
        if self.heads.is_empty() {
            *self = o;
            return;
        }
        let by = (self.rest.len() / 8) as u32;
        self.heads.extend(o.heads.iter().map(|h| Head { at: h.at + by, ..*h }));
        self.rest.extend_from_slice(&o.rest);
    }
    fn sort(&mut self) {
        let rest = &self.rest;
        let cmp = |a: &Head, b: &Head| {
            order((a.first, a.len), || rest_of(rest, a), (b.first, b.len), || rest_of(rest, b))
        };
        let n = self.heads.len();
        let cores = thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 8);
        if n < 1 << 17 || cores == 1 {
            self.heads.sort_unstable_by(cmp);
        } else {
            thread::scope(|s| {
                for c in self.heads.chunks_mut(n.div_ceil(cores)) {
                    s.spawn(move || c.sort_unstable_by(cmp));
                }
            });
            // Finds the sorted stretches and merges them.
            self.heads.sort_by(cmp);
        }
        self.heads.dedup_by(|a, b| cmp(a, b) == Cmp::Equal);
    }
    /// `a` and `b` in one, each key once.
    fn merge(a: &Self, b: &Self) -> Self {
        let mut out = Self {
            heads: Vec::with_capacity(a.heads.len() + b.heads.len()),
            rest: Vec::with_capacity(a.rest.len() + b.rest.len()),
        };
        let (mut i, mut j) = (0, 0);
        while i < a.heads.len() || j < b.heads.len() {
            let c = match (a.heads.get(i), b.heads.get(j)) {
                (Some(x), Some(y)) => a.cmp(x, b, y),
                (Some(_), None) => Cmp::Less,
                _ => Cmp::Greater,
            };
            let (from, h) = if c == Cmp::Greater { (b, &b.heads[j]) } else { (a, &a.heads[i]) };
            out.push(h.first, h.len as usize, rest_of(&from.rest, h));
            i += (c != Cmp::Greater) as usize;
            j += (c != Cmp::Less) as usize;
        }
        out
    }
}

struct Run {
    keys: Keys,
    /// Everybody who noted one of these keys did so in this epoch or before.
    epoch: u64,
}
impl Run {
    fn len(&self) -> usize {
        self.keys.heads.len()
    }
}
/// Oldest first.
type Runs = Vec<Arc<Run>>;

#[derive(Default)]
pub(crate) struct Order {
    /// Sessions note the keys they add, from the next epoch they enter on.
    pub on: AtomicBool,
    /// The first scan is over.
    ready: AtomicBool,
    /// Keys in the logs, or a few less.
    pub noted: AtomicUsize,
    /// Held by whoever empties the logs, so that nobody misses what another has taken.
    take: Mutex<()>,
    runs: Mutex<Arc<Runs>>,
    thread: OnceLock<Thread>,
}

impl Order {
    /// To be called now and then: get the thread going if there is enough to do.
    pub fn poke(&self) {
        if self.noted.load(Relaxed) > MANY
            && let Some(t) = self.thread.get()
        {
            t.unpark();
        }
    }
    fn runs(&self) -> Arc<Runs> {
        self.runs.lock().unwrap().clone()
    }
    /// Turn the logs into a run.
    fn absorb(&self, s: &Shared) {
        let _one = self.take.lock().unwrap();
        self.noted.store(0, Relaxed);
        let mut keys = Keys::default();
        for c in s.ctxs() {
            let mut log = c.noted.lock().unwrap();
            if !log.heads.is_empty() {
                keys.append(std::mem::take(&mut log));
            }
        }
        if keys.heads.is_empty() {
            return;
        }
        let epoch = s.cur.load(SeqCst);
        keys.sort();
        let mut new = Run { keys, epoch };
        let mut runs = self.runs.lock().unwrap();
        let mut list = Runs::clone(&runs);
        // Only we touch short ones, and only the last can be short.
        while let Some(last) = list.pop_if(|r| r.len() < SMALL) {
            new = Run { keys: Keys::merge(&last.keys, &new.keys), epoch: epoch.max(last.epoch) };
        }
        list.push(Arc::new(new));
        *runs = Arc::new(list);
    }
    /// Replace `old`, neighbours in the list, by `new`.
    fn replace(&self, old: &[Arc<Run>], new: Run) {
        let mut runs = self.runs.lock().unwrap();
        let mut list = Runs::clone(&runs);
        let i = list.iter().position(|r| Arc::ptr_eq(r, &old[0])).expect("only the thread removes long runs");
        list.splice(i..i + old.len(), (new.len() > 0).then(|| Arc::new(new)));
        *runs = Arc::new(list);
    }
}

/// Drop the keys that do not exist any more. Everybody must have left `run.epoch`.
fn weed(sess: &mut Session, run: Run) -> Run {
    let mut out = Keys::default();
    let (mut names, mut found) = (vec![Vec::new(); 256], Batch::default());
    for c in run.keys.heads.chunks(256) {
        for (h, n) in c.iter().zip(&mut names) {
            run.keys.write(h, n);
        }
        sess.find_batch(&names[..c.len()], &mut found);
        for (_, h) in c.iter().enumerate().filter(|(i, _)| found.found(*i) != Found::Absent) {
            out.push(h.first, h.len as usize, rest_of(&run.keys.rest, h));
        }
    }
    Run { keys: out, epoch: run.epoch }
}

/// Keep the logs short and the runs few.
fn keep_order(s: &Shared) {
    let mut sess = Session::new(s);
    let o = &s.order;
    while !s.stop.load(Acquire) {
        if o.noted.load(Relaxed) > MANY {
            o.absorb(s);
        }
        let runs = o.runs();
        let long = &runs[..runs.iter().position(|r| r.len() < SMALL).unwrap_or(runs.len())];
        let all: usize = long.iter().map(|r| r.len()).sum();
        // From the end, as many as are not much longer than all after them.
        let (mut from, mut sum) = (long.len().saturating_sub(1), long.last().map_or(0, |r| r.len()));
        while from > 0 && long[from - 1].len() < 2 * sum {
            from -= 1;
            sum += long[from].len();
        }
        if all > 2 * s.live() + 16 * MANY {
            from = 0;
        } else if from + 1 >= long.len() {
            thread::park_timeout(Duration::from_millis(100));
            continue;
        }
        let picked = &long[from..];
        let mut out = Keys::default();
        for r in picked.iter().rev() {
            out = Keys::merge(&r.keys, &out);
        }
        let epoch = picked.iter().map(|r| r.epoch).max().unwrap();
        let mut n = 0;
        while s.gathered.load(Acquire) < epoch {
            if s.stop.load(Acquire) {
                return;
            }
            s.request_seal();
            pause(&mut n);
        }
        let new = weed(&mut sess, Run { keys: out, epoch });
        o.replace(picked, new);
    }
}

impl Session<'_> {
    /// The first `max` keys, in order, from `start` on and before `end`, live or
    /// [buried](Self::bury). Some may have been removed: look them up. False if there may
    /// be more after the last one; without `end` there is no other bound.
    ///
    /// Every key added before the call is seen, unless it is removed meanwhile. The first
    /// call reads the whole table. From then on the engine keeps the keys in order, for
    /// some 16 bytes per key, plus what is beyond their first 8, and up to twice that
    /// while it sorts.
    pub fn keys_from(&mut self, start: &[u8], end: Option<&[u8]>, max: usize, out: &mut Vec<Vec<u8>>) -> bool {
        out.clear();
        let s = self.s;
        if !s.order.ready.load(Acquire) {
            self.begin_order();
        }
        s.order.absorb(s);
        let runs = s.order.runs();
        // What is left of each run.
        let mut left: Vec<(&Keys, &[Head])> = runs
            .iter()
            .map(|r| {
                let to = end.map_or(r.len(), |e| r.keys.seek(e));
                (&r.keys, r.keys.heads.get(r.keys.seek(start)..to).unwrap_or(&[]))
            })
            .filter(|r| !r.1.is_empty())
            .collect();
        while !left.is_empty() {
            if out.len() >= max {
                return false;
            }
            let (keys, heads) = *left.iter().min_by(|a, b| a.0.cmp(&a.1[0], b.0, &b.1[0])).unwrap();
            let key = heads[0];
            let mut name = Vec::new();
            keys.write(&key, &mut name);
            out.push(name);
            left.retain_mut(|r| {
                if r.0.cmp(&r.1[0], keys, &key) == Cmp::Equal {
                    r.1 = &r.1[1..];
                }
                !r.1.is_empty()
            });
        }
        true
    }

    #[cold]
    fn begin_order(&mut self) {
        let s = self.s;
        let o = &s.order;
        let _one = o.take.lock().unwrap();
        if o.ready.load(Acquire) {
            return;
        }
        // Whoever enters an epoch after this one notes what they add; whatever others
        // have added is in the table once they are gone.
        o.on.store(true, SeqCst);
        s.wait_gathered(s.cur.load(SeqCst));
        let (mut at, mut items, mut keys) = (0, Vec::new(), Keys::default());
        // SAFETY: called back while announced.
        while self.scan_step(&mut at, crate::maint::END, &mut items, |_, _| true, |me, items: &[Item]| unsafe {
            for i in items {
                match me.item_key(i) {
                    KeyRef::Word(kk, w) => keys.note(kk, w, &[]),
                    KeyRef::Long(k) => keys.note(K_LONG, 0, k),
                };
            }
        }) {}
        let epoch = s.cur.load(SeqCst);
        keys.sort();
        // The logs were not touched, as we have the lock, so this is the first run.
        o.runs.lock().map(|mut r| *r = Arc::new(vec![Arc::new(Run { keys, epoch })])).unwrap();
        o.ready.store(true, Release);
        struct Handle(*const Shared);
        // SAFETY: `Shared` is `Sync`, and `Engine::drop` joins the thread before it goes.
        unsafe impl Send for Handle {}
        let h = Handle(s);
        let t = spawn("pocket-order", move || {
            let h = h;
            // SAFETY: as above.
            keep_order(unsafe { &*h.0 })
        });
        // Without the thread scans still work, only with more and more runs.
        if let Ok(t) = t {
            let _ = o.thread.set(t.thread().clone());
            s.movers.lock().unwrap().push(t);
        }
    }
}

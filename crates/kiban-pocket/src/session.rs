//! Sessions: the read, write and batch paths.
//!
//! A write announces the current epoch, moves its slot with one 128-bit CAS that also
//! stamps the epoch into it, and if that was the slot's first write in the epoch,
//! journals `(slot, old state)`. Nothing else is shared between threads.

use crate::arena::{Heap, MAX_BLOCK, footprint, len_of};
use crate::engine::{Error, IDLE, Shared, View, live_add, pause};
use crate::format::{Item, KeyRef, ValRef, pack_short, unpack};
use crate::hash::{hash_long, mix, mix4, unmix};
use crate::order::Keys;
use crate::pocket::*;
use crate::region::{Big, Plain, Region};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::*, compiler_fence};
use std::sync::Mutex;
use std::thread;

pub(crate) const MAX_SESSIONS: usize = 128;
/// Operations that share one epoch announcement and prefetch round.
pub const BATCH: usize = 16;
/// Journal entries kept free so a whole batch always fits.
pub(crate) const SLACK: usize = 4 * BATCH;
/// First touches a session makes in an epoch before it helps with the epoch before.
const ASSIST: usize = 8192;
/// Inserts a session makes before it adds them to the shared count.
const CREDIT: usize = 64;

/// First write to a slot in an epoch.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct JEntry {
    /// `slot | old value kind << 62`.
    slot: u64,
    pub old: u64,
}
impl JEntry {
    #[inline(always)]
    pub fn slot(&self) -> u64 {
        self.slot & ((1 << 62) - 1)
    }
    #[inline(always)]
    pub fn vk(&self) -> u64 {
        self.slot >> 62
    }
}

/// A session's journal for one epoch parity.
#[repr(align(128))]
pub(crate) struct Side {
    /// Published entries of `journal`.
    pub jlen: AtomicU64,
    pub ops: AtomicU64,
    pub journal: *mut JEntry,
}
#[repr(align(128))]
pub(crate) struct Ctx {
    /// Epoch the session is working in, or `IDLE`.
    pub active: AtomicU64,
    /// Keys this place has added minus keys it has removed.
    pub live: AtomicI64,
    /// Out-of-line bytes it has added minus those it has removed, likewise, and the
    /// same for records that dead long keys keep.
    pub bytes: AtomicI64,
    pub dead: AtomicI64,
    pub sides: [Side; 2],
    pub taken: AtomicBool,
    /// Keys added since somebody last looked, see `order`.
    pub noted: Mutex<Keys>,
    heap: UnsafeCell<Heap>,
    _mem: Region,
}
// SAFETY: `heap` belongs to the session holding `taken`. A side's journal is written by
// that session in its epoch; entries below `jlen` are immutable until the committer,
// after the epoch is quiescent, resets it.
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}
impl Ctx {
    pub fn new(mem: Region, half: usize) -> Self {
        // SAFETY: `mem` holds two halves.
        let side = |k: usize| Side {
            jlen: AtomicU64::new(0),
            ops: AtomicU64::new(0),
            journal: unsafe { mem.ptr().add(k * half) }.cast(),
        };
        Self {
            active: AtomicU64::new(IDLE),
            live: AtomicI64::new(0),
            bytes: AtomicI64::new(0),
            dead: AtomicI64::new(0),
            sides: [side(0), side(1)],
            taken: AtomicBool::new(true),
            noted: Mutex::default(),
            heap: UnsafeCell::default(),
            _mem: mem,
        }
    }
}

/// What a write replaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swapped {
    /// Epoch the write belongs to. 0 if it changed nothing (deleting a missing key).
    pub epoch: u64,
    /// The slot's state before: `(word, kind)`, kind 0 meaning the key was absent. The
    /// word is the value itself if it has 8 bytes (kind 1), else opaque.
    pub old: (u64, u64),
    /// The same after the write.
    pub new: (u64, u64),
}
const NOTHING: Swapped = Swapped { epoch: 0, old: (0, 0), new: (0, 0) };

/// One operation of a batch over 8-byte keys and values of `L >= 8` bytes.
#[derive(Clone, Copy, Debug)]
pub enum Op<const L: usize> {
    Get { key: u64, out: [u8; L], hit: bool },
    Put { key: u64, val: [u8; L] },
    Delete { key: u64 },
}
impl<const L: usize> Op<L> {
    #[inline(always)]
    fn key(&self) -> u64 {
        match self {
            Op::Get { key, .. } | Op::Put { key, .. } | Op::Delete { key } => *key,
        }
    }
}

/// What the engine knows about a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    Live,
    /// Deleted by [`Session::bury`]: do not ask a colder tier.
    Buried,
    Absent,
}
/// A key, and its value unless it is buried.
pub type Entry = (Vec<u8>, Option<Vec<u8>>);

/// Many entries, packed: a million of them take a few allocations, not two million.
#[derive(Default)]
pub struct Entries {
    data: Vec<Big>,
    at: Big<Span>,
    bytes: usize,
}
// SAFETY: integers without padding.
unsafe impl Plain for Span {}
/// An entry's key is at `from` in `data[part]`, and its value follows.
#[derive(Clone, Copy)]
#[repr(C)]
struct Span {
    from: u64,
    part: u32,
    key: u32,
    /// `u32::MAX` for no value, which is longer than any.
    value: u32,
    _unused: u32,
}
impl Entries {
    pub fn push(&mut self, key: &[u8], value: Option<&[u8]>) {
        let n = key.len() + value.map_or(0, <[u8]>::len);
        assert!(n < u32::MAX as usize, "an entry of 4 GiB");
        if self.data.is_empty() {
            self.data.push(Big::default());
        }
        let part = self.data.len() - 1;
        let p = &mut self.data[part];
        self.at.push(Span {
            from: p.len() as u64,
            part: part as u32,
            key: key.len() as u32,
            value: value.map_or(u32::MAX, |v| v.len() as u32),
            _unused: 0,
        });
        p.extend_from_slice(key);
        p.extend_from_slice(value.unwrap_or(&[]));
        self.bytes += n;
    }
    pub fn append(&mut self, other: Self) {
        let before = self.data.len() as u32;
        self.data.extend(other.data);
        self.at.reserve(other.at.len());
        other.at.iter().for_each(|s| self.at.push(Span { part: s.part + before, ..*s }));
        self.bytes += other.bytes;
    }
    pub fn len(&self) -> usize {
        self.at.len()
    }
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }
    /// Of all keys and values.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    #[inline]
    pub fn get(&self, i: usize) -> (&[u8], Option<&[u8]>) {
        let s = &self.at[i];
        let (key, rest) = self.data[s.part as usize][s.from as usize..].split_at(s.key as usize);
        (key, (s.value != u32::MAX).then(|| &rest[..s.value as usize]))
    }
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], Option<&[u8]>)> {
        (0..self.len()).map(|i| self.get(i))
    }
}
impl<'a> FromIterator<(&'a [u8], Option<&'a [u8]>)> for Entries {
    fn from_iter<T: IntoIterator<Item = (&'a [u8], Option<&'a [u8]>)>>(all: T) -> Self {
        let mut e = Self::default();
        all.into_iter().for_each(|(k, v)| e.push(k, v));
        e
    }
}

/// When [`Session::drain`] hands over what it has: at so many entries or bytes, whichever
/// comes first. With fewer bytes than `least` when it is through, it leaves them.
#[derive(Clone, Copy, Debug)]
pub struct BatchSize {
    pub entries: usize,
    pub bytes: usize,
    pub least: usize,
}

/// Results of [`Session::find_batch`]. Reuse it to avoid allocating.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    bytes: Vec<u8>,
    ends: Vec<(usize, Found)>,
}
impl Batch {
    pub fn len(&self) -> usize {
        self.ends.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
    pub fn found(&self, i: usize) -> Found {
        self.ends[i].1
    }
    /// The value of key number `i`, if it is live.
    #[inline]
    pub fn get(&self, i: usize) -> Option<&[u8]> {
        let (end, f) = self.ends[i];
        let from = if i == 0 { 0 } else { self.ends[i - 1].0 };
        (f == Found::Live).then(|| &self.bytes[from..end])
    }
}

enum Step {
    Done(Swapped),
    /// The slot is already in the next epoch; re-announce and retry.
    Refresh,
    Full,
}
/// Why a batch stopped early.
enum Halt {
    Room,
    Memory,
    Shape,
}
/// What the table being replaced has to say about a key the new one lacks.
enum Old {
    /// Look at the new table again.
    Retry,
    Absent,
}

pub struct Session<'a> {
    t: Table,
    pub(crate) s: &'a Shared,
    ctx: &'a Ctx,
    arena_ptr: *mut u8,
    seed: u64,
    /// Epoch the cached fields below belong to.
    pub(crate) e: u64,
    pub(crate) view: &'a View,
    tag: u64,
    tag_shifted: u64,
    next_tag: u64,
    retire_half: u64,
    /// The table is being replaced.
    moving: bool,
    logging: bool,
    /// New keys are to be noted.
    noting: bool,
    /// Something is owed, or much memory is waiting for reclamation.
    over: bool,
    /// Adaptive 1-bit predictor: last 8-byte key read held an out-of-line (`V_LOC`) value.
    expect_loc: bool,
    journal: *mut JEntry,
    jlen: usize,
    ops: u64,
    /// Do not start another operation in this epoch: the journal is full.
    stall: u64,
    last_write: u64,
    /// Inserts not yet added to the shared count.
    fresh: usize,
    /// First touches not yet paid for, see [`Pace`](crate::pace::Pace).
    owed: usize,
    /// Pacing deadline deferred across writes, in ns since `pace.base`.
    pay_until: u64,
    _not_sync: PhantomData<*mut ()>,
}

/// Kind and hash of a key.
#[inline(always)]
pub(crate) fn classify(key: &[u8], seed: u64) -> (u64, u64) {
    match key.len() {
        8 => (K_WORD, mix(u64::from_le_bytes(key.try_into().unwrap()) ^ seed)),
        0..8 => (K_SHORT, mix(pack_short(key) ^ seed)),
        _ => (K_LONG, hash_long(key, seed)),
    }
}

impl<'a> Session<'a> {
    pub(crate) fn new(s: &'a Shared) -> Self {
        Self::try_new(s).expect("too many sessions")
    }
    pub(crate) fn try_new(s: &'a Shared) -> Option<Self> {
        // SAFETY: views live as long as `s`.
        let view = unsafe { &*s.view.load(Acquire) };
        Some(Self {
            t: view.new,
            s,
            ctx: s.ctx()?,
            arena_ptr: s.arena.ptr(),
            seed: s.seed,
            e: IDLE,
            view,
            tag: 0,
            tag_shifted: 0,
            next_tag: u64::MAX,
            retire_half: s.cfg.retire_cap / 2,
            moving: view.old.is_some(),
            logging: false,
            noting: false,
            over: false,
            expect_loc: false,
            journal: std::ptr::null_mut(),
            jlen: 0,
            ops: 0,
            stall: IDLE,
            last_write: IDLE,
            fresh: 0,
            owed: 0,
            pay_until: 0,
            _not_sync: PhantomData,
        })
    }

    /// Announce the current epoch. Pairs with the committer's `membarrier`: either
    /// it sees our announcement, or our second load sees its new epoch.
    #[inline(always)]
    pub(crate) fn enter(&mut self) {
        loop {
            let e = self.s.cur.load(Acquire);
            self.ctx.active.store(e, Release);
            compiler_fence(SeqCst);
            if self.s.cur.load(Acquire) == e {
                if e != self.e {
                    self.new_epoch(e);
                }
                if e != self.stall {
                    return;
                }
                self.leave();
                self.wait_epoch(e);
            }
        }
    }
    /// Lightweight epoch announcement for reads: never journals so never waits on `stall`.
    #[inline(always)]
    fn enter_read(&mut self) {
        loop {
            let e = self.s.cur.load(Acquire);
            self.ctx.active.store(e, Release);
            compiler_fence(SeqCst);
            if self.s.cur.load(Acquire) == e {
                if e != self.e {
                    self.new_epoch(e);
                }
                return;
            }
        }
    }
    #[inline(always)]
    pub(crate) fn leave(&mut self) {
        if self.logging {
            self.ctx.sides[(self.e & 1) as usize].ops.store(self.ops, Relaxed);
        }
        self.ctx.active.store(IDLE, Release);
    }
    #[inline(always)]
    fn leave_read(&self) {
        self.ctx.active.store(IDLE, Release);
    }
    #[cold]
    fn new_epoch(&mut self, e: u64) {
        let s = self.s;
        // SAFETY: views live as long as `s`.
        let view = unsafe { &*s.views[(e & 1) as usize].load(Acquire) };
        if !std::ptr::eq(view, self.view) {
            self.flush_fresh();
            (self.view, self.t, self.moving) = (view, view.new, view.old.is_some());
        }
        // Until everyone has left the epoch before, the old table may still change.
        // They never wait for us, so this is as short as their current operation.
        let mut n = 0;
        while !view.sealed.load(Acquire) {
            pause(&mut n);
        }
        self.e = e;
        self.noting = s.order.on.load(Acquire);
        self.logging = e >= s.log_from.load(Acquire);
        if self.logging {
            self.tag = self.t.lay.tag_of_epoch(e);
            self.tag_shifted = self.t.lay.shift_tag(self.tag);
            self.next_tag = self.t.lay.tag_of_epoch(e + 1);
        } else {
            self.tag = 0;
            self.tag_shifted = 0;
        }
        let side = &self.ctx.sides[(e & 1) as usize];
        self.journal = side.journal;
        // Non-zero when an earlier session left this place in the same epoch.
        self.jlen = side.jlen.load(Relaxed) as usize;
        self.ops = side.ops.load(Relaxed);
        if self.logging && self.jlen + SLACK > s.cfg.journal_cap {
            self.stall = e;
        }
        if self.heap().waiting > (2 << 20) {
            self.heap().reap(&s.arena, s.gathered.load(Acquire), 512);
        }
    }
    #[cold]
    fn wait_epoch(&self, e: u64) {
        let mut n = 0u32;
        while self.s.cur.load(Acquire) == e {
            if n.is_multiple_of(1024) {
                self.s.request_seal();
            }
            if self.s.help_gather(true) {
                continue;
            }
            n += 1;
            if n < 100 { std::hint::spin_loop() } else { thread::yield_now() }
        }
    }
    /// Move to the current epoch mid-batch; what is done so far stays in the old one.
    #[cold]
    fn refresh(&mut self) {
        self.leave();
        self.enter();
    }
    fn flush_fresh(&mut self) {
        self.view.usage.fresh.fetch_add(std::mem::take(&mut self.fresh), Relaxed);
    }

    /// Does a long-key slot with `word` hold `key`?
    #[inline(always)]
    unsafe fn holds(&self, word: u64, key: &[u8]) -> bool {
        self.s.arena.record(word).0 == key
    }

    /// The write path: one probe, one 128-bit CAS, one private journal append.
    /// `ok(word, kind)` may veto based on the current state.
    /// `new_bytes` is the arena footprint of a freshly allocated `val.0`, or 0.
    #[inline]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn swap<const LONG: bool>(
        &mut self,
        h: u64,
        kk: u64,
        key: &[u8],
        val: (u64, u64),
        new_bytes: i64,
        ok: impl Fn(u64, u64) -> bool,
    ) -> Step {
        let t = self.t;
        let (word, vk) = val;
        let mut noted = false;
        // Set once the old table is known not to have the key.
        let mut settled = !self.moving;
        let (slot, old, ovk, new, first) = 'done: loop {
            match t.probe(h, kk, |_, w, _| !LONG || self.holds(w, key)) {
                Probe::Found(slot, mut v, mut m) => loop {
                    let tag = t.lay.tag(m);
                    if tag == self.next_tag {
                        return Step::Refresh;
                    }
                    let ovk = t.lay.vk(m);
                    if vk | ovk == V_NONE || !ok(v, ovk) {
                        return Step::Done(NOTHING);
                    }
                    if ovk == V_NONE && self.noting && !noted {
                        self.note(h, kk, key);
                        noted = true;
                    }
                        // A deleted long key keeps its record: the slot is still its own.
                        let new = if LONG && vk == V_NONE { v } else { word };
                        match t.cas(slot, (v, m), (new, t.lay.meta_pre(m, vk, self.tag_shifted))) {
                            Ok(()) => break 'done (slot, v, ovk, new, tag != self.tag),
                            Err(now) => (v, m) = now,
                        }
                },
                Probe::Empty(slot, ident) => {
                    if !settled {
                        match self.pull::<LONG>(h, kk, key, slot, ident) {
                            Old::Retry => continue,
                            Old::Absent => {
                                // Another thread may have moved it since our probe.
                                settled = true;
                                continue;
                            }
                        }
                    }
                    if vk == V_NONE || !ok(0, V_NONE) {
                        return Step::Done(NOTHING);
                    }
                    let u = &self.view.usage;
                    if u.fresh.load(Relaxed) >= u.room.load(Relaxed) {
                        return Step::Full;
                    }
                    if self.noting && !noted {
                        self.note(h, kk, key);
                        noted = true;
                    }
                    if t.cas(slot, (0, 0), (word, t.lay.meta_pre(ident, vk, self.tag_shifted))).is_ok() {
                        self.claimed();
                        break (slot, 0, V_NONE, word, true);
                    }
                }
                Probe::Full => return Step::Full,
            }
        };
        if self.logging && first {
            self.first_touch(slot, old, ovk);
        }
        if !LONG {
            let old_bytes = if ovk == V_LOC {
                let e = self.e + self.moving as u64;
                let heap = self.heap();
                let b = heap.retire(e, old);
                if heap.waiting > self.retire_half {
                    self.over = true;
                }
                b
            } else {
                0
            };
            let delta = new_bytes - old_bytes;
            if delta != 0 {
                live_add(&self.ctx.bytes, delta);
            }
        } else if vk == V_NONE {
            let f = footprint(old);
            live_add(&self.ctx.bytes, -f);
            live_add(&self.ctx.dead, f);
        } else {
            let old_bytes = if old != 0 && old != new {
                let e = self.e + self.moving as u64;
                let heap = self.heap();
                let b = heap.retire(e, old);
                if heap.waiting > self.retire_half {
                    self.over = true;
                }
                b
            } else {
                0
            };
            if old_bytes != 0 && ovk == V_NONE {
                live_add(&self.ctx.dead, -old_bytes);
                if new_bytes != 0 {
                    live_add(&self.ctx.bytes, new_bytes);
                }
            } else {
                let delta = new_bytes - old_bytes;
                if delta != 0 {
                    live_add(&self.ctx.bytes, delta);
                }
            }
        }
        if ovk == V_NONE || vk == V_NONE {
            live_add(&self.ctx.live, (vk != V_NONE) as i64 - (ovk != V_NONE) as i64);
        }
        self.ops += 1;
        self.last_write = self.e;
        Step::Done(Swapped { epoch: self.e, old: (old, ovk), new: (new, vk) })
    }

    /// A key is about to be added.
    #[cold]
    fn note(&self, h: u64, kk: u64, key: &[u8]) {
        let n = self.ctx.noted.lock().unwrap().note(kk, unmix(h) ^ self.seed, key);
        if n.is_multiple_of(64) {
            self.s.order.noted.fetch_add(64, Relaxed);
        }
    }
    #[inline(always)]
    fn claimed(&mut self) {
        self.fresh += 1;
        if self.fresh == CREDIT {
            self.flush_fresh();
            if self.view.usage.claimed() > self.t.slots() / 4 * 3 {
                self.s.request_seal();
            }
        }
    }

    #[inline(always)]
    unsafe fn first_touch(&mut self, slot: usize, old: u64, ovk: u64) {
        self.journal.add(self.jlen).write(JEntry { slot: slot as u64 | ovk << 62, old });
        self.jlen += 1;
        self.ctx.sides[(self.e & 1) as usize].jlen.store(self.jlen as u64, Release);
        if self.jlen.is_multiple_of(32) {
            self.journal_check();
        }
    }
    #[cold]
    fn journal_check(&mut self) {
        let cap = self.s.cfg.journal_cap;
        if self.s.pace.limited() {
            self.owed += 32;
            self.over = true;
        }
        if self.jlen + SLACK + 32 > cap {
            self.stall = self.e;
        }
        if self.jlen * 2 > cap {
            self.s.request_seal();
        }
        // The epoch before is still being encoded, and this one is getting large. Two
        // entries of that for each of ours, and it cannot become any larger.
        if self.jlen > ASSIST && self.jlen.is_multiple_of(128) {
            self.s.help_gather(false);
        }
    }

    // ------------------------------------------------------ table replacement

    /// The new table lacks this key: bring it over if the old one has it. `slot` is
    /// where the new table wants it.
    #[cold]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn pull<const LONG: bool>(&mut self, h: u64, kk: u64, key: &[u8], slot: usize, ident: u64) -> Old {
        let old = self.view.old.expect("only called while moving");
        let Some((s, v, m)) = self.probe_old::<LONG>(&old, h, kk, key) else { return Old::Absent };
        // A dead entry comes first: it gets the mark too, but never a copy.
        if old.lay.vk(m) == V_NONE {
            return Old::Absent;
        }
        if old.lay.tag(m) == old.lay.moved {
            return Old::Retry;
        }
        self.bring(&old, s, (v, m), slot, ident);
        Old::Retry
    }
    /// A key's slot in the old table. A long key whose entry has been moved is not
    /// found: its record may be gone.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn probe_old<const LONG: bool>(&self, old: &Table, h: u64, kk: u64, key: &[u8]) -> Option<(usize, u64, u64)> {
        let same = |_: usize, v: u64, m: u64| {
            !LONG || (old.lay.tag(m) != old.lay.moved && self.s.arena.record(v).0 == key)
        };
        let Probe::Found(s, v, m) = old.probe(h, kk, same) else { return None };
        Some((s, v, m))
    }
    /// Copy one live entry to `slot` of the new table, then mark it as moved. False if
    /// the slot was taken in the meantime.
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn bring(&self, old: &Table, from: usize, (v, m): (u64, u64), slot: usize, ident: u64) -> bool {
        let (o, n, born) = (&old.lay, &self.t.lay, self.view.born);
        // Remember when it was last written, unless that is so long ago by *now* that
        // the stamp could come round again before a sweep of the new table clears it.
        let tag = match o.tag(m) {
            0 => 0,
            t => match o.age(t, born) + (self.e - born) {
                a if a > self.e - born && a < n.horizon() => n.tag_of_epoch(self.e - a),
                _ => 0,
            },
        };
        let ok = self.t.cas(slot, (0, 0), (v, n.meta(ident, o.vk(m), tag))).is_ok();
        if ok {
            self.view.usage.moved.fetch_add(1, Relaxed);
            self.mark(old, from, (v, m));
        }
        ok
    }
    #[target_feature(enable = "cmpxchg16b")]
    unsafe fn mark(&self, old: &Table, slot: usize, (v, m): (u64, u64)) -> bool {
        old.cas(slot, (v, m), (v, old.lay.meta(m, old.lay.vk(m), old.lay.moved))).is_ok()
    }
    /// Move every entry in `pockets` of the old table. Call announced. False if one
    /// did not fit.
    #[target_feature(enable = "avx2,cmpxchg16b")]
    pub(crate) unsafe fn move_pockets(&mut self, old: &Table, pockets: std::ops::Range<usize>) -> bool {
        let mut fits = true;
        for p in pockets.clone() {
            // Homes keep their order across table sizes, so this is nearly sequential.
            for s in p * 4..p * 4 + 4 {
                let (v, m) = old.load(s);
                if m == 0 || old.lay.tag(m) == old.lay.moved {
                    continue;
                }
                let (h, kk) = (old.lay.hash_at(p, m), old.lay.kk(m));
                if old.lay.vk(m) == V_NONE {
                    // A tombstone ends here. Only we handle these, so the record a
                    // long key kept is retired once.
                    if self.mark(old, s, (v, m)) && kk == K_LONG {
                        let e = self.e + 1;
                        let b = self.heap().retire(e, v);
                        live_add(&self.ctx.dead, -b);
                    }
                    continue;
                }
                let t = self.t;
                loop {
                    let same = |_: usize, w: u64, _| kk != K_LONG || self.holds(w, self.s.arena.record(v).0);
                    match t.probe(h, kk, same) {
                        Probe::Found(..) => {
                            self.mark(old, s, (v, m));
                        }
                        Probe::Empty(slot, ident) if !self.bring(old, s, (v, m), slot, ident) => continue,
                        Probe::Empty(..) => {}
                        Probe::Full => fits = false,
                    }
                    break;
                }
            }
        }
        fits
    }

    // ------------------------------------------------------- waiting for space

    /// Out of slots: ask for a bigger table and wait for it.
    #[cold]
    fn wait_room(&mut self) -> Result<(), Error> {
        self.flush_fresh();
        let (s, v) = (self.s, self.view as *const View as *mut View);
        let claimed = self.view.usage.claimed();
        if !self.moving && claimed < self.t.slots() / 8 && claimed <= s.live() {
            // Nearly empty and nothing dead, yet one probe run is full: the keys were
            // made to collide, and no table would help.
            return Err(Error::Full);
        }
        let (e, mut n) = (s.cur.load(Acquire), 0);
        while s.view.load(Acquire) == v {
            if self.view.job.stuck.load(Acquire) {
                return Err(Error::Full);
            }
            if s.cur.load(Acquire) > e + 1 && s.no_room.load(Acquire) == v {
                return Err(Error::Full);
            }
            s.want_room.store(v, Release);
            s.request_seal();
            if !s.help_gather(true) && !self.help_move() {
                pause(&mut n);
            }
        }
        Ok(())
    }
    /// Out of arena: let two epochs pass and see what comes free. `tries` counts down.
    #[cold]
    fn wait_memory(&mut self, tries: &mut u32) -> Result<(), Error> {
        if *tries == 0 {
            return Err(Error::Full);
        }
        *tries -= 1;
        let s = self.s;
        s.wait_gathered(s.cur.load(Acquire) + 2);
        self.heap().reap(&s.arena, s.gathered.load(Acquire), usize::MAX);
        Ok(())
    }
    /// Keep the log to be written and the memory waiting for reclamation bounded. Call
    /// while not announced.
    #[cold]
    fn throttle(&mut self) {
        let owed = std::mem::take(&mut self.owed);
        if owed > 0 || self.pay_until > 0 {
            self.s.pace.pay(owed, &mut self.pay_until, self.s);
        }
        let (s, mut n) = (self.s, 0);
        if self.heap().waiting <= s.cfg.retire_cap / 2 {
            if owed > 0 && self.heap().waiting > (2 << 20) {
                self.heap().reap(&s.arena, s.gathered.load(Acquire), 64);
            }
            self.over = self.pay_until > 0 || self.heap().waiting > s.cfg.retire_cap / 2;
            return;
        }
        loop {
            let reaped = self.heap().reap(&s.arena, s.gathered.load(Acquire), 256);
            let w = self.heap().waiting;
            self.over = self.pay_until > 0 || w > s.cfg.retire_cap / 2;
            if w > s.cfg.retire_cap / 2 {
                s.request_seal();
            }
            if w <= s.cfg.retire_cap {
                return;
            }
            if reaped > 0 {
                continue;
            }
            if !s.help_gather(true) {
                pause(&mut n);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    fn heap(&self) -> &mut Heap {
        // SAFETY: only the session that owns the context touches its heap, never
        // through two references at once.
        unsafe { &mut *self.ctx.heap.get() }
    }
    #[inline(always)]
    fn alloc(&self, len: usize) -> Option<(u64, i64)> {
        self.heap().alloc(&self.s.arena, len, &self.s.gathered)
    }
    /// Give back a block that was never published.
    #[cold]
    fn unalloc(&self, loc: u64) {
        self.heap().release(&self.s.arena, loc);
    }
    /// Copy `parts` into a fresh block. Returns `(locator, footprint)`.
    #[inline]
    fn store(&mut self, parts: &[&[u8]]) -> Result<(u64, i64), Error> {
        let len = parts.iter().map(|p| p.len()).sum::<usize>();
        if len > MAX_BLOCK {
            return Err(Error::TooLarge);
        }
        let mut tries = 4;
        let (loc, bytes) = loop {
            match self.alloc(len) {
                Some(l) => break l,
                None => self.wait_memory(&mut tries)?,
            }
        };
        let mut at = self.s.arena.at(loc);
        for p in parts {
            // SAFETY: a private block of `len` bytes until the CAS publishes it.
            unsafe {
                std::ptr::copy_nonoverlapping(p.as_ptr(), at, p.len());
                at = at.add(p.len());
            }
        }
        Ok((loc, bytes))
    }
    /// Copy a single slice into a fresh block using inline AVX2 for `<= 64` B.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_one_avx2(&mut self, val: &[u8]) -> Result<(u64, i64), Error> {
        let len = val.len();
        if len > MAX_BLOCK {
            return Err(Error::TooLarge);
        }
        let mut tries = 4;
        let (loc, bytes) = loop {
            match self.alloc(len) {
                Some(l) => break l,
                None => self.wait_memory(&mut tries)?,
            }
        };
        copy_fast_avx2(val.as_ptr(), self.arena_ptr.add((loc >> 28 << 4) as usize), len);
        Ok((loc, bytes))
    }

    // -------------------------------------------------------------- writes

    #[inline]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn write_avx2<const LONG: bool>(
        &mut self,
        h: u64,
        kk: u64,
        key: &[u8],
        val: (u64, u64),
        new_bytes: i64,
        ok: impl Fn(u64, u64) -> bool + Copy,
    ) -> Result<Swapped, Error> {
        if self.over {
            self.throttle();
        }
        self.enter();
        loop {
            match self.swap::<LONG>(h, kk, key, val, new_bytes, ok) {
                Step::Done(r) => {
                    self.leave();
                    return Ok(r);
                }
                Step::Refresh => self.refresh(),
                Step::Full => {
                    self.leave();
                    self.wait_room()?;
                    self.enter();
                }
            }
        }
    }
    #[inline]
    fn write<const LONG: bool>(
        &mut self,
        h: u64,
        kk: u64,
        key: &[u8],
        val: (u64, u64),
        new_bytes: i64,
        ok: impl Fn(u64, u64) -> bool + Copy,
    ) -> Result<Swapped, Error> {
        // SAFETY: CPU features checked at open.
        unsafe { self.write_avx2::<LONG>(h, kk, key, val, new_bytes, ok) }
    }
    #[inline(always)]
    fn write_any(
        &mut self,
        key: &[u8],
        val: (u64, u64),
        new_bytes: i64,
        ok: impl Fn(u64, u64) -> bool + Copy,
    ) -> Result<Swapped, Error> {
        let (kk, h) = classify(key, self.seed);
        if kk == K_LONG {
            self.write::<true>(h, kk, key, val, new_bytes, ok)
        } else {
            self.write::<false>(h, kk, &[], val, new_bytes, ok)
        }
    }

    /// Same as [`put`](Self::put) with both sides as 8 little-endian bytes.
    #[inline]
    pub fn put_u64(&mut self, key: u64, val: u64) -> Result<Swapped, Error> {
        self.write::<false>(mix(key ^ self.seed), K_WORD, &[], (val, V_WORD), 0, |_, _| true)
    }
    /// Same as [`delete`](Self::delete) for an 8-byte key.
    #[inline]
    pub fn delete_u64(&mut self, key: u64) -> Result<Swapped, Error> {
        self.write::<false>(mix(key ^ self.seed), K_WORD, &[], (0, V_NONE), 0, |_, _| true)
    }
    /// Set `key` to `val`. Keys and values of up to 8 bytes stay inside the pocket.
    #[inline(always)]
    pub fn put(&mut self, key: &[u8], val: &[u8]) -> Result<Swapped, Error> {
        if key.len() == 8 {
            let k = u64::from_le_bytes(key.try_into().unwrap());
            // SAFETY: CPU features checked at open.
            return match val.len() {
                8 => unsafe { self.put_word_avx2(k, u64::from_le_bytes(val.try_into().unwrap())) },
                0..8 => unsafe { self.put_short_val_avx2(k, pack_short(val)) },
                _ => unsafe { self.put_loc_avx2(k, val) },
            };
        }
        self.put_other(key, val)
    }
    #[inline]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn put_word_avx2(&mut self, key: u64, val: u64) -> Result<Swapped, Error> {
        self.write_avx2::<false>(mix(key ^ self.seed), K_WORD, &[], (val, V_WORD), 0, |_, _| true)
    }
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn put_short_val_avx2(&mut self, key: u64, val: u64) -> Result<Swapped, Error> {
        self.write_avx2::<false>(mix(key ^ self.seed), K_WORD, &[], (val, V_SHORT), 0, |_, _| true)
    }
    #[inline]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn put_loc_avx2(&mut self, key: u64, val: &[u8]) -> Result<Swapped, Error> {
        let h = mix(key ^ self.seed);
        let (loc, bytes) = self.store_one_avx2(val)?;
        let r = self.write_avx2::<false>(h, K_WORD, &[], (loc, V_LOC), bytes, |_, _| true);
        if r.is_err() {
            self.unalloc(loc);
        }
        r
    }
    #[cold]
    #[inline(never)]
    fn put_other(&mut self, key: &[u8], val: &[u8]) -> Result<Swapped, Error> {
        if key.len() > 8 {
            if key.len() > MAX_BLOCK {
                return Err(Error::TooLarge);
            }
            let len = (key.len() as u32).to_le_bytes();
            let (loc, bytes) = self.store(&[&len, key, val])?;
            return self.put_loc(key, (loc, V_LOC), bytes);
        }
        match val.len() {
            8 => self.write_any(key, (u64::from_le_bytes(val.try_into().unwrap()), V_WORD), 0, |_, _| true),
            0..8 => self.write_any(key, (pack_short(val), V_SHORT), 0, |_, _| true),
            _ => {
                let (loc, bytes) = self.store(&[val])?;
                self.put_loc(key, (loc, V_LOC), bytes)
            }
        }
    }
    #[inline]
    fn put_loc(&mut self, key: &[u8], val: (u64, u64), new_bytes: i64) -> Result<Swapped, Error> {
        let r = self.write_any(key, val, new_bytes, |_, _| true);
        if r.is_err() {
            self.unalloc(val.0);
        }
        r
    }
    /// Set all of `pairs`, in order. The pockets are prefetched sixteen at a time.
    pub fn put_batch<K: AsRef<[u8]>, V: AsRef<[u8]>>(&mut self, pairs: &[(K, V)]) -> Result<(), Error> {
        for c in pairs.chunks(BATCH) {
            for (k, _) in c {
                self.t.prefetch::<true>(classify(k.as_ref(), self.seed).1);
            }
            for (k, v) in c {
                self.put(k.as_ref(), v.as_ref())?;
            }
        }
        Ok(())
    }
    /// Record that `key` is deleted, whatever a colder tier says about it. To `get` it
    /// is absent, but [`find_into`](Self::find_into), [`drain`](Self::drain), the log
    /// and checkpoints know the difference. Keys of up to 8 bytes stay in the pocket.
    #[inline]
    pub fn bury(&mut self, key: &[u8]) -> Result<Swapped, Error> {
        if key.len() <= 8 {
            return self.write_any(key, (BURIED, V_SHORT), 0, |_, _| true);
        }
        if key.len() > MAX_BLOCK {
            return Err(Error::TooLarge);
        }
        let (loc, bytes) = self.store(&[&(key.len() as u32).to_le_bytes(), key])?;
        self.put_loc(key, (loc, V_SHORT), bytes)
    }
    /// Forget `key`, so that a colder tier decides about it.
    #[inline]
    pub fn delete(&mut self, key: &[u8]) -> Result<Swapped, Error> {
        self.write_any(key, (0, V_NONE), 0, |_, _| true)
    }
    /// Remove `key` if its value is still exactly `val`.
    pub fn delete_if(&mut self, key: &[u8], val: &[u8]) -> Result<bool, Error> {
        self.forget_if(key, Some(val))
    }
    /// Forget `key` if it still is as [`drain`](Self::drain) reports it: `Some` value,
    /// or `None` for buried.
    pub fn forget_if(&mut self, key: &[u8], val: Option<&[u8]>) -> Result<bool, Error> {
        let (arena, long) = (&self.s.arena, key.len() > 8);
        // SAFETY: called while announced, on a word just read from the key's slot.
        let same = |w: u64, vk: u64| match val {
            Some(val) => unsafe { with_value(arena, long, w, vk, |b| b == val).unwrap_or(false) },
            None => is_buried(long, w, vk),
        };
        Ok(self.write_any(key, (0, V_NONE), 0, same)?.epoch != 0)
    }
    pub(crate) fn apply(&mut self, k: KeyRef, v: ValRef) -> Result<(), Error> {
        let (kb, vb);
        let key = match k {
            KeyRef::Word(kk, w) => {
                kb = w.to_le_bytes();
                unpack(&kb, kk == K_WORD)
            }
            KeyRef::Long(b) => b,
        };
        let val = match v {
            ValRef::Gone => return self.delete(key).map(drop),
            ValRef::Buried => return self.bury(key).map(drop),
            ValRef::Word(vk, w) => {
                vb = w.to_le_bytes();
                unpack(&vb, vk == V_WORD)
            }
            ValRef::Bytes(b) => b,
        };
        self.put(key, val).map(drop)
    }

    // --------------------------------------------------------------- reads

    /// The value of an 8-byte key; `None` if it is absent or not 8 bytes long. One
    /// atomic slot read, nothing announced.
    #[inline]
    pub fn get_u64(&mut self, key: u64) -> Option<u64> {
        let h = mix(key ^ self.seed);
        match self.home_word(h) {
            None => self.get_slow(h),
            r => r,
        }
    }
    /// An 8-byte value found where it nearly always is; `None` says nothing.
    #[inline(always)]
    fn home_word(&self, h: u64) -> Option<u64> {
        // The session's own copy of the table is usually current; checking that is a
        // well-predicted branch, where following the pointer would be a dependency.
        // While the table is being replaced, what the new one has still wins.
        // SAFETY: CPU features checked at open.
        let r = unsafe { self.t.home_word(h) };
        if std::ptr::eq(self.s.view.load(Acquire), self.view) { r } else { None }
    }
    #[cold]
    fn get_slow(&mut self, h: u64) -> Option<u64> {
        if !std::ptr::eq(self.s.view.load(Acquire), self.view) {
            // A session that only reads would never learn of a new table otherwise.
            self.enter_read();
            self.leave_read();
        }
        // SAFETY: CPU features checked at open.
        let (v, vk) = unsafe { self.peek(h, K_WORD) };
        (vk == V_WORD).then_some(v)
    }
    /// Current `(word, kind)` of a key of up to 8 bytes, without announcing. If the
    /// tables changed meanwhile, the memory read may have been anything: start over.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn peek(&self, h: u64, kk: u64) -> (u64, u64) {
        loop {
            let p = self.s.view.load(Acquire);
            let v = &*p;
            let mut r = find(&v.new, h, kk);
            if let (None, Some(old)) = (r, &v.old) {
                // Absent from the new table a moment ago, so then the old one ruled.
                r = find(old, h, kk);
            }
            compiler_fence(SeqCst);
            if self.s.view.load(Acquire) == p {
                return r.unwrap_or((0, V_NONE));
            }
        }
    }
    /// Current `(word, kind)` of any key. Call announced; the word stays valid until
    /// [`leave`](Self::leave).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lookup<const LONG: bool>(&self, h: u64, kk: u64, key: &[u8]) -> (u64, u64) {
        let t = &self.t;
        let look = || match t.probe(h, kk, |_, w, _| !LONG || self.holds(w, key)) {
            Probe::Found(_, v, m) => Some((v, t.lay.vk(m))),
            _ => None,
        };
        if let Some(r) = look() {
            return r;
        }
        let Some(old) = &self.view.old else { return (0, V_NONE) };
        match self.probe_old::<LONG>(old, h, kk, key) {
            Some((_, v, m)) if old.lay.tag(m) != old.lay.moved => (v, old.lay.vk(m)),
            // Moved while we looked, so by now it is in the new table or nowhere.
            _ => look().unwrap_or((0, V_NONE)),
        }
    }

    /// Copy the value of `key` into `out` (replacing its content); false if absent.
    #[inline]
    pub fn get_into(&mut self, key: &[u8], out: &mut Vec<u8>) -> bool {
        self.find_into(key, out) == Found::Live
    }
    /// Like [`get_into`](Self::get_into), but tells a buried key from an unknown one.
    #[inline(always)]
    pub fn find_into(&mut self, key: &[u8], out: &mut Vec<u8>) -> Found {
        if key.len() == 8 {
            let k = u64::from_le_bytes(key.try_into().unwrap());
            // SAFETY: CPU features checked at open.
            return if self.expect_loc {
                unsafe { self.find_into_loc_avx2(k, out) }
            } else {
                unsafe { self.find_into_word_avx2(k, out) }
            };
        }
        // SAFETY: CPU features checked at open.
        unsafe { self.find_into_nonword(key, out) }
    }
    /// Fast path for 8-byte keys with inline 8-byte values: one home-pocket probe,
    /// zero epoch announcement, zero extra calls.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn find_into_word_avx2(&mut self, key: u64, out: &mut Vec<u8>) -> Found {
        let h = mix(key ^ self.seed);
        let r = self.t.home_word(h);
        if std::ptr::eq(self.s.view.load(Acquire), self.view)
            && let Some(w) = r
        {
            write_vec_u64(out, w);
            return Found::Live;
        }
        self.find_into_kword_slow(h, out)
    }
    /// Fast path for 8-byte keys with out-of-line (`V_LOC`) values: single announcement,
    /// single home-pocket `V_LOC` probe, inlined AVX2 copy, single store on leave.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn find_into_loc_avx2(&mut self, key: u64, out: &mut Vec<u8>) -> Found {
        let h = mix(key ^ self.seed);
        self.enter_read();
        if let Some(w) = self.t.home_loc(h) {
            let ptr = self.arena_ptr.add((w >> 28 << 4) as usize);
            let len = len_of(w);
            if out.capacity() < len {
                reserve_vec(out, len);
            }
            copy_fast_avx2(ptr, out.as_mut_ptr(), len);
            out.set_len(len);
            self.leave_read();
            return Found::Live;
        }
        self.find_into_loc_miss(h, out)
    }
    /// Called while announced when `home_loc` missed (displaced key, moving table, or non-`V_LOC`).
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn find_into_loc_miss(&mut self, h: u64, out: &mut Vec<u8>) -> Found {
        let (w, vk) = self.lookup::<false>(h, K_WORD, &[]);
        let hit = if vk == V_LOC {
            write_vec_bytes_avx2(out, self.s.arena.bytes(w));
            Found::Live
        } else {
            if vk == V_WORD {
                self.expect_loc = false;
            }
            finish_inline_short(w, vk, out)
        };
        self.leave_read();
        hit
    }
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn find_into_kword_slow(&mut self, h: u64, out: &mut Vec<u8>) -> Found {
        if !std::ptr::eq(self.s.view.load(Acquire), self.view) {
            // Refresh stale view so read-only sessions do not stay on `peek` after a resize.
            self.enter_read();
            self.leave_read();
        }
        let (w, vk) = self.peek(h, K_WORD);
        if vk != V_LOC {
            return finish_inline_short(w, vk, out);
        }
        self.expect_loc = true;
        self.enter_read();
        let (w, vk) = self.lookup::<false>(h, K_WORD, &[]);
        let hit = if vk == V_LOC {
            write_vec_bytes_avx2(out, self.s.arena.bytes(w));
            Found::Live
        } else {
            finish_inline_short(w, vk, out)
        };
        self.leave_read();
        hit
    }
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn find_into_nonword(&mut self, key: &[u8], out: &mut Vec<u8>) -> Found {
        let (kk, h) = classify(key, self.seed);
        if kk != K_LONG {
            let (w, vk) = self.peek(h, kk);
            if vk != V_LOC {
                return finish_inline_short(w, vk, out);
            }
        }
        self.enter_read();
        let long = kk == K_LONG;
        let (w, vk) = if long { self.lookup::<true>(h, kk, key) } else { self.lookup::<false>(h, kk, key) };
        let hit = if vk == V_LOC {
            let bytes = if long { self.s.arena.record(w).1 } else { self.s.arena.bytes(w) };
            write_vec_bytes_avx2(out, bytes);
            Found::Live
        } else if long {
            out.clear();
            found(&self.s.arena, true, w, vk, out)
        } else {
            finish_inline_short(w, vk, out)
        };
        self.leave_read();
        hit
    }
    pub fn get(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        let mut v = Vec::new();
        self.get_into(key, &mut v).then_some(v)
    }

    /// Look up all of `keys`, sixteen at a time: hash all, prefetch all pockets, then
    /// probe each; out-of-line values get one more prefetch round. `out` is replaced.
    pub fn find_batch<K: AsRef<[u8]>>(&mut self, keys: &[K], out: &mut Batch) {
        out.bytes.clear();
        out.ends.clear();
        for c in keys.chunks(BATCH) {
            let mut at = [(0, 0); BATCH];
            for (k, at) in c.iter().zip(&mut at) {
                *at = classify(k.as_ref(), self.seed);
            }
            self.enter_read();
            for (_, h) in &at[..c.len()] {
                self.t.prefetch::<false>(*h);
            }
            for (k, x) in c.iter().zip(&mut at) {
                let (kk, h) = *x;
                // SAFETY: CPU features checked at open; announced until all are copied.
                let (w, vk) = unsafe {
                    if kk == K_LONG { self.lookup::<true>(h, kk, k.as_ref()) } else { self.lookup::<false>(h, kk, &[]) }
                };
                if vk == V_LOC {
                    prefetch(self.s.arena.at(w));
                }
                *x = (w, vk);
            }
            for (k, (w, vk)) in c.iter().zip(at) {
                // SAFETY: as above.
                let f = unsafe { found(&self.s.arena, k.as_ref().len() > 8, w, vk, &mut out.bytes) };
                out.ends.push((out.bytes.len(), f));
            }
            self.leave_read();
        }
    }

    // -------------------------------------------------------------- batches

    /// Run `ops` in order, sixteen at a time: hash all, prefetch all pockets, then
    /// probe and apply each; out-of-line values get one more prefetch round.
    #[inline]
    pub fn batch<const L: usize>(&mut self, ops: &mut [Op<L>]) -> Result<(), Error> {
        const { assert!(L >= 8, "batches take values of at least 8 bytes") }
        for c in ops.chunks_mut(BATCH) {
            let (mut from, mut tries) = (0, 4);
            loop {
                if self.over {
                    self.throttle();
                }
                self.enter();
                // SAFETY: CPU features checked at open; we are announced.
                let r = unsafe { self.lockstep(&mut c[from..]) };
                self.leave();
                let Err((done, why)) = r else { break };
                from += done;
                match why {
                    Halt::Room => self.wait_room()?,
                    Halt::Memory => self.wait_memory(&mut tries)?,
                    Halt::Shape => return Err(Error::Shape),
                }
            }
        }
        Ok(())
    }

    /// Run up to 16 operations; on `Err` the given number are done.
    #[inline]
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn lockstep<const L: usize>(&mut self, ops: &mut [Op<L>]) -> Result<(), (usize, Halt)> {
        let s = self.s;
        let n = ops.len();
        let mut h = [0u64; BATCH];
        for (i, o) in ops.iter().enumerate() {
            h[i] = o.key() ^ self.seed;
        }
        for q in h[..n.next_multiple_of(4)].as_chunks_mut::<4>().0 {
            *q = mix4(q);
        }
        for (o, &h) in ops.iter().zip(&h) {
            if matches!(o, Op::Get { .. }) { self.t.prefetch::<false>(h) } else { self.t.prefetch::<true>(h) }
        }
        // Blocks found whose bytes are still to be copied. Leaving the epoch gives up
        // their protection, so `finish` always runs first.
        let mut locs = [0u64; BATCH];
        for i in 0..n {
            let (val, new_bytes) = match &ops[i] {
                Op::Get { .. } => {
                    let (v, vk) = loop {
                        let t = &self.t;
                        let Probe::Found(_, v, m) = t.probe(h[i], K_WORD, |_, _, _| true) else {
                            break if self.moving { self.lookup::<false>(h[i], K_WORD, &[]) } else { (0, 0) };
                        };
                        if t.lay.tag(m) != self.next_tag {
                            break (v, t.lay.vk(m));
                        }
                        // Having read epoch e+1, no later write of ours may commit in e.
                        self.finish(ops, &mut locs);
                        self.refresh();
                    };
                    let Op::Get { out, hit, .. } = &mut ops[i] else { unreachable!() };
                    *hit = vk != V_NONE && !is_buried(false, v, vk);
                    if *hit {
                        if L == 8 && vk == V_WORD {
                            out[..8].copy_from_slice(&v.to_le_bytes());
                        } else if L != 8 && vk == V_LOC && len_of(v) == L {
                            locs[i] = v;
                            prefetch(s.arena.at(v));
                        } else {
                            self.finish(ops, &mut locs);
                            return Err((i, Halt::Shape));
                        }
                    }
                    continue;
                }
                Op::Put { val, .. } if L == 8 => ((u64::from_le_bytes(val[..8].try_into().unwrap()), V_WORD), 0),
                Op::Put { val, .. } => {
                    let Some((loc, bytes)) = self.alloc(L) else {
                        self.finish(ops, &mut locs);
                        return Err((i, Halt::Memory));
                    };
                    // SAFETY: a private block of `L` bytes until the CAS publishes it.
                    std::ptr::copy_nonoverlapping(val.as_ptr(), s.arena.at(loc), L);
                    ((loc, V_LOC), bytes)
                }
                Op::Delete { .. } => ((0, V_NONE), 0),
            };
            loop {
                match self.swap::<false>(h[i], K_WORD, &[], val, new_bytes, |_, _| true) {
                    Step::Done(_) => break,
                    Step::Refresh => {
                        self.finish(ops, &mut locs);
                        self.refresh();
                    }
                    Step::Full => {
                        if val.1 == V_LOC {
                            self.unalloc(val.0);
                        }
                        self.finish(ops, &mut locs);
                        return Err((i, Halt::Room));
                    }
                }
            }
        }
        self.finish(ops, &mut locs);
        Ok(())
    }
    #[inline(always)]
    fn finish<const L: usize>(&self, ops: &mut [Op<L>], locs: &mut [u64; BATCH]) {
        if L == 8 {
            return;
        }
        for (o, loc) in ops.iter_mut().zip(locs) {
            if let (Op::Get { out, .. }, true) = (o, *loc != 0) {
                // SAFETY: still announced in the epoch the locator was read in.
                unsafe { std::ptr::copy_nonoverlapping(self.s.arena.at(*loc), out.as_mut_ptr(), L) };
                *loc = 0;
            }
        }
    }

    /// Epoch of this session's newest write.
    pub fn last_write(&self) -> u64 {
        self.last_write
    }
    /// Block until every write of this session survives a crash.
    pub fn sync(&self) -> Result<(), Error> {
        self.s.wait_durable(self.last_write)
    }

    // ---------------------------------------------------------------- scans

    /// Read the slots of `t` whose keys hash into `from..to`. Call announced.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn read_range(&self, t: &Table, from: u128, to: u128, mut f: impl FnMut(Item, u64)) {
        let lay = &t.lay;
        let (a, b) = (lay.home(from as u64), lay.home((to - 1) as u64));
        // A key sits up to REACH - 1 pockets after its home.
        for p in a..b + REACH {
            let p = p & (t.pockets() - 1);
            for slot in p * 4..p * 4 + 4 {
                let (v, m) = t.load(slot);
                if m == 0 {
                    continue;
                }
                let h = lay.hash_at(p, m);
                if (from..to).contains(&(h as u128)) {
                    f(Item { h, word: v, kk: lay.kk(m) as u8, vk: lay.vk(m) as u8 }, m);
                }
            }
        }
    }
    pub(crate) unsafe fn item_key(&self, i: &Item) -> KeyRef<'_> {
        if i.kk as u64 == K_LONG {
            KeyRef::Long(self.s.arena.record(i.word).0)
        } else {
            KeyRef::Word(i.kk as u64, unmix(i.h) ^ self.seed)
        }
    }
    /// Bytes of an item read in the current announcement, if `keep` likes its key. No
    /// value means it is buried.
    pub(crate) unsafe fn item_bytes(&self, i: &Item, keep: impl FnOnce(&[u8]) -> bool) -> Option<Entry> {
        let a = &self.s.arena;
        let long = i.kk as u64 == K_LONG;
        let word = (unmix(i.h) ^ self.seed).to_le_bytes();
        let key = if long { a.record(i.word).0 } else { unpack(&word, i.kk as u64 == K_WORD) };
        keep(key).then(|| (key.to_vec(), with_value(a, long, i.word, i.vk as u64, |b| b.to_vec())))
    }
    /// Append such an item to `out` if `want` approves its value.
    pub(crate) unsafe fn item_into(&self, i: &Item, out: &mut Entries, want: impl Fn(Option<&[u8]>) -> bool) {
        let a = &self.s.arena;
        let long = i.kk as u64 == K_LONG;
        let word = (unmix(i.h) ^ self.seed).to_le_bytes();
        let key = if long { a.record(i.word).0 } else { unpack(&word, i.kk as u64 == K_WORD) };
        let mut add = |v: Option<&[u8]>| {
            if want(v) {
                out.push(key, v);
            }
        };
        if with_value(a, long, i.word, i.vk as u64, |b| add(Some(b))).is_none() {
            add(None);
        }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.flush_fresh();
        self.heap().close(&self.s.arena);
        self.ctx.taken.store(false, Release);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn find(t: &Table, h: u64, kk: u64) -> Option<(u64, u64)> {
    let Probe::Found(_, v, m) = t.probe(h, kk, |_, _, _| true) else { return None };
    Some((v, t.lay.vk(m)))
}
#[cold]
#[inline(never)]
fn reserve_vec(out: &mut Vec<u8>, need: usize) {
    out.clear();
    out.reserve(need);
}
/// Overwrite `out` with an 8-byte little-endian word without redundant `clear` + `len` stores.
#[inline(always)]
fn write_vec_u64(out: &mut Vec<u8>, w: u64) {
    if out.capacity() < 8 {
        reserve_vec(out, 8);
    }
    // SAFETY: capacity >= 8, `u8` has no Drop.
    unsafe {
        out.as_mut_ptr().cast::<u64>().write_unaligned(w.to_le());
        out.set_len(8);
    }
}
/// Inline AVX2 copy for small/medium values (avoiding indirect GOT calls to glibc `memcpy`
/// and `vzeroupper` transitions on 9..=64-byte values).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn copy_fast_avx2(src: *const u8, dst: *mut u8, n: usize) {
    if n <= 64 {
        if n >= 32 {
            let v0 = _mm256_loadu_si256(src.cast());
            let v1 = _mm256_loadu_si256(src.add(n - 32).cast());
            _mm256_storeu_si256(dst.cast(), v0);
            _mm256_storeu_si256(dst.add(n - 32).cast(), v1);
        } else if n >= 16 {
            let v0 = _mm_loadu_si128(src.cast());
            let v1 = _mm_loadu_si128(src.add(n - 16).cast());
            _mm_storeu_si128(dst.cast(), v0);
            _mm_storeu_si128(dst.add(n - 16).cast(), v1);
        } else if n >= 8 {
            let v0 = src.cast::<u64>().read_unaligned();
            let v1 = src.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(v0);
            dst.add(n - 8).cast::<u64>().write_unaligned(v1);
        } else {
            std::ptr::copy_nonoverlapping(src, dst, n);
        }
    } else {
        std::ptr::copy_nonoverlapping(src, dst, n);
    }
}
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn write_vec_bytes_avx2(out: &mut Vec<u8>, src: &[u8]) {
    let n = src.len();
    if out.capacity() < n {
        reserve_vec(out, n);
    }
    copy_fast_avx2(src.as_ptr(), out.as_mut_ptr(), n);
    out.set_len(n);
}
#[inline(always)]
fn finish_inline_short(w: u64, vk: u64, out: &mut Vec<u8>) -> Found {
    if vk == V_NONE {
        out.clear();
        return Found::Absent;
    }
    if vk == V_WORD {
        write_vec_u64(out, w);
        return Found::Live;
    }
    if w == BURIED {
        out.clear();
        return Found::Buried;
    }
    out.clear();
    out.extend_from_slice(unpack(&w.to_le_bytes(), false));
    Found::Live
}
/// Append a slot's value to `out`.
///
/// # Safety
/// As [`with_value`].
#[inline(always)]
unsafe fn found(a: &crate::arena::Arena, long: bool, word: u64, vk: u64, out: &mut Vec<u8>) -> Found {
    match with_value(a, long, word, vk, |b| out.extend_from_slice(b)) {
        Some(()) => Found::Live,
        None if vk == V_NONE => Found::Absent,
        None => Found::Buried,
    }
}
/// Call `f` with the bytes of a slot's value, unless it has none.
///
/// # Safety
/// The caller must be announced since before the word was read.
#[inline(always)]
unsafe fn with_value<R>(
    a: &crate::arena::Arena,
    long: bool,
    word: u64,
    vk: u64,
    f: impl FnOnce(&[u8]) -> R,
) -> Option<R> {
    Some(match vk {
        V_NONE => return None,
        V_SHORT if is_buried(long, word, vk) => return None,
        V_LOC if long => f(a.record(word).1),
        V_LOC => f(a.bytes(word)),
        _ => f(unpack(&word.to_le_bytes(), vk == V_WORD)),
    })
}

#[inline(always)]
fn prefetch(p: *const u8) {
    // SAFETY: prefetch never faults.
    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast()) }
}

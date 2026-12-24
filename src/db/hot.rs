//! The hot L0 tier: a `kiban-pocket` engine, the sessions the application's threads use
//! it through, and its memory budget. What happens between the tiers is in `tiered`.

use super::tiered::PocketL0Config;
use crate::wal::{DurabilityToken, L0_LANE};
use kiban_pocket::{Config, Cursor, Engine, Session};
pub(super) use kiban_pocket::{Batch, Big, Entries, Entry, Found, Plain};
use std::cell::{Cell, RefCell};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Threads that get a session of their own; the engine has 128 in all and uses a few
/// itself. Further threads share `SHARED` ones.
const LEASES: usize = 96;
const SHARED: usize = 4;
/// A thread looks at the budget itself after this many writes (or bytes / 256).
const CHECK_EVERY: usize = 1024;
/// And after this many while the tier is nearly full.
const CHECK_NEARLY_FULL: usize = 64;
/// From this usage on writers are slowed down, more and more towards 1. Draining is then
/// the limit, and it is better if everybody waits a little than if all wait long.
const NEARLY_FULL: f64 = 0.85;

const OPEN: u8 = 0;
const FULL: u8 = 1;
const FAILED: u8 = 2;

/// A session and how much its user may write before looking at the budget again.
#[repr(C, align(128))]
struct Slot {
    credit: usize,
    s: Session<'static>,
}
#[derive(Clone, Copy)]
struct SlotPtr(*mut Slot);
// SAFETY: a slot is used by whoever took it out of the `free` list under its lock, or
// under the lock of a `shared` one. Nothing in a session is tied to a thread.
unsafe impl Send for SlotPtr {}

/// # Which thread uses which session
/// A thread takes a slot on its first call and keeps it until it exits, so an operation
/// costs one comparison and no atomic. Slots belong to the `Hot`. Threads remember them
/// by the `Hot`'s id, which is never used twice, so a pointer to a dead one is never
/// followed: `Hot` is only dropped when no call is running, and no later call has its id.
type FreeList = Mutex<Vec<SlotPtr>>;
struct Lease {
    id: u64,
    slot: SlotPtr,
    /// Gone if the `Hot` is.
    home: Weak<FreeList>,
}
struct Leases(Vec<Lease>);
impl Drop for Leases {
    fn drop(&mut self) {
        // Destructors that run after this one may still use the database.
        LAST.set((0, std::ptr::null_mut()));
        for l in self.0.drain(..) {
            if let Some(home) = l.home.upgrade() {
                home.lock().unwrap().push(l.slot);
            }
        }
    }
}
thread_local! {
    static LAST: Cell<(u64, *mut Slot)> = const { Cell::new((0, std::ptr::null_mut())) };
    static LEASED: RefCell<Leases> = const { RefCell::new(Leases(Vec::new())) };
}

/// Read by every operation, so nothing that changes may share its cache line.
/// `id` is immutable and `gate` only flips at 100% full or log failure, so co-locating
/// them keeps every hot op to one read-only cache line of `Hot`.
#[repr(C, align(128))]
struct Fast {
    id: u64,
    gate: AtomicU8,
}

pub(super) struct Hot {
    fast: Fast,
    /// Limits of the budget: keys, and bytes outside the table.
    max_keys: usize,
    budget: u64,
    /// Bytes the table takes at least, of the budget.
    table: u64,
    pub drain_at: f64,
    pub drain_to: f64,
    /// Held while entries move to the cold tier; see `Session::drain` for why there
    /// can be only one drain. The cursor spreads evictions evenly.
    pub drain: Mutex<Cursor>,
    /// Why the last drain failed.
    pub error: Mutex<Option<String>>,
    /// In thousandths, how far the cold tier is behind with merging.
    pub behind: AtomicU32,
    pub stop: AtomicBool,
    pub drainer: Mutex<Option<JoinHandle<()>>>,
    free: Arc<FreeList>,
    shared: Vec<Mutex<SlotPtr>>,
    /// Every slot ever made.
    all: Mutex<Vec<SlotPtr>>,
    /// Dropped after `Hot::drop` has freed the sessions, which point into it.
    pub eng: Engine,
}
// SAFETY: the pointers are `SlotPtr`s, see there.
unsafe impl Sync for Hot {}

impl Drop for Hot {
    fn drop(&mut self) {
        for p in self.all.get_mut().unwrap().drain(..) {
            // SAFETY: from `Box::into_raw`; no call is running any more.
            drop(unsafe { Box::from_raw(p.0) });
        }
    }
}

impl Hot {
    pub fn open(dir: &Path, cfg: &PocketL0Config) -> io::Result<Self> {
        let budget = cfg.memory_budget.max(4 << 20);
        // At most half for the table, and that at most half full, so that it never has
        // to grow beyond this. The rest is for what does not fit into it.
        let bits = (budget / 2 / 64).ilog2();
        let (slots, table) = (4usize << bits, 64usize << bits);
        let d = Config::default();
        // With the cold tier in memory the budget is a small part of it all, and the table has
        // its final size at once. Otherwise it is worth it to use all of the budget: the
        // table grows only if there are many small entries, at the expense of large ones.
        let on_disk = cfg.cold_on_disk;
        let start = if on_disk { bits.saturating_sub(3).max(15).min(bits) } else { bits };
        let table = if on_disk { 64usize << start } else { table };
        // What each thread that writes needs for its journals, 32 bytes per entry.
        let journal_cap = if on_disk { (budget >> 13).clamp(4096, d.journal_cap) } else { d.journal_cap };
        // Opening reads it several times, which is slow if it does not fit into memory, and
        // of that the budget should not be more than a quarter or so.
        let journal = if on_disk { (2 * budget as u64).max(32 << 20) } else { u64::MAX };
        let eng = Engine::open(Config {
            path: Some(dir.into()),
            pocket_bits: start.min(d.pocket_bits),
            journal_cap,
            // The engine's own limits are far away: opening with a smaller budget than
            // before must work, and the budget is kept by draining.
            arena_bytes: d.arena_bytes.max(budget.saturating_mul(8)).min(1 << 40),
            interval: cfg.commit_interval,
            huge_pages: cfg.huge_pages,
            retire_cap: ((budget - table) as u64 / 32).clamp(1 << 20, d.retire_cap),
            queue_bytes: (budget / 4).clamp(if on_disk { 4 << 20 } else { 16 << 20 }, d.queue_bytes),
            checkpoint_log_bytes: Some(cfg.journal_checkpoint_bytes.min(journal)),
            ..d
        })?;
        if let Some(parent) = dir.parent() {
            // Else a power failure could take the whole directory away.
            std::fs::File::open(parent)?.sync_all()?;
        }
        static IDS: AtomicU64 = AtomicU64::new(1);
        let mut hot = Self {
            fast: Fast { id: IDS.fetch_add(1, Relaxed), gate: AtomicU8::new(OPEN) },
            max_keys: slots / 2,
            budget: budget as u64,
            table: table as u64,
            drain_at: cfg.drain_at.clamp(0.05, 0.95),
            drain_to: cfg.drain_to.clamp(0.0, 0.9).min(cfg.drain_at),
            drain: Mutex::new(Cursor::in_turns()),
            error: Default::default(),
            behind: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            drainer: Default::default(),
            free: Default::default(),
            shared: Vec::new(),
            all: Default::default(),
            eng,
        };
        hot.shared = (0..SHARED).map(|_| Mutex::new(hot.slot().expect("a new engine has sessions left"))).collect();
        hot.refresh();
        Ok(hot)
    }

    /// A new slot, if there may be more.
    fn slot(&self) -> Option<SlotPtr> {
        // Locked until the slot is in, or many threads at once could take every session
        // the engine has, and leave none for draining.
        let mut all = self.all.lock().unwrap();
        if all.len() >= LEASES + SHARED {
            return None;
        }
        let s = self.eng.try_session()?;
        // SAFETY: only the lifetime changes. A session points to memory the engine keeps
        // at a fixed address, and `Hot::drop` frees all sessions before the engine.
        let s = unsafe { std::mem::transmute::<Session<'_>, Session<'static>>(s) };
        let p = SlotPtr(Box::into_raw(Box::new(Slot { s, credit: CHECK_EVERY })));
        all.push(p);
        Some(p)
    }

    /// Acquire or fetch this thread's leased slot without touching the shared fallback.
    #[cold]
    #[inline(never)]
    fn lease_fast(&self) -> Option<*mut Slot> {
        if let Ok(Some(p)) = LEASED.try_with(|l| self.lease(&mut l.borrow_mut().0)) {
            LAST.set((self.fast.id, p.0));
            return Some(p.0);
        }
        None
    }
    #[cold]
    #[inline(never)]
    fn with_shared<R>(&self, f: impl FnOnce(&mut Slot) -> R) -> R {
        // Too many threads, or this one is on its way out.
        let idle = self.shared.iter().find_map(|s| s.try_lock().ok());
        let mut p = idle.unwrap_or_else(|| self.shared[0].lock().unwrap());
        // SAFETY: we hold its lock.
        f(unsafe { &mut *p.0 })
    }
    /// Run `f` with this thread's session. `f` must not call the database.
    #[inline(always)]
    fn with<R>(&self, f: impl FnOnce(&mut Slot) -> R) -> R {
        let (id, mut p) = LAST.get();
        if id != self.fast.id {
            if let Some(leased) = self.lease_fast() {
                p = leased;
            } else {
                return self.with_shared(f);
            }
        }
        // SAFETY: this thread has the lease on the slot, and `f` does not get here.
        f(unsafe { &mut *p })
    }
    fn lease(&self, held: &mut Vec<Lease>) -> Option<SlotPtr> {
        if let Some(l) = held.iter().find(|l| l.id == self.fast.id) {
            return Some(l.slot);
        }
        // Forget databases that are gone.
        held.retain(|l| l.home.strong_count() > 0);
        let free = self.free.lock().unwrap().pop();
        let slot = free.or_else(|| self.slot())?;
        held.push(Lease { id: self.fast.id, slot, home: Arc::downgrade(&self.free) });
        Some(slot)
    }

    // --------------------------------------------------------------- budget

    /// Share of the budget in use.
    pub fn usage(&self) -> f64 {
        let keys = self.eng.len() as f64 / self.max_keys as f64;
        keys.max(self.eng.arena_live() as f64 / self.max_bytes() as f64)
    }
    /// The part of the budget that is not for the table.
    pub fn max_bytes(&self) -> u64 {
        // A table can be too large for a while, after opening with a smaller budget.
        self.budget - (64 << self.eng.pocket_bits()).clamp(self.table, self.budget / 2)
    }
    /// Memory in use: the table, and the blocks of live and of removed entries.
    pub fn memory(&self) -> u64 {
        (64 << self.eng.pocket_bits()) + self.eng.arena_live() + self.eng.arena_dead()
    }
    /// Open or close the gate for writers. Returns the usage.
    pub fn refresh(&self) -> f64 {
        let used = self.usage();
        let g = if self.eng.failed() { FAILED } else if used >= 1.0 { FULL } else { OPEN };
        if self.fast.gate.load(Relaxed) != g {
            self.fast.gate.store(g, Relaxed);
        }
        if self.eng.arena_dead() > self.max_bytes() / 8 {
            self.eng.sweep();
        }
        used
    }
    /// Wait until the drainer has made room.
    #[cold]
    fn wait_room(&self) -> io::Result<()> {
        loop {
            self.refresh();
            match self.fast.gate.load(Relaxed) {
                OPEN => return Ok(()),
                FAILED => return Err(kiban_pocket::Error::Log.into()),
                _ => {}
            }
            if let Some(e) = &*self.error.lock().unwrap() {
                return Err(io::Error::other(format!("the hot tier is full and cannot be drained: {e}")));
            }
            if let Some(d) = &*self.drainer.lock().unwrap() {
                d.thread().unpark();
            }
            thread::sleep(Duration::from_micros(100));
        }
    }

    // ----------------------------------------------------------- operations

    #[inline(always)]
    fn finish_write(&self, slot: &mut Slot, size: usize) -> io::Result<DurabilityToken> {
        let cost = 1 + (size >> 8);
        if slot.credit <= cost {
            slot.credit = self.look();
        } else {
            slot.credit -= cost;
        }
        Ok(DurabilityToken { lane_id: L0_LANE, lsn: slot.s.last_write() })
    }
    #[inline(always)]
    fn write(
        &self,
        size: usize,
        f: impl FnOnce(&mut Session<'static>) -> Result<(), kiban_pocket::Error>,
    ) -> io::Result<DurabilityToken> {
        if self.fast.gate.load(Relaxed) != OPEN {
            self.wait_room()?;
        }
        self.with(|slot| {
            f(&mut slot.s)?;
            self.finish_write(slot, size)
        })
    }
    /// How much a thread may write before it looks again. Waits first if there is a reason.
    #[cold]
    #[inline(never)]
    fn look(&self) -> usize {
        let full = (self.refresh() - NEARLY_FULL) / (1.0 - NEARLY_FULL);
        let x = full.max(self.behind.load(Relaxed) as f64 / 1e3);
        if x <= 0.0 {
            return CHECK_EVERY;
        }
        let x = x.min(1.0);
        thread::sleep(Duration::from_micros((300.0 * x / (1.05 - x)) as u64));
        CHECK_NEARLY_FULL
    }
    #[inline(always)]
    pub fn put(&self, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        if self.fast.gate.load(Relaxed) != OPEN {
            self.wait_room()?;
        }
        let (id, mut p) = LAST.get();
        if id != self.fast.id {
            if let Some(leased) = self.lease_fast() {
                p = leased;
            } else {
                return self.put_shared(key, value);
            }
        }
        // SAFETY: this thread has the lease on the slot.
        let slot = unsafe { &mut *p };
        slot.s.put(key, value)?;
        self.finish_write(slot, value.len())
    }
    #[cold]
    #[inline(never)]
    fn put_shared(&self, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        self.with_shared(|slot| {
            slot.s.put(key, value)?;
            self.finish_write(slot, value.len())
        })
    }
    #[inline]
    pub fn bury(&self, key: &[u8]) -> io::Result<DurabilityToken> {
        self.write(0, |s| s.bury(key).map(drop))
    }
    /// At most `CHECK_EVERY` pairs.
    pub fn put_batch(&self, pairs: &[(&[u8], &[u8])]) -> io::Result<DurabilityToken> {
        let size = pairs.iter().map(|p| 256 + p.1.len()).sum();
        self.write(size, |s| s.put_batch(pairs))
    }
    #[inline(always)]
    pub fn find(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        let (id, mut p) = LAST.get();
        if id != self.fast.id {
            if let Some(leased) = self.lease_fast() {
                p = leased;
            } else {
                return self.find_shared(key, out);
            }
        }
        // SAFETY: this thread has the lease on the slot.
        unsafe { (*p).s.find_into(key, out) }
    }
    #[cold]
    #[inline(never)]
    fn find_shared(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        self.with_shared(|slot| slot.s.find_into(key, out))
    }
    pub fn find_batch(&self, keys: &[&[u8]], out: &mut Batch) {
        self.with(|slot| slot.s.find_batch(keys, out))
    }
    /// See `Session::keys_from`.
    pub fn keys_from(&self, start: &[u8], end: Option<&[u8]>, max: usize, out: &mut Vec<Vec<u8>>) -> bool {
        self.with(|slot| slot.s.keys_from(start, end, max, out))
    }
    pub fn collect_if(&self, keep: impl FnMut(&[u8]) -> bool) -> Vec<Entry> {
        self.with(|slot| slot.s.collect_if(keep))
    }
    pub fn wait_durable(&self, epoch: u64) -> io::Result<()> {
        Ok(self.eng.wait_durable(epoch)?)
    }
    /// Wait for every write that has returned.
    pub fn sync(&self) -> io::Result<()> {
        self.wait_durable(self.eng.epoch())
    }
    pub fn durable(&self) -> u64 {
        self.eng.durable_epoch()
    }
}

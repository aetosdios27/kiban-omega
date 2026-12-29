//! The pocket L0 tier in front of the ordered index and the WAL ("the cold tier").
//!
//! # Who decides about a key
//! 1. An entry in the hot tier, live or *buried* (deleted), is the truth about its key.
//!    A delete is always written as "buried": merely forgetting the key would bring back
//!    the cold tier's older value.
//! 2. Only a key the hot tier does not know is looked up in the cold tier.
//!
//! # Draining
//! For user keys the cold tier changes only by draining, one drain at a time:
//!
//! 1. copy entries out of the hot tier, and wait until they are durable there;
//! 2. apply them to the cold tier, and sync its WAL lanes;
//! 3. forget each in the hot tier *if it is still what was copied*.
//!
//! So whatever the moment of a crash, a drained entry is still in the hot tier's journal
//! or already durable in the cold tier, usually both, and then the hot one wins. An entry
//! that was overwritten during the drain stays, and shadows the outdated cold copy.
//!
//! A reader that misses in the hot tier may see any later state of the cold one: what is
//! there by then was the key's current value at some moment since the miss. Scans collect
//! the hot entries first for the same reason, as entries only ever move from hot to cold.
//!
//! Lock order: `Hot::drain`, `aux` (keeps index merges away), then a shard's
//! `write_order`, then the WAL's own locks.

use super::hot::{Batch, Entries, Found, Hot};
use super::*;
use crate::wal::{Durability, L0_LANE};
use std::collections::{BinaryHeap, binary_heap::PeekMut};
use std::fs;

const DIR: &str = "pocket-l0";
/// A tier that has been emptied and is being removed.
const DIR_GONE: &str = "pocket-l0.gone";
/// The cold tier, if it is on disk.
const DIR_COLD: &str = "cold";

/// Settings of the pocket L0 tier, see [`KibanOmegaOptions::pocket_l0`].
#[derive(Clone, Debug)]
pub struct PocketL0Config {
    /// Memory for the hot tier, at least 4 MiB. Up to half of it (a power of two) goes to
    /// the table, 32 bytes per key; the rest to keys and values of more than 8 bytes.
    /// While the table is rebuilt, a second one exists for a moment.
    ///
    /// This bounds the hot tier only. The cold tier holds all its keys and values in
    /// memory as well, unless `cold_on_disk` is set.
    pub memory_budget: usize,
    /// Longest a write stays volatile if nobody waits for it, not counting the disk. At
    /// least 80 ms while the disk cannot keep up.
    pub commit_interval: Duration,
    /// Shares of the budget at which draining begins and ends. Writers have to wait only
    /// once all of it is used.
    pub drain_at: f64,
    pub drain_to: f64,
    /// Size of the journal that triggers a checkpoint of the hot tier. With `cold_on_disk`
    /// at most twice the budget, or 32 MiB.
    pub journal_checkpoint_bytes: u64,
    pub huge_pages: bool,
    /// Keep the cold tier on disk, in sorted files that are merged in the background, so
    /// that a store can be larger than memory. What it needs there is some 2 bytes per
    /// key. Reading a key that is neither in the hot tier nor in the page cache then takes
    /// one read of the disk. The store needs up to twice the size of its data.
    ///
    /// Opening a store with this for the first time moves what the ordered index holds to
    /// disk. There is no way back: from then on the store is opened like that whatever
    /// this says, and cannot be opened without the pocket L0 tier.
    ///
    /// Reads panic if the disk fails or a file is damaged, as `get` cannot return errors.
    pub cold_on_disk: bool,
}
impl Default for PocketL0Config {
    fn default() -> Self {
        Self {
            memory_budget: 1 << 30,
            commit_interval: Duration::from_millis(5),
            drain_at: 0.75,
            drain_to: 0.5,
            journal_checkpoint_bytes: 4 << 30,
            huge_pages: true,
            cold_on_disk: false,
        }
    }
}

/// State of the pocket L0 tier.
#[derive(Clone, Copy, Debug)]
pub struct PocketL0Stats {
    /// Live and deleted keys it holds.
    pub entries: usize,
    /// Table plus out-of-line memory in use.
    pub memory_bytes: u64,
    /// Share of the budget, as compared to `drain_at`.
    pub usage: f64,
}

/// Results of [`KibanOmega::get_batch_into`]. Reuse it to avoid allocating.
#[derive(Clone, Debug, Default)]
pub struct ValueBatch {
    hot: Batch,
    /// Results for the keys the hot tier does not know; empty if there are none.
    cold: Vec<Option<Vec<u8>>>,
    len: usize,
}
impl ValueBatch {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The value of key number `i`, if it exists.
    #[inline]
    pub fn get(&self, i: usize) -> Option<&[u8]> {
        match self.cold.get(i) {
            Some(Some(v)) => Some(v),
            _ if i < self.hot.len() => self.hot.get(i),
            _ => None,
        }
    }
}

fn check_key(key: &[u8]) -> io::Result<()> {
    if key.starts_with(COGNITIVE_WAL_PREFIX) || key.starts_with(crate::db::BTX_PREFIX) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "reserved internal key"));
    }
    Ok(())
}
fn hash_of(key: &[u8]) -> u64 {
    hash_key_64(key).max(1)
}

/// Dies here if a test's child process asked for it.
fn crash_point(name: &str) {
    if std::env::var_os("KIBAN_L0_CRASH").is_some_and(|v| v == name) {
        // SAFETY: no pointers involved; the process ends without any cleanup.
        unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    }
}

/// The parts of the database a drain works on, also from its own thread.
struct Cold<B: StorageBackend> {
    wal: Arc<WalEngine<B>>,
    ordered: Arc<[OrderedShardSlot]>,
    aux: Arc<Mutex<ColdAuxiliaryState>>,
    disk: Option<Arc<Disk>>,
}

impl<B: StorageBackend> Cold<B> {
    /// The WAL lane for keys of an ordered shard.
    fn lane(&self, shard: usize) -> u16 {
        (shard % self.wal.num_lanes()) as u16
    }

    /// Delete `keys` (no duplicates), all of shard `at`. `_no_merge` proves that no
    /// index merge is running.
    fn delete(
        &self,
        _no_merge: &ColdAuxiliaryState,
        at: usize,
        keys: Vec<(&[u8], u64)>,
    ) -> io::Result<DurabilityToken> {
        let (slot, home) = (&self.ordered[at], self.lane(at));
        let _write_order = slot.write_order.lock().unwrap();
        // Writers are locked out and merges are not running, so this stays valid.
        let plan = slot.state.read().unwrap().plan_removal(keys);
        // `put_key` lets the caller choose the lane, so older versions can sit in any of
        // them. Each lane gets its own delete, newer than anything it has of the key.
        for lane in 0..self.wal.num_lanes() {
            let mut any = false;
            for (key, hash) in &plan.keys {
                let id = self.wal.with_shard(lane, |st| {
                    let e = st.live_keys.get_hashed(key, *hash)?;
                    // Ranked entries are memories, which are not addressed by key.
                    if e.is_delete || e.rank_metric.is_some() {
                        return None;
                    }
                    Some(st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset()).map(|r| r.0))
                });
                if let Some(id) = id {
                    let id = id.ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "a live key has no record")
                    })?;
                    self.wal.delete(lane as u16, b"kv:", key, id, None)?;
                    any = true;
                }
            }
            // One token can speak for one lane only.
            if any && lane != home as usize {
                self.wal.flush_lane_for_commit(lane as u16)?;
            }
        }
        slot.state.write().unwrap().apply_removal(plan);
        Ok(self.wal.newest_token(home))
    }

    /// Make the cold tier agree with `entries` (no duplicate keys), durably.
    fn apply(&self, no_merge: Option<&ColdAuxiliaryState>, entries: &Entries) -> io::Result<()> {
        if let Some(disk) = &self.disk {
            disk.add(entries, false, || crash_point("drain-written"))?;
            crash_point("drain-synced");
            return Ok(());
        }
        type Work<'a> = (Vec<(&'a [u8], &'a [u8])>, Vec<(&'a [u8], u64)>);
        let mut work: Vec<Work> = vec![Default::default(); self.ordered.len()];
        for (k, v) in entries.iter() {
            let h = hash_of(k);
            let (puts, deletes) = &mut work[shard_of(self.ordered.len(), h)];
            match v {
                Some(v) => puts.push((k, v)),
                None => deletes.push((k, h)),
            }
        }
        let lanes = self.wal.num_lanes();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() / 2);
        let work: Vec<_> = work.into_iter().map(|w| Mutex::new(Some(w))).collect();
        self.each(if entries.len() < 256 { 1 } else { threads }, work.len(), |i| {
            let (puts, deletes) = work[i].lock().unwrap().take().expect("taken once");
            for (k, v) in puts {
                KibanOmega::put_cold(&self.wal, &self.ordered, self.lane(i), k, v)?;
            }
            if !deletes.is_empty() {
                self.delete(no_merge.expect("deletes are only drained with merges locked out"), i, deletes)?;
            }
            Ok(())
        })?;
        crash_point("drain-written");
        self.each(lanes, lanes, |l| self.wal.flush_lane_for_commit(l as u16).map(drop))?;
        crash_point("drain-synced");
        Ok(())
    }

    /// Run `f(0..n)` on up to `threads` threads; returns some error if there was one.
    fn each(&self, threads: usize, n: usize, f: impl Fn(usize) -> io::Result<()> + Sync) -> io::Result<()> {
        if threads <= 1 {
            return (0..n).try_for_each(f);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    return Ok(());
                }
                f(i)?;
            }
        };
        std::thread::scope(|s| {
            let all: Vec<_> = (0..threads.min(n)).map(|_| s.spawn(work)).collect();
            all.into_iter().try_for_each(|t| t.join().expect("a drain worker panicked"))
        })
    }

    /// The first `most` pairs with keys from `start` on and before `end`, in order.
    fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        if let Some(disk) = &self.disk {
            return disk.range(start, end, most);
        }
        // Keys are spread evenly over the shards, so each has about its share of the result.
        // Merge them, and go back only to a shard that turns out to have more. That also
        // keeps the time short for which writers have to wait for a shard.
        let read = |shard: usize, from: &[u8], need: usize| {
            let share = need / self.ordered.len();
            let ask = (share + 2 * share.isqrt() + 4).min(need).min(MAX_CHUNK);
            let mut rows = Vec::with_capacity(ask);
            self.ordered[shard].state.read().unwrap().range(from, end, ask, &mut rows);
            Chunk { shard, more: rows.len() == ask, rows: rows.into_iter() }
        };
        let mut out = Vec::new();
        if most == 0 {
            return out;
        }
        let mut heads = BinaryHeap::with_capacity(self.ordered.len());
        for shard in 0..self.ordered.len() {
            let mut chunk = read(shard, start, most);
            heads.extend(chunk.rows.next().map(|row| Head { row, chunk }));
        }
        while let Some(mut head) = heads.peek_mut() {
            let (k, v) = &head.row;
            out.push((k.to_vec(), v.to_vec()));
            if out.len() == most {
                break;
            }
            let mut next = head.chunk.rows.next();
            if next.is_none() && head.chunk.more {
                let after = [&head.row.0[..], &[0]].concat();
                head.chunk = read(head.chunk.shard, &after, most - out.len());
                next = head.chunk.rows.next();
            }
            match next {
                Some(row) => head.row = row,
                None => drop(PeekMut::pop(head)),
            }
        }
        out
    }
}

/// The most rows to copy out of a shard under its lock at a time.
const MAX_CHUNK: usize = 256;

/// Consecutive rows of a shard.
struct Chunk {
    shard: usize,
    /// Whether the shard may have more in the range.
    more: bool,
    rows: std::vec::IntoIter<(SharedBytes, SharedBytes)>,
}

/// The next row of a shard, and what follows it. The greatest is the one with the first key.
struct Head {
    row: (SharedBytes, SharedBytes),
    chunk: Chunk,
}
impl Ord for Head {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.row.0.cmp(&self.row.0)
    }
}
impl PartialOrd for Head {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Head {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Head {}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod drain {
    use super::*;
    use kiban_pocket::{BatchSize, Cursor};
    use std::sync::atomic::Ordering::*;

    impl<B: StorageBackend> Cold<B> {
        /// Move entries out of the hot tier: all there are now, or as many as it takes to
        /// get down to `target`, those first that have not been written for long.
        pub fn drain(&self, hot: &Hot, target: Option<f64>) -> io::Result<u64> {
            let mut at = hot.drain.lock().unwrap();
            let mut s = hot.eng.session();
            // A batch becomes a file, so on disk they should not be too small, yet small
            // enough that draining frees hot memory frequently and keeps peak RSS low.
            let batch = match self.disk {
                Some(_) => {
                    let bytes = hot.max_bytes().div_ceil(6).clamp(1 << 20, 24 << 20) as usize;
                    BatchSize { entries: 1 << 20, bytes, least: bytes / 2 }
                }
                None => BatchSize { entries: 16384, bytes: 16 << 20, least: 0 },
            };
            let Some(target) = target else {
                let aux = self.aux.lock().unwrap();
                let batch = BatchSize { least: 0, ..batch };
                return s.drain(&mut Default::default(), 0, batch, |_| true, || true, |e| self.apply(Some(&aux), e));
            };
            let mut moved = 0;
            let old = hot.eng.idle_horizon();
            for idle in [old, old / 8, 0] {
                let batch = BatchSize { least: if idle == 0 { 0 } else { batch.least }, ..batch };
                // Deletes need index merges to pause. Rather than wait for a running one,
                // leave them, unless there is nothing else.
                let aux = if idle == 0 { Some(self.aux.lock().unwrap()) } else { self.aux.try_lock().ok() };
                let deletes = aux.is_some();
                // Once more than it has parts, as the first pass may start anywhere.
                for _ in 0..=Cursor::PASSES {
                    if hot.refresh() <= target || hot.stop.load(Relaxed) {
                        return Ok(moved);
                    }
                    let batch_start = std::cell::Cell::new(std::time::Instant::now());
                    let batch_bytes = std::cell::Cell::new(0usize);
                    hot.drain_begin();
                    let drain_res = s.drain(
                        &mut at,
                        idle,
                        batch,
                        |v| v.is_some() || deletes,
                        || {
                            let drained = batch_bytes.replace(0);
                            if drained > 0 {
                                hot.note_drain(drained, batch_start.get().elapsed());
                            }
                            batch_start.set(std::time::Instant::now());
                            self.tell_behind(hot);
                            let more = hot.refresh() > target && !hot.stop.load(Relaxed);
                            if more {
                                hot.drain_begin();
                            }
                            more
                        },
                        |e| {
                            batch_bytes.set(e.bytes());
                            self.apply(aux.as_deref(), e)
                        },
                    );
                    let drained = batch_bytes.replace(0);
                    hot.note_drain(drained, batch_start.get().elapsed());
                    moved += drain_res?;
                }
            }
            Ok(moved)
        }

        /// Writers slow down when the disk tier cannot keep up.
        fn tell_behind(&self, hot: &Hot) {
            if let Some(d) = &self.disk {
                hot.behind.store((d.behind() * 1e3) as u32, Relaxed);
            }
        }

        /// Body of the thread that keeps the hot tier within its budget.
        pub fn keep_drained(&self, hot: &Hot) {
            struct Gone<'a>(&'a Hot);
            impl Drop for Gone<'_> {
                fn drop(&mut self) {
                    if std::thread::panicking() {
                        // Or writers would wait for room for ever.
                        *self.0.error.lock().unwrap() = Some("the drain thread panicked".into());
                    }
                }
            }
            let _gone = Gone(hot);
            while !hot.stop.load(Acquire) {
                self.tell_behind(hot);
                if hot.refresh() < hot.drain_at {
                    std::thread::park_timeout(Duration::from_millis(1));
                    continue;
                }
                let r = self.drain(hot, Some(hot.drain_to));
                let failed = r.is_err();
                *hot.error.lock().unwrap() = r.err().map(|e| e.to_string());
                if failed {
                    std::thread::park_timeout(Duration::from_millis(50));
                }
            }
        }
    }

    impl<B: StorageBackend> KibanOmega<B> {
        /// Last step of opening: bring up the hot tier, or empty one left by a run that had it.
        pub(in crate::db) fn open_hot(&mut self) -> io::Result<()> {
            let dir = self.wal.backend().checkpoint_dir().map(Path::to_path_buf);
            let Some(dir) = dir else {
                return match self.opts.pocket_l0 {
                    None => Ok(()),
                    Some(_) => Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "the pocket L0 tier needs a backend with a directory",
                    )),
                };
            };
            let (path, gone, on_disk) = (dir.join(DIR), dir.join(DIR_GONE), dir.join(DIR_COLD));
            if on_disk.exists() || self.opts.pocket_l0.as_ref().is_some_and(|c| c.cold_on_disk) {
                let Some(cfg) = &self.opts.pocket_l0 else {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "the store has a cold tier on disk, and needs the pocket L0 tier to be opened",
                    ));
                };
                // Size the user-space verified-block SIEVE cache proportionally to the hot budget
                // so hot blocks bypass syscalls and checksums without starving Linux page cache.
                let cache_bytes = (cfg.memory_budget / 8).clamp(4 << 20, 32 << 20);
                let disk = Disk::open_with_cache(&on_disk, cache_bytes)?;
                self.move_to_disk(&disk)?;
                self.disk = Some(Arc::new(disk));
            }
            if gone.exists() {
                fs::remove_dir_all(&gone)?;
            }
            if let Some(cfg) = &self.opts.pocket_l0 {
                let hot = Arc::new(Hot::open(&path, cfg)?);
                let (cold, h) = (self.cold(), hot.clone());
                let t = std::thread::Builder::new().name("kiban-drain".into());
                let handle = t.spawn(move || cold.keep_drained(&h))?;
                let _ = hot.drainer_thread.set(handle.thread().clone());
                *hot.drainer.lock().unwrap() = Some(handle);
                self.hot = Some(hot);
            } else if path.exists() {
                let hot = Hot::open(&path, &PocketL0Config::default())?;
                self.cold().drain(&hot, None)?;
                drop(hot);
                // Everything is in the cold tier now. The rename makes a crash while
                // deleting the files harmless.
                fs::rename(&path, &gone)?;
                fs::File::open(&dir)?.sync_all()?;
                fs::remove_dir_all(&gone)?;
            }
            Ok(())
        }

        /// Move what the ordered index holds to the disk. All of it is older than what the
        /// disk has. A crash in between is no problem: the next open goes on.
        fn move_to_disk(&self, disk: &Disk) -> io::Result<()> {
            let aux = self.aux.lock().unwrap();
            let cold = self.cold();
            for at in 0..self.ordered.len() {
                let mut pairs = Vec::new();
                self.ordered[at].state.read().unwrap().range(&[], None, usize::MAX, &mut pairs);
                pairs.retain(|(k, _)| {
                    !k.starts_with(COGNITIVE_WAL_PREFIX) && !k.starts_with(crate::db::BTX_PREFIX)
                });
                if pairs.is_empty() {
                    continue;
                }
                let mut v = Vec::new();
                let mut new = Entries::default();
                for (k, value) in &pairs {
                    if disk.find(k, &mut v) == Found::Absent {
                        new.push(k, Some(value));
                    }
                }
                disk.add(&new, true, || ())?;
                cold.delete(&aux, at, pairs.iter().map(|(k, _)| (&k[..], hash_of(k))).collect())?;
            }
            let lanes = self.wal.num_lanes();
            cold.each(lanes, lanes, |l| self.wal.flush_lane_for_commit(l as u16).map(drop))
        }

        pub(in crate::db) fn close_hot(&mut self) {
            if let Some(hot) = self.hot.take() {
                hot.stop.store(true, Release);
                let t = hot.drainer.lock().unwrap().take();
                if let Some(t) = t {
                    t.thread().unpark();
                    let _ = t.join();
                }
                debug_assert_eq!(Arc::strong_count(&hot), 1);
            }
        }

        /// While the guard lives, nothing moves between the tiers.
        pub(in crate::db) fn hold_drains(&self) -> Option<impl Drop + '_> {
            Some(self.hot.as_ref()?.drain.lock().unwrap())
        }

        pub(in crate::db) fn relieve_hot(&self) -> io::Result<()> {
            match &self.hot {
                Some(hot) if hot.usage() >= hot.drain_at => {
                    self.cold().drain(hot, Some(hot.drain_to)).map(drop)
                }
                _ => Ok(()),
            }
        }

        /// Move everything the pocket L0 tier holds now to the cold tier, then checkpoint the
        /// former, which cuts its journal. Writers keep running, and what they write
        /// meanwhile may stay. Returns the number of entries moved; 0 without such a tier.
        pub fn drain_to_cold(&self) -> io::Result<u64> {
            let Some(hot) = &self.hot else { return Ok(0) };
            let n = self.cold().drain(hot, None)?;
            hot.eng.checkpoint()?;
            Ok(n)
        }

        pub fn pocket_l0_stats(&self) -> Option<PocketL0Stats> {
            let h = self.hot.as_ref()?;
            Some(PocketL0Stats { entries: h.eng.len(), memory_bytes: h.memory(), usage: h.usage() })
        }
        /// `None` if the cold tier is in memory, see [`PocketL0Config::cold_on_disk`].
        pub fn disk_stats(&self) -> Option<DiskStats> {
            Some(self.disk.as_ref()?.stats())
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl<B: StorageBackend> KibanOmega<B> {
    pub(super) fn open_hot(&mut self) -> io::Result<()> {
        if let Some(cfg) = &self.opts.pocket_l0 {
            self.hot = Some(Arc::new(Hot::open(Path::new(DIR), cfg)?));
        }
        let left = self.wal.backend().checkpoint_dir().is_some_and(|d| d.join(DIR).exists());
        if left {
            let _ = (DIR_GONE, fs::exists(DIR_GONE));
            return Err(io::Error::new(io::ErrorKind::Unsupported, "the store has a pocket L0 tier"));
        }
        Ok(())
    }
    pub(super) fn close_hot(&mut self) {}
    pub(super) fn hold_drains(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        None
    }
    pub(super) fn relieve_hot(&self) -> io::Result<()> {
        Ok(())
    }
    pub fn drain_to_cold(&self) -> io::Result<u64> {
        Ok(0)
    }
    pub fn pocket_l0_stats(&self) -> Option<PocketL0Stats> {
        None
    }
    pub fn disk_stats(&self) -> Option<DiskStats> {
        None
    }
}

/// Keys and values as bytes, with deletes. All of this works with and without the pocket
/// L0 tier; with it, `put` and `delete` are far cheaper.
impl<B: StorageBackend> KibanOmega<B> {
    fn cold(&self) -> Cold<B> {
        Cold { wal: self.wal.clone(), ordered: self.ordered.clone(), aux: self.aux.clone(), disk: self.disk.clone() }
    }

    #[inline(always)]
    pub(super) fn put_hot(hot: &Hot, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        // What the WAL cannot hold could never be drained.
        WalRecord::validate_slices(None, b"kv:", key, None, value)?;
        hot.put(key, value)
    }

    /// Set `key` to `value`. Visible at once; durable when [`Self::wait_durable`] says so.
    #[inline]
    pub fn put(&self, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        check_key(key)?;
        if let Some(hot) = &self.hot {
            return Self::put_hot(hot, key, value);
        }
        let shard = shard_of(self.ordered.len(), hash_of(key));
        self.put_ordered((shard % self.opts.num_lanes) as u16, key, value)
    }

    /// Remove the search record of a memory, if there is one under this key, and have the next
    /// compaction take it off the disk. `_no_merge` keeps out compactions and other deletes.
    pub(super) fn erase_sidecar(&self, _no_merge: &ColdAuxiliaryState, key: &[u8]) -> io::Result<()> {
        let (hash, lanes) = (hash_of(key), self.wal.num_lanes());
        let home = CognitiveRecord::agent_of_wal_key(key).map(|agent| agent as usize % lanes);
        for lane in 0..lanes {
            let id = self.wal.with_shard(lane, |st| {
                let e = st.live_keys.get_hashed(key, hash).filter(|e| !e.is_delete)?;
                Some(st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset()).map(|r| r.0))
            });
            let Some(id) = id else { continue };
            let id = id.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "a live key has no record"))?;
            self.wal.erase(lane as u16, b"kv:", key, id, None)?;
            // What follows goes to the memory's own lane, and must not reach the disk before this.
            if Some(lane) != home {
                self.wal.flush_lane_for_commit(lane as u16)?;
            }
        }
        Ok(())
    }

    /// Remove `key`. Without the pocket L0 tier this rebuilds one of the index's shards,
    /// and waits for a running compaction.
    #[inline]
    pub fn delete(&self, key: &[u8]) -> io::Result<DurabilityToken> {
        check_key(key)?;
        if let Some(hot) = &self.hot {
            WalRecord::validate_slices(None, b"kv:", key, None, &[])?;
            return hot.bury(key);
        }
        let hash = hash_of(key);
        let aux = self.aux.lock().unwrap();
        self.cold().delete(&aux, shard_of(self.ordered.len(), hash), vec![(key, hash)])
    }

    /// Current value of `key`.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.get_key(key)
    }

    /// Like [`Self::get`], into a buffer whose content is replaced. False if there is no value.
    #[inline]
    pub fn get_into(&self, key: &[u8], out: &mut Vec<u8>) -> bool {
        if let Some(hot) = &self.hot {
            match hot.find(key, out) {
                Found::Live => return true,
                Found::Buried => return false,
                Found::Absent => {}
            }
        }
        self.get_into_cold(key, out)
    }
    #[cold]
    #[inline(never)]
    fn get_into_cold(&self, key: &[u8], out: &mut Vec<u8>) -> bool {
        if let Some(disk) = &self.disk {
            match disk.find(key, out) {
                Found::Live => return true,
                Found::Buried => return false,
                Found::Absent => {}
            }
        }
        out.clear();
        let hash = hash_of(key);
        let shard = self.ordered[self.ordered_idx(hash)].state.read().unwrap();
        shard.get_shared_hashed(key, hash).map(|v| out.extend_from_slice(v)).is_some()
    }

    /// Set all of `pairs`, in order, though not atomically. The token covers all of them.
    pub fn put_batch(&self, pairs: &[(&[u8], &[u8])]) -> io::Result<DurabilityToken> {
        let mut last = DurabilityToken { lane_id: 0, lsn: 0 };
        for (k, v) in pairs {
            check_key(k)?;
            WalRecord::validate_slices(None, b"kv:", k, None, v)?;
        }
        if let Some(hot) = &self.hot {
            for c in pairs.chunks(256) {
                last = hot.put_batch(c)?;
            }
            return Ok(last);
        }
        // Several lanes; make all but one of them durable so that one token is enough.
        let mut lanes = 0u64;
        for (k, v) in pairs {
            last = self.put(k, v)?;
            lanes |= 1 << last.lane_id;
        }
        for l in (0..self.opts.num_lanes as u16).filter(|&l| lanes >> l & 1 == 1 && l != last.lane_id) {
            self.wal.flush_lane_for_commit(l)?;
        }
        Ok(last)
    }

    /// Current values of `keys`, each read on its own: with the pocket L0 tier, writes may
    /// fall between them, even between two reads of the same key.
    pub fn get_batch(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        self.get_batch_pipelined(keys)
    }
    pub(super) fn get_batch_tiered(&self, _: &Hot, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        let mut b = ValueBatch::default();
        self.get_batch_into(keys, &mut b);
        (0..keys.len()).map(|i| b.get(i).map(<[u8]>::to_vec)).collect()
    }
    /// Like [`Self::get_batch`]; allocates nothing for keys in the pocket L0 tier once
    /// `out` has grown to size.
    pub fn get_batch_into(&self, keys: &[&[u8]], out: &mut ValueBatch) {
        out.len = keys.len();
        out.cold.clear();
        let Some(hot) = &self.hot else {
            out.hot = Batch::default();
            out.cold = self.get_batch_cold(keys);
            return;
        };
        hot.find_batch(keys, &mut out.hot);
        let missing: Vec<usize> = (0..keys.len()).filter(|&i| out.hot.found(i) == Found::Absent).collect();
        if !missing.is_empty() {
            let ask: Vec<&[u8]> = missing.iter().map(|&i| keys[i]).collect();
            out.cold.resize(keys.len(), None);
            let found = match &self.disk {
                Some(disk) => disk.get_batch(&ask),
                None => self.get_batch_cold(&ask),
            };
            for (i, v) in missing.into_iter().zip(found) {
                out.cold[i] = v;
            }
        }
    }

    /// Turn a description of the cold tier into one of the whole store. Needs
    /// `hold_drains`, so that no entry is counted in both or neither.
    pub(super) fn overlay_hot(&self, snap: &mut EngineSnapshot) {
        let Some(hot) = &self.hot else { return };
        if let Some(disk) = &self.disk {
            let mut buf = Vec::new();
            disk.each(|k, v| {
                if hot.find(k, &mut buf) == Found::Absent {
                    snap.lthash.insert_kv(k, v);
                    snap.syndrome.toggle(hash_of(k));
                    snap.live_keys += 1;
                }
            });
        }
        for (key, new) in hot.collect_if(|_| true) {
            let hash = hash_of(&key);
            let shard = self.ordered[self.ordered_idx(hash)].state.read().unwrap();
            let old = shard.get_shared_hashed(&key, hash);
            if let Some(old) = old {
                let mut lt = LtHash::zero();
                lt.insert_kv(&key, old);
                snap.lthash.sub_assign(&lt);
            }
            if let Some(new) = &new {
                snap.lthash.insert_kv(&key, new);
            }
            if old.is_some() != new.is_some() {
                snap.syndrome.toggle(hash);
                snap.live_keys = if new.is_some() { snap.live_keys + 1 } else { snap.live_keys - 1 };
            }
        }
    }

    /// The first `limit` pairs, in key order, from `start` on and before `end`.
    ///
    /// Sees every write that had returned before the call. Writes during the scan may or may
    /// not be seen, each on its own: this is not a snapshot. The first scan with a pocket L0
    /// tier reads its whole table, and from then on the tier keeps its keys in order, for
    /// some 16 bytes each.
    pub fn scan(&self, start: &[u8], end: Option<&[u8]>, limit: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        let (mut from, mut out) = (start.to_vec(), Vec::new());
        let (mut keys, mut values, mut most) = (Vec::new(), Batch::default(), 4096);
        while out.len() < limit {
            // First hot, then cold, see the module's documentation.
            let want = limit - out.len();
            let mut done = true;
            if let Some(hot) = &self.hot {
                done = hot.keys_from(&from, end, want.saturating_add(16).min(most), &mut keys);
                hot.find_batch(&keys.iter().map(|k| &k[..]).collect::<Vec<_>>(), &mut values);
            }
            // Up to here we know all hot keys.
            let next = (!done).then(|| [keys.last().expect("else there is no end"), &[0][..]].concat());
            // Each hot entry can hide one cold one, so this is enough for `want` results.
            let cold = self.cold().range(&from, next.as_deref().or(end), want.saturating_add(keys.len()));
            let cold = cold.into_iter().filter(|(k, _)| {
                !k.starts_with(COGNITIVE_WAL_PREFIX) && !k.starts_with(crate::db::BTX_PREFIX)
            });
            let mut cold = cold.peekable();
            for (i, k) in keys.drain(..).enumerate() {
                let found = values.found(i);
                if found == Found::Absent {
                    // It has moved to the cold tier, or is gone.
                    continue;
                }
                while out.len() < limit
                    && let Some(c) = cold.next_if(|c| c.0 < k)
                {
                    out.push(c);
                }
                if out.len() == limit {
                    return out;
                }
                cold.next_if(|c| c.0 == k);
                out.extend(values.get(i).map(|v| (k, v.to_vec())));
            }
            let room = limit - out.len();
            out.extend(cold.take(room));
            match next {
                Some(n) => from = n,
                None => break,
            }
            most = (most * 2).min(1 << 18);
        }
        out
    }
    /// The first `limit` pairs, in key order, whose keys start with `prefix`.
    pub fn scan_prefix(&self, prefix: &[u8], limit: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        // The smallest key after all of those: drop trailing 0xFF, then add one.
        let mut end = prefix.to_vec();
        while end.last() == Some(&0xff) {
            end.pop();
        }
        if let Some(b) = end.last_mut() {
            *b += 1;
        }
        self.scan(prefix, (!end.is_empty()).then_some(&end), limit)
    }

    /// Block until the write behind `token` survives a crash.
    pub fn wait_durable(&self, token: DurabilityToken) -> io::Result<GateWaitStats> {
        if token.lane_id != L0_LANE {
            return Ok(self.wal.wait_durable(token));
        }
        let t0 = std::time::Instant::now();
        // Without the tier, opening has moved all it had to the cold one, durably.
        let was_already_durable = self.is_durable(token);
        if let (false, Some(hot)) = (was_already_durable, &self.hot) {
            hot.wait_durable(token.lsn)?;
        }
        Ok(GateWaitStats { was_already_durable, wait_duration: t0.elapsed(), fsync_to_release: Duration::ZERO })
    }
    /// Block until the write behind `token`, and every earlier one of its lane, survives what
    /// `durability` says. With [`Durability::Normal`] this is a write to the page cache and does
    /// not wait for the disk, not even while another write is being synced.
    ///
    /// Writes to the pocket L0 tier are always [`Durability::Full`].
    pub fn commit(&self, token: DurabilityToken, durability: Durability) -> io::Result<()> {
        if durability == Durability::Normal && token.lane_id != L0_LANE {
            return self.wal.wait_written(token);
        }
        self.wait_durable(token).map(drop)
    }
    pub fn is_durable(&self, token: DurabilityToken) -> bool {
        if token.lane_id != L0_LANE {
            return self.wal.is_durable(token);
        }
        self.hot.as_ref().is_none_or(|h| h.durable() >= token.lsn)
    }
    /// Panics if the hot tier's journal has failed: the output must not be released, and
    /// waiting longer is of no use.
    pub(super) fn wait_durable_causal(&self, causal: &CausalTokenVec) -> GateWaitStats {
        let mut wal = *causal;
        let epoch = std::mem::take(&mut wal.lsns[L0_LANE as usize]);
        let mut stats = self.wal.wait_durable_causal(&wal);
        if epoch > 0 {
            let token = DurabilityToken { lane_id: L0_LANE, lsn: epoch };
            let hot = self.wait_durable(token).expect("the pocket L0 journal has failed");
            stats.was_already_durable &= hot.was_already_durable;
            stats.wait_duration += hot.wait_duration;
        }
        stats
    }
    /// Make everything in the hot tier durable, and add it to `frontier`.
    pub(super) fn sync_hot(&self, mut frontier: DurableFrontier) -> io::Result<DurableFrontier> {
        if let Some(hot) = &self.hot {
            hot.sync()?;
            frontier.lane_lsns.resize(L0_LANE as usize + 1, 0);
            frontier.lane_lsns[L0_LANE as usize] = hot.durable();
        }
        Ok(frontier)
    }
}

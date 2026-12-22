//! The cold tier on disk, for more data than fits in memory.
//!
//! It is a list of *runs*: files of sorted entries that never change once written. Each
//! drain of the hot tier adds one, and a thread merges neighbours in age so that there
//! are never many. A key's newest entry counts; an entry without a value says that the
//! key was deleted, and goes once nothing older is left for it to hide.
//!
//! In memory stay, per run, the first key of each block of 4 KiB and a filter of 12 bits
//! per key that spares nearly every read of a run without the key. So a lookup reads one
//! block, or none if the key does not exist. Everything else is up to the page cache.
//!
//! # Crashes
//! `MANIFEST` names the runs, and is replaced by renaming a new one over it. A run is on
//! disk before the manifest names it, and is deleted only after a manifest without it is.
//! Files it does not name are left-overs, and are removed when opening.
//!
//! # File format
//! Blocks, index, filter, footer. A block is `[key len: u32][value len: u32][key][value]`
//! again and again, with length `u32::MAX` for no value. Whatever is read is checked
//! against a hash: a block's is in the index, that of index and filter in the footer, and
//! the footer's in the manifest.

use super::hot::Entry;
use super::*;
use std::fs::{self, File};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::thread::JoinHandle;

const BLOCK: usize = 4096;
const GONE: u32 = u32::MAX;
const MAGIC: &[u8; 8] = b"KIBANRUN";
const FOOTER: usize = 8 * 6 + 32;
/// Merge as soon as this many neighbours are of similar size.
const FEW: usize = 4;
/// Merge anyway from this many runs on. From twice as many on writers are slowed down, more
/// and more, and at `MOST` drains have to wait.
const MANY: usize = 12;
const MOST: usize = 4 * MANY;
/// One of them leaves merges of more than `LARGE` bytes to the others, so that small ones
/// never have to wait until a large one is done.
const MERGERS: usize = 3;
const LARGE: u64 = 256 << 20;
/// Bytes to write between syncs: one large sync would hold up the log's small ones.
const SYNC_EVERY: usize = 16 << 20;

type Pair = (Vec<u8>, Vec<u8>);
type Digest = [u8; 32];

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("the disk tier is damaged: {what}"))
}
/// Lookups have no way to say that they failed. To say that the key does not exist
/// would be a lie, and whoever relies on it might destroy more.
fn must<T>(r: io::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("kiban: cannot read the disk tier: {e}"))
}
fn short_hash(b: &[u8]) -> u64 {
    u64::from_le_bytes(blake3::hash(b).as_bytes()[..8].try_into().unwrap())
}
fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

// ---------------------------------------------------------------- filter

/// A Bloom filter in blocks of 256 bits: one bit in each of eight words of one block.
#[derive(Default)]
struct Filter(Vec<[u32; 8]>);
impl Filter {
    fn new(keys: usize) -> Self {
        Self(vec![[0; 8]; (keys * 12).div_ceil(256).max(1)])
    }
    fn place(&self, hash: u64) -> (usize, [u32; 8]) {
        const SALT: [u32; 8] =
            [0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947, 0x5c6bfb31];
        // The shard number of the tier in memory is made of the same bits.
        let h = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ hash >> 32;
        let at = (((h >> 32) * self.0.len() as u64) >> 32) as usize;
        (at, SALT.map(|s| 1 << ((h as u32).wrapping_mul(s) >> 27)))
    }
    fn add(&mut self, hash: u64) {
        let (at, bits) = self.place(hash);
        self.0[at].iter_mut().zip(bits).for_each(|(w, b)| *w |= b);
    }
    fn may_have(&self, hash: u64) -> bool {
        let (at, bits) = self.place(hash);
        self.0[at].iter().zip(bits).all(|(w, b)| w & b != 0)
    }
}

// ----------------------------------------------------------------- index

struct Place {
    at: u64,
    len: u32,
    /// Where the block's first key ends in `keys`.
    key_end: u32,
    hash: u64,
}
#[derive(Default)]
struct Index {
    blocks: Vec<Place>,
    keys: Vec<u8>,
}
impl Index {
    fn key(&self, i: usize) -> &[u8] {
        let from = if i == 0 { 0 } else { self.blocks[i - 1].key_end as usize };
        &self.keys[from..self.blocks[i].key_end as usize]
    }
    /// The only block that can hold `key`.
    fn find(&self, key: &[u8]) -> Option<usize> {
        let (mut a, mut b) = (0, self.blocks.len());
        while a < b {
            let m = (a + b) / 2;
            if self.key(m) <= key { a = m + 1 } else { b = m }
        }
        a.checked_sub(1)
    }
}

// ------------------------------------------------------------------ runs

struct Run {
    id: u64,
    file: File,
    path: PathBuf,
    /// Hash of the footer.
    digest: Digest,
    index: Index,
    filter: Filter,
    last: Vec<u8>,
    entries: u64,
    bytes: u64,
    /// No manifest names it any more: remove the file with the last reader.
    dead: AtomicBool,
}
impl Drop for Run {
    fn drop(&mut self) {
        if *self.dead.get_mut() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// The entry at `*at`, which is moved past it.
fn entry<'a>(b: &'a [u8], at: &mut usize) -> io::Result<(&'a [u8], Option<&'a [u8]>)> {
    let head = b.get(*at..*at + 8).ok_or_else(|| bad("a block ends early"))?;
    let (k, v) = (get_u32(head, 0) as usize, get_u32(head, 4));
    let vl = if v == GONE { 0 } else { v as usize };
    let body = b.get(*at + 8..*at + 8 + k + vl).ok_or_else(|| bad("an entry is too long"))?;
    *at += 8 + k + vl;
    Ok((&body[..k], (v != GONE).then_some(&body[k..])))
}

impl Run {
    fn path(dir: &Path, id: u64) -> PathBuf {
        dir.join(format!("{id:016x}.run"))
    }
    fn open(dir: &Path, id: u64, digest: Digest) -> io::Result<Self> {
        let path = Self::path(dir, id);
        let file = File::open(&path)?;
        let bytes = file.metadata()?.len();
        let mut foot = [0; FOOTER];
        file.read_exact_at(&mut foot, bytes.checked_sub(FOOTER as u64).ok_or_else(|| bad("a run is too short"))?)?;
        if *blake3::hash(&foot).as_bytes() != digest || &foot[..8] != MAGIC {
            return Err(bad("a run has the wrong footer"));
        }
        let [at, blocks, keys, words, entries] = [1, 2, 3, 4, 5].map(|i| get_u64(&foot, i * 8));
        let (places, keys) = (blocks as usize * 24, keys as usize);
        let mut meta = vec![0; (bytes - FOOTER as u64 - at) as usize];
        file.read_exact_at(&mut meta, at)?;
        if blake3::hash(&meta).as_bytes()[..] != foot[48..] || places + keys + words as usize * 32 > meta.len() {
            return Err(bad("the index of a run is wrong"));
        }
        let index = Index {
            blocks: meta[..places]
                .as_chunks::<24>()
                .0
                .iter()
                .map(|b| Place { at: get_u64(b, 0), len: get_u32(b, 8), key_end: get_u32(b, 12), hash: get_u64(b, 16) })
                .collect(),
            keys: meta[places..places + keys].to_vec(),
        };
        let rest = &meta[places + keys..];
        let (filter, last) = rest.split_at(words as usize * 32);
        let filter = Filter(filter.as_chunks::<32>().0.iter().map(|b| std::array::from_fn(|i| get_u32(b, i * 4))).collect());
        // SAFETY: only a hint. Whoever reads on asks for more himself.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        let last = last.to_vec();
        Ok(Self { id, file, path, digest, index, filter, last, entries, bytes, dead: AtomicBool::new(false) })
    }
    /// Read blocks `from..to`, which are neighbours, and check them.
    fn read(&self, from: usize, to: usize, buf: &mut Vec<u8>) -> io::Result<()> {
        let b = &self.index.blocks[from..to];
        let (at, last) = (b[0].at, &b[b.len() - 1]);
        buf.clear();
        buf.resize((last.at + last.len as u64 - at) as usize, 0);
        self.file.read_exact_at(buf, at)?;
        for p in b {
            if short_hash(&buf[(p.at - at) as usize..][..p.len as usize]) != p.hash {
                return Err(bad(&format!("a block of {} is wrong", self.path.display())));
            }
        }
        Ok(())
    }
    fn block_of(&self, key: &[u8], hash: u64) -> Option<usize> {
        if !self.filter.may_have(hash) || key > self.last.as_slice() {
            return None;
        }
        self.index.find(key)
    }
    fn memory(&self) -> usize {
        self.index.blocks.len() * 24 + self.index.keys.len() + self.filter.0.len() * 32
    }
    /// Start reading a block that will be needed.
    fn hint(&self, block: usize) {
        let p = &self.index.blocks[block];
        // SAFETY: no pointers involved.
        unsafe { libc::posix_fadvise(self.file.as_raw_fd(), p.at as i64, p.len as i64, libc::POSIX_FADV_WILLNEED) };
    }
}

/// Entries in the order of the keys, cut into blocks.
#[derive(Default)]
struct Blocks {
    index: Index,
    hashes: Vec<u64>,
    /// The last block in it, still open, begins at `block`.
    buf: Vec<u8>,
    block: usize,
    /// Bytes before `buf`.
    at: u64,
    first: Vec<u8>,
    last: Vec<u8>,
    entries: u64,
}
impl Blocks {
    fn add(&mut self, key: &[u8], value: Option<&[u8]>) -> io::Result<()> {
        debug_assert!(self.entries == 0 || key > self.last.as_slice(), "entries out of order");
        if self.buf.len() == self.block {
            self.first.clear();
            self.first.extend_from_slice(key);
        }
        self.buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(&value.map_or(GONE, |v| v.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(key);
        self.buf.extend_from_slice(value.unwrap_or(&[]));
        self.hashes.push(hash_key_64(key));
        self.entries += 1;
        self.last.clear();
        self.last.extend_from_slice(key);
        // Full, or the next one of this size would not fit.
        if self.buf.len() - self.block + (8 + key.len() + value.map_or(0, <[u8]>::len)) > BLOCK {
            self.end()?;
        }
        Ok(())
    }
    /// End the open block.
    fn end(&mut self) -> io::Result<()> {
        let b = &self.buf[self.block..];
        if !b.is_empty() {
            self.index.keys.extend_from_slice(&self.first);
            let key_end = key_end(self.index.keys.len())?;
            let at = self.at + self.block as u64;
            self.index.blocks.push(Place { at, len: b.len() as u32, key_end, hash: short_hash(b) });
            self.block = self.buf.len();
        }
        Ok(())
    }
}
fn key_end(n: usize) -> io::Result<u32> {
    u32::try_from(n).map_err(|_| io::Error::other("the index of a run is too large"))
}

/// Writes a run.
struct Builder<'a> {
    dir: &'a Path,
    id: u64,
    file: File,
    filter: Filter,
    blocks: Blocks,
    /// Bytes written since the last sync.
    dirty: usize,
}
impl<'a> Builder<'a> {
    /// `most` is a limit for the number of entries.
    fn new(dir: &'a Path, id: u64, most: usize) -> io::Result<Self> {
        let file = File::options().write(true).create(true).truncate(true).open(Run::path(dir, id))?;
        Ok(Self { dir, id, file, filter: Filter::new(most), blocks: Blocks::default(), dirty: 0 })
    }
    fn add(&mut self, key: &[u8], value: Option<&[u8]>) -> io::Result<()> {
        self.blocks.add(key, value)?;
        if self.blocks.block >= 1 << 20 { self.flush() } else { Ok(()) }
    }
    /// Add blocks that begin at 0, and with a later key than there is.
    fn append(&mut self, new: Blocks) -> io::Result<()> {
        self.flush()?;
        let b = &mut self.blocks;
        debug_assert!(b.buf.is_empty() && new.at == 0);
        let keys = b.index.keys.len();
        for p in new.index.blocks {
            let key_end = key_end(keys + p.key_end as usize)?;
            b.index.blocks.push(Place { at: b.at + p.at, key_end, ..p });
        }
        b.index.keys.extend_from_slice(&new.index.keys);
        (b.block, b.buf, b.hashes, b.last) = (new.block, new.buf, new.hashes, new.last);
        b.entries += new.entries;
        self.flush()
    }
    /// Write all blocks that have ended.
    fn flush(&mut self) -> io::Result<()> {
        let b = &mut self.blocks;
        b.hashes.drain(..).for_each(|h| self.filter.add(h));
        self.file.write_all(&b.buf[..b.block])?;
        b.at += b.block as u64;
        self.dirty += b.block;
        b.buf.drain(..b.block);
        b.block = 0;
        if self.dirty >= SYNC_EVERY {
            self.dirty = 0;
            self.file.sync_data()?;
        }
        Ok(())
    }
    /// The run, durable but for its name in the directory. `None` if it has no entries.
    fn finish(mut self) -> io::Result<Option<Run>> {
        self.blocks.end()?;
        self.flush()?;
        let b = &self.blocks;
        if b.entries == 0 {
            fs::remove_file(Run::path(self.dir, self.id))?;
            return Ok(None);
        }
        let mut meta = Vec::new();
        for p in &b.index.blocks {
            meta.extend_from_slice(&p.at.to_le_bytes());
            meta.extend_from_slice(&p.len.to_le_bytes());
            meta.extend_from_slice(&p.key_end.to_le_bytes());
            meta.extend_from_slice(&p.hash.to_le_bytes());
        }
        meta.extend_from_slice(&b.index.keys);
        meta.extend(self.filter.0.iter().flatten().flat_map(|w| w.to_le_bytes()));
        meta.extend_from_slice(&b.last);
        let mut foot = MAGIC.to_vec();
        let n = [b.at, b.index.blocks.len() as u64, b.index.keys.len() as u64, self.filter.0.len() as u64, b.entries];
        foot.extend(n.iter().flat_map(|n| n.to_le_bytes()));
        foot.extend_from_slice(blake3::hash(&meta).as_bytes());
        self.file.write_all(&meta)?;
        self.file.write_all(&foot)?;
        self.file.sync_all()?;
        Run::open(self.dir, self.id, *blake3::hash(&foot).as_bytes()).map(Some)
    }
}

/// Reads a run from some key on, in ever larger pieces.
struct Reader {
    run: Arc<Run>,
    buf: Vec<u8>,
    at: usize,
    /// The next block to read, and how many at once.
    block: usize,
    ahead: usize,
    /// The current entry: its place in `buf`, and where the value begins; `None` at the end.
    key: Option<std::ops::Range<usize>>,
    value: Option<std::ops::Range<usize>>,
}
impl Reader {
    fn new(run: Arc<Run>, start: &[u8], ahead: usize) -> io::Result<Self> {
        let block = run.index.find(start).unwrap_or(0);
        let mut r = Self { run, buf: Vec::new(), at: 0, block, ahead, key: None, value: None };
        r.next()?;
        while r.key().is_some_and(|k| k < start) {
            r.next()?;
        }
        Ok(r)
    }
    fn key(&self) -> Option<&[u8]> {
        self.key.clone().map(|k| &self.buf[k])
    }
    fn value(&self) -> Option<&[u8]> {
        self.value.clone().map(|v| &self.buf[v])
    }
    fn next(&mut self) -> io::Result<()> {
        if self.at == self.buf.len() {
            let to = (self.block + self.ahead).min(self.run.index.blocks.len());
            if self.block == to {
                self.key = None;
                return Ok(());
            }
            self.run.read(self.block, to, &mut self.buf)?;
            (self.at, self.block, self.ahead) = (0, to, (self.ahead * 2).min(64));
        }
        let from = self.at + 8;
        let (k, v) = entry(&self.buf, &mut self.at)?;
        self.key = Some(from..from + k.len());
        self.value = v.map(|v| from + k.len()..from + k.len() + v.len());
        Ok(())
    }
}

/// Several runs as one. The newest come first.
struct Merged(Vec<Reader>);
impl Merged {
    fn new(runs: &[Arc<Run>], start: &[u8], ahead: usize) -> io::Result<Self> {
        let inside = runs.iter().filter(|r| r.last.as_slice() >= start);
        Ok(Self(inside.map(|r| Reader::new(r.clone(), start, ahead)).collect::<io::Result<_>>()?))
    }
    /// Hand the next key and its newest value to `f`; `None` at the end.
    fn next<R>(&mut self, f: impl FnOnce(&[u8], Option<&[u8]>) -> R) -> io::Result<Option<R>> {
        let mut first: Option<usize> = None;
        for (i, r) in self.0.iter().enumerate() {
            if let Some(k) = r.key()
                && first.is_none_or(|j| k < self.0[j].key().unwrap())
            {
                first = Some(i);
            }
        }
        let Some(i) = first else { return Ok(None) };
        let (older, rest) = (i + 1, &self.0[i]);
        let out = f(rest.key().unwrap(), rest.value());
        let (a, b) = self.0.split_at_mut(older);
        for r in b.iter_mut().filter(|r| r.key() == a[i].key()) {
            r.next()?;
        }
        a[i].next()?;
        Ok(Some(out))
    }
}

// ------------------------------------------------------------------ tier

/// Newest first.
type Runs = Vec<Arc<Run>>;

/// State of the cold tier on disk.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskStats {
    pub runs: usize,
    /// Entries in all runs: a key can be in several, and deleted ones count.
    pub entries: u64,
    pub bytes: u64,
    /// Memory for indexes and filters.
    pub memory_bytes: u64,
}

struct Shared {
    dir: PathBuf,
    runs: RwLock<Arc<Runs>>,
    /// Number of the next run. Locked while the list changes.
    next: Mutex<u64>,
    /// Runs being merged. Lock `next` first.
    busy: Mutex<Vec<u64>>,
    /// Large merges under way.
    large: AtomicUsize,
    /// Wakes the mergers, and those who wait for it.
    changed: Condvar,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
}
pub(super) struct Disk {
    s: Arc<Shared>,
    mergers: Vec<JoinHandle<()>>,
}
impl Drop for Disk {
    fn drop(&mut self) {
        {
            let _g = self.s.next.lock();
            self.s.stop.store(true, Release);
            self.s.changed.notify_all();
        }
        for t in self.mergers.drain(..) {
            let _ = t.join();
        }
    }
}

const MANIFEST: &str = "MANIFEST";

impl Shared {
    fn runs(&self) -> Arc<Runs> {
        self.runs.read().unwrap().clone()
    }
    fn number(&self) -> u64 {
        let mut n = self.next.lock().unwrap();
        *n += 1;
        *n - 1
    }
    /// Make `new` the list, durably. The caller holds `next`.
    fn install(&self, next: u64, new: Runs) -> io::Result<()> {
        let mut m = Vec::new();
        m.extend_from_slice(&next.to_le_bytes());
        for r in &new {
            m.extend_from_slice(&r.id.to_le_bytes());
            m.extend_from_slice(&r.digest);
        }
        let h = blake3::hash(&m);
        m.extend_from_slice(h.as_bytes());
        let tmp = self.dir.join("MANIFEST.new");
        let mut f = File::create(&tmp)?;
        f.write_all(&m)?;
        f.sync_all()?;
        // The new runs' names must not come after the manifest that mentions them.
        sync_dir(&self.dir)?;
        fs::rename(&tmp, self.dir.join(MANIFEST))?;
        sync_dir(&self.dir)?;
        let old = std::mem::replace(&mut *self.runs.write().unwrap(), Arc::new(new));
        let now = self.runs();
        for r in old.iter().filter(|r| !now.iter().any(|n| n.id == r.id)) {
            r.dead.store(true, Release);
        }
        self.changed.notify_all();
        Ok(())
    }

    /// Which neighbours to merge next, of runs that are not `busy`.
    fn pick(runs: &Runs, busy: &[u64]) -> Option<std::ops::Range<usize>> {
        let free = |i: usize| !busy.contains(&runs[i].id);
        for from in (0..runs.len()).filter(|&i| free(i)) {
            // As long as the next older one is no larger than all of these together, it
            // costs little to have it join them.
            let (mut to, mut sum) = (from + 1, runs[from].bytes);
            while to < runs.len() && free(to) && runs[to].bytes <= sum {
                sum += runs[to].bytes;
                to += 1;
            }
            // The oldest run is most of the data; with half as much again on top, half of
            // that may be out of date.
            if to - from >= FEW || to == runs.len() && to - from > 1 {
                return Some(from..to);
            }
        }
        (runs.len() > MANY).then(|| (0..=runs.len() - FEW).find(|&i| (i..i + FEW).all(free)).map(|i| i..i + FEW))?
    }
    fn merge(&self, picked: &[Arc<Run>], oldest: bool) -> io::Result<()> {
        let most = picked.iter().map(|r| r.entries as usize).sum();
        let mut out = Builder::new(&self.dir, self.number(), most)?;
        let mut all = Merged::new(picked, &[], 64)?;
        // What a deleted key hides is among these runs, or there is something older.
        while let Some(r) = all.next(|k, v| if oldest && v.is_none() { Ok(()) } else { out.add(k, v) })? {
            r?;
            if self.stop.load(Relaxed) {
                // The next open removes the file.
                return Ok(());
            }
        }
        let new = out.finish()?;
        let next = self.next.lock().unwrap();
        // The list may have changed in the meantime, but not between these.
        let mut list = Runs::clone(&self.runs());
        let at = list.iter().position(|r| r.id == picked[0].id).expect("only who merges a run removes it");
        list.splice(at..at + picked.len(), new.map(Arc::new));
        self.install(*next, list)
    }
    fn keep_merged(&self) {
        struct Gone<'a>(&'a Shared);
        impl Drop for Gone<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    // Or drains would wait for ever.
                    *self.0.error.lock().unwrap_or_else(|e| e.into_inner()) = Some("the merger panicked".into());
                    self.0.changed.notify_all();
                }
            }
        }
        let _gone = Gone(self);
        while !self.stop.load(Acquire) {
            let g = self.next.lock().unwrap();
            let (runs, mut busy) = (self.runs(), self.busy.lock().unwrap());
            let size = |p: &std::ops::Range<usize>| runs[p.clone()].iter().map(|r| r.bytes).sum::<u64>();
            let spare = self.large.load(Relaxed) + 1 < MERGERS;
            let Some(p) = Self::pick(&runs, &busy).filter(|p| spare || size(p) <= LARGE) else {
                drop(busy);
                if !self.stop.load(Acquire) {
                    drop(self.changed.wait(g).unwrap());
                }
                continue;
            };
            let picked = &runs[p.clone()];
            busy.extend(picked.iter().map(|r| r.id));
            let large = (size(&p) > LARGE) as usize;
            self.large.fetch_add(large, Relaxed);
            drop((g, busy));
            let r = self.merge(picked, p.end == runs.len());
            let failed = r.is_err();
            {
                let _g = self.next.lock().unwrap();
                self.busy.lock().unwrap().retain(|id| !picked.iter().any(|r| r.id == *id));
                self.large.fetch_sub(large, Relaxed);
                *self.error.lock().unwrap() = r.err().map(|e| e.to_string());
                self.changed.notify_all();
            }
            if failed {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

impl Disk {
    pub fn open(dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        if let Some(parent) = dir.parent() {
            sync_dir(parent)?;
        }
        let (mut next, mut runs) = (1, Runs::new());
        match fs::read(dir.join(MANIFEST)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
            Ok(m) => {
                let n = m.len().checked_sub(40).filter(|n| n.is_multiple_of(40)).ok_or_else(|| bad("the manifest is too short"))?;
                if blake3::hash(&m[..8 + n]).as_bytes()[..] != m[8 + n..] {
                    return Err(bad("the manifest is wrong"));
                }
                next = get_u64(&m, 0);
                for r in m[8..8 + n].as_chunks::<40>().0 {
                    runs.push(Arc::new(Run::open(dir, get_u64(r, 0), r[8..].try_into().unwrap())?));
                }
            }
        }
        for f in fs::read_dir(dir)? {
            let f = f?;
            let name = f.file_name();
            if name != MANIFEST && !runs.iter().any(|r| r.path.file_name() == Some(&name)) {
                fs::remove_file(f.path())?;
            }
        }
        let s = Arc::new(Shared {
            dir: dir.into(),
            runs: RwLock::new(Arc::new(runs)),
            next: Mutex::new(next),
            busy: Mutex::default(),
            large: AtomicUsize::new(0),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            error: Mutex::new(None),
        });
        let mut disk = Self { s, mergers: Vec::new() };
        for _ in 0..MERGERS {
            let s = disk.s.clone();
            let t = std::thread::Builder::new().name("kiban-merge".into());
            disk.mergers.push(t.spawn(move || s.keep_merged())?);
        }
        Ok(disk)
    }

    /// Add `entries` (no duplicates, any order), newer than all there is, or older.
    /// Durable on return. Call one at a time.
    pub fn add(&self, entries: &[Entry], oldest: bool, written: impl FnOnce()) -> io::Result<()> {
        let mut order: Vec<(u64, u32)> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut b = [0; 8];
                let n = e.0.len().min(8);
                b[..n].copy_from_slice(&e.0[..n]);
                (u64::from_be_bytes(b), i as u32)
            })
            .collect();
        let cmp = |a: &(u64, u32), b: &(u64, u32)| {
            a.0.cmp(&b.0).then_with(|| entries[a.1 as usize].0.cmp(&entries[b.1 as usize].0))
        };
        // The entries are all over the memory, which makes this slow for one thread.
        let threads = if entries.len() < 8192 { 1 } else { 4 };
        let part = entries.len().div_ceil(threads).max(1);
        if threads > 1 {
            std::thread::scope(|s| order.chunks_mut(part).for_each(|c| drop(s.spawn(|| c.sort_unstable_by(cmp)))));
        }
        // Finds the sorted parts and merges them.
        order.sort_by(cmp);
        let build = |order: &[(u64, u32)]| {
            let mut b = Blocks::default();
            for (_, i) in order {
                let (k, v) = &entries[*i as usize];
                b.add(k, v.as_deref())?;
            }
            b.end()?;
            Ok::<_, io::Error>(b)
        };
        let parts: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = order.chunks(part).map(|c| s.spawn(|| build(c))).collect();
            all.into_iter().map(|t| t.join().expect("no panic in here")).collect()
        });
        let mut out = Builder::new(&self.s.dir, self.s.number(), entries.len())?;
        for p in parts {
            out.append(p?)?;
        }
        let Some(run) = out.finish()? else { return Ok(()) };
        written();
        let mut next = self.s.next.lock().unwrap();
        while self.s.runs().len() >= MOST {
            if let Some(e) = &*self.s.error.lock().unwrap() {
                return Err(io::Error::other(format!("cannot merge the disk tier: {e}")));
            }
            next = self.s.changed.wait(next).unwrap();
        }
        let mut list = Runs::clone(&self.s.runs());
        list.insert(if oldest { list.len() } else { 0 }, Arc::new(run));
        self.s.install(*next, list)
    }

    /// How far merging is behind: 0 is not at all, and at 1 drains have to wait.
    pub fn behind(&self) -> f64 {
        (self.s.runs().len() as f64 - 2.0 * MANY as f64).max(0.0) / (MOST - 2 * MANY) as f64
    }

    fn find_in(runs: &Runs, key: &[u8], hash: u64, buf: &mut Vec<u8>, out: &mut Vec<u8>) -> io::Result<Found> {
        for r in runs.iter() {
            let Some(b) = r.block_of(key, hash) else { continue };
            r.read(b, b + 1, buf)?;
            let mut at = 0;
            while at < buf.len() {
                let (k, v) = entry(buf, &mut at)?;
                if k < key {
                    continue;
                }
                if k > key {
                    break;
                }
                out.clear();
                return Ok(match v {
                    Some(v) => {
                        out.extend_from_slice(v);
                        Found::Live
                    }
                    None => Found::Buried,
                });
            }
        }
        Ok(Found::Absent)
    }
    /// Value of `key` into `out`.
    pub fn find(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        thread_local!(static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
        BUF.with_borrow_mut(|b| must(Self::find_in(&self.s.runs(), key, hash_key_64(key), b, out)))
    }
    #[cfg(test)]
    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        let mut v = Vec::new();
        (self.find(key, &mut v) == Found::Live).then_some(v)
    }
    /// Values of `keys`. The disk is asked for all blocks at once, before the first is used.
    pub fn get_batch(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        let runs = self.s.runs();
        let hashes: Vec<u64> = keys.iter().map(|k| hash_key_64(k)).collect();
        if keys.len() > 1 {
            for (k, h) in keys.iter().zip(&hashes) {
                if let Some((r, b)) = runs.iter().find_map(|r| Some((r, r.block_of(k, *h)?))) {
                    r.hint(b);
                }
            }
        }
        let mut buf = Vec::new();
        let get = |(k, h): (&&[u8], &u64)| {
            let mut v = Vec::new();
            (must(Self::find_in(&runs, k, *h, &mut buf, &mut v)) == Found::Live).then_some(v)
        };
        keys.iter().zip(&hashes).map(get).collect()
    }
    /// The first `most` live pairs, in order, from `start` on and before `end`.
    pub fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize) -> Vec<Pair> {
        let mut out = Vec::new();
        let mut all = must(Merged::new(&self.s.runs(), start, 1));
        while out.len() < most {
            let next = all.next(|k, v| {
                let inside = end.is_none_or(|e| k < e);
                if let (true, Some(v)) = (inside, v) {
                    out.push((k.to_vec(), v.to_vec()));
                }
                inside
            });
            if must(next) != Some(true) {
                break;
            }
        }
        out
    }
    /// Every live pair.
    pub fn each(&self, mut f: impl FnMut(&[u8], &[u8])) {
        let mut all = must(Merged::new(&self.s.runs(), &[], 64));
        while must(all.next(|k, v| if let Some(v) = v { f(k, v) })).is_some() {}
    }
    pub fn stats(&self) -> DiskStats {
        let runs = self.s.runs();
        DiskStats {
            runs: runs.len(),
            entries: runs.iter().map(|r| r.entries).sum(),
            bytes: runs.iter().map(|r| r.bytes).sum(),
            memory_bytes: runs.iter().map(|r| r.memory() as u64).sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn dir(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("kiban-disk-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        Dir(d)
    }
    fn rng(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move |n| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 8) % n
        }
    }
    fn key(r: &mut impl FnMut(u64) -> u64) -> Vec<u8> {
        if r(2) == 0 {
            (0..r(12)).map(|_| [0, 1, b'a', 255][r(4) as usize]).collect()
        } else {
            r(5000).to_be_bytes().to_vec()
        }
    }

    #[test]
    fn agrees_with_a_model() {
        for seed in 1..6 {
            let d = dir(&format!("model{seed}"));
            let mut r = rng(seed);
            let mut disk = Disk::open(&d.0).unwrap();
            let mut want = BTreeMap::<Vec<u8>, Vec<u8>>::new();
            for round in 0..60 {
                let mut add = BTreeMap::new();
                for _ in 0..r(3000) {
                    let long = if r(200) == 0 { 20_000 } else { 100 };
                    let v = (r(4) > 0).then(|| vec![r(256) as u8; r(long) as usize]);
                    add.insert(key(&mut r), v);
                }
                for (k, v) in &add {
                    match v {
                        Some(v) => drop(want.insert(k.clone(), v.clone())),
                        None => drop(want.remove(k)),
                    }
                }
                disk.add(&add.into_iter().rev().collect::<Vec<_>>(), false, || ()).unwrap();
                if round % 10 == 9 {
                    drop(disk);
                    disk = Disk::open(&d.0).unwrap();
                }
                for _ in 0..20 {
                    let (a, b, most) = (key(&mut r), (r(3) > 0).then(|| key(&mut r)), r(200) as usize);
                    let got = disk.range(&a, b.as_deref(), most);
                    let inside = |k: &Vec<u8>| *k >= a && b.as_ref().is_none_or(|b| k < b);
                    let all = want.iter().filter(|e| inside(e.0)).take(most);
                    assert!(got.iter().map(|e| (&e.0, &e.1)).eq(all), "seed {seed} round {round}");
                }
                let ask: Vec<Vec<u8>> = (0..200).map(|_| key(&mut r)).collect();
                let ask: Vec<&[u8]> = ask.iter().map(|k| &k[..]).collect();
                for (k, v) in ask.iter().zip(disk.get_batch(&ask)) {
                    assert_eq!(v.as_ref(), want.get(*k));
                    assert_eq!(disk.get(k).as_ref(), want.get(*k));
                }
            }
            let mut n = 0;
            disk.each(|k, v| {
                assert_eq!(want.get(k).map(|v| &v[..]), Some(v));
                n += 1;
            });
            assert_eq!(n, want.len());
            assert!(disk.stats().runs <= MANY + 1, "{:?}", disk.stats());
        }
    }

    #[test]
    fn damage_is_noticed() {
        let d = dir("damage");
        let pairs: Vec<Entry> = (0..20_000u64).map(|i| (i.to_be_bytes().to_vec(), Some(vec![1; 40]))).collect();
        drop(Disk::open(&d.0).unwrap().add(&pairs, false, || ()));
        let run = fs::read_dir(&d.0).unwrap().map(|f| f.unwrap().path()).find(|p| p.extension().is_some()).unwrap();
        let good = fs::read(&run).unwrap();
        let mut r = rng(3);
        for _ in 0..200 {
            let mut b = good.clone();
            let at = r(b.len() as u64) as usize;
            b[at] ^= 1 << r(8);
            fs::write(&run, &b).unwrap();
            let read = || {
                let disk = Disk::open(&d.0)?;
                let runs = disk.s.runs();
                (0..runs[0].index.blocks.len()).try_for_each(|i| runs[0].read(i, i + 1, &mut Vec::new()))
            };
            assert!(read().is_err(), "byte {at} of {} is changed", good.len());
        }
        fs::write(&run, &good).unwrap();
        assert_eq!(Disk::open(&d.0).unwrap().get(&7u64.to_be_bytes()), Some(vec![1; 40]));
    }

    #[test]
    fn filters_spare_reads() {
        let mut f = Filter::new(100_000);
        let h = |i: u64| hash_key_64(&i.to_le_bytes());
        (0..100_000).for_each(|i| f.add(h(i)));
        assert!((0..100_000).all(|i| f.may_have(h(i))));
        let wrong = (100_000..1_100_000).filter(|&i| f.may_have(h(i))).count();
        assert!(wrong < 10_000, "{wrong} of a million");
    }
}

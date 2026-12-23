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
//! again and again, with length `u32::MAX` for no value. It has several entries only if they
//! fit into 4 KiB, and is padded to a multiple of that, so that no lookup reads two pages
//! where one would do: `u32::MAX` for a key's length, or less than 8 bytes, means that the
//! rest is padding. Files of the first version have none. Whatever is read is checked
//! against a hash: a block's is in the index, that of index and filter in the footer, and
//! the footer's in the manifest.

use super::hot::{Big, Entries, Plain};
use super::*;
use std::fs::{self, File};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::JoinHandle;

const BLOCK: usize = 4096;
const GONE: u32 = u32::MAX;
const MAGIC: &[u8; 8] = b"KIBANRN2";
/// Before blocks were padded.
const MAGIC_1: &[u8; 8] = b"KIBANRUN";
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
/// Bytes after which to have the disk start on them, where direct writes are not possible: one
/// large sync at the end would hold up the log's small ones.
const SYNC_EVERY: usize = 4 << 20;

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
/// Have the disk write a part of `f`, and `wait` for it. Does not make it durable.
fn start_writing(f: &File, at: i64, n: i64, wait: bool) -> io::Result<()> {
    let all = libc::SYNC_FILE_RANGE_WAIT_BEFORE | libc::SYNC_FILE_RANGE_WRITE | libc::SYNC_FILE_RANGE_WAIT_AFTER;
    // SAFETY: no pointers involved.
    let r = unsafe { libc::sync_file_range(f.as_raw_fd(), at, n, if wait { all } else { libc::SYNC_FILE_RANGE_WRITE }) };
    match io::Error::last_os_error() {
        // To be told of a failure here can mean not to be told again by the sync at the end.
        e if r != 0 && matches!(e.raw_os_error(), Some(libc::EIO | libc::ENOSPC | libc::EDQUOT)) => Err(e),
        // Not every file system can do this, and none has to.
        _ => Ok(()),
    }
}
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

// ---------------------------------------------------------------- filter

/// A Bloom filter in blocks of 256 bits: one bit in each of eight words of one block.
struct Filter;
impl Filter {
    fn size(keys: usize) -> usize {
        (keys * 12).div_ceil(256).max(1) * 32
    }
    #[inline]
    fn place(size: usize, hash: u64) -> (usize, [u32; 8]) {
        const SALT: [u32; 8] =
            [0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947, 0x5c6bfb31];
        // The shard number of the tier in memory is made of the same bits.
        let h = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ hash >> 32;
        let at = (((h >> 32) * (size as u64 / 32)) >> 32) as usize;
        (at * 32, SALT.map(|s| 1 << ((h as u32).wrapping_mul(s) >> 27)))
    }
    fn add(filter: &mut [u8], hash: u64) {
        let (at, bits) = Self::place(filter.len(), hash);
        for (w, b) in filter[at..at + 32].as_chunks_mut::<4>().0.iter_mut().zip(bits) {
            *w = (u32::from_le_bytes(*w) | b).to_le_bytes();
        }
    }
    #[inline]
    fn may_have(filter: &[u8], hash: u64) -> bool {
        let (at, bits) = Self::place(filter.len(), hash);
        filter[at..at + 32].as_chunks::<4>().0.iter().zip(bits).all(|(w, b)| u32::from_le_bytes(*w) & b != 0)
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
impl Place {
    const SIZE: usize = 24;
    fn bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0; Self::SIZE];
        b[..8].copy_from_slice(&self.at.to_le_bytes());
        b[8..12].copy_from_slice(&self.len.to_le_bytes());
        b[12..16].copy_from_slice(&self.key_end.to_le_bytes());
        b[16..].copy_from_slice(&self.hash.to_le_bytes());
        b
    }
}

/// What a run keeps in memory, laid out as in its file: places of the blocks, their first
/// keys, the filter, the last key.
struct Meta {
    all: Big,
    blocks: usize,
    /// Where the filter begins and ends.
    filter: std::ops::Range<usize>,
}
impl Meta {
    fn place(&self, i: usize) -> Place {
        let b = &self.all[i * Place::SIZE..][..Place::SIZE];
        Place { at: get_u64(b, 0), len: get_u32(b, 8), key_end: get_u32(b, 12), hash: get_u64(b, 16) }
    }
    fn key(&self, i: usize) -> &[u8] {
        let end = |i: usize| get_u32(&self.all, i * Place::SIZE + 12) as usize;
        let from = if i == 0 { 0 } else { end(i - 1) };
        &self.all[self.blocks * Place::SIZE..self.filter.start][from..end(i)]
    }
    fn filter(&self) -> &[u8] {
        &self.all[self.filter.clone()]
    }
    fn last(&self) -> &[u8] {
        &self.all[self.filter.end..]
    }
    /// The only block that can hold `key`.
    fn find(&self, key: &[u8]) -> Option<usize> {
        let (mut a, mut b) = (0, self.blocks);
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
    meta: Meta,
    entries: u64,
    bytes: u64,
    padded: bool,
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

/// Where to go on after the entry that ends at `at`.
fn after_padding(b: &[u8], at: usize) -> usize {
    let next = at.next_multiple_of(BLOCK);
    if next - at < 8 || get_u32(b, at) == GONE { next } else { at }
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
        if *blake3::hash(&foot).as_bytes() != digest || &foot[..8] != MAGIC && &foot[..8] != MAGIC_1 {
            return Err(bad("a run has the wrong footer"));
        }
        let [at, blocks, keys, words, entries] = [1, 2, 3, 4, 5].map(|i| get_u64(&foot, i * 8));
        let (blocks, keys) = (blocks as usize, keys as usize);
        let mut all = Big::zeroed((bytes - FOOTER as u64 - at) as usize);
        file.read_exact_at(&mut all, at)?;
        let filter = blocks * Place::SIZE + keys;
        let filter = filter..filter + words as usize * 32;
        if blake3::hash(&all).as_bytes()[..] != foot[48..] || filter.end > all.len() {
            return Err(bad("the index of a run is wrong"));
        }
        // SAFETY: only a hint. Whoever reads on asks for more himself.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        let meta = Meta { all, blocks, filter };
        Ok(Self { id, file, path, digest, meta, entries, bytes, padded: &foot[..8] == MAGIC, dead: AtomicBool::new(false) })
    }
    /// Read blocks `from..to`, which are neighbours, and check them.
    fn read(&self, from: usize, to: usize, buf: &mut Big) -> io::Result<()> {
        let (at, last) = (self.meta.place(from).at, self.meta.place(to - 1));
        buf.clear();
        buf.set_len((last.at + last.len as u64 - at) as usize);
        self.file.read_exact_at(buf, at)?;
        for p in (from..to).map(|i| self.meta.place(i)) {
            if short_hash(&buf[(p.at - at) as usize..][..p.len as usize]) != p.hash {
                return Err(bad(&format!("a block of {} is wrong", self.path.display())));
            }
        }
        Ok(())
    }
    fn block_of(&self, key: &[u8], hash: u64) -> Option<usize> {
        if !Filter::may_have(self.meta.filter(), hash) || key > self.meta.last() {
            return None;
        }
        self.meta.find(key)
    }
    fn memory(&self) -> usize {
        self.meta.all.len()
    }
    /// Start reading blocks `from..to`, which will be needed.
    fn hint(&self, from: usize, to: usize) {
        let (a, b) = (self.meta.place(from), self.meta.place(to - 1));
        let len = b.at + b.len as u64 - a.at;
        // SAFETY: no pointers involved.
        unsafe { libc::posix_fadvise(self.file.as_raw_fd(), a.at as i64, len as i64, libc::POSIX_FADV_WILLNEED) };
    }
}

/// Entries in the order of the keys, cut into blocks.
#[derive(Default)]
struct Blocks {
    /// As in `Meta`.
    places: Big,
    keys: Big,
    count: usize,
    hashes: Big<u64>,
    /// The last block in it, still open, begins at `block`.
    buf: Big,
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
        let size = 8 + key.len() + value.map_or(0, <[u8]>::len);
        if self.buf.len() > self.block && self.buf.len() - self.block + size > BLOCK {
            self.end()?;
        }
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
        Ok(())
    }
    /// End the open block.
    fn end(&mut self) -> io::Result<()> {
        let b = &self.buf[self.block..];
        if !b.is_empty() {
            self.keys.extend_from_slice(&self.first);
            let key_end = key_end(self.keys.len())?;
            let at = self.at + self.block as u64;
            let pad = b.len().next_multiple_of(BLOCK) - b.len();
            self.buf.extend_from_slice(&[0xff; BLOCK][..pad]);
            let b = &self.buf[self.block..];
            self.places.extend_from_slice(&Place { at, len: b.len() as u32, key_end, hash: short_hash(b) }.bytes());
            self.count += 1;
            self.block = self.buf.len();
        }
        Ok(())
    }
}
fn key_end(n: usize) -> io::Result<u32> {
    u32::try_from(n).map_err(|_| io::Error::other("the index of a run is too large"))
}

/// Writes blocks to a file, on a thread of its own and past the page cache. Through it, the
/// mergers would fill it with what is not on disk yet, and then the kernel makes everybody
/// who writes sleep, for up to 0.2 seconds: also the drain that all writers wait for.
struct Writer {
    queue: Option<SyncSender<Big>>,
    thread: Option<JoinHandle<io::Result<()>>>,
}
impl Writer {
    fn new(file: File) -> io::Result<Self> {
        let (queue, blocks) = sync_channel::<Big>(1);
        let run = move || {
            // SAFETY: no pointers involved.
            let direct = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) } & libc::O_DIRECT != 0;
            let (mut at, mut begun) = (0, 0);
            for b in blocks {
                file.write_all_at(&b, at as u64)?;
                at += b.len();
                if !direct && at - begun >= SYNC_EVERY {
                    // Have it written, and wait for the piece before, which makes the sync at
                    // the end a short one.
                    start_writing(&file, begun as i64, (at - begun) as i64, false)?;
                    if begun > 0 {
                        start_writing(&file, 0, begun as i64, true)?;
                    }
                    begun = at;
                }
            }
            Ok(())
        };
        let thread = std::thread::Builder::new().name("kiban-write".into()).spawn(run)?;
        Ok(Self { queue: Some(queue), thread: Some(thread) })
    }
    /// Write whole blocks, after those before.
    fn write(&mut self, b: Big) -> io::Result<()> {
        debug_assert!(b.len().is_multiple_of(BLOCK));
        match self.queue.as_ref().expect("not finished").send(b) {
            Ok(()) => Ok(()),
            // It has ended early, and knows why.
            Err(_) => self.finish(),
        }
    }
    /// Wait until all is written, which is not yet durable.
    fn finish(&mut self) -> io::Result<()> {
        self.queue = None;
        let end = self.thread.take().map(|t| t.join().expect("no panic in here"));
        end.unwrap_or_else(|| Err(io::Error::other("a run could not be written")))
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        self.queue = None;
        // The file may be deleted next, and its number used again.
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Writes a run.
struct Builder<'a> {
    dir: &'a Path,
    id: u64,
    out: Writer,
    filter: Big,
    blocks: Blocks,
}
impl<'a> Builder<'a> {
    /// `most` is a limit for the number of entries.
    fn new(dir: &'a Path, id: u64, most: usize) -> io::Result<Self> {
        // On btrfs without copy-on-write, and so without its checksums: blocks have their own.
        let file = kiban_pocket::log::create(&Run::path(dir, id), true, true)?;
        Ok(Self { dir, id, out: Writer::new(file)?, filter: Big::zeroed(Filter::size(most)), blocks: Blocks::default() })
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
        let keys = b.keys.len();
        for p in new.places.as_chunks::<{ Place::SIZE }>().0 {
            let key_end = key_end(keys + get_u32(p, 12) as usize)?;
            let p = Place { at: b.at + get_u64(p, 0), len: get_u32(p, 8), key_end, hash: get_u64(p, 16) };
            b.places.extend_from_slice(&p.bytes());
        }
        b.count += new.count;
        b.keys.extend_from_slice(&new.keys);
        (b.block, b.buf, b.hashes, b.last) = (new.block, new.buf, new.hashes, new.last);
        b.entries += new.entries;
        self.flush()
    }
    /// Write all blocks that have ended.
    fn flush(&mut self) -> io::Result<()> {
        let b = &mut self.blocks;
        b.hashes.iter().for_each(|h| Filter::add(&mut self.filter, *h));
        b.hashes.clear();
        if b.block > 0 {
            let mut rest = Big::default();
            rest.extend_from_slice(&b.buf[b.block..]);
            let mut full = std::mem::replace(&mut b.buf, rest);
            full.set_len(b.block);
            b.at += b.block as u64;
            b.block = 0;
            self.out.write(full)?;
        }
        Ok(())
    }
    /// The run, durable but for its name in the directory. `None` if it has no entries.
    fn finish(mut self) -> io::Result<Option<Run>> {
        self.blocks.end()?;
        self.flush()?;
        self.out.finish()?;
        let b = &self.blocks;
        if b.entries == 0 {
            fs::remove_file(Run::path(self.dir, self.id))?;
            return Ok(None);
        }
        // The places move on; there is no need for a second copy of anything but the keys.
        let mut meta = std::mem::take(&mut self.blocks.places);
        let b = &self.blocks;
        meta.extend_from_slice(&b.keys);
        meta.extend_from_slice(&self.filter);
        meta.extend_from_slice(&b.last);
        let mut foot = MAGIC.to_vec();
        let n = [b.at, b.count as u64, b.keys.len() as u64, self.filter.len() as u64 / 32, b.entries];
        foot.extend(n.iter().flat_map(|n| n.to_le_bytes()));
        foot.extend_from_slice(blake3::hash(&meta).as_bytes());
        // This is not made of whole blocks, and it is read again right away.
        let file = File::options().write(true).open(Run::path(self.dir, self.id))?;
        file.write_all_at(&meta, b.at)?;
        file.write_all_at(&foot, b.at + meta.len() as u64)?;
        file.sync_all()?;
        drop(meta);
        Run::open(self.dir, self.id, *blake3::hash(&foot).as_bytes()).map(Some)
    }
}

/// Reads a run from some key on, in ever larger pieces.
struct Reader {
    run: Arc<Run>,
    buf: Big,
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
        let block = run.meta.find(start).unwrap_or(0);
        let mut r = Self { run, buf: Big::default(), at: 0, block, ahead, key: None, value: None };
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
        if self.run.padded {
            self.at = after_padding(&self.buf, self.at);
        }
        if self.at == self.buf.len() {
            let to = (self.block + self.ahead).min(self.run.meta.blocks);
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
    fn new(runs: &[Arc<Run>], start: &[u8], ahead: impl Fn(&Run) -> usize) -> io::Result<Self> {
        let inside = runs.iter().filter(|r| r.meta.last() >= start);
        Ok(Self(inside.map(|r| Reader::new(r.clone(), start, ahead(r))).collect::<io::Result<_>>()?))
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

/// Entry number `at`, by the first bytes of its key.
#[derive(Clone, Copy)]
#[repr(C)]
struct Rank {
    first: u64,
    at: u64,
}
// SAFETY: integers without padding.
unsafe impl Plain for Rank {}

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
        let mut all = Merged::new(picked, &[], |_| 64)?;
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
    pub fn add(&self, entries: &Entries, oldest: bool, written: impl FnOnce()) -> io::Result<()> {
        let mut order = Big::<Rank>::default();
        order.reserve(entries.len());
        for (i, (k, _)) in entries.iter().enumerate() {
            let (mut b, n) = ([0; 8], k.len().min(8));
            b[..n].copy_from_slice(&k[..n]);
            order.push(Rank { first: u64::from_be_bytes(b), at: i as u64 });
        }
        let key = |a: &Rank| entries.get(a.at as usize).0;
        let cmp = |a: &Rank, b: &Rank| a.first.cmp(&b.first).then_with(|| key(a).cmp(key(b)));
        // The entries are all over the memory, which makes this slow for one thread.
        let threads = if entries.len() < 8192 { 1 } else { 4 };
        if threads > 1 {
            let part = entries.len().div_ceil(threads);
            std::thread::scope(|s| order.chunks_mut(part).for_each(|c| drop(s.spawn(|| c.sort_unstable_by(cmp)))));
        }
        // Finds the sorted parts and merges them.
        order.sort_by(cmp);
        let build = |order: &[Rank]| {
            let mut b = Blocks::default();
            for r in order {
                let (k, v) = entries.get(r.at as usize);
                b.add(k, v)?;
            }
            b.end()?;
            Ok::<_, io::Error>(b)
        };
        let mut out = Builder::new(&self.s.dir, self.s.number(), entries.len())?;
        // A few at a time: all of them would be a second copy of everything.
        for some in order.chunks(8192 * threads) {
            let parts: Vec<_> = std::thread::scope(|s| {
                let mut all = some.chunks(8192);
                let mine = all.next().expect("chunks are not empty");
                let others: Vec<_> = all.map(|c| s.spawn(|| build(c))).collect();
                let mine = build(mine);
                let others = others.into_iter().map(|t| t.join().expect("no panic in here"));
                std::iter::once(mine).chain(others).collect()
            });
            for p in parts {
                out.append(p?)?;
            }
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

    fn find_in(runs: &Runs, key: &[u8], hash: u64, buf: &mut Big, out: &mut Vec<u8>) -> io::Result<Found> {
        for r in runs.iter() {
            let Some(b) = r.block_of(key, hash) else { continue };
            r.read(b, b + 1, buf)?;
            let mut at = 0;
            while at < buf.len() {
                let (k, v) = entry(buf, &mut at)?;
                if k < key {
                    if r.padded {
                        at = after_padding(buf, at);
                    }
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
        thread_local!(static BUF: std::cell::RefCell<Big> = std::cell::RefCell::default());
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
                    r.hint(b, b + 1);
                }
            }
        }
        let mut buf = Big::default();
        let get = |(k, h): (&&[u8], &u64)| {
            let mut v = Vec::new();
            (must(Self::find_in(&runs, k, *h, &mut buf, &mut v)) == Found::Live).then_some(v)
        };
        keys.iter().zip(&hashes).map(get).collect()
    }
    /// The first `most` live pairs, in order, from `start` on and before `end`.
    pub fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize) -> Vec<Pair> {
        let mut out = Vec::new();
        let runs = self.s.runs();
        // Every run will be read. Rather than wait for one after the other, ask for all at
        // once, and for as much of each as its part in the result should be.
        let total: u64 = runs.iter().map(|r| r.entries).sum();
        let part = |r: &Run| (most as u128 * r.meta.blocks as u128 / total.max(1) as u128) as usize;
        let ahead = |r: &Run| (part(r) + 2).min(64);
        if runs.len() > 1 || runs.iter().any(|r| ahead(r) > 2) {
            for r in runs.iter().filter(|r| r.meta.last() >= start) {
                let from = r.meta.find(start).unwrap_or(0);
                r.hint(from, (from + ahead(r)).min(r.meta.blocks));
            }
        }
        let mut all = must(Merged::new(&runs, start, ahead));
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
        let mut all = must(Merged::new(&self.s.runs(), &[], |_| 64));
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
                disk.add(&add.iter().rev().map(|(k, v)| (&k[..], v.as_deref())).collect::<Entries>(), false, || ()).unwrap();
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
        let mut pairs = Entries::default();
        (0..20_000u64).for_each(|i| pairs.push(&i.to_be_bytes(), Some(&[1; 40])));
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
                (0..runs[0].meta.blocks).try_for_each(|i| runs[0].read(i, i + 1, &mut Big::default()))
            };
            assert!(read().is_err(), "byte {at} of {} is changed", good.len());
        }
        fs::write(&run, &good).unwrap();
        assert_eq!(Disk::open(&d.0).unwrap().get(&7u64.to_be_bytes()), Some(vec![1; 40]));
    }

    /// A run as the first version wrote it, without padding.
    fn write_version_1(d: &Path, pairs: &[(Vec<u8>, Option<Vec<u8>>)]) {
        let (mut file, mut places, mut keys) = (Vec::new(), Vec::new(), Vec::new());
        let mut filter = vec![0; Filter::size(pairs.len())];
        for some in pairs.chunks(30) {
            let mut b = Vec::new();
            for (k, v) in some {
                b.extend((k.len() as u32).to_le_bytes());
                b.extend(v.as_ref().map_or(GONE, |v| v.len() as u32).to_le_bytes());
                b.extend(k);
                b.extend(v.iter().flatten());
                Filter::add(&mut filter, hash_key_64(k));
            }
            keys.extend(&some[0].0);
            let (at, len, hash) = (file.len() as u64, b.len() as u32, short_hash(&b));
            places.extend(Place { at, len, key_end: keys.len() as u32, hash }.bytes());
            file.extend(b);
        }
        let n = [file.len(), places.len() / 24, keys.len(), filter.len() / 32, pairs.len()];
        let meta = [&places[..], &keys, &filter, &pairs.last().unwrap().0].concat();
        let mut foot = MAGIC_1.to_vec();
        foot.extend(n.iter().flat_map(|n| (*n as u64).to_le_bytes()));
        foot.extend(blake3::hash(&meta).as_bytes());
        let mut m = 2u64.to_le_bytes().to_vec();
        m.extend(1u64.to_le_bytes());
        m.extend(blake3::hash(&foot).as_bytes());
        m.extend(*blake3::hash(&m).as_bytes());
        fs::create_dir_all(d).unwrap();
        fs::write(Run::path(d, 1), [file, meta, foot].concat()).unwrap();
        fs::write(d.join(MANIFEST), m).unwrap();
    }
    #[test]
    fn reads_files_of_the_first_version() {
        let d = dir("version1");
        let old = |i: u64| (!i.is_multiple_of(7)).then(|| vec![i as u8; (i % 150) as usize]);
        let pairs: Vec<_> = (0..20_000u64).map(|i| (i.to_be_bytes().to_vec(), old(i))).collect();
        write_version_1(&d.0, &pairs);
        let disk = Disk::open(&d.0).unwrap();
        let check = |new: u64| {
            let want = |i: u64| if i < new { Some(vec![9; 300]) } else { old(i) };
            for i in 0..20_000u64 {
                assert_eq!(disk.get(&i.to_be_bytes()), want(i), "{i} of {new}");
            }
            let live = (0..20_000u64).filter_map(|i| Some((i.to_be_bytes().to_vec(), want(i)?)));
            assert!(disk.range(&[], None, usize::MAX).into_iter().eq(live));
        };
        check(0);
        // Together with new ones, and merged with them.
        for new in [100u64, 15_000] {
            let keys: Vec<_> = (0..new).map(u64::to_be_bytes).collect();
            disk.add(&keys.iter().map(|k| (&k[..], Some(&[9; 300][..]))).collect(), false, || ()).unwrap();
            check(new);
        }
        while disk.stats().runs > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        check(15_000);
        assert!(disk.s.runs()[0].padded);
    }

    #[test]
    fn filters_spare_reads() {
        let mut f = Big::zeroed(Filter::size(100_000));
        let h = |i: u64| hash_key_64(&i.to_le_bytes());
        (0..100_000).for_each(|i| Filter::add(&mut f, h(i)));
        assert!((0..100_000).all(|i| Filter::may_have(&f, h(i))));
        let wrong = (100_000..1_100_000).filter(|&i| Filter::may_have(&f, h(i))).count();
        assert!(wrong < 10_000, "{wrong} of a million");
    }
}

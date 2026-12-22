//! Files of a store, and what recovery reads back from them.
//!
//! ```text
//! LOCK                    held while an engine has the store open
//! epochs-<seq>.log        a header block, then epoch records; `seq` counts from 1
//! checkpoint-<seq>.snap   all keys, to be followed by the segments from `seq` on
//! *.tmp                   unfinished, ignored and removed
//! ```
//! A segment or checkpoint appears under its real name only once it is complete and
//! synced. Older files go only after the checkpoint replacing them is durable, so at
//! every instant the newest checkpoint plus the segments from its `seq` on (or, with
//! no checkpoint, all segments from 1) are the whole store.

use crate::format::{BLOCK, Buf, Digest, Head, KeyRef, ValRef, read_head, read_runs, set_word, word};
use std::fs::{File, OpenOptions};
use std::io::{self, Error, ErrorKind::InvalidData};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

const SEG_MAGIC: u64 = 0x3130_4745_534b_4f50; // "POKSEG01"
const CHUNK_MAGIC: u64 = 0x3130_4b4e_4843_4b50; // "PKCHNK01"
const FOOT_MAGIC: u64 = 0x3130_544f_4f46_4b50; // "PKFOOT01"
const CHUNK_HEAD: usize = 64;

fn bad(what: impl Into<String>) -> Error {
    Error::new(InvalidData, what.into())
}
pub fn seg_path(dir: &Path, seq: u64) -> PathBuf {
    dir.join(format!("epochs-{seq:016x}.log"))
}
pub fn ckpt_path(dir: &Path, seq: u64) -> PathBuf {
    dir.join(format!("checkpoint-{seq:016x}.snap"))
}
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Create a file for block-aligned writes. O_DIRECT and no-copy-on-write are speedups
/// some file systems lack, so failing to get either is not an error.
pub fn create(path: &Path, direct: bool, nocow: bool) -> io::Result<File> {
    let _ = std::fs::remove_file(path);
    let f = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
    if nocow && is_btrfs(&f) {
        // Btrfs would otherwise checksum and compress every record, which carries its
        // own digest already. Only possible while the file is empty.
        // SAFETY: the ioctl takes a pointer to an int-sized flag word.
        unsafe { libc::ioctl(f.as_raw_fd(), libc::FS_IOC_SETFLAGS, &(flags(&f) | NOCOW)) };
    }
    drop(f);
    open_rw(path, direct)
}
pub fn open_rw(path: &Path, direct: bool) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.read(true).write(true);
    let f = o.open(path)?;
    // Direct writes to copy-on-write files are far slower than buffered ones.
    if direct && (!is_btrfs(&f) || flags(&f) & NOCOW != 0)
        && let Ok(f) = o.custom_flags(libc::O_DIRECT).open(path) {
            return Ok(f);
        }
    Ok(f)
}
const NOCOW: libc::c_int = 0x0080_0000;
fn flags(f: &File) -> libc::c_int {
    let mut flags = 0;
    // SAFETY: as in `create`; on failure the word stays 0.
    unsafe { libc::ioctl(f.as_raw_fd(), libc::FS_IOC_GETFLAGS, &mut flags) };
    flags
}
fn is_btrfs(f: &File) -> bool {
    // SAFETY: plain out-parameter.
    unsafe {
        let mut s: libc::statfs = std::mem::zeroed();
        libc::fstatfs(f.as_raw_fd(), &mut s) == 0 && s.f_type as i64 == 0x9123_683E
    }
}

/// Create segment `seq`, durable and empty. `prev` is the digest of the last record
/// before it, `epoch` the newest epoch before it.
pub fn new_segment(dir: &Path, seq: u64, epoch: u64, prev: &Digest, direct: bool, nocow: bool) -> io::Result<File> {
    let tmp = dir.join("segment.tmp");
    let f = create(&tmp, direct, nocow)?;
    let mut buf = Buf::default();
    let b = buf.grow(BLOCK);
    b.fill(0);
    set_word(b, 0, SEG_MAGIC);
    set_word(b, 8, seq);
    set_word(b, 16, epoch);
    b[32..64].copy_from_slice(prev);
    let d = blake3::hash(&b[..64]);
    b[64..96].copy_from_slice(d.as_bytes());
    f.write_all_at(b, 0)?;
    f.sync_all()?;
    std::fs::rename(&tmp, seg_path(dir, seq))?;
    sync_dir(dir)?;
    Ok(f)
}

/// Read-only private mapping of a whole file.
struct Map(*mut libc::c_void, usize);
// SAFETY: read-only memory.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}
impl Map {
    fn open(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self(std::ptr::null_mut(), 0));
        }
        // SAFETY: read-only private mapping of an open file.
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0)
        };
        if p == libc::MAP_FAILED { Err(Error::last_os_error()) } else { Ok(Self(p, len)) }
    }
    fn bytes(&self) -> &[u8] {
        if self.1 == 0 {
            return &[];
        }
        // SAFETY: mapped for `self`'s lifetime; the lock file keeps other engines away.
        unsafe { std::slice::from_raw_parts(self.0.cast(), self.1) }
    }
}
impl Drop for Map {
    fn drop(&mut self) {
        if self.1 > 0 {
            // SAFETY: the range mapped above.
            unsafe { libc::munmap(self.0, self.1) };
        }
    }
}

/// Run `f(0..n)` on up to `threads` threads.
pub fn parallel(threads: usize, n: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    };
    if threads.min(n) <= 1 {
        return work();
    }
    std::thread::scope(|s| {
        for _ in 0..threads.min(n) {
            s.spawn(work);
        }
    });
}

struct Segment {
    seq: u64,
    map: Map,
    recs: Vec<(usize, Head)>,
}

/// A verified checkpoint.
pub struct Checkpoint {
    map: Map,
    /// Body range of every chunk.
    chunks: Vec<(usize, usize)>,
    pub entries: u64,
    /// Segments from here on complete it.
    pub seq: u64,
    pub size: u64,
    /// Newest epoch before segment `seq`.
    epoch: u64,
    /// Newest record whose effects the scan may have seen: the log must reach it.
    needs: u64,
    prev: Digest,
}

/// Where the valid log ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tail {
    /// Newest epoch found, in a record or implied by the checkpoint.
    pub epoch: u64,
    /// Records replayed on top of the checkpoint.
    pub epochs: usize,
    /// Keys in the checkpoint, if there is one.
    pub checkpoint: Option<u64>,
    /// Last segment, and the bytes of it that are valid. 0 = there is none yet.
    pub seq: u64,
    pub valid_bytes: u64,
    /// The bytes after that belonged to commits that were never acknowledged.
    pub torn: bool,
    /// Bytes in all segments.
    pub log_bytes: u64,
    pub digest: Digest,
}

/// Everything a store holds, verified but not yet applied.
pub struct Recovered {
    pub checkpoint: Option<Checkpoint>,
    segs: Vec<Segment>,
    pub tail: Tail,
    /// Files the checkpoint has made redundant.
    pub stale: Vec<PathBuf>,
}

/// Read and verify the store in `dir` without changing it.
pub fn recover(dir: &Path, threads: usize) -> io::Result<Recovered> {
    let (mut segs, mut ckpts, mut stale) = (Vec::new(), Vec::new(), Vec::new());
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let seq = |p: &str, s: &str| u64::from_str_radix(name.strip_prefix(p)?.strip_suffix(s)?, 16).ok();
        if let Some(n) = seq("epochs-", ".log") {
            segs.push(n);
        } else if let Some(n) = seq("checkpoint-", ".snap") {
            ckpts.push(n);
        } else if name.ends_with(".tmp") {
            stale.push(e.path());
        }
    }
    segs.sort_unstable();
    ckpts.sort_unstable();
    let checkpoint = match ckpts.pop() {
        Some(seq) => Some(Checkpoint::open(&ckpt_path(dir, seq), seq, threads)?),
        None => None,
    };
    let first = checkpoint.as_ref().map_or(1, |c| c.seq);
    stale.extend(ckpts.iter().map(|&s| ckpt_path(dir, s)));
    stale.extend(segs.iter().filter(|&&s| s < first).map(|&s| seg_path(dir, s)));
    segs.retain(|&s| s >= first);
    if checkpoint.is_some() && segs.is_empty() || segs.iter().zip(first..).any(|(&s, want)| s != want) {
        return Err(bad(format!("log segment missing: need {first}.., have {segs:?}")));
    }

    let mut t = Tail::default();
    let mut needs = 0;
    if let Some(c) = &checkpoint {
        (t.epoch, t.digest, t.checkpoint, needs) = (c.epoch, c.prev, Some(c.entries), c.needs);
    }
    let mut out = Vec::new();
    for (i, &seq) in segs.iter().enumerate() {
        let map = Map::open(&seg_path(dir, seq))?;
        let b = map.bytes();
        let head_ok = b.len() >= BLOCK
            && (word(b, 0), word(b, 8)) == (SEG_MAGIC, seq)
            && blake3::hash(&b[..64]).as_bytes()[..] == b[64..96];
        if !head_ok || b[32..64] != t.digest {
            return Err(bad(format!("log segment {seq} is damaged or does not continue the one before it")));
        }
        t.epoch = t.epoch.max(word(b, 16));
        // Headers form a chain and are cheap; then check the bodies side by side.
        let (mut at, mut prev, mut epoch) = (BLOCK, t.digest, t.epoch);
        let mut recs: Vec<(usize, Head)> = Vec::new();
        while let Some(h) = read_head(&b[at..]) {
            if h.seq != seq || h.prev != prev || h.epoch <= epoch {
                break;
            }
            (prev, epoch) = (h.digest, h.epoch);
            at += h.size;
            recs.push((at - h.size, h));
        }
        let parts: Vec<_> = recs.iter().enumerate().flat_map(|(r, x)| (0..x.1.parts.len()).map(move |p| (r, p))).collect();
        let good: Vec<_> = recs.iter().map(|_| AtomicBool::new(true)).collect();
        parallel(threads, parts.len(), |i| {
            let (r, p) = parts[i];
            if !recs[r].1.part_ok(&b[recs[r].0..], p) {
                good[r].store(false, Relaxed);
            }
        });
        recs.truncate(good.iter().position(|g| !g.load(Relaxed)).unwrap_or(recs.len()));
        let mut end = BLOCK;
        if let Some((at, h)) = recs.last() {
            end = at + h.size;
            (t.epoch, t.digest) = (h.epoch, h.digest);
        }
        t.epochs += recs.len();
        let torn = b[end..].iter().any(|&x| x != 0);
        if torn && i + 1 < segs.len() {
            return Err(bad(format!("log segment {seq} is damaged at byte {end}")));
        }
        // Commits in flight may hit the disk in any order, so good records after a bad
        // one are normal in a torn tail, unless one of them knew the bad one was safe.
        for o in (end..if torn { b.len() } else { end }).step_by(BLOCK) {
            if let Some(h) = read_head(&b[o..]).filter(|h| h.seq == seq && h.durable > t.epoch) {
                let e = format!("log segment {seq} is damaged at byte {end}: epoch {} was durable", h.durable);
                return Err(bad(e));
            }
        }
        t.log_bytes += end as u64;
        (t.seq, t.valid_bytes, t.torn) = (seq, end as u64, torn);
        out.push(Segment { seq, map, recs });
    }
    if t.epoch < needs {
        return Err(bad(format!("log ends at epoch {} but the checkpoint needs {needs}", t.epoch)));
    }
    Ok(Recovered { checkpoint, segs: out, tail: t, stale })
}

impl Recovered {
    /// Visit the entries of every record in order: `f(epoch, key, value)`.
    pub fn replay<'a>(&'a self, mut f: impl FnMut(u64, KeyRef<'a>, ValRef<'a>)) -> io::Result<()> {
        for s in &self.segs {
            for (at, h) in &s.recs {
                let mut n = 0;
                for (from, to, _) in &h.parts {
                    let runs = read_runs(&s.map.bytes()[at + from..at + to], |k, v| f(h.epoch, k, v));
                    n += runs.ok_or_else(|| bad("verified record does not decode"))?;
                }
                if n != h.entries {
                    return Err(bad(format!("epoch {} of segment {} lacks entries", h.epoch, s.seq)));
                }
            }
        }
        Ok(())
    }
    /// `(epoch, ops, distinct keys, file bytes)` of every record.
    pub fn epochs(&self) -> Vec<(u64, u64, u64, usize)> {
        self.segs.iter().flat_map(|s| &s.recs).map(|(_, h)| (h.epoch, h.ops, h.entries, h.size)).collect()
    }
}

/// Writes a checkpoint under a temporary name.
pub struct CheckpointWriter {
    dir: PathBuf,
    tmp: PathBuf,
    file: File,
    at: u64,
    heads: blake3::Hasher,
    chunks: u64,
    entries: u64,
}
impl CheckpointWriter {
    pub fn new(dir: &Path, direct: bool, nocow: bool) -> io::Result<Self> {
        let tmp = dir.join("checkpoint.tmp");
        let file = create(&tmp, direct, nocow)?;
        Ok(Self { dir: dir.into(), tmp, file, at: 0, heads: blake3::Hasher::new(), chunks: 0, entries: 0 })
    }
    /// Start a chunk; append runs to the buffer, then call [`chunk`](Self::chunk).
    pub fn begin(buf: &mut Buf) {
        buf.clear();
        buf.grow(CHUNK_HEAD).fill(0);
    }
    pub fn chunk(&mut self, buf: &mut Buf, entries: u64) -> io::Result<()> {
        let len = buf.bytes().len() - CHUNK_HEAD;
        let digest = blake3::hash(&buf.bytes()[CHUNK_HEAD..]);
        let b = buf.bytes_mut();
        for (i, x) in [CHUNK_MAGIC, self.chunks, len as u64, entries].into_iter().enumerate() {
            set_word(b, i * 8, x);
        }
        b[32..64].copy_from_slice(digest.as_bytes());
        self.heads.update(&b[..CHUNK_HEAD]);
        buf.pad();
        self.file.write_all_at(buf.bytes(), self.at)?;
        self.at += buf.bytes().len() as u64;
        self.chunks += 1;
        self.entries += entries;
        Ok(())
    }
    /// Make it the store's checkpoint, durably. Returns its size.
    pub fn publish(mut self, seq: u64, epoch: u64, needs: u64, prev: &Digest) -> io::Result<u64> {
        let mut buf = Buf::default();
        let b = buf.grow(BLOCK);
        b.fill(0);
        self.at += BLOCK as u64;
        let words = [FOOT_MAGIC, self.chunks, self.entries, epoch, needs, seq, self.at];
        for (i, x) in words.into_iter().enumerate() {
            set_word(b, i * 8, x);
        }
        b[64..96].copy_from_slice(prev);
        b[96..128].copy_from_slice(self.heads.finalize().as_bytes());
        let d = blake3::hash(&b[..128]);
        b[128..160].copy_from_slice(d.as_bytes());
        self.file.write_all_at(b, self.at - BLOCK as u64)?;
        self.file.sync_all()?;
        std::fs::rename(&self.tmp, ckpt_path(&self.dir, seq))?;
        sync_dir(&self.dir)?;
        Ok(self.at)
    }
}

impl Checkpoint {
    fn open(path: &Path, seq: u64, threads: usize) -> io::Result<Self> {
        let map = Map::open(path)?;
        let b = map.bytes();
        let err = || bad(format!("checkpoint {} is damaged", path.display()));
        let foot = b.len().checked_sub(BLOCK).map(|at| &b[at..]).ok_or_else(err)?;
        let ok = (word(foot, 0), word(foot, 40), word(foot, 48)) == (FOOT_MAGIC, seq, b.len() as u64)
            && blake3::hash(&foot[..128]).as_bytes()[..] == foot[128..160];
        if !ok {
            return Err(err());
        }
        let (mut at, mut chunks, mut heads) = (0, Vec::new(), blake3::Hasher::new());
        for i in 0..word(foot, 8) {
            let h = b.get(at..at + CHUNK_HEAD).ok_or_else(err)?;
            let end = at + CHUNK_HEAD + word(h, 16) as usize;
            if (word(h, 0), word(h, 8)) != (CHUNK_MAGIC, i) || end > b.len() - BLOCK {
                return Err(err());
            }
            heads.update(h);
            chunks.push((at + CHUNK_HEAD, end));
            at = end.next_multiple_of(BLOCK);
        }
        if heads.finalize().as_bytes()[..] != foot[96..128] {
            return Err(err());
        }
        let ok = AtomicBool::new(true);
        parallel(threads, chunks.len(), |i| {
            let (from, to) = chunks[i];
            if blake3::hash(&b[from..to]).as_bytes()[..] != b[from - 32..from] {
                ok.store(false, Relaxed);
            }
        });
        if !ok.load(Relaxed) {
            return Err(err());
        }
        let (entries, epoch, needs) = (word(foot, 16), word(foot, 24), word(foot, 32));
        let prev = foot[64..96].try_into().unwrap();
        Ok(Self { chunks, entries, seq, size: b.len() as u64, epoch, needs, prev, map })
    }
    pub fn chunks(&self) -> usize {
        self.chunks.len()
    }
    pub fn read<'a>(&'a self, chunk: usize, f: impl FnMut(KeyRef<'a>, ValRef<'a>)) -> io::Result<()> {
        let (from, to) = self.chunks[chunk];
        read_runs(&self.map.bytes()[from..to], f).map(drop).ok_or_else(|| bad("verified checkpoint does not decode"))
    }
}

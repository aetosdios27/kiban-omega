//! The log writer: one thread that places, writes and syncs epoch records.
//!
//! With `io_uring`, records are cut into 1 MiB writes that run side by side, and the
//! next epochs' writes start while the sync of the previous ones is still going. One
//! `fdatasync` at a time covers every record written before it began. An epoch is
//! durable once a sync that started after its last write, and after those of all
//! epochs before it, has finished. Without `io_uring` the same loop is `pwrite` and
//! `fdatasync`, grouping whatever has queued up.

use crate::engine::Shared;
use crate::format::{BLOCK, Buf, Digest, Record};
use crate::log;
use io_uring::{IoUring, opcode, types};
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::*;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

const CHUNK: usize = 1 << 20;
const DEPTH: usize = 16;
/// While an `fdatasync` is in flight, cap concurrent writes so the sync is not
/// starved behind a deep queue of writes on btrfs/NVMe.
const SYNC_DEPTH: usize = 8;

/// A counter the kernel can wait on, to interrupt a wait for I/O.
pub struct Wake(File);
impl Wake {
    pub fn new() -> io::Result<Self> {
        // SAFETY: creates a descriptor we then own.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        // SAFETY: as above.
        if fd < 0 { Err(io::Error::last_os_error()) } else { Ok(Self(unsafe { File::from_raw_fd(fd) })) }
    }
    pub fn notify(&self) {
        let _ = io::Write::write(&mut &self.0, &1u64.to_ne_bytes());
    }
    fn clear(&self) {
        let _ = io::Read::read(&mut &self.0, &mut [0; 8]);
    }
}

pub enum Msg {
    /// An epoch, in order; `None` if it had no writes.
    Epoch(u64, Option<Record>),
    /// Start a new segment. Answered once everything before it is durable.
    Rotate(Sender<io::Result<Rotated>>),
}
pub struct Rotated {
    /// The new segment, the newest epoch before it, and its last record's digest.
    pub seq: u64,
    pub epoch: u64,
    pub prev: Digest,
    /// Bytes in all closed segments.
    pub closed: u64,
}

pub struct Writer {
    pub s: Arc<Shared>,
    pub rx: Receiver<Msg>,
    pub back: Sender<Vec<Buf>>,
    pub wake: Arc<Wake>,
    pub dir: PathBuf,
    pub file: File,
    pub seq: u64,
    /// Next free byte, and the end of the preallocated space.
    pub at: u64,
    pub end: u64,
    pub prev: Digest,
    /// Newest epoch and newest record that are durable.
    pub epoch: u64,
    pub rec: u64,
}

/// `(newest epoch, newest record)` up to some point.
type Upto = (u64, u64);

/// A record on its way to the disk, or an empty epoch keeping its place in line.
struct Pending {
    epoch: u64,
    rec: Option<Record>,
    left: usize,
}
struct Write {
    ptr: *const u8,
    len: usize,
    at: u64,
    /// Running number of the [`Pending`] it belongs to.
    of: u64,
}

/// Without `io_uring`: how long to go on writing before a sync.
const LONGEST: Duration = Duration::from_millis(5);
/// Messages to take before looking after writes and syncs again.
const AT_ONCE: usize = 64;

impl Writer {
    pub fn run(mut self, ring: Option<IoUring>) {
        let r = match ring {
            Some(ring) => self.uring(ring),
            None => self.plain(),
        };
        if let Err(e) = r {
            // After a failed write or sync the kernel may have dropped the data, so
            // nothing later can be trusted either: stop for good.
            eprintln!("kiban-pocket: epoch log failed: {e}");
            self.s.failed.store(true, Release);
            self.s.notify();
            while let Ok(m) = self.rx.recv() {
                match m {
                    Msg::Epoch(_, Some(r)) => self.release(r),
                    Msg::Epoch(..) => {}
                    Msg::Rotate(tx) => drop(tx.send(Err(io::Error::other("the log has failed")))),
                }
            }
        } else {
            // Give unused preallocated space back.
            let _ = self.file.set_len(self.at);
        }
    }

    fn release(&self, r: Record) {
        self.s.queued.fetch_sub(r.size(), Release);
        self.s.waiting.fetch_sub(1, Release);
        let _ = self.back.send(r.bufs);
    }

    fn wrote(&self, bytes: usize, in_flight_done: usize) {
        let rem = self.s.queued.load(Relaxed).saturating_sub(in_flight_done);
        self.s.pace.wrote(bytes, rem, self.s.cfg.queue_bytes);
    }

    /// Give a record its place and make sure there is space for it.
    fn place(&mut self, r: &mut Record) -> u64 {
        self.prev = r.stamp(self.seq, self.rec, &self.prev);
        let (at, size) = (self.at, r.size() as u64);
        self.at += size;
        if self.at > self.end {
            let more = (self.at / 2).clamp(4 << 20, 256 << 20);
            self.end = (self.at + more).next_multiple_of(BLOCK as u64);
            // Saves a size change per sync; failure is fine.
            // SAFETY: valid descriptor.
            unsafe { libc::fallocate(self.file.as_raw_fd(), 0, at as i64, (self.end - at) as i64) };
        }
        self.s.n.log_bytes.fetch_add(size, Relaxed);
        at
    }

    fn durable(&mut self, (epoch, rec): Upto) {
        (self.epoch, self.rec) = (epoch, rec);
        self.s.durable_rec.store(rec, Release);
        self.s.durable.store(epoch, Release);
        self.s.notify();
        self.s.maybe_checkpoint(self.at);
    }

    /// Everything so far is durable: close this segment and open the next.
    fn rotate(&mut self) -> io::Result<Rotated> {
        let (direct, nocow) = (self.s.cfg.direct_io, self.s.cfg.nocow);
        let next = log::new_segment(&self.dir, self.seq + 1, self.epoch, &self.prev, direct, nocow)?;
        self.file.set_len(self.at)?;
        self.file.sync_all()?;
        let closed = self.s.closed_bytes.fetch_add(self.at, AcqRel) + self.at;
        self.file = next;
        self.seq += 1;
        (self.at, self.end) = (BLOCK as u64, 0);
        Ok(Rotated { seq: self.seq, epoch: self.epoch, prev: self.prev, closed })
    }
    fn answer(&mut self, tx: Sender<io::Result<Rotated>>) -> io::Result<()> {
        // If this fails half-way the old segment is still the last one and still open.
        let r = self.rotate();
        let failed = r.as_ref().err().map(|e| io::Error::new(e.kind(), e.to_string()));
        let _ = tx.send(r);
        failed.map_or(Ok(()), Err)
    }

    fn plain(&mut self) -> io::Result<()> {
        loop {
            let first = match self.rx.try_recv() {
                Ok(m) => m,
                Err(TryRecvError::Empty) => {
                    self.s.pace.idle();
                    match self.rx.recv() {
                        Ok(m) => m,
                        Err(_) => return Ok(()),
                    }
                }
                Err(TryRecvError::Disconnected) => return Ok(()),
            };
            let (mut upto, mut dirty, mut turn) = ((self.epoch, self.rec), false, None);
            let mut next = Some(first);
            let begin = Instant::now();
            while let Some(m) = next.take() {
                match m {
                    Msg::Rotate(tx) => {
                        turn = Some(tx);
                        break;
                    }
                    Msg::Epoch(e, None) => upto.0 = e,
                    Msg::Epoch(e, Some(mut r)) => {
                        let mut at = self.place(&mut r);
                        let mut done = 0usize;
                        for b in &r.bufs {
                            self.file.write_all_at(b.bytes(), at)?;
                            done += b.bytes().len();
                            self.wrote(b.bytes().len(), done);
                            at += b.bytes().len() as u64;
                        }
                        self.release(r);
                        (upto, dirty) = ((e, e), true);
                    }
                }
                // Epochs may arrive as fast as they are written. The sync must not wait for a
                // moment without any.
                if begin.elapsed() > LONGEST {
                    break;
                }
                next = self.rx.try_recv().ok();
            }
            if dirty {
                let t = Instant::now();
                self.file.sync_data()?;
                self.s.n.sync(t);
            }
            self.durable(upto);
            if let Some(tx) = turn {
                self.answer(tx)?;
            }
        }
    }

    fn uring(&mut self, mut ring: IoUring) -> io::Result<()> {
        const SYNC: u64 = u64::MAX;
        const WAKE: u64 = u64::MAX - 1;
        let mut line: VecDeque<Pending> = VecDeque::new();
        // Number of the front of `line`.
        let mut front = 0u64;
        let mut todo: VecDeque<Write> = VecDeque::new();
        let mut flying: [Option<Write>; DEPTH] = [const { None }; DEPTH];
        let mut n_flying = 0;
        let mut in_flight_done = 0usize;
        let mut syncing: Option<(Upto, Instant)> = None;
        // Written, but no sync has begun since.
        let mut written: Option<Upto> = None;
        let (mut armed, mut open) = (false, true);
        let mut turn = None;
        let mut error: Option<io::Error> = None;
        let push = |ring: &mut IoUring, e: &io_uring::squeue::Entry| {
            // SAFETY: buffers live in `line` until their writes complete; the ring has
            // room for every operation that can be in flight.
            unsafe { ring.submission().push(e) }.expect("submission queue sized for the worst case");
        };
        loop {
            // Buffers handed to the kernel must outlive the writes, so even after an
            // error wait for what is in flight.
            if n_flying == 0
                && syncing.is_none()
                && let Some(e) = error.take()
            {
                for p in line.drain(..) {
                    p.rec.into_iter().for_each(|r| self.release(r));
                }
                return Err(e);
            }
            // Not until there are none left: they may arrive as fast as this takes them.
            for _ in 0..AT_ONCE {
                if !open || turn.is_some() || error.is_some() {
                    break;
                }
                let idle = line.is_empty() && syncing.is_none() && written.is_none();
                let m = if idle {
                    match self.rx.try_recv() {
                        Ok(m) => Ok(m),
                        Err(TryRecvError::Empty) => {
                            self.s.pace.idle();
                            self.rx.recv().map_err(|_| TryRecvError::Disconnected)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    self.rx.try_recv()
                };
                match m {
                    Ok(Msg::Rotate(tx)) => turn = Some(tx),
                    Ok(Msg::Epoch(epoch, mut rec)) => {
                        let mut left = 0;
                        if let Some(r) = &mut rec {
                            let mut at = self.place(r);
                            for c in r.bufs.iter().flat_map(|b| b.bytes().chunks(CHUNK)) {
                                let of = front + line.len() as u64;
                                todo.push_back(Write { ptr: c.as_ptr(), len: c.len(), at, of });
                                at += c.len() as u64;
                                left += 1;
                            }
                        }
                        line.push_back(Pending { epoch, rec, left });
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => open = false,
                }
            }
            let fd = types::Fd(self.file.as_raw_fd());
            let limit = if syncing.is_some() { SYNC_DEPTH } else { DEPTH };
            while n_flying < limit && error.is_none() {
                let Some(w) = todo.pop_front() else { break };
                let i = flying.iter().position(|f| f.is_none()).unwrap();
                let op = opcode::Write::new(fd, w.ptr, w.len as u32).offset(w.at);
                push(&mut ring, &op.build().user_data(i as u64));
                flying[i] = Some(w);
                n_flying += 1;
            }
            while line.front().is_some_and(|p| p.left == 0) {
                let p = line.pop_front().unwrap();
                front += 1;
                let rec = match p.rec {
                    Some(r) => {
                        in_flight_done = in_flight_done.saturating_sub(r.size());
                        self.release(r);
                        p.epoch
                    }
                    // Keep the newest record known in line.
                    None => written.or(syncing.map(|s| s.0)).map_or(self.rec, |u| u.1),
                };
                written = Some((p.epoch, rec));
            }
            if let (Some(u), None, None) = (written, syncing, &error) {
                written = None;
                if u.1 == self.rec {
                    self.durable(u);
                } else {
                    let op = opcode::Fsync::new(fd).flags(types::FsyncFlags::DATASYNC);
                    push(&mut ring, &op.build().user_data(SYNC));
                    syncing = Some((u, Instant::now()));
                }
            }
            if n_flying == 0 && syncing.is_none() {
                if error.is_none() && line.is_empty() && written.is_none() {
                    if let Some(tx) = turn.take() {
                        self.answer(tx)?;
                    } else if !open {
                        return Ok(());
                    }
                }
                continue;
            }
            if !armed && open && turn.is_none() {
                let op = opcode::PollAdd::new(types::Fd(self.wake.0.as_raw_fd()), libc::POLLIN as u32);
                push(&mut ring, &op.build().user_data(WAKE));
                armed = true;
            }
            match ring.submit_and_wait(1) {
                Err(e) if !matches!(e.raw_os_error(), Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)) => {
                    // The ring itself is broken: writes may still be in flight, so
                    // their buffers can never be reused.
                    std::mem::forget(line);
                    return Err(e);
                }
                _ => {}
            }
            while let Some(c) = ring.completion().next() {
                let res = c.result();
                match c.user_data() {
                    WAKE => {
                        self.wake.clear();
                        armed = false;
                    }
                    SYNC => {
                        let (u, t) = syncing.take().unwrap();
                        if res < 0 {
                            error.get_or_insert(io::Error::from_raw_os_error(-res));
                        } else if error.is_none() {
                            self.s.n.sync(t);
                            self.durable(u);
                        }
                    }
                    i => {
                        let mut w = flying[i as usize].take().unwrap();
                        n_flying -= 1;
                        if res == -libc::EINTR || res == -libc::EAGAIN {
                            todo.push_front(w);
                        } else if res <= 0 {
                            let e = if res == 0 { libc::EIO } else { -res };
                            error.get_or_insert(io::Error::from_raw_os_error(e));
                        } else if (res as usize) < w.len {
                            let n = res as usize;
                            in_flight_done += n;
                            self.wrote(n, in_flight_done);
                            // SAFETY: still inside the same buffer.
                            w.ptr = unsafe { w.ptr.add(n) };
                            w.len -= n;
                            w.at += n as u64;
                            todo.push_front(w);
                        } else {
                            line[(w.of - front) as usize].left -= 1;
                            in_flight_done += w.len;
                            self.wrote(w.len, in_flight_done);
                        }
                    }
                }
            }
        }
    }
}

/// A ring, if this kernel (and sandbox) allows one.
pub fn ring() -> Option<IoUring> {
    let ring = IoUring::builder().setup_cqsize(4 * DEPTH as u32).build(2 * DEPTH as u32).ok()?;
    let mut p = io_uring::Probe::new();
    ring.submitter().register_probe(&mut p).ok()?;
    let need = [opcode::Write::CODE, opcode::Fsync::CODE, opcode::PollAdd::CODE];
    need.iter().all(|&c| p.is_supported(c)).then_some(ring)
}

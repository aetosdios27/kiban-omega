//! Shared state, opening and closing, and the committer (seal, gather, hand over).

use crate::arena::Arena;
use crate::format::{Buf, HEADER, Item, PART, RUN, Record, emit_run};
use crate::gather::{Gather, Missed};
use crate::io::{Msg, Wake, Writer};
use crate::log::{self, Tail};
use crate::maint;
use crate::order::Order;
use crate::pace::Pace;
use crate::pocket::{MAX_POCKET_BITS, MIN_POCKET_BITS, Table};
use crate::region::{Pool, Region};
use crate::session::{Ctx, JEntry, MAX_SESSIONS, SLACK, Session};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

pub(crate) const IDLE: u64 = 0;

#[derive(Clone, Debug)]
pub struct Config {
    /// Directory of the store. `None` = memory only, nothing is ever durable.
    pub path: Option<PathBuf>,
    /// The table starts with, and never shrinks below, `2^pocket_bits` pockets of
    /// four slots.
    pub pocket_bits: u32,
    /// The table never grows beyond this. Up to 5/8 of its slots are then always
    /// usable; beyond that inserts can fail with [`Error::Full`].
    pub max_pocket_bits: u32,
    /// Address space for keys and values longer than 8 bytes, backed lazily.
    pub arena_bytes: usize,
    pub huge_pages: bool,
    /// First touches one session may make per epoch before it waits.
    pub journal_cap: usize,
    /// Longest an epoch with writes stays open.
    pub interval: Duration,
    /// Overwritten bytes one session may have waiting for reclamation before its
    /// writes wait for the epochs to catch up.
    pub retire_cap: u64,
    /// Threads that encode a large epoch side by side (and that move a table). Sessions
    /// that would have to wait for them help out.
    pub helpers: usize,
    /// Encoded epochs waiting for the disk may take this much memory. Writers are slowed
    /// down to the speed of the disk well before that.
    pub queue_bytes: usize,
    /// Take a checkpoint once the log is this long *and* longer than the last
    /// checkpoint, and after opening a store with much log to replay. `None` = only when
    /// [`Engine::checkpoint`] is called.
    pub checkpoint_log_bytes: Option<u64>,
    /// Use `io_uring` when the kernel has it.
    pub io_uring: bool,
    /// Bypass the page cache for the log and checkpoints, where possible.
    pub direct_io: bool,
    /// On btrfs, create log files without copy-on-write.
    pub nocow: bool,
    /// Fixed hash seed, for tests. Normally every open draws a random one, so nobody
    /// can choose keys that collide.
    pub seed: Option<u64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            path: None,
            pocket_bits: 16,
            max_pocket_bits: 32,
            arena_bytes: 256 << 30,
            huge_pages: true,
            journal_cap: 1 << 16,
            interval: Duration::from_millis(5),
            retire_cap: 64 << 20,
            helpers: 4,
            queue_bytes: 256 << 20,
            checkpoint_log_bytes: Some(4 << 30),
            io_uring: true,
            direct_io: true,
            nocow: true,
            seed: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The table is at its size limit, or the arena is used up.
    Full,
    /// The key holds a value of another length than the batch asked for.
    Shape,
    /// Key plus value exceed 256 MiB.
    TooLarge,
    /// The log failed; nothing after `durable_epoch()` is safe.
    Log,
    /// The engine is memory-only.
    Volatile,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Error::Full => "table or arena is full",
            Error::Shape => "value has another length than the batch asked for",
            Error::TooLarge => "key and value are too large",
            Error::Log => "the epoch log has failed",
            Error::Volatile => "the engine has no log",
        })
    }
}
impl std::error::Error for Error {}
impl From<Error> for io::Error {
    fn from(e: Error) -> Self {
        io::Error::other(e)
    }
}

/// A log longer than this *and* longer than the checkpoint is replaced by a new checkpoint,
/// in the background, right after opening.
const REPLAY_AGAIN: u64 = 8 << 20;

#[derive(Default)]
pub(crate) struct Counters {
    epochs: AtomicU64,
    ops: AtomicU64,
    distinct: AtomicU64,
    pub log_bytes: AtomicU64,
    syncs: AtomicU64,
    sync_ns: AtomicU64,
    gather_ns: AtomicU64,
    chase_ns: AtomicU64,
    scrubbed: AtomicU64,
    pub resizes: AtomicU64,
    pub checkpoints: AtomicU64,
}
impl Counters {
    pub fn sync(&self, since: Instant) {
        self.syncs.fetch_add(1, Relaxed);
        self.sync_ns.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }
}
/// Totals since open.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Epochs that had writes, their operations and distinct keys.
    pub epochs: u64,
    pub ops: u64,
    pub distinct: u64,
    pub log_bytes: u64,
    pub syncs: u64,
    pub sync_ns: u64,
    /// Time spent resolving and encoding epochs.
    pub gather_ns: u64,
    /// Part of that spent on keys the next epoch had already overwritten.
    pub chase_ns: u64,
    pub scrubbed: u64,
    /// Tables finished replacing: growth, shrinkage and tombstone removal.
    pub resizes: u64,
    pub checkpoints: u64,
}

/// Slots claimed in one table. Shared between the views it appears in.
#[repr(align(128))]
#[derive(Default)]
pub(crate) struct Usage {
    /// Taken over from the table before.
    pub moved: AtomicUsize,
    /// Claimed by inserts, and how many of those there may be.
    pub fresh: AtomicUsize,
    pub room: AtomicUsize,
}
impl Usage {
    pub fn claimed(&self) -> usize {
        self.moved.load(Relaxed) + self.fresh.load(Relaxed)
    }
}

/// The table(s) in use during a range of epochs. Never freed before the engine, so
/// comparing addresses tells whether anything changed.
///
/// While a table is being replaced, `old` is immutable from the moment `sealed` is
/// set, and the new table wins wherever it has an entry.
pub(crate) struct View {
    pub new: Table,
    pub old: Option<Table>,
    pub usage: Arc<Usage>,
    /// First epoch of this view.
    pub born: u64,
    /// Everyone has left the last epoch that wrote to `old`.
    pub sealed: AtomicBool,
    pub job: Job,
}
/// Progress of the threads emptying `old`, in chunks.
#[repr(align(128))]
#[derive(Default)]
pub(crate) struct Job {
    pub next: AtomicUsize,
    pub done: AtomicUsize,
    pub finished: AtomicBool,
    /// Some entry did not fit the new table. Both tables then stay in use.
    pub stuck: AtomicBool,
}

/// Encoded epochs copied for a running [`Session::export`].
#[derive(Default)]
pub(crate) struct Tee {
    pub epochs: VecDeque<(u64, Vec<Vec<u8>>)>,
    pub bytes: usize,
    /// The export is busy in its sink, and will come back for more without needing
    /// the committer.
    pub sinking: bool,
}

pub(crate) struct Shared {
    pub cfg: Config,
    pub seed: u64,
    pub arena: Arena,
    pub pool: Pool,
    /// Current epoch; starts at 1 so `IDLE` is never an epoch.
    pub cur: AtomicU64,
    /// Newest epoch that is quiescent and fully copied out of shared memory.
    pub gathered: AtomicU64,
    pub durable: AtomicU64,
    pub durable_rec: AtomicU64,
    /// First epoch that is logged; `u64::MAX` while memory-only or recovering.
    pub log_from: AtomicU64,
    /// Set by `open` after recovery: start logging, from an epoch of at least this.
    start_log: AtomicU64,
    pub failed: AtomicBool,
    /// View of each live epoch, by parity, and the newest one.
    pub views: [AtomicPtr<View>; 2],
    pub view: AtomicPtr<View>,
    all_views: Mutex<Vec<*mut View>>,
    /// View in which somebody ran out of room, and view known to be beyond help.
    pub want_room: AtomicPtr<View>,
    pub no_room: AtomicPtr<View>,
    /// Threads that move tables, and the one that keeps the keys in order.
    pub movers: Mutex<Vec<JoinHandle<()>>>,
    seal: AtomicBool,
    pub stop: AtomicBool,
    committer: OnceLock<Thread>,
    ctxs: [OnceLock<Box<Ctx>>; MAX_SESSIONS],
    n_ctx: AtomicUsize,
    wait: (Mutex<()>, Condvar),
    /// The epoch being encoded, if it is large. `gathering` is a cheap look at it.
    pub gather: Mutex<Option<Arc<Gather>>>,
    pub gathering: AtomicBool,
    /// Bytes of records not yet written.
    pub queued: AtomicUsize,
    /// Number of those records.
    pub waiting: AtomicUsize,
    pub pace: Pace,
    pub order: Order,
    pub tee: Mutex<Option<Tee>>,
    pub closed_bytes: AtomicU64,
    pub ckpt: maint::Request,
    pub n: Counters,
}
// SAFETY: the raw pointers are to leaked `View`s, freed only in `drop`; everything
// else is `Sync` on its own.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Drop for Shared {
    fn drop(&mut self) {
        for v in self.all_views.get_mut().unwrap().drain(..) {
            // SAFETY: made by `Box::into_raw`; no session can outlive us.
            drop(unsafe { Box::from_raw(v) });
        }
    }
}

/// One half of a session journal for `entries`, or `None` if its buffers or mapping
/// would overflow.
fn journal_half(entries: usize) -> Option<usize> {
    const HUGE: usize = 2 << 20;
    let half = entries.checked_mul(size_of::<JEntry>())?.checked_next_multiple_of(4096)?.max(4096);
    let total = half.checked_mul(2)?.checked_add(2 * HUGE)?;
    (total <= isize::MAX as usize).then_some(half)
}

impl Shared {
    pub fn request_seal(&self) {
        if !self.seal.load(Relaxed)
            && !self.seal.swap(true, AcqRel)
            && let Some(t) = self.committer.get()
        {
            t.unpark();
        }
    }
    pub fn ctxs(&self) -> impl Iterator<Item = &Ctx> {
        self.ctxs[..self.n_ctx.load(Acquire)].iter().filter_map(|c| c.get().map(|b| &**b))
    }
    pub fn notify(&self) {
        let _g = self.wait.0.lock().unwrap();
        self.wait.1.notify_all();
    }
    pub fn failed(&self) -> bool {
        self.failed.load(Relaxed)
    }
    pub fn live(&self) -> usize {
        self.ctxs().map(|c| c.live.load(Relaxed)).sum::<i64>().max(0) as usize
    }
    /// Out-of-line bytes that live and buried keys take up.
    pub fn arena_bytes_live(&self) -> u64 {
        self.ctxs().map(|c| c.bytes.load(Relaxed)).sum::<i64>().max(0) as u64
    }
    /// Claim a place for a session, reusing one that is free.
    pub fn ctx(&self) -> Option<&Ctx> {
        if let Some(c) = self.ctxs().find(|c| !c.taken.swap(true, AcqRel)) {
            return Some(c);
        }
        let _g = self.wait.0.lock().unwrap();
        let i = self.n_ctx.load(Relaxed);
        if i == MAX_SESSIONS {
            return None;
        }
        let n = if self.cfg.path.is_some() { self.cfg.journal_cap } else { 0 };
        let half = journal_half(n).expect("checked in Engine::open");
        let mem = Region::new(2 * half, self.cfg.huge_pages && half >= 1 << 20).expect("session buffers");
        let ctx = self.ctxs[i].get_or_init(|| Box::new(Ctx::new(mem, half)));
        self.n_ctx.store(i + 1, Release);
        Some(ctx)
    }
    pub fn publish_view(&self, v: View) -> *mut View {
        let p = Box::into_raw(Box::new(v));
        self.all_views.lock().unwrap().push(p);
        p
    }
    pub fn wait_durable(&self, e: u64) -> Result<(), Error> {
        if self.cfg.path.is_none() {
            return Err(Error::Volatile);
        }
        let mut asked = IDLE;
        while self.durable.load(Acquire) < e {
            if self.failed.load(Acquire) {
                return Err(Error::Log);
            }
            // Once is enough. A second time, just as the epoch ends, would end the next one.
            let cur = self.cur.load(Acquire);
            if cur <= e && cur != asked {
                self.request_seal();
                asked = cur;
            }
            if self.gathered.load(Acquire) < e && self.help_gather(true) {
                continue;
            }
            let g = self.wait.0.lock().unwrap();
            if self.durable.load(Acquire) < e && !self.failed.load(Acquire) {
                drop(self.wait.1.wait_timeout(g, Duration::from_millis(1)).unwrap());
            }
        }
        Ok(())
    }
    /// Take part in encoding a large epoch, for one task. False if there is nothing to do.
    pub fn help_gather(&self, helper: bool) -> bool {
        if !self.gathering.load(Acquire) {
            return false;
        }
        let g = self.gather.lock().unwrap().clone();
        g.is_some_and(|g| g.work(self, helper))
    }
    /// Block until epoch `e` is quiescent and gathered.
    pub fn wait_gathered(&self, e: u64) {
        let mut n = 0;
        while self.gathered.load(Acquire) < e {
            self.request_seal();
            pause(&mut n);
        }
    }
}

/// Spin, then yield, then sleep.
pub(crate) fn pause(n: &mut u32) {
    *n += 1;
    match *n {
        0..100 => std::hint::spin_loop(),
        100..200 => thread::yield_now(),
        _ => thread::sleep(Duration::from_micros(50)),
    }
}

pub struct Engine {
    s: Arc<Shared>,
    /// Background checkpoint thread, stopped before `threads` so the committer and log
    /// writer stay alive while an in-flight checkpoint finishes or aborts.
    ckpt: Option<JoinHandle<()>>,
    /// In the order in which they must stop.
    threads: Vec<JoinHandle<()>>,
    recovered: Tail,
    uring: bool,
    lock: Option<File>,
}

fn membarrier(cmd: libc::c_int) -> io::Result<()> {
    // SAFETY: no pointers involved.
    let r = unsafe { libc::syscall(libc::SYS_membarrier, cmd, 0, 0) };
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

/// Table size for recovery: <= 5/8 load so bulk loading completes with zero resizes
/// while matching the steady-state memory footprint of normal inserts.
fn bits_for_load(live: usize, least: u32) -> u32 {
    (live.saturating_mul(8) / 5).div_ceil(4).max(1).next_power_of_two().trailing_zeros().max(least)
}
/// Smallest table that `live` keys fill at most half.
fn bits_for(live: usize, least: u32) -> u32 {
    (live * 2).div_ceil(4).max(1).next_power_of_two().trailing_zeros().max(least)
}
/// Slots that may be claimed at all, of `slots`; and while entries are being moved in.
fn capacity(slots: usize) -> usize {
    slots / 8 * 7
}
fn moving_capacity(slots: usize) -> usize {
    slots / 8 * 5
}

impl Engine {
    /// Open the store at `cfg.path`, or make one: load the checkpoint, then replay the
    /// log after it.
    pub fn open(mut cfg: Config) -> io::Result<Self> {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("cmpxchg16b")) {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "needs AVX2 and CMPXCHG16B"));
        }
        assert!(cfg.journal_cap > 2 * SLACK, "journal_cap too small");
        if journal_half(cfg.journal_cap).is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "journal_cap too large"));
        }
        cfg.pocket_bits = cfg.pocket_bits.max(MIN_POCKET_BITS);
        cfg.max_pocket_bits = cfg.max_pocket_bits.clamp(cfg.pocket_bits, MAX_POCKET_BITS);
        cfg.helpers = cfg.helpers.max(1);
        membarrier(libc::MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED)?;

        let cores = thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let mut found = None;
        let mut lock = None;
        if let Some(dir) = &cfg.path {
            std::fs::create_dir_all(dir)?;
            let l = OpenOptions::new().write(true).create(true).truncate(false).open(dir.join("LOCK"))?;
            l.try_lock().map_err(|e| io::Error::other(format!("store is in use: {e}")))?;
            lock = Some(l);
            found = Some(log::recover(dir, cores)?);
        }
        let keys = found.as_ref().map_or(0, |f| f.estimate_distinct_keys());
        let bits = bits_for_load(keys, cfg.pocket_bits).min(cfg.max_pocket_bits);

        let pool = Pool::default();
        let table = Table::new(pool.take(64 << bits, cfg.huge_pages)?, bits);
        let usage = Usage { room: AtomicUsize::new(capacity(table.slots())), ..Default::default() };
        let view = View {
            new: table,
            old: None,
            usage: Arc::new(usage),
            born: 1,
            sealed: AtomicBool::new(true),
            job: Job::default(),
        };
        let random = || std::hash::RandomState::new().build_hasher().finish();
        let s = Arc::new(Shared {
            seed: cfg.seed.unwrap_or_else(random),
            arena: Arena::new(cfg.arena_bytes, cfg.huge_pages)?,
            pool,
            cur: AtomicU64::new(1),
            gathered: AtomicU64::new(0),
            durable: AtomicU64::new(0),
            durable_rec: AtomicU64::new(0),
            log_from: AtomicU64::new(u64::MAX),
            start_log: AtomicU64::new(0),
            failed: AtomicBool::new(false),
            views: Default::default(),
            view: Default::default(),
            all_views: Default::default(),
            want_room: Default::default(),
            no_room: Default::default(),
            movers: Default::default(),
            seal: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            committer: OnceLock::new(),
            ctxs: [const { OnceLock::new() }; MAX_SESSIONS],
            n_ctx: AtomicUsize::new(0),
            wait: Default::default(),
            gather: Default::default(),
            gathering: AtomicBool::new(false),
            queued: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            pace: Pace::default(),
            order: Order::default(),
            tee: Default::default(),
            closed_bytes: AtomicU64::new(0),
            ckpt: Default::default(),
            n: Counters::default(),
            cfg,
        });
        let v = s.publish_view(view);
        s.views.iter().chain([&s.view]).for_each(|p| p.store(v, Release));

        // Recovery runs through ordinary sessions, on an engine that does not log yet.
        let (tx, rx) = channel();
        let (back_tx, back) = channel();
        let wake = Arc::new(Wake::new()?);
        let (s2, tx2, wake2) = (s.clone(), tx.clone(), wake.clone());
        let committer = spawn("pocket-commit", move || {
            let _ = s2.committer.set(thread::current());
            Committer {
                s: &s2,
                tx: tx2,
                wake: wake2,
                back,
                spare: Vec::new(),
                scrub_at: 0,
                helpers: HelperPool::default(),
                chase_tab: ChaseTable::default(),
            }
            .run();
        })?;
        let mut eng = Self { s, ckpt: None, threads: vec![committer], recovered: Tail::default(), uring: false, lock };
        if let Some(found) = found {
            eng.start(found, cores, tx, rx, back_tx, wake)?;
        }
        Ok(eng)
    }

    /// Apply what recovery found, then switch logging on.
    fn start(
        &mut self,
        found: log::Recovered,
        cores: usize,
        tx: Sender<Msg>,
        rx: Receiver<Msg>,
        back: Sender<Vec<Buf>>,
        wake: Arc<Wake>,
    ) -> io::Result<()> {
        let s = &self.s;
        let dir = s.cfg.path.clone().unwrap();
        maint::load(s, &found, cores)?;
        let mut tail = found.tail.clone();
        let size = found.checkpoint.as_ref().map_or(0, |c| c.size);
        s.ckpt.last_size.store(size, Relaxed);
        for f in &found.stale {
            std::fs::remove_file(f)?;
        }
        drop(found);
        let file = if tail.seq == 0 {
            tail.seq = 1;
            tail.valid_bytes = crate::format::BLOCK as u64;
            tail.log_bytes = tail.valid_bytes;
            log::new_segment(&dir, 1, tail.epoch, &tail.digest, s.cfg.direct_io, s.cfg.nocow)?
        } else {
            let f = log::open_rw(&log::seg_path(&dir, tail.seq), s.cfg.direct_io)?;
            // Drop the torn tail, so it can never sit in front of a new record.
            f.set_len(tail.valid_bytes)?;
            f.sync_all()?;
            f
        };
        log::sync_dir(&dir)?;
        s.closed_bytes.store(tail.log_bytes - tail.valid_bytes, Relaxed);
        s.start_log.store(tail.epoch + 1, Release);
        // Until that epoch has begun, and not only been announced: what is written in the one
        // before is not logged.
        let mut n = 0;
        while s.cur.load(Acquire) < s.log_from.load(Acquire) {
            s.request_seal();
            pause(&mut n);
        }
        let ring = if s.cfg.io_uring { crate::io::ring() } else { None };
        self.uring = ring.is_some();
        let w = Writer {
            s: s.clone(),
            rx,
            back,
            wake: wake.clone(),
            dir,
            file,
            seq: tail.seq,
            at: tail.valid_bytes,
            end: tail.valid_bytes,
            prev: tail.digest,
            epoch: s.log_from.load(Acquire) - 1,
            rec: tail.epoch,
        };
        self.threads.push(spawn("pocket-io", move || w.run(ring))?);
        let s2 = s.clone();
        self.ckpt = Some(spawn("pocket-ckpt", move || maint::checkpointer(&s2, tx, wake))?);
        // The next open should not have to replay what this one just did. Without this, a store
        // that crashes over and over opens more slowly every time.
        if s.cfg.checkpoint_log_bytes.is_some() && tail.epochs > 0 && tail.log_bytes > size.max(REPLAY_AGAIN) {
            s.ckpt.ask();
        }
        self.recovered = tail;
        Ok(())
    }

    /// What `open` found on disk.
    pub fn recovered(&self) -> &Tail {
        &self.recovered
    }
    /// Whether the log goes through `io_uring` (as opposed to `pwrite`).
    pub fn uses_io_uring(&self) -> bool {
        self.uring
    }
    /// One per thread. Dropping it frees the place for another session.
    ///
    /// # Panics
    /// With 128 sessions open, some of which are the engine's own.
    pub fn session(&self) -> Session<'_> {
        Session::new(&self.s)
    }
    /// Like [`session`](Self::session), but `None` when there are too many.
    pub fn try_session(&self) -> Option<Session<'_>> {
        Session::try_new(&self.s)
    }
    /// The log has failed: writes are no longer made durable.
    pub fn failed(&self) -> bool {
        self.s.failed()
    }
    pub fn epoch(&self) -> u64 {
        self.s.cur.load(Acquire)
    }
    /// Every epoch up to this one survives a crash.
    pub fn durable_epoch(&self) -> u64 {
        self.s.durable.load(Acquire)
    }
    /// End the current epoch soon, without waiting for it.
    pub fn seal(&self) {
        self.s.request_seal();
    }
    /// Block until epoch `e` is on disk.
    pub fn wait_durable(&self, e: u64) -> Result<(), Error> {
        self.s.wait_durable(e)
    }
    /// Write all live keys to a checkpoint and drop the log before it. Writers keep
    /// running. Returns when it is durable.
    pub fn checkpoint(&self) -> io::Result<()> {
        if self.s.cfg.path.is_none() {
            return Err(Error::Volatile.into());
        }
        self.s.ckpt.run(&self.s)
    }
    /// Live and buried keys. Exact when no write is running.
    pub fn len(&self) -> usize {
        self.s.live()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// log2 of the table's pockets.
    pub fn pocket_bits(&self) -> u32 {
        // SAFETY: views live as long as the engine.
        unsafe { &*self.s.view.load(Acquire) }.new.lay.b
    }
    /// How long, in epochs, the engine remembers that a key was written: the largest
    /// useful `min_idle` for [`Session::drain_cold_epoch`].
    pub fn idle_horizon(&self) -> u64 {
        // SAFETY: as above.
        unsafe { &*self.s.view.load(Acquire) }.new.lay.horizon()
    }
    /// Out-of-line bytes that live and buried keys take up. Exact when no write is running.
    pub fn arena_live(&self) -> u64 {
        self.s.arena_bytes_live()
    }
    /// Out-of-line bytes that removed long keys hold until the table is replaced.
    pub fn arena_dead(&self) -> u64 {
        self.s.ctxs().map(|c| c.dead.load(Relaxed)).sum::<i64>().max(0) as u64
    }
    /// Replace the table soon, which frees what removed keys still take up. Does
    /// nothing while a replacement is running.
    pub fn sweep(&self) {
        self.s.want_room.store(self.s.view.load(Acquire), Release);
        self.s.request_seal();
    }
    /// High-water mark of out-of-line memory, in bytes.
    pub fn arena_used(&self) -> u64 {
        self.s.arena.used()
    }
    pub fn stats(&self) -> Stats {
        let n = &self.s.n;
        let g = |a: &AtomicU64| a.load(Relaxed);
        Stats {
            epochs: g(&n.epochs),
            ops: g(&n.ops),
            distinct: g(&n.distinct),
            log_bytes: g(&n.log_bytes),
            syncs: g(&n.syncs),
            sync_ns: g(&n.sync_ns),
            gather_ns: g(&n.gather_ns),
            chase_ns: g(&n.chase_ns),
            scrubbed: g(&n.scrubbed),
            resizes: g(&n.resizes),
            checkpoints: g(&n.checkpoints),
        }
    }
}

impl Drop for Engine {
    /// Commits what is left, then stops. Sessions borrow the engine, so none are live.
    fn drop(&mut self) {
        // Stop the checkpointer while the committer and log writer are still running,
        // or a checkpoint waiting for durability could wait for an epoch nobody commits.
        self.s.ckpt.stop();
        if let Some(t) = self.ckpt.take() {
            let _ = t.join();
        }
        self.s.stop.store(true, Release);
        for t in self.threads.drain(..) {
            t.thread().unpark();
            let _ = t.join();
        }
        for t in std::mem::take(&mut *self.s.movers.lock().unwrap()) {
            t.thread().unpark();
            let _ = t.join();
        }
        // Closing alone would leave the lock with any child that has forked but not
        // yet exec'd, and reopening would then fail.
        if let Some(l) = &self.lock {
            let _ = l.unlock();
        }
    }
}

/// A background thread that panics has found a broken invariant. Writers would wait
/// for it for ever, and going on could lose data, so the process stops instead.
pub(crate) fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> io::Result<JoinHandle<()>> {
    struct FailStop;
    impl Drop for FailStop {
        fn drop(&mut self) {
            if thread::panicking() {
                std::process::abort();
            }
        }
    }
    thread::Builder::new().name(name.into()).spawn(move || {
        let _guard = FailStop;
        f()
    })
}

// --------------------------------------------------------------- committer

/// Slot numbers are already spread by the key hash; one multiply is enough.
/// From how many journal entries on helpers are worth waking.
const MANY: usize = 32768;
/// From how many missed slots on `chase` runs across helpers.
const CHASE_MANY: usize = 32768;
/// Most records waiting for the disk.
const LINE: usize = 64;
/// Shortest time between epochs nobody asked for while the disk cannot keep up.
const SLOW: Duration = Duration::from_millis(80);
/// 512 KiB L2/L3-resident bit-filter (4,194,304 bits) in front of `ChaseTable`.
const FILTER_WORDS: usize = 1 << 16;
/// Bit position the filter index is taken from in `mix_slot`.
const FILTER_SHIFT: u32 = 42;
// The unchecked filter reads in `ChaseTable::get` rely on every index fitting `FILTER_WORDS`.
const _: () = assert!(FILTER_WORDS * 64 == 1 << (u64::BITS - FILTER_SHIFT));

/// Read-only open-addressed lookup table of slots missed during `Gather`, fronted by a
/// 512 KiB bit-filter that rejects >95% of non-matching `e + 1` journal entries in L2.
#[derive(Default)]
struct ChaseTable {
    filter: Vec<u64>,
    slots: Vec<Missed>,
    mask: usize,
}
impl ChaseTable {
    #[inline(always)]
    fn mix_slot(slot: u64) -> u64 {
        slot.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
    #[inline(always)]
    fn filter_bit(slot: u64) -> usize {
        (Self::mix_slot(slot) >> FILTER_SHIFT) as usize
    }
    fn build(&mut self, open: &[Missed]) {
        if self.filter.is_empty() {
            self.filter.resize(FILTER_WORDS, 0);
        }
        let cap = (open.len() * 2).max(16).next_power_of_two();
        self.mask = cap - 1;
        if self.slots.len() < cap {
            self.slots.resize(cap, Missed::EMPTY);
        }
        self.slots[..cap].fill(Missed::EMPTY);
        for &m in open {
            let slot = m.slot();
            let b = Self::filter_bit(slot);
            self.filter[b >> 6] |= 1u64 << (b & 63);
            let mut i = (Self::mix_slot(slot) >> 32) as usize & self.mask;
            while self.slots[i].slot_kk != u64::MAX {
                i = (i + 1) & self.mask;
            }
            self.slots[i] = m;
        }
    }
    fn clear(&mut self, open: &[Missed]) {
        for m in open {
            let b = Self::filter_bit(m.slot());
            self.filter[b >> 6] = 0;
        }
    }
    #[inline(always)]
    fn prefetch(&self, slot: u64) {
        let b = Self::filter_bit(slot);
        // SAFETY: `b >> 6 < FILTER_WORDS == self.filter.len()`, and prefetch never faults.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                self.filter.as_ptr().add(b >> 6).cast(),
            );
        }
    }
    #[inline(always)]
    fn get(&self, slot: u64) -> Option<(u64, u8)> {
        let b = Self::filter_bit(slot);
        // SAFETY: `b >> 6 < FILTER_WORDS == self.filter.len()`.
        if (unsafe { *self.filter.get_unchecked(b >> 6) } & (1u64 << (b & 63))) == 0 {
            return None;
        }
        let mut i = (Self::mix_slot(slot) >> 32) as usize & self.mask;
        loop {
            // SAFETY: `i <= self.mask < self.slots.len()`.
            let e = unsafe { *self.slots.get_unchecked(i) };
            if e.slot_kk == u64::MAX {
                return None;
            }
            if e.slot() == slot {
                return Some((e.h, e.kk()));
            }
            i = (i + 1) & self.mask;
        }
    }
}

struct ChaseCtx {
    s: *const Shared,
    e: u64,
    table: *const ChaseTable,
    ctxs: Vec<*const Ctx>,
    seen: Vec<AtomicUsize>,
    next_ctx: AtomicUsize,
    remaining: AtomicUsize,
    parts_count: AtomicUsize,
    spare: Mutex<Vec<Buf>>,
    sealed: Mutex<Vec<(Buf, [u8; PART])>>,
    empty: Mutex<Vec<Buf>>,
}
// SAFETY: `ChaseCtx` lives on the committer's stack while helpers run, and the committer
// waits for every helper to finish before returning.
unsafe impl Send for ChaseCtx {}
unsafe impl Sync for ChaseCtx {}

impl ChaseCtx {
    #[target_feature(enable = "avx2")]
    unsafe fn run_worker(&self) {
        const AHEAD: usize = 16;
        let s = &*self.s;
        let tab = &*self.table;
        let par = ((self.e + 1) & 1) as usize;
        let mut buf: Option<Buf> = None;
        let mut items = Vec::with_capacity(RUN);
        let mut sealed = Vec::new();
        let mut found = 0usize;
        let take_spare = || -> Buf { self.spare.lock().unwrap().pop().unwrap_or_else(|| Buf::with_capacity(1 << 20)) };
        loop {
            let idx = self.next_ctx.fetch_add(1, Relaxed);
            let Some(&c_ptr) = self.ctxs.get(idx) else {
                break;
            };
            let c = &*c_ptr;
            let side = &c.sides[par];
            let n = side.jlen.load(Acquire) as usize;
            self.seen[idx].store(n, Relaxed);
            if n == 0 {
                continue;
            }
            let j = std::slice::from_raw_parts(side.journal, n);
            for x in j.iter().take(AHEAD) {
                tab.prefetch(x.slot());
            }
            for (i, x) in j.iter().enumerate() {
                if let Some(a) = j.get(i + AHEAD) {
                    tab.prefetch(a.slot());
                }
                if let Some((h, kk)) = tab.get(x.slot()) {
                    items.push(Item { h, word: x.old, kk, vk: x.vk() as u8 });
                    found += 1;
                    if items.len() == RUN {
                        let b = buf.get_or_insert_with(take_spare);
                        emit_run(b, &s.arena, s.seed, &items);
                        items.clear();
                        if Gather::is_full(b.bytes().len(), self.parts_count.load(Relaxed)) {
                            let mut full_b = buf.take().unwrap();
                            self.parts_count.fetch_add(1, Relaxed);
                            let p = Record::seal_part(&mut full_b, 0);
                            sealed.push((full_b, p));
                        }
                    }
                }
            }
        }
        if !items.is_empty() {
            let b = buf.get_or_insert_with(take_spare);
            emit_run(b, &s.arena, s.seed, &items);
            items.clear();
        }
        if let Some(mut b) = buf {
            if b.bytes().is_empty() {
                self.empty.lock().unwrap().push(b);
            } else {
                self.parts_count.fetch_add(1, Relaxed);
                let p = Record::seal_part(&mut b, 0);
                sealed.push((b, p));
            }
        }
        if found > 0 {
            self.remaining.fetch_sub(found, Release);
        }
        if !sealed.is_empty() {
            self.sealed.lock().unwrap().append(&mut sealed);
        }
    }
}

#[derive(Clone)]
enum HelperJob {
    Gather(Arc<Gather>),
    Chase(*const ChaseCtx),
}
// SAFETY: `ChaseCtx` outlives every helper invocation; `Gather` is `Send + Sync`.
unsafe impl Send for HelperJob {}
unsafe impl Sync for HelperJob {}

#[derive(Default)]
struct PoolState {
    round: u64,
    job: Option<HelperJob>,
    active: usize,
    stop: bool,
}

/// Persistent worker threads owned by the committer, spawned lazily on the first large
/// epoch so small tests pay zero thread-spawn overhead.
#[derive(Default)]
struct HelperPool {
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}
impl HelperPool {
    fn run(&mut self, s: &Arc<Shared>, job: HelperJob, main_work: impl FnOnce()) {
        let want = s.cfg.helpers.saturating_sub(1);
        while self.threads.len() < want {
            let st = self.state.clone();
            let s2 = s.clone();
            // A retry after partial thread creation starts at the current
            // round. Capture it before spawning so a late worker cannot miss a job.
            let mut seen = st.0.lock().unwrap().round;
            match spawn("pocket-help", move || {
                loop {
                    let job = {
                        let mut g = st.0.lock().unwrap();
                        while g.round == seen && !g.stop {
                            g = st.1.wait(g).unwrap();
                        }
                        if g.stop {
                            return;
                        }
                        seen = g.round;
                        g.job.clone().unwrap()
                    };
                    match job {
                        HelperJob::Gather(g) => g.run_helper(&s2),
                        // SAFETY: CPU features checked at open; committer waits for completion.
                        HelperJob::Chase(c) => unsafe { (*c).run_worker() },
                    }
                    let mut g = st.0.lock().unwrap();
                    g.active -= 1;
                    if g.active == 0 {
                        st.2.notify_one();
                    }
                }
            }) {
                Ok(t) => self.threads.push(t),
                Err(_) => break,
            }
        }
        if self.threads.is_empty() {
            main_work();
            return;
        }
        {
            let mut g = self.state.0.lock().unwrap();
            g.round += 1;
            g.job = Some(job);
            g.active = self.threads.len();
            self.state.1.notify_all();
        }
        // Chase workers borrow the caller's stack. Join the round even if
        // the committer unwinds, before it drops the borrowed context.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(main_work));
        let mut g = self.state.0.lock().unwrap();
        while g.active > 0 {
            g = self.state.2.wait(g).unwrap();
        }
        g.job = None;
        drop(g);
        if let Err(payload) = result {
            std::panic::resume_unwind(payload);
        }
    }
}
impl Drop for HelperPool {
    fn drop(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        {
            let mut g = self.state.0.lock().unwrap();
            g.stop = true;
            self.state.1.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

struct Committer<'a> {
    s: &'a Arc<Shared>,
    tx: Sender<Msg>,
    wake: Arc<Wake>,
    /// Buffers coming back from the log writer.
    back: Receiver<Vec<Buf>>,
    spare: Vec<Buf>,
    scrub_at: usize,
    helpers: HelperPool,
    chase_tab: ChaseTable,
}

impl Committer<'_> {
    fn run(&mut self) {
        let s = self.s;
        let mut last = Instant::now();
        loop {
            let stop = s.stop.load(Acquire);
            if !stop && !s.seal.load(Acquire) {
                // With the disk as the limit, epochs wait in line for longer than this
                // anyway. Longer ones say the same with fewer bytes: overwritten values
                // are not logged.
                let slow = if s.pace.limited() { SLOW } else { Duration::ZERO };
                let left = s.cfg.interval.max(slow).saturating_sub(last.elapsed());
                if !left.is_zero() {
                    thread::park_timeout(left);
                    continue;
                }
            }
            let asked = s.seal.swap(false, AcqRel);
            last = Instant::now();
            let e = s.cur.load(Relaxed);
            let quiet =
                e >= s.log_from.load(Relaxed) && s.ctxs().all(|c| c.sides[(e & 1) as usize].jlen.load(Relaxed) == 0);
            // Memory-only epochs still turn over: that is what frees old blocks.
            if asked || stop || !quiet {
                // SAFETY: CPU features checked at open; this is the only committer.
                unsafe { self.commit(e) };
            }
            if stop {
                return;
            }
        }
    }

    /// The view for the epoch after `e`: usually the same one.
    fn next_view(&self, now: *mut View, next: u64) -> *mut View {
        let s = self.s;
        // SAFETY: views live as long as the engine.
        let v = unsafe { &*now };
        if v.old.is_some() {
            if !v.job.finished.load(Acquire) {
                return now;
            }
            s.n.resizes.fetch_add(1, Relaxed);
            let moved = v.usage.moved.load(Relaxed);
            v.usage.room.store(capacity(v.new.slots()).saturating_sub(moved), Relaxed);
            return s.publish_view(View {
                new: v.new,
                old: None,
                usage: v.usage.clone(),
                born: next,
                sealed: AtomicBool::new(true),
                job: Job::default(),
            });
        }
        let (claimed, slots, bits) = (v.usage.claimed(), v.new.slots(), v.new.lay.b);
        let forced = s.want_room.load(Acquire) == now;
        if claimed <= slots / 4 * 3 && !forced {
            return now;
        }
        s.no_room.store(std::ptr::null_mut(), Release);
        let live = s.live();
        let dead = claimed.saturating_sub(live);
        let few_dead = dead < slots / 16;
        let mut want = bits_for(live, s.cfg.pocket_bits).min(s.cfg.max_pocket_bits);
        if claimed < slots / 8 {
            // Somebody's probe run is full in a nearly empty table. Those keys were
            // made to collide, so a larger one is no help, only fewer dead ones are.
            want = bits;
        } else if want <= bits && few_dead {
            want = (bits + 1).min(s.cfg.max_pocket_bits);
        }
        if want == bits && dead == 0 || want == bits && few_dead && !forced || live >= moving_capacity(4 << want) {
            s.no_room.store(now, Release);
            return now;
        }
        let ptr = match s.pool.take(64 << want, s.cfg.huge_pages) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("kiban-pocket: cannot grow the table: {e}");
                s.no_room.store(now, Release);
                return now;
            }
        };
        s.publish_view(View {
            new: Table::new(ptr, want),
            old: Some(v.new),
            usage: Arc::default(),
            born: next,
            sealed: AtomicBool::new(false),
            job: Job::default(),
        })
    }

    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn commit(&mut self, e: u64) {
        let s = self.s;
        let mut next = e + 1;
        let start = s.start_log.swap(0, AcqRel);
        if start > 0 {
            // Recovery is over: continue above every epoch on disk, keeping parity.
            while next < start {
                next += 2;
            }
            s.durable.store(next - 1, Release);
            s.log_from.store(next, Release);
        }
        let now = s.views[(e & 1) as usize].load(Relaxed);
        let then = self.next_view(now, next);
        s.views[(next & 1) as usize].store(then, Release);
        s.view.store(then, Release);
        s.cur.store(next, SeqCst);
        membarrier(libc::MEMBARRIER_CMD_PRIVATE_EXPEDITED).expect("membarrier was registered");
        for c in s.ctxs() {
            let mut n = 0u32;
            while c.active.load(Acquire) == e {
                n += 1;
                if n < 1000 { std::hint::spin_loop() } else { thread::yield_now() }
            }
        }
        // Epoch e is now frozen: nobody writes its journals or, if the view changed,
        // reads a table that only the old view had.
        let (now, then) = (&*now, &*then);
        let changed = !std::ptr::eq(now, then);
        if changed && let Some(old) = then.old {
            let live = s.live();
            then.usage.room.store(moving_capacity(then.new.slots()).saturating_sub(live), Relaxed);
            debug_assert!(std::ptr::eq(old.ptr(), now.new.ptr()));
            then.sealed.store(true, Release);
            maint::start_movers(s, then);
        }
        if e >= s.log_from.load(Relaxed) {
            let par = (e & 1) as usize;
            let entries = s.ctxs().map(|c| c.sides[par].jlen.load(Acquire) as usize).sum::<usize>();
            let ops = s.ctxs().map(|c| c.sides[par].ops.load(Relaxed)).sum::<u64>();
            let rec = (entries > 0).then(|| self.collect(e, ops, entries, now, then));
            if let Some(r) = &rec {
                let before = s.queued.fetch_add(r.size(), Relaxed);
                s.waiting.fetch_add(1, Relaxed);
                s.pace.queued(r.size(), entries, before, s.cfg.queue_bytes);
            }
            let _ = self.tx.send(Msg::Epoch(e, rec));
            self.wake.notify();
            for c in s.ctxs() {
                c.sides[par].jlen.store(0, Relaxed);
                c.sides[par].ops.store(0, Relaxed);
            }
            // Every sweep ends within a quarter of the tag period, so with the horizon
            // at another quarter no tag gets old enough to alias.
            let t = &then.new;
            if changed {
                self.scrub_at = 0;
            }
            let slice = t.pockets().div_ceil((t.lay.period as usize / 4).max(1));
            let end = (self.scrub_at + slice).min(t.pockets());
            s.n.scrubbed.fetch_add(t.scrub(self.scrub_at..end, next) as u64, Relaxed);
            self.scrub_at = end % t.pockets();
        }
        if changed && let (Some(old), None) = (now.old, then.old) {
            s.pool.give(old.ptr());
        }
        s.gathered.store(e, Release);
        s.arena.reap_orphans(e);
        s.order.poke();
        // Far too much on its way to the disk, or too many small records, which would do as
        // well as a few larger ones: hold the next epoch back.
        let mut n = 0;
        while (s.queued.load(Acquire) > s.cfg.queue_bytes || s.waiting.load(Acquire) > LINE) && !s.failed.load(Relaxed)
        {
            pause(&mut n);
        }
        // The same for an export whose sink cannot keep up.
        while s.tee.lock().unwrap().as_ref().is_some_and(|t| t.sinking && t.bytes > s.cfg.queue_bytes) {
            pause(&mut n);
        }
    }

    /// Empty buffers for the next record.
    fn spare_bufs(&mut self) -> Vec<Buf> {
        self.spare.extend(self.back.try_iter().flatten());
        // Keep no more memory around than the queue may use anyway.
        let mut total = 0;
        let cap = self.s.cfg.queue_bytes;
        self.spare.retain_mut(|b| {
            b.clear();
            total += b.capacity();
            total <= cap
        });
        std::mem::take(&mut self.spare)
    }

    /// Turn frozen epoch `e` into a record.
    ///
    /// The journals name each slot written in `e` exactly once. Its final value is
    /// still in the slot, unless `e + 1` has already overwritten it, and then it is
    /// what the first toucher in `e + 1` journalled. If the table was replaced between
    /// the two epochs, the old one is immutable and no slot is overwritten.
    #[target_feature(enable = "avx2,cmpxchg16b")]
    unsafe fn collect(&mut self, e: u64, ops: u64, entries: usize, now: &View, then: &View) -> Record {
        let s = self.s;
        let t0 = Instant::now();
        let par = (e & 1) as usize;
        let table = now.new;
        let chase = std::ptr::eq(table.ptr(), then.new.ptr());
        let journals: Vec<&[JEntry]> = s
            .ctxs()
            .map(|c| std::slice::from_raw_parts(c.sides[par].journal, c.sides[par].jlen.load(Acquire) as usize))
            .collect();
        let mut spare = self.spare_bufs();
        let mut first = spare.pop().unwrap_or_default();
        let g = Arc::new(Gather::new(e, table, chase, &journals, spare));
        if entries <= 2 * RUN {
            while g.work(s, true) {}
        } else {
            *s.gather.lock().unwrap() = Some(g.clone());
            s.gathering.store(true, Release);
            if entries < MANY || s.cfg.helpers <= 1 {
                g.run_helper(s);
            } else {
                self.helpers.run(s, HelperJob::Gather(g.clone()), || g.run_helper(s));
            }
            s.gathering.store(false, Relaxed);
            *s.gather.lock().unwrap() = None;
        }
        // Sessions may still be busy with the last tasks.
        let (mut parts, open) = g.finish(&mut self.spare);
        let t1 = Instant::now();
        let chase_stragglers = self.chase(e, &open, &mut parts);
        s.n.chase_ns.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
        Record::begin(&mut first, parts.len() + 1);
        if !chase_stragglers.is_empty() {
            for c in chase_stragglers.chunks(RUN) {
                emit_run(&mut first, &s.arena, s.seed, c);
            }
        }
        let head = HEADER + (parts.len() + 1) * PART;
        let sealed = Record::seal_part(&mut first, head);
        parts.insert(0, (first, sealed));
        let (bufs, table_of_parts): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        if let Some(tee) = &mut *s.tee.lock().unwrap() {
            let mut parts: Vec<Vec<u8>> = Vec::new();
            for (i, (b, p)) in bufs.iter().zip(&table_of_parts).enumerate() {
                let from = if i == 0 { head } else { 0 };
                parts.push(b.bytes()[from..from + crate::format::word(p, 0) as usize].to_vec());
            }
            tee.bytes += parts.iter().map(|p| p.len()).sum::<usize>();
            tee.epochs.push_back((e, parts));
        }
        let rec = Record::finish(e, ops, entries as u64, bufs, &table_of_parts);
        s.n.epochs.fetch_add(1, Relaxed);
        s.n.ops.fetch_add(ops, Relaxed);
        s.n.distinct.fetch_add(entries as u64, Relaxed);
        s.n.gather_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        rec
    }

    /// Find the final value of slots that `e + 1` has overwritten: it is the pre-image
    /// their first toucher journalled, or is about to. Its CAS came just before.
    ///
    /// Returns any late straggler items to append to part 0; bulk chased entries are
    /// encoded and hashed in parallel into `parts`.
    #[target_feature(enable = "avx2")]
    unsafe fn chase(&mut self, e: u64, open: &[Missed], parts: &mut Vec<(Buf, [u8; PART])>) -> Vec<Item> {
        if open.is_empty() {
            return Vec::new();
        }
        let s = self.s;
        self.chase_tab.build(open);
        let mut seen = [0usize; MAX_SESSIONS];
        let mut rem = open.len();
        if open.len() >= CHASE_MANY && s.cfg.helpers > 1 {
            let ctxs: Vec<*const Ctx> = s.ctxs().map(|c| c as *const Ctx).collect();
            let seen_atomics: Vec<AtomicUsize> = (0..ctxs.len()).map(|_| AtomicUsize::new(0)).collect();
            let chase_ctx = ChaseCtx {
                s: &**s as *const Shared,
                e,
                table: &self.chase_tab as *const ChaseTable,
                ctxs,
                seen: seen_atomics,
                next_ctx: AtomicUsize::new(0),
                remaining: AtomicUsize::new(open.len()),
                parts_count: AtomicUsize::new(parts.len()),
                spare: Mutex::new(std::mem::take(&mut self.spare)),
                sealed: Default::default(),
                empty: Default::default(),
            };
            let ptr = &chase_ctx as *const ChaseCtx;
            self.helpers.run(s, HelperJob::Chase(ptr), || chase_ctx.run_worker());
            parts.extend(chase_ctx.sealed.into_inner().unwrap());
            self.spare.extend(chase_ctx.spare.into_inner().unwrap());
            self.spare.extend(chase_ctx.empty.into_inner().unwrap());
            for (dst, src) in seen.iter_mut().zip(chase_ctx.seen) {
                *dst = src.into_inner();
            }
            rem = chase_ctx.remaining.into_inner();
        }
        let mut stragglers = Vec::new();
        if rem > 0 {
            const AHEAD: usize = 16;
            let par = ((e + 1) & 1) as usize;
            let tab = &self.chase_tab;
            while rem > 0 {
                for (c, seen) in s.ctxs().zip(&mut seen) {
                    let side = &c.sides[par];
                    let n = side.jlen.load(Acquire) as usize;
                    if n > *seen {
                        let j = std::slice::from_raw_parts(side.journal.add(*seen), n - *seen);
                        for x in j.iter().take(AHEAD) {
                            tab.prefetch(x.slot());
                        }
                        for (i, x) in j.iter().enumerate() {
                            if let Some(a) = j.get(i + AHEAD) {
                                tab.prefetch(a.slot());
                            }
                            if let Some((h, kk)) = tab.get(x.slot()) {
                                stragglers.push(Item { h, word: x.old, kk, vk: x.vk() as u8 });
                                rem -= 1;
                            }
                        }
                        *seen = n;
                    }
                }
                if rem > 0 {
                    std::hint::spin_loop();
                }
            }
        }
        self.chase_tab.clear(open);
        stragglers
    }
}

pub(crate) fn live_add(a: &AtomicI64, d: i64) {
    // Only the owning session writes it.
    a.store(a.load(Relaxed) + d, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{Config, Engine, journal_half};
    use crate::session::{JEntry, SLACK};
    use std::io;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn temp_dir(name: &str) -> TempDir {
        let d = std::env::temp_dir().join(format!("kiban-pocket-engine-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        TempDir(d)
    }
    fn open_err(cfg: Config) -> io::Error {
        match Engine::open(cfg) {
            Ok(_) => panic!("expected open to fail"),
            Err(e) => e,
        }
    }

    #[test]
    fn journal_half_matches_the_old_formula_and_rejects_overflow() {
        for n in [0, 1, 255, 256, 257, 4096, 1 << 16] {
            let want = (n * size_of::<JEntry>()).next_multiple_of(4096).max(4096);
            assert_eq!(journal_half(n), Some(want), "{n}");
        }
        for n in
            [usize::MAX, usize::MAX / 16, usize::MAX / 16 + 1, usize::MAX / 32, isize::MAX as usize / 32]
        {
            if let Some(half) = journal_half(n) {
                let bytes = n.checked_mul(size_of::<JEntry>()).expect("a half that fits its entries");
                assert!(half >= bytes, "{n}");
            }
        }
    }

    #[test]
    fn journal_cap_overflow_is_rejected_before_creating_anything() {
        let d = temp_dir("journal-overflow");
        let caps = [usize::MAX / 16 + 2 * SLACK + 1, usize::MAX / 32 + 2 * SLACK + 1, usize::MAX - SLACK];
        for (i, &journal_cap) in caps.iter().enumerate() {
            let store = d.0.join(format!("store{i}"));
            let cfg = Config { path: Some(store.clone()), journal_cap, huge_pages: false, ..Config::default() };
            let err = open_err(cfg);
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(err.to_string(), "journal_cap too large");
            assert!(!store.exists());
        }
        let existing = d.0.join("existing");
        std::fs::create_dir_all(&existing).unwrap();
        let cfg = Config { path: Some(existing.clone()), journal_cap: caps[0], huge_pages: false, ..Config::default() };
        let err = open_err(cfg);
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read_dir(&existing).unwrap().count(), 0);
        let cfg = Config { path: None, journal_cap: caps[0], huge_pages: false, ..Config::default() };
        let err = open_err(cfg);
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(err.to_string(), "journal_cap too large");
    }

    #[test]
    fn a_normal_config_still_opens_writes_and_reads() {
        let d = temp_dir("normal-cap");
        let cfg = Config {
            path: Some(d.0.clone()),
            pocket_bits: 15,
            arena_bytes: 1 << 30,
            huge_pages: false,
            journal_cap: 4096,
            direct_io: false,
            checkpoint_log_bytes: None,
            seed: Some(0x1234_5678_9abc_def1),
            ..Config::default()
        };
        let eng = Engine::open(cfg).unwrap();
        let mut s = eng.session();
        s.put(b"key", b"value").unwrap();
        assert_eq!(s.get(b"key").as_deref(), Some(&b"value"[..]));
        s.sync().unwrap();
    }
}

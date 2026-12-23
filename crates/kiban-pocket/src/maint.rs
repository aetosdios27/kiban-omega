//! Work beside the read and write paths: table replacement, scans, checkpoints,
//! draining, and loading a store.
//!
//! # Replacing a table
//! Growing, shrinking and dropping tombstones are one mechanism. The committer
//! publishes a view with an empty new table for epoch `g`. Sessions entering `g` wait
//! until epoch `g - 1` is quiescent; from then on the old table never changes. Helper
//! threads copy its live entries over, and a writer that needs a key first copies it
//! itself. The new table wins wherever it has an entry, so a key's copy can never
//! hide a later write. When all are over, the next epoch's view drops the old table.
//! Until then inserts may fill the new one to 5/8 at most, so that every copy finds a
//! place within a probe's reach.
//!
//! A long key can only be compared by following its locator, and the old table's copy
//! of a locator goes stale once the key is overwritten in the new one. So an entry is
//! marked right after it has been copied, only unmarked entries are followed, and
//! blocks retired during a replacement wait one epoch more. That is enough: whoever
//! sees an entry unmarked runs beside the session that copied it, so at most one epoch
//! after it, and that one at most one epoch after whoever overwrote the key.
//!
//! # Scans
//! Scans go through the keys in hash order, which is the order of the pockets in a
//! table of any size. A replacement in the middle of a scan only moves the place where
//! it goes on, and every key is still seen exactly once.
//!
//! # Checkpoints
//! A checkpoint is such a scan, taken while writers run, so it is not a state the
//! store was ever in. It becomes one with the log: rotate to a new segment, then scan.
//! Whatever changed after the rotation is in the new segments with its final value,
//! and replaying them fixes every key the scan saw too late. The scan may contain
//! writes of its last epoch, so that epoch must be durable before the checkpoint
//! counts. Entries may never be left out of the log because an epoch "changed
//! nothing": the scan may have seen the state in between.

use crate::engine::{Error, Shared, Tee, View, pause, spawn};
use crate::format::{Buf, Item, KeyRef, RUN, emit_run, read_runs};
use crate::hash::{hash_long, mix};
use crate::io::{Msg, Wake};
use crate::log::{self, CheckpointWriter, Recovered, parallel};
use crate::pocket::{Table, V_NONE};
use crate::session::{BatchSize, Entries, Entry, Session};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Pockets moved under one epoch announcement.
const MOVE: usize = 256;

pub(crate) fn start_movers(s: &Shared, v: &View) {
    // Threads need a `'static` handle; `Engine::drop` joins them before `s` can go.
    struct Handle(*const Shared, *const View);
    // SAFETY: both are `Sync`, and outlive the thread, see above.
    unsafe impl Send for Handle {}
    let mut all = s.movers.lock().unwrap();
    all.retain(|t| !t.is_finished());
    for i in 0..s.cfg.helpers {
        let h = Handle(s, v);
        let t = spawn("pocket-move", move || {
            let h = h;
            // SAFETY: as above.
            unsafe { run_mover(&*h.0, &*h.1) }
        });
        match t {
            Ok(t) => all.push(t),
            // One is enough. Without any, the table could never be replaced.
            Err(e) => assert!(i > 0, "cannot start a thread to grow the table: {e}"),
        }
    }
}

unsafe fn run_mover(s: &Shared, v: &View) {
    let mut sess = Session::new(s);
    while !s.stop.load(Relaxed) && std::ptr::eq(s.view.load(Acquire), v) {
        if !sess.help_move() {
            return;
        }
    }
}

impl Session<'_> {
    /// Move a few pockets, if the table is being replaced. False if there are none left.
    /// Call while not announced.
    pub(crate) fn help_move(&mut self) -> bool {
        // SAFETY: views live as long as the engine.
        let v = unsafe { &*self.s.view.load(Acquire) };
        let Some(old) = v.old else { return false };
        let chunks = old.pockets().div_ceil(MOVE);
        if v.job.next.load(Relaxed) >= chunks {
            return false;
        }
        self.enter();
        // Else this replacement is over, and another may have begun.
        let c = if std::ptr::eq(self.view, v) { v.job.next.fetch_add(1, Relaxed) } else { chunks };
        if c < chunks {
            // SAFETY: CPU features checked at open; announced.
            if !unsafe { self.move_pockets(&old, c * MOVE..((c + 1) * MOVE).min(old.pockets())) } {
                v.job.stuck.store(true, Release);
            }
        }
        self.leave();
        if c < chunks && v.job.done.fetch_add(1, AcqRel) + 1 == chunks && !v.job.stuck.load(Acquire) {
            v.job.finished.store(true, Release);
            self.s.request_seal();
        }
        c < chunks
    }
}

// ------------------------------------------------------------------- scans

/// Homes read under one epoch announcement.
const STEP: usize = 512;
/// Behind the last hash.
pub(crate) const END: u128 = 1 << 64;

impl Session<'_> {
    /// Read the next stretch of keys from hash `*at` on, move `at` past it, and call
    /// `f` with the entries while they are still protected. False if it was at `end`.
    pub(crate) fn scan_step(&mut self, at: &mut u128, end: u128, items: &mut Vec<Item>, live: impl Fn(&Table, u64) -> bool, f: impl FnOnce(&Self, &[Item])) -> bool {
        if *at >= end {
            return false;
        }
        let mut n = 0;
        loop {
            self.enter();
            let job = &self.view.job;
            let stuck = job.stuck.load(Acquire)
                && self.view.old.is_some_and(|o| job.done.load(Acquire) == o.pockets().div_ceil(MOVE));
            if self.view.old.is_none() || stuck {
                break;
            }
            // Being replaced, which takes milliseconds: come back when it is done.
            self.leave();
            pause(&mut n);
        }
        let t = self.view.new;
        let to = (((*at >> t.lay.rem_bits) + STEP as u128) << t.lay.rem_bits).min(end);
        items.clear();
        // SAFETY: CPU features checked at open; announced.
        unsafe {
            if let Some(o) = &self.view.old {
                // Entries that did not fit the new table still live here.
                self.read_range(o, *at, to, |i, m| {
                    if i.vk as u64 != V_NONE && o.lay.tag(m) != o.lay.moved && live(o, m) {
                        items.push(i);
                    }
                });
            }
            self.read_range(&t, *at, to, |i, m| {
                if i.vk as u64 != V_NONE && live(&t, m) {
                    items.push(i);
                }
            });
            for i in items.iter() {
                i.prefetch(&self.s.arena);
            }
        }
        f(self, items);
        self.leave();
        *at = to;
        true
    }

    /// All live pairs, in no useful order, without stopping anyone. Each pair is read
    /// atomically, and a key that exists throughout is returned exactly once, but
    /// different pairs are from different moments. For one consistent state use
    /// [`export`](Self::export).
    pub fn iter_live(&mut self) -> LiveIter<'_, Self> {
        LiveIter { sess: self, at: 0, items: Vec::new(), ready: VecDeque::new() }
    }

    /// Hand one consistent state of the whole engine to `sink` while writers keep
    /// running. `sink` gets every live pair, and then or in between corrections:
    /// `(key, Some(value))` to set and `(key, None)` to remove. Applied in order, they
    /// add up to exactly the state at the end of the returned epoch. Needs a log.
    ///
    /// The epoch need not be durable yet; see `Engine::wait_durable`. A sink that is
    /// slower than the writers slows them down, so it must not wait for them.
    pub fn export(&mut self, mut sink: impl FnMut(&[u8], Option<&[u8]>) -> io::Result<()>) -> io::Result<u64> {
        let s = self.s;
        if s.cfg.path.is_none() {
            return Err(Error::Volatile.into());
        }
        {
            let mut tee = s.tee.lock().unwrap();
            if tee.is_some() {
                return Err(io::Error::new(io::ErrorKind::ResourceBusy, "another export is running"));
            }
            *tee = Some(Tee::default());
        }
        struct Untee<'a>(&'a Shared);
        impl Drop for Untee<'_> {
            fn drop(&mut self) {
                *self.0.tee.lock().unwrap() = None;
            }
        }
        let _untee = Untee(s);
        // Every epoch gathered from now on is copied to us. Let the others finish, so
        // that the scan sees all they wrote.
        s.wait_gathered(s.cur.load(Acquire));
        // Pass on what the committer has copied, except for keys the scan has yet to
        // reach (from hash `at` on): it will find them as they are by then.
        type Sink<'a> = &'a mut dyn FnMut(&[u8], Option<&[u8]>) -> io::Result<()>;
        let correct = |at: u128, sink: Sink| {
            let all = {
                let mut tee = s.tee.lock().unwrap();
                let tee = tee.as_mut().unwrap();
                tee.bytes = 0;
                std::mem::take(&mut tee.epochs)
            };
            let mut res = Ok(());
            for part in all.iter().flat_map(|x| &x.1) {
                read_runs(part, |k, v| {
                    let h = match k {
                        KeyRef::Word(_, w) => mix(w ^ s.seed),
                        KeyRef::Long(b) => hash_long(b, s.seed),
                    };
                    if res.is_ok() && (h as u128) < at {
                        res = sink(&k.to_vec(), v.to_vec().as_deref());
                    }
                })
                .expect("a run we just encoded");
            }
            res.map(|()| all.back().map_or(0, |x| x.0))
        };
        let sinking = |yes| s.tee.lock().unwrap().as_mut().unwrap().sinking = yes;
        let (mut at, mut items, mut pairs) = (0, Vec::new(), Vec::new());
        // SAFETY: called back while announced.
        while self.scan_step(&mut at, END, &mut items, |_, _| true, |me, items| {
            pairs.extend(items.iter().filter_map(|i| unsafe { me.item_bytes(i, |_| true) }));
        }) {
            // Pairs first: an epoch copied by now may be newer than they are. Where it
            // is older, the correction for the epoch they are from is still to come.
            sinking(true);
            for (k, v) in pairs.drain(..) {
                sink(&k, v.as_deref())?;
            }
            correct(at, &mut sink)?;
            sinking(false);
        }
        // The scan may have seen writes up to the current epoch; include them all.
        let mut last = s.cur.load(Acquire);
        s.wait_gathered(last);
        sinking(true);
        last = last.max(correct(at, &mut sink)?);
        Ok(last)
    }

    /// Move cold pairs out of the engine. Pairs not written for `min_idle` epochs (at
    /// most [`Engine::idle_horizon`](crate::Engine::idle_horizon); everything is cold
    /// to a memory-only engine) go to `sink` in batches. **When `sink` returns `Ok`,
    /// the batch must be durable on its side.** Pairs that nobody has changed since are
    /// then removed here. Returns how many were.
    ///
    /// No crash can lose a pair: each is first durable here, then there, and only then
    /// removed here. A pair overwritten meanwhile stays, so this engine must be asked
    /// before the colder one. A removal is logged like a delete.
    ///
    /// This variant passes over [buried](Self::bury) keys, which stay. Use
    /// [`drain`](Self::drain) to hand them over as well.
    pub fn drain_cold_epoch(
        &mut self,
        min_idle: u64,
        mut sink: impl FnMut(&[(Vec<u8>, Vec<u8>)]) -> io::Result<()>,
    ) -> io::Result<u64> {
        let mut pairs = Vec::new();
        let batch = BatchSize { entries: 16384, bytes: 16 << 20, least: 0 };
        self.drain(&mut Cursor::default(), min_idle, batch, |v| v.is_some(), || true, |entries| {
            pairs.clear();
            pairs.extend(entries.iter().filter_map(|(k, v)| Some((k.to_vec(), v?.to_vec()))));
            sink(&pairs)
        })
    }

    /// The general form of [`drain_cold_epoch`](Self::drain_cold_epoch): goes on from
    /// `at` to the end of the table, hands over only entries that `want` approves
    /// (`None` is a buried key), and stops early once `more_wanted` says so, which it is
    /// asked after each batch. `at` is then where to go on, or back at the start. If it goes
    /// in turns, further ones follow until there is enough for a batch.
    ///
    /// Only one drain into the same store may run at a time. Of two, the slower could
    /// put an old value on top of a newer one that the other has handed over.
    pub fn drain(
        &mut self,
        at: &mut Cursor,
        min_idle: u64,
        batch: BatchSize,
        want: impl Fn(Option<&[u8]>) -> bool + Sync,
        mut more_wanted: impl FnMut() -> bool,
        mut sink: impl FnMut(&Entries) -> io::Result<()>,
    ) -> io::Result<u64> {
        let (s, mut gone) = (self.s, 0);
        // What one thread takes at a time, in units of the hash.
        let step = (STEP as u128) << self.view.new.lay.rem_bits;
        let (mut entries, mut turns) = (Entries::default(), 0);
        loop {
            let (e, turn, from) = (s.cur.load(Acquire), at.turn, at.at);
            let cold = |t: &Table, m: u64| {
                // The low bits of `m` are those of the hash. The high ones are the place.
                if turn.is_some_and(|turn| m % TURNS != turn) {
                    return false;
                }
                let (tag, lay) = (t.lay.tag(m), &t.lay);
                // Beyond half a period it is no age but an epoch after `e`.
                tag == 0 || (min_idle.min(lay.horizon())..=lay.period / 2).contains(&lay.age(tag, e))
            };
            let next = AtomicU64::new(0);
            let (count, bytes) = (AtomicUsize::new(entries.len()), AtomicUsize::new(entries.bytes()));
            let collect = |sess: &mut Self| {
                let (mut items, mut out) = (Vec::new(), Entries::default());
                while count.load(Relaxed) < batch.entries && bytes.load(Relaxed) < batch.bytes {
                    let mut at = from + next.fetch_add(1, Relaxed) as u128 * step;
                    let (to, before) = ((at + step).min(END), (out.len(), out.bytes()));
                    // SAFETY: called back while announced.
                    while at < to && sess.scan_step(&mut at, to, &mut items, cold, |me, items| {
                        items.iter().for_each(|i| unsafe { me.item_into(i, &mut out, &want) });
                    }) {}
                    if to == END {
                        break;
                    }
                    count.fetch_add(out.len() - before.0, Relaxed);
                    bytes.fetch_add(out.bytes() - before.1, Relaxed);
                }
                out
            };
            for part in self.side_by_side(collect) {
                entries.append(part);
            }
            // Everything any of them took, they have also finished.
            at.at = from + next.into_inner() as u128 * step;
            let end = at.at >= END;
            if end {
                *at = Cursor { at: 0, turn: turn.map(|t| (t + 1) % TURNS) };
                turns += 1;
                // Once around, no further, or it would meet again what it has already.
                if turn.is_some() && turns < TURNS && entries.len() < batch.entries && entries.bytes() < batch.bytes {
                    continue;
                }
                if entries.bytes() < batch.least {
                    return Ok(gone);
                }
            }
            if !entries.is_empty() {
                if s.cfg.path.is_some() {
                    // What the colder store shows after a crash must have been
                    // committed here.
                    s.wait_durable(s.cur.load(Acquire))?;
                }
                sink(&entries)?;
                let next = AtomicUsize::new(0);
                let all = &entries;
                let forget = |sess: &mut Self| -> Result<u64, Error> {
                    let mut n = 0;
                    loop {
                        let from = next.fetch_add(1024, Relaxed);
                        if from >= all.len() {
                            return Ok(n);
                        }
                        for i in from..(from + 1024).min(all.len()) {
                            let (k, v) = all.get(i);
                            n += sess.forget_if(k, v)? as u64;
                        }
                    }
                };
                for n in if all.len() < 4096 { vec![forget(self)] } else { self.side_by_side(forget) } {
                    gone += n?;
                }
            }
            if end || !entries.is_empty() && !more_wanted() {
                return Ok(gone);
            }
            (entries, turns) = (Entries::default(), 0);
        }
    }
    /// Run `f` on this session and on a few others at the same time.
    fn side_by_side<R: Send>(&mut self, f: impl Fn(&mut Self) -> R + Sync) -> Vec<R> {
        let s = self.s;
        let f = &f;
        std::thread::scope(|sc| {
            let others: Vec<_> = (1..s.cfg.helpers)
                .map(|_| sc.spawn(move || Session::try_new(s).map(|mut sess| f(&mut sess))))
                .collect();
            let mut out = vec![f(self)];
            out.extend(others.into_iter().filter_map(|t| t.join().expect("a drain worker panicked")));
            out
        })
    }

    /// All live and buried entries whose keys `keep` approves, with the guarantees of
    /// [`iter_live`](Self::iter_live). Reads the whole table, but copies only those.
    pub fn collect_if(&mut self, mut keep: impl FnMut(&[u8]) -> bool) -> Vec<Entry> {
        let (mut at, mut items, mut out) = (0, Vec::new(), Vec::new());
        // SAFETY: called back while announced.
        while self.scan_step(&mut at, END, &mut items, |_, _| true, |me, items| {
            out.extend(items.iter().filter_map(|i| unsafe { me.item_bytes(i, &mut keep) }));
        }) {}
        out
    }
}

/// Where a [`Session::drain`] goes on. The default is the start of the table.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cursor {
    at: u128,
    /// Which keys this pass takes, if not all.
    turn: Option<u64>,
}
/// Passes it takes until every key had its turn.
const TURNS: u64 = 16;
impl Cursor {
    /// Take one of 16 keys per pass through the table, others each time.
    ///
    /// For drains that stop when there is enough room again. If those took all keys on
    /// their way, there would always be a stretch of the table they have not been to for
    /// long. With new keys coming in it fills up, twice as much as the rest, and then
    /// these keys do not fit any table that would be large enough for their number.
    pub fn in_turns() -> Self {
        Self { at: 0, turn: Some(0) }
    }
    pub const PASSES: u64 = TURNS;
}

/// See [`Session::iter_live`].
pub struct LiveIter<'s, S> {
    sess: &'s mut S,
    at: u128,
    items: Vec<Item>,
    ready: VecDeque<(Vec<u8>, Vec<u8>)>,
}
impl Iterator for LiveIter<'_, Session<'_>> {
    type Item = (Vec<u8>, Vec<u8>);
    fn next(&mut self) -> Option<Self::Item> {
        while self.ready.is_empty() {
            let ready = &mut self.ready;
            // SAFETY: called back while announced.
            let more = self.sess.scan_step(&mut self.at, END, &mut self.items, |_, _| true, |me, items| {
                let all = items.iter().filter_map(|i| unsafe { me.item_bytes(i, |_| true) });
                ready.extend(all.filter_map(|(k, v)| Some((k, v?))));
            });
            if !more {
                return None;
            }
        }
        self.ready.pop_front()
    }
}

// ------------------------------------------------------------- checkpoints

/// Asking for a checkpoint and waiting for it.
#[derive(Default)]
pub(crate) struct Request {
    state: Mutex<State>,
    cv: Condvar,
    /// The engine is closing: stop after any in-flight step and do not start new ones.
    closing: AtomicBool,
    /// Size of the newest checkpoint.
    pub last_size: AtomicU64,
}
#[derive(Default)]
struct State {
    /// Runs asked for, begun and ended.
    asked: u64,
    begun: u64,
    ended: u64,
    error: Option<String>,
}
impl Request {
    pub fn stop(&self) {
        self.closing.store(true, Release);
        let _g = self.state.lock().unwrap();
        self.cv.notify_all();
    }
    pub fn stopping(&self) -> bool {
        self.closing.load(Acquire)
    }
    /// Start a run in the background, unless there is one.
    pub fn ask(&self) {
        let mut g = self.state.lock().unwrap();
        if g.asked == g.ended {
            g.asked += 1;
            self.cv.notify_all();
        }
    }
    /// Start a run (after the current one, whose scan may be past us) and wait for it.
    pub fn run(&self, s: &Shared) -> io::Result<()> {
        let mut g = self.state.lock().unwrap();
        g.asked = g.asked.max(g.begun + 1);
        let want = g.asked;
        self.cv.notify_all();
        while g.ended < want {
            if s.failed.load(Acquire) {
                return Err(Error::Log.into());
            }
            g = self.cv.wait_timeout(g, Duration::from_millis(50)).unwrap().0;
        }
        g.error.clone().map_or(Ok(()), |e| Err(io::Error::other(e)))
    }
}
impl Shared {
    /// Called by the log writer when its segment has grown to `at` bytes.
    pub fn maybe_checkpoint(&self, at: u64) {
        let Some(limit) = self.cfg.checkpoint_log_bytes else { return };
        let log = self.closed_bytes.load(Relaxed) + at;
        if log <= EARLY_LOG.min(limit) {
            return;
        }
        // Few keys written over and over make a long log of little. The checkpoint that
        // replaces it is then small, so take it early: opening replays the log.
        let size = 20 * self.live() as u64 + self.arena_bytes_live();
        let limit = limit.min((size * EARLY_RATIO).max(EARLY_LOG));
        if log > limit.max(self.ckpt.last_size.load(Relaxed)) {
            self.ckpt.ask();
        }
    }
}

/// A shorter log is never worth a checkpoint before its limit.
const EARLY_LOG: u64 = 256 << 20;
/// Beyond that, checkpoint once the log is this many times what the checkpoint will be.
const EARLY_RATIO: u64 = 64;

/// Body of the checkpoint thread.
pub(crate) fn checkpointer(s: &Shared, tx: Sender<Msg>, wake: Arc<Wake>) {
    loop {
        {
            let mut g = s.ckpt.state.lock().unwrap();
            while g.begun >= g.asked && !s.ckpt.stopping() {
                g = s.ckpt.cv.wait(g).unwrap();
            }
            if s.ckpt.stopping() {
                return;
            }
            g.begun += 1;
        }
        let r = checkpoint(s, &tx, &wake);
        if let Err(e) = &r
            && !s.ckpt.stopping() {
                // The old checkpoint and the whole log are still there.
                eprintln!("kiban-pocket: checkpoint failed: {e}");
                // Do not try again before the log has grown by as much once more.
                let more = s.cfg.checkpoint_log_bytes.unwrap_or(0);
                s.ckpt.last_size.store(s.closed_bytes.load(Relaxed) + more, Relaxed);
            }
        let mut g = s.ckpt.state.lock().unwrap();
        g.ended = g.begun;
        g.error = r.err().map(|e| e.to_string());
        s.ckpt.cv.notify_all();
    }
}

/// Bytes per chunk of a checkpoint file.
const CHUNK: usize = 4 << 20;

fn checkpoint(s: &Shared, tx: &Sender<Msg>, wake: &Wake) -> io::Result<()> {
    let dir = s.cfg.path.as_ref().unwrap();
    let failed = || io::Error::from(Error::Log);
    let (reply, answer) = channel();
    tx.send(Msg::Rotate(reply)).map_err(|_| failed())?;
    wake.notify();
    let r = answer.recv().map_err(|_| failed())??;

    // The writer got every epoch before the new segment from the committer, so all of
    // them are quiescent, and the scan sees everything they wrote.
    let mut out = CheckpointWriter::new(dir, s.cfg.direct_io, s.cfg.nocow)?;
    let mut sess = Session::new(s);
    let (mut buf, mut entries, mut at, mut items) = (Buf::default(), 0, 0, Vec::new());
    CheckpointWriter::begin(&mut buf);
    // SAFETY: called back while announced.
    while sess.scan_step(&mut at, END, &mut items, |_, _| true, |_, items| {
        entries += items.len() as u64;
        items.chunks(RUN).for_each(|c| unsafe { emit_run(&mut buf, &s.arena, s.seed, c) });
    }) {
        if buf.bytes().len() >= CHUNK {
            out.chunk(&mut buf, entries)?;
            CheckpointWriter::begin(&mut buf);
            entries = 0;
        }
        if s.ckpt.stopping() {
            return Err(io::Error::other("the engine is closing"));
        }
    }
    drop(sess);
    if s.ckpt.stopping() {
        return Err(io::Error::other("the engine is closing"));
    }
    if entries > 0 {
        out.chunk(&mut buf, entries)?;
    }
    s.wait_durable(s.cur.load(Acquire))?;
    crash_point("checkpoint-unpublished");
    let size = out.publish(r.seq, r.epoch, s.durable_rec.load(Acquire), &r.prev)?;
    crash_point("checkpoint-published");
    s.ckpt.last_size.store(size, Relaxed);
    s.closed_bytes.fetch_sub(r.closed, AcqRel);
    s.n.checkpoints.fetch_add(1, Relaxed);
    // From here on the older files are only garbage; recovery removes leftovers too.
    for f in std::fs::read_dir(dir)? {
        let (path, name) = f.map(|f| (f.path(), f.file_name().to_string_lossy().into_owned()))?;
        let seq = |p: &str, x: &str| u64::from_str_radix(name.strip_prefix(p)?.strip_suffix(x)?, 16).ok();
        if seq("epochs-", ".log").or(seq("checkpoint-", ".snap")).is_some_and(|n| n < r.seq) {
            std::fs::remove_file(path)?;
            crash_point("checkpoint-half-removed");
        }
    }
    log::sync_dir(dir)
}

/// Dies here if a test's child process asked for it.
fn crash_point(name: &str) {
    if std::env::var("KIBAN_POCKET_CRASH").is_ok_and(|v| v == name) {
        // SAFETY: no pointers involved; the process ends without any cleanup.
        unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    }
}

// ----------------------------------------------------------------- loading

/// Bring what is on disk into the (not yet logging) engine.
pub(crate) fn load(s: &Shared, found: &Recovered, threads: usize) -> io::Result<()> {
    let failed = Mutex::new(None);
    let fail = |e: io::Error| {
        failed.lock().unwrap().get_or_insert(e);
    };
    if let Some(c) = &found.checkpoint {
        parallel(threads, c.chunks(), |i| {
            let mut sess = Session::new(s);
            let mut res = Ok(());
            let r = c.read(i, |k, v| {
                if res.is_ok() {
                    res = sess.apply(k, v);
                }
            });
            if let Err(e) = r.and(res.map_err(Into::into)) {
                fail(e);
            }
        });
    }
    // Each thread walks the whole log but applies only its share of the keys, so all
    // versions of a key stay in order.
    if found.tail.epochs > 0 {
        let n = if found.tail.log_bytes < 1 << 20 { 1 } else { threads };
        parallel(n, n, |t| {
            let mut sess = Session::new(s);
            let mut res = Ok(());
            let r = found.replay(|_, k, v| {
                let share = match k {
                    KeyRef::Word(_, w) => w.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32,
                    KeyRef::Long(b) if b.len() > 8 => hash_long(b, 0) >> 32,
                    KeyRef::Long(_) => 0,
                };
                if share as usize % n == t && res.is_ok() {
                    res = sess.apply(k, v);
                }
            });
            if let Err(e) = r.and(res.map_err(Into::into)) {
                fail(e);
            }
        });
    }
    failed.into_inner().unwrap().map_or(Ok(()), Err)
}

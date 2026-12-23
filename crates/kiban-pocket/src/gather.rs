//! Encoding a frozen epoch, by whoever has time.
//!
//! The committer cuts the journals into small tasks. Its helpers encode tasks and hash
//! finished parts; sessions only encode and leave hashing to the helpers. Without
//! sessions helping, writers can outrun the helpers: each epoch then takes longer to
//! encode than the one before, the next one fills up in the meantime, and in the end
//! everybody waits a tenth of a second for a few threads.

use crate::engine::{Shared, pause};
use crate::format::{Buf, Item, PART, RUN, Record, emit_run};
use crate::pocket::Table;
use crate::session::JEntry;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::*};

/// Journal entries in a task: some 20 microseconds of work.
const TASK: usize = RUN;
/// A part of the record is sealed once it has this many bytes. Keeping a margin below
/// 1 MiB avoids doubling the 1 MiB buffer to 2 MiB on its last run, and hashing it then
/// finds most of it still in the cache.
const ENOUGH: usize = (1 << 20) - (64 << 10);
/// How far ahead slots are prefetched.
const AHEAD: usize = 24;

pub(crate) struct Gather {
    e: u64,
    table: Table,
    /// The next epoch writes to the same table.
    chase: bool,
    tasks: Vec<(*const JEntry, usize)>,
    next: AtomicUsize,
    done: AtomicUsize,
    /// Parts sealed or waiting to be sealed.
    parts: AtomicUsize,
    /// Parts waiting for a helper to hash and pad them.
    n_ready: AtomicUsize,
    /// Parts that nobody is adding to right now, and at the bottom empty buffers.
    open: Mutex<Vec<Buf>>,
    ready: Mutex<Vec<Buf>>,
    empty: Mutex<Vec<Buf>>,
    sealed: Mutex<Vec<(Buf, [u8; PART])>>,
    /// Slots the next epoch had already overwritten.
    missed: Mutex<Vec<u64>>,
}
// SAFETY: a frozen journal is read-only, and stays frozen until every task is done.
unsafe impl Send for Gather {}
unsafe impl Sync for Gather {}

impl Gather {
    pub fn new(e: u64, table: Table, chase: bool, journals: &[&[JEntry]], spare: Vec<Buf>) -> Self {
        let tasks = journals.iter().flat_map(|j| j.chunks(TASK)).map(|c| (c.as_ptr(), c.len())).collect();
        Self {
            e,
            table,
            chase,
            tasks,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parts: AtomicUsize::new(0),
            n_ready: AtomicUsize::new(0),
            open: Mutex::new(spare),
            ready: Default::default(),
            empty: Default::default(),
            sealed: Default::default(),
            missed: Default::default(),
        }
    }

    /// A record has room for 4096 parts, so if there are many, they get larger.
    fn full(&self, len: usize) -> bool {
        len >= ENOUGH && len >> (self.parts.load(Relaxed) / 256) >= ENOUGH
    }

    /// Seal one ready buffer, if any.
    fn seal_ready(&self) -> bool {
        if self.n_ready.load(Acquire) == 0 {
            return false;
        }
        let Some(mut b) = self.ready.lock().unwrap().pop() else { return false };
        self.n_ready.fetch_sub(1, Relaxed);
        let p = Record::seal_part(&mut b, 0);
        self.sealed.lock().unwrap().push((b, p));
        true
    }

    /// Do one task. Helpers also hash finished parts; sessions leave hashing to helpers.
    /// False if nothing is left to do.
    pub fn work(&self, s: &Shared, helper: bool) -> bool {
        if helper && self.seal_ready() {
            return true;
        }
        // Mostly late-comers: do not make the counter run away.
        if self.next.load(Relaxed) >= self.tasks.len() {
            return false;
        }
        let i = self.next.fetch_add(1, Relaxed);
        let Some(&(at, n)) = self.tasks.get(i) else { return false };
        // Only who has the last task may say so: the epoch cannot end before that is done,
        // while a late-comer could say it of the next one.
        if i + 1 == self.tasks.len() {
            s.gathering.store(false, Relaxed);
        }
        let open = self.open.lock().unwrap().pop();
        let mut b = open.unwrap_or_default();
        let mut missed = Vec::new();
        // SAFETY: CPU features checked at open. The journal is frozen, and the blocks it
        // leads to are not reused, until `finish` has seen this task done.
        unsafe { self.encode(s, std::slice::from_raw_parts(at, n), &mut b, &mut missed) };
        if !missed.is_empty() {
            self.missed.lock().unwrap().append(&mut missed);
        }
        // Out of tasks: then nothing will be added to it. Helpers hash it right away.
        let last = self.next.load(Relaxed) >= self.tasks.len();
        if helper && (last || self.full(b.bytes().len())) {
            self.parts.fetch_add(1, Relaxed);
            let p = Record::seal_part(&mut b, 0);
            self.sealed.lock().unwrap().push((b, p));
        } else if !helper && self.full(b.bytes().len()) {
            self.parts.fetch_add(1, Relaxed);
            self.ready.lock().unwrap().push(b);
            self.n_ready.fetch_add(1, Release);
        } else {
            self.open.lock().unwrap().push(b);
        }
        self.done.fetch_add(1, Release);
        true
    }

    /// Run a helper until every task is done and every remaining part is sealed in parallel.
    pub fn run_helper(&self, s: &Shared) {
        while self.work(s, true) {}
        let mut n = 0;
        while self.done.load(Acquire) < self.tasks.len() {
            if self.seal_ready() {
                n = 0;
            } else {
                pause(&mut n);
            }
        }
        while self.seal_ready() {}
        // Every encoding task is done, so `open` will not change; seal remaining parts in
        // parallel.
        loop {
            let Some(mut b) = self.open.lock().unwrap().pop() else { break };
            if b.bytes().is_empty() {
                self.empty.lock().unwrap().push(b);
                continue;
            }
            let p = Record::seal_part(&mut b, 0);
            self.sealed.lock().unwrap().push((b, p));
        }
    }

    /// Wait for tasks still in work, then return the parts and the missed slots. Buffers
    /// that were not needed go back to `spare`.
    pub fn finish(&self, spare: &mut Vec<Buf>) -> (Vec<(Buf, [u8; PART])>, Vec<u64>) {
        let mut n = 0;
        while self.done.load(Acquire) < self.tasks.len() {
            if self.seal_ready() {
                n = 0;
            } else {
                pause(&mut n);
            }
        }
        let mut parts = std::mem::take(&mut *self.sealed.lock().unwrap());
        for mut b in self.ready.lock().unwrap().drain(..) {
            let p = Record::seal_part(&mut b, 0);
            parts.push((b, p));
        }
        for mut b in self.open.lock().unwrap().drain(..) {
            if b.bytes().is_empty() {
                spare.push(b);
                continue;
            }
            let p = Record::seal_part(&mut b, 0);
            parts.push((b, p));
        }
        spare.extend(self.empty.lock().unwrap().drain(..));
        (parts, std::mem::take(&mut *self.missed.lock().unwrap()))
    }

    /// Encode the final state of the slots in `j`.
    #[target_feature(enable = "avx2")]
    unsafe fn encode(&self, s: &Shared, j: &[JEntry], buf: &mut Buf, missed: &mut Vec<u64>) {
        let t = &self.table;
        let next = t.lay.tag_of_epoch(self.e + 1);
        let mut items = Vec::with_capacity(RUN);
        for x in j.iter().take(AHEAD) {
            t.prefetch_slot(x.slot() as usize);
        }
        for (i, x) in j.iter().enumerate() {
            if let Some(a) = j.get(i + AHEAD) {
                t.prefetch_slot(a.slot() as usize);
            }
            let slot = x.slot() as usize;
            let (v, m) = t.load(slot);
            if self.chase && t.lay.tag(m) == next {
                missed.push(slot as u64);
                continue;
            }
            let it = slot_item(t, slot, v, m, t.lay.vk(m));
            // Final values of e stay in place until e+1 has been gathered too.
            it.prefetch(&s.arena);
            items.push(it);
        }
        emit_run(buf, &s.arena, s.seed, &items);
    }
}

#[inline(always)]
pub(crate) fn slot_item(t: &Table, slot: usize, word: u64, meta: u64, vk: u64) -> Item {
    Item { h: t.lay.hash_at(slot / 4, meta), word, kk: t.lay.kk(meta) as u8, vk: vk as u8 }
}

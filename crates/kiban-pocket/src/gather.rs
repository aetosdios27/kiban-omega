//! Encoding a frozen epoch, by whoever has time.
//!
//! The committer cuts the journals into small tasks. Its helpers take them, and so do
//! sessions: one that has to wait for the epoch, and one that writes so much that the
//! next epoch would get even larger. Without that, writers can outrun the helpers. Each
//! epoch then takes longer to encode than the one before, the next one fills up in the
//! meantime, and in the end everybody waits a tenth of a second for a few threads.

use crate::engine::{Shared, pause};
use crate::format::{Buf, Item, PART, RUN, Record, emit_run};
use crate::pocket::Table;
use crate::session::JEntry;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::*};

/// Journal entries in a task: some 20 microseconds of work.
const TASK: usize = RUN;
/// A part of the record is sealed once it has this many bytes. Hashing it then finds
/// most of it still in the cache.
const ENOUGH: usize = 1 << 20;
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
    /// Parts that nobody is adding to right now, and at the bottom empty buffers.
    open: Mutex<Vec<Buf>>,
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
            open: Mutex::new(spare),
            sealed: Default::default(),
            missed: Default::default(),
        }
    }

    /// Do one task. False if all have been taken.
    pub fn work(&self, s: &Shared) -> bool {
        // Mostly late-comers: do not make the counter run away.
        if self.next.load(Relaxed) >= self.tasks.len() {
            return false;
        }
        let Some(&(at, n)) = self.tasks.get(self.next.fetch_add(1, Relaxed)) else { return false };
        let open = self.open.lock().unwrap().pop();
        let mut b = open.unwrap_or_default();
        let mut missed = Vec::new();
        // SAFETY: CPU features checked at open. The journal is frozen, and the blocks it
        // leads to are not reused, until `finish` has seen this task done.
        unsafe { self.encode(s, std::slice::from_raw_parts(at, n), &mut b, &mut missed) };
        if !missed.is_empty() {
            self.missed.lock().unwrap().append(&mut missed);
        }
        // Out of tasks: then nothing will be added to it. That leaves little to hash for
        // the committer alone.
        let last = self.next.load(Relaxed) >= self.tasks.len();
        // A record has room for 4096 parts, so if there are many, they get larger.
        let full = |len: usize| len >= ENOUGH && len >> (self.sealed.lock().unwrap().len() / 256) >= ENOUGH;
        if last || full(b.bytes().len()) {
            let p = Record::seal_part(&mut b, 0);
            self.sealed.lock().unwrap().push((b, p));
        } else {
            self.open.lock().unwrap().push(b);
        }
        self.done.fetch_add(1, Release);
        true
    }

    /// Wait for tasks still in work, then return the parts and the missed slots. Buffers
    /// that were not needed go back to `spare`.
    pub fn finish(&self, spare: &mut Vec<Buf>) -> (Vec<(Buf, [u8; PART])>, Vec<u64>) {
        let mut n = 0;
        while self.done.load(Acquire) < self.tasks.len() {
            pause(&mut n);
        }
        let mut parts = std::mem::take(&mut *self.sealed.lock().unwrap());
        for mut b in self.open.lock().unwrap().drain(..) {
            if b.bytes().is_empty() {
                spare.push(b);
                continue;
            }
            let p = Record::seal_part(&mut b, 0);
            parts.push((b, p));
        }
        (parts, std::mem::take(&mut *self.missed.lock().unwrap()))
    }

    /// Encode the final state of the slots in `j`.
    #[target_feature(enable = "avx2")]
    unsafe fn encode(&self, s: &Shared, j: &[JEntry], buf: &mut Buf, missed: &mut Vec<u64>) {
        let t = &self.table;
        let next = t.lay.tag_of_epoch(self.e + 1);
        let mut items = Vec::with_capacity(RUN);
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

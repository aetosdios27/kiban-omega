//! One lane of the log, step by step as in `src/wal/engine.rs`. The names are the same there.

use crate::Design;
use crate::disk::{Disk, Frame, Page, Rec};

/// A frame number and a number of records in it. A record is durable once a sync has covered it.
pub type Token = (u8, u8);

/// How many records fit in a frame.
pub const FRAME_RECORDS: usize = 3;
const FRAME_SLOTS: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Batch {
    lsn: u8,
    recs: Vec<Rec>,
    sealed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct OpenFrame {
    lsn: u8,
    base: usize,
    latest: usize,
    end: usize,
    durable: Option<usize>,
    syncing: Option<usize>,
    records: u8,
    hash_after: u64,
}

impl OpenFrame {
    fn next_slot(&self, design: &Design) -> usize {
        let keep = |pos| self.durable == Some(pos) || self.syncing == Some(pos);
        if design.one_slot || !keep(self.latest) {
            return self.latest;
        }
        (self.base..).find(|&pos| !keep(pos)).unwrap()
    }

    fn next_base(&self) -> usize {
        if self.durable == Some(self.latest) && self.syncing.is_none() { self.latest + 1 } else { self.end }
    }
}

/// A running `fdatasync`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Sync {
    frames: Vec<(usize, Frame)>,
    written: Token,
    pages: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Lane {
    ready: Vec<Batch>,
    pending: Vec<Rec>,
    next_lsn: u8,
    buffered: Token,

    next_frame: usize,
    chain: u64,
    open: Option<OpenFrame>,
    unsynced: Vec<(usize, Frame)>,
    rewrite: bool,

    written: Token,
    pub durable: Token,
    sync: Option<Sync>,
}

impl Lane {
    /// Follows the chain through the pages as `walk_hot_segment` does. Returns the records, and
    /// how many frames of the file to keep.
    pub fn recover(disk: &Disk) -> (Self, Vec<Rec>, usize) {
        let pages = disk.read();
        let (mut recs, mut chain, mut lsn, mut len) = (vec![], 0, None, 0);
        let mut durable = (0, 0);
        let mut pos = 0;
        while pos < pages.len() {
            let frame = |at: usize| match pages[at] {
                Page::Holds(frame) => Some(frame),
                _ => None,
            };
            if frame(pos).is_some_and(|f| lsn.is_some_and(|lsn| lsn > 1 && f.lsn == lsn - 1)) {
                pos += 1;
                continue;
            }
            let fits = |f: &&Frame| f.prev == chain && lsn.is_none_or(|lsn| f.lsn == lsn);
            let Some((at, frame)) = (pos..pages.len().min(pos + FRAME_SLOTS))
                .filter_map(|at| Some((at, frame(at).filter(fits)?)))
                .max_by_key(|&(at, f)| (f.recs.len(), std::cmp::Reverse(at)))
            else {
                break;
            };
            recs.extend(&frame.recs);
            chain = frame.chain();
            lsn = Some(frame.lsn + 1);
            durable = (frame.lsn, frame.recs.len() as u8);
            pos = at + 1;
            len = pos;
        }
        let lane = Self {
            ready: vec![],
            pending: vec![],
            next_lsn: durable.0 + 1,
            buffered: durable,
            next_frame: len,
            chain,
            open: None,
            unsynced: vec![],
            rewrite: false,
            written: durable,
            durable,
            sync: None,
        };
        (lane, recs, len)
    }

    pub fn put(&mut self, rec: Rec) -> Token {
        if self.pending.len() == FRAME_RECORDS {
            let recs = std::mem::take(&mut self.pending);
            self.ready.push(Batch { lsn: self.next_lsn, recs, sealed: true });
            self.next_lsn += 1;
        }
        self.pending.push(rec);
        self.buffered = (self.next_lsn, self.pending.len() as u8);
        self.buffered
    }

    pub fn is_syncing(&self) -> bool {
        self.sync.is_some()
    }

    pub fn syncing_pages(&self) -> &[usize] {
        &self.sync.as_ref().unwrap().pages
    }

    fn batches(&self) -> Vec<Batch> {
        if self.buffered <= self.written && self.ready.is_empty() {
            return vec![];
        }
        let mut batches = self.ready.clone();
        if (self.next_lsn, self.pending.len() as u8) > self.written && !self.pending.is_empty() {
            batches.push(Batch { lsn: self.next_lsn, recs: self.pending.clone(), sealed: false });
        }
        batches
    }

    /// The most frames that the next [`Self::write`] can write.
    pub fn to_write(&self) -> usize {
        self.batches().len() + if self.rewrite { self.unsynced.len() } else { 0 }
    }

    /// `write_lane`. Only the first `room` frames find room on the disk. Returns whether all did.
    pub fn write(&mut self, disk: &mut Disk, mut room: usize, design: &Design) -> bool {
        let mut write = |at: usize, frame: &Frame| {
            let fits = room > 0;
            if fits {
                room -= 1;
                disk.write(at, frame);
            }
            fits
        };
        if self.rewrite {
            if !design.forgets_failed_frames && !self.unsynced.iter().all(|(at, frame)| write(*at, frame)) {
                return false;
            }
            self.rewrite = false;
        }
        let batches = self.batches();
        // A copy that is published only when every write has succeeded.
        let (mut next, mut chain, mut open) = (self.next_frame, self.chain, self.open.clone());
        let mut unsynced: Vec<(usize, Frame)> = vec![];
        for batch in &batches {
            let records = batch.recs.len() as u8;
            if let Some(o) = &open
                && (o.lsn != batch.lsn || batch.sealed && o.records == records)
            {
                chain = o.hash_after;
                next = o.next_base();
                let same = o.lsn == batch.lsn;
                open = None;
                if same {
                    continue;
                }
            }
            let (base, pos) = open.as_ref().map_or((next, next), |o| (o.base, o.next_slot(design)));
            let end = open.as_ref().map_or(0, |o| o.end).max(pos + 1);
            assert!(pos < base + FRAME_SLOTS);
            let frame = Frame { lsn: batch.lsn, prev: chain, recs: batch.recs.clone() };
            if !write(pos, &frame) {
                self.rewrite = true;
                return false;
            }
            let hash_after = frame.chain();
            match unsynced.last_mut() {
                Some(last) if last.0 == pos => last.1 = frame,
                _ => unsynced.push((pos, frame)),
            }
            if batch.sealed {
                (chain, next, open) = (hash_after, end, None);
            } else {
                open = Some(OpenFrame {
                    lsn: batch.lsn,
                    base,
                    latest: pos,
                    end,
                    durable: open.as_ref().and_then(|o| o.durable),
                    syncing: open.as_ref().and_then(|o| o.syncing),
                    records,
                    hash_after,
                });
            }
        }
        self.ready.clear();
        (self.next_frame, self.chain, self.open) = (next, chain, open);
        if let (Some(last), Some(new)) = (self.unsynced.last(), unsynced.first())
            && last.0 == new.0
        {
            self.unsynced.pop();
        }
        self.unsynced.append(&mut unsynced);
        self.written = self.written.max(self.buffered);
        true
    }

    /// `flush_lane_locked`, up to where it lets go of the lane and calls `fdatasync`.
    pub fn start_sync(&mut self, disk: &mut Disk, design: &Design) {
        self.write(disk, usize::MAX, design);
        if self.unsynced.is_empty() {
            return;
        }
        let frames = std::mem::take(&mut self.unsynced);
        if let Some(o) = &mut self.open {
            o.syncing = Some(o.latest);
        }
        self.sync = Some(Sync { frames, written: self.written, pages: disk.dirty() });
    }

    pub fn has_work(&self) -> bool {
        self.to_write() > 0 || !self.unsynced.is_empty()
    }

    /// `synced`
    pub fn end_sync(&mut self, ok: bool) {
        let mut sync = self.sync.take().unwrap();
        let syncing = self.open.as_mut().and_then(|o| o.syncing.take());
        if !ok {
            sync.frames.append(&mut self.unsynced);
            self.unsynced = sync.frames;
            self.rewrite = true;
            return;
        }
        if let Some(o) = &mut self.open
            && syncing.is_some()
        {
            o.durable = syncing;
        }
        self.durable = self.durable.max(sync.written);
    }

    /// What was written when the running sync began.
    pub fn sync_covers(&self) -> Token {
        self.sync.as_ref().unwrap().written
    }

    pub fn written(&self) -> Token {
        self.written
    }

    pub fn uses_third_slot(&self) -> bool {
        self.open.as_ref().is_some_and(|o| o.latest == o.base + 2)
    }
}

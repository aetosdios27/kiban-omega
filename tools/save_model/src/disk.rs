//! A file on Linux, page by page. The model gives each frame one page.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// What a log can say. There is one merge, which replaces the memory `Old` by the memory `New`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Rec {
    Old,
    Save(u8),
    /// `btx:m`, which names the new memory.
    MarkNew,
    New,
    /// `btx:d`, which names the old one.
    MarkOld,
    /// `btx:ok`
    Commit,
    DeleteOld,
    DeleteNew,
    EraseMarkNew,
    EraseMarkOld,
    EraseCommit,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Frame {
    pub lsn: u8,
    /// Stands for the chain hash of all frames before.
    pub prev: u64,
    pub recs: Vec<Rec>,
}

impl Frame {
    pub fn chain(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Page {
    Empty,
    Torn,
    Holds(Frame),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    /// What survives a power cut.
    platter: Page,
    /// What a read returns.
    cached: Page,
    /// Every version written since the kernel last took the page for clean.
    dirty: Vec<Page>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Disk {
    slots: Vec<Slot>,
    /// The kernel failed to write a page in the background, and has told nobody yet.
    error: bool,
}

/// Which version of each page is on the platter, by its place in [`Slot::outcomes`].
pub type Fate = Vec<u8>;

impl Slot {
    /// What can be on the platter while the first `n` dirty versions are on their way.
    fn outcomes(&self, n: usize) -> Vec<Page> {
        let mut all = vec![self.platter.clone()];
        if n > 0 {
            all.push(Page::Torn);
            all.extend(self.dirty[..n].iter().cloned());
        }
        all.dedup();
        all
    }
}

impl Disk {
    pub fn formatted(frame: Frame) -> Self {
        let page = Page::Holds(frame);
        Self { slots: vec![Slot { platter: page.clone(), cached: page, dirty: vec![] }], error: false }
    }

    pub fn write(&mut self, at: usize, frame: &Frame) {
        while self.slots.len() <= at {
            self.slots.push(Slot { platter: Page::Empty, cached: Page::Empty, dirty: vec![] });
        }
        let slot = &mut self.slots[at];
        slot.cached = Page::Holds(frame.clone());
        slot.dirty.push(slot.cached.clone());
    }

    pub fn read(&self) -> Vec<&Page> {
        self.slots.iter().map(|slot| &slot.cached).collect()
    }

    /// How many versions of each page a sync that starts now has to write.
    pub fn dirty(&self) -> Vec<usize> {
        self.slots.iter().map(|slot| slot.dirty.len()).collect()
    }

    pub fn has_error(&self) -> bool {
        self.error
    }

    /// Every way in which the pages counted in `going` may have ended up.
    pub fn fates(&self, going: &[usize]) -> Vec<Fate> {
        let mut fates = vec![vec![]];
        for (slot, &n) in self.slots.iter().zip(going) {
            let outcomes = slot.outcomes(n).len() as u8;
            fates = fates
                .iter()
                .flat_map(|fate: &Fate| (0..outcomes).map(move |o| [&fate[..], &[o]].concat()))
                .collect();
        }
        fates
    }

    pub fn synced(&mut self, going: &[usize]) {
        for (slot, &n) in self.slots.iter_mut().zip(going) {
            if let Some(last) = slot.dirty.drain(..n).next_back() {
                slot.platter = last;
            }
        }
    }

    /// Linux takes the pages for clean after a failed write, and still returns them to readers.
    /// The next sync does not write them.
    pub fn failed(&mut self, going: &[usize], fate: &Fate) {
        for ((slot, &n), &o) in self.slots.iter_mut().zip(going).zip(fate) {
            slot.platter = slot.outcomes(n).swap_remove(o.into());
            slot.dirty.drain(..n);
        }
        self.error = false;
    }

    /// Like [`Self::failed`], but before anybody has asked for a sync. The next one is told.
    pub fn failed_in_background(&mut self, fate: &Fate) {
        self.failed(&self.dirty(), fate);
        self.error = true;
    }

    /// `posix_fadvise(POSIX_FADV_DONTNEED)`: the next read of a clean page is from the platter.
    pub fn drop_clean_pages(&mut self) {
        for slot in self.slots.iter_mut().filter(|slot| slot.dirty.is_empty()) {
            slot.cached = slot.platter.clone();
        }
    }

    pub fn power_cut(&mut self, fate: &Fate) {
        self.failed(&self.dirty(), fate);
        self.drop_clean_pages();
    }

    /// Cuts the file and syncs it. Fails if there is an error nobody has been told about.
    pub fn truncate(&mut self, len: usize) -> Result<(), ()> {
        self.slots.truncate(len);
        self.synced(&self.dirty());
        if std::mem::take(&mut self.error) { Err(()) } else { Ok(()) }
    }
}

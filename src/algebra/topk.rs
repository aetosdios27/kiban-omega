//! Bounded Top-K Join-Semilattice (`TopKLattice<const K: usize>`).
//!
//! Stores the `K` newest `(HlcStamp, ValueLocator)` entries for a prefix.
//! `join` merges two sorted `K`-element arrays in `O(K)` with zero heap
//! allocation, enabling `recent-for-prefix(K)` queries in tens of nanoseconds
//! without opening a range iterator.

use crate::algebra::hlc::HlcStamp;
use crate::algebra::lattice::JoinSemilattice;

/// Compact 64-bit locator pointing to a value in the Log-Structured Value Manifold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ValueLocator(pub u64);

impl ValueLocator {
    /// Empty / null locator.
    pub const NONE: Self = Self(0);

    /// Packs `(arena_id: u24, offset: u40)` into a 64-bit locator.
    #[inline]
    pub const fn new(arena_id: u32, offset: u64) -> Self {
        Self((((arena_id as u64) & 0x00FF_FFFF) << 40) | (offset & 0x00FF_FFFF_FFFF))
    }

    /// Extracts the 24-bit arena ID.
    #[inline]
    pub const fn arena_id(self) -> u32 {
        (self.0 >> 40) as u32
    }

    /// Extracts the 40-bit byte offset within the arena.
    #[inline]
    pub const fn offset(self) -> u64 {
        self.0 & 0x00FF_FFFF_FFFF
    }
}

/// Single entry inside a `TopKLattice`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TopKEntry {
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
}

impl TopKEntry {
    /// Empty sentinel slot (`stamp == HlcStamp::ZERO`).
    pub const EMPTY: Self = Self {
        stamp: HlcStamp::ZERO,
        locator: ValueLocator::NONE,
    };

    #[inline]
    pub const fn new(stamp: HlcStamp, locator: ValueLocator) -> Self {
        Self { stamp, locator }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.stamp.is_zero()
    }

    /// Strict total order key: higher `(stamp, locator)` is newer / greater.
    #[inline]
    const fn order_key(self) -> (u64, u64) {
        (self.stamp.as_u64(), self.locator.0)
    }
}

/// Bounded join-semilattice retaining the `K` newest `(HlcStamp, ValueLocator)` entries.
///
/// Invariant:
/// - Active (non-empty) entries occupy `entries[0..len]` in strictly descending
///   order of `(stamp, locator)` with no duplicates.
/// - Unused slots `entries[len..K]` are `TopKEntry::EMPTY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopKLattice<const K: usize> {
    entries: [TopKEntry; K],
}

impl<const K: usize> Default for TopKLattice<K> {
    fn default() -> Self {
        Self::bottom()
    }
}

impl<const K: usize> TopKLattice<K> {
    /// Creates an empty `TopKLattice` (`⊥`).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            entries: [TopKEntry::EMPTY; K],
        }
    }

    /// Creates a singleton `TopKLattice` containing one entry (if non-empty and `K > 0`).
    #[inline]
    pub fn singleton(stamp: HlcStamp, locator: ValueLocator) -> Self {
        let mut s = Self::empty();
        if K > 0 && !stamp.is_zero() {
            s.entries[0] = TopKEntry::new(stamp, locator);
        }
        s
    }

    /// Inserts a single `(stamp, locator)` into the lattice in `O(K)`.
    #[inline]
    pub fn insert(&mut self, stamp: HlcStamp, locator: ValueLocator) {
        if K == 0 || stamp.is_zero() {
            return;
        }
        let candidate = TopKEntry::new(stamp, locator);
        let cand_key = candidate.order_key();

        // Find insertion position in descending-sorted array.
        let mut pos = K;
        for (i, &cur) in self.entries.iter().enumerate() {
            if cur.is_empty() {
                pos = i;
                break;
            }
            let cur_key = cur.order_key();
            if cand_key == cur_key {
                // Idempotent duplicate: no change.
                return;
            }
            if cand_key > cur_key {
                pos = i;
                break;
            }
        }
        if pos < K {
            // Shift tail right by 1 and insert at `pos`.
            let mut j = K - 1;
            while j > pos {
                self.entries[j] = self.entries[j - 1];
                j -= 1;
            }
            self.entries[pos] = candidate;
        }
    }

    /// Returns the number of populated (non-empty) entries (`0..=K`).
    #[inline]
    pub fn len(&self) -> usize {
        let mut n = 0;
        while n < K && !self.entries[n].is_empty() {
            n += 1;
        }
        n
    }

    /// Returns `true` if no entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        K == 0 || self.entries[0].is_empty()
    }

    /// Returns a slice of the populated entries, newest first.
    #[inline]
    pub fn as_slice(&self) -> &[TopKEntry] {
        &self.entries[..self.len()]
    }

    /// Returns the newest entries visible at or before `snapshot_stamp`.
    #[inline]
    pub fn visible_at(&self, snapshot_stamp: HlcStamp) -> Self {
        let mut out = Self::empty();
        let mut w = 0;
        for &e in &self.entries {
            if e.is_empty() {
                break;
            }
            if e.stamp <= snapshot_stamp {
                out.entries[w] = e;
                w += 1;
            }
        }
        out
    }
}

impl<const K: usize> JoinSemilattice for TopKLattice<K> {
    #[inline]
    fn bottom() -> Self {
        Self::empty()
    }

    /// Merges two descending-sorted `K`-element lattices into the top `K`
    /// distinct newest entries in `O(K)` with zero allocations.
    #[inline]
    fn join(&self, other: &Self) -> Self {
        let mut out = [TopKEntry::EMPTY; K];
        let mut i = 0usize;
        let mut j = 0usize;
        let mut w = 0usize;

        while w < K {
            let a = if i < K {
                self.entries[i]
            } else {
                TopKEntry::EMPTY
            };
            let b = if j < K {
                other.entries[j]
            } else {
                TopKEntry::EMPTY
            };

            if a.is_empty() && b.is_empty() {
                break;
            }

            let ka = a.order_key();
            let kb = b.order_key();

            if ka > kb {
                out[w] = a;
                i += 1;
            } else if kb > ka {
                out[w] = b;
                j += 1;
            } else {
                // Exact duplicate: consume both to preserve idempotence.
                out[w] = a;
                i += 1;
                j += 1;
            }
            w += 1;
        }

        Self { entries: out }
    }
}

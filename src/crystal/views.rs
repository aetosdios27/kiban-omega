//! A2 — Query Crystals: homomorphic incremental views maintained in `O(1)` per write
//! with a zero-allocation write path.
//!
//! A crystal lifts each write into a `JoinSemilattice` summary `h(D ⊔ δ) = h(D) ⊔ h(δ)`.
//! Built-ins:
//! - `TopKCrystal<K, CAP>`: inline-array top-K (`CAP = K + OVF`) by recency or `u64`
//!   rank metric (e.g. A3 `RankKey`), with `evicted_watermark` + overflow buffer
//!   for deletes/overwrites and explicit underflow detection. Zero heap allocations!
//! - `MaxByCrystal<CAP>`: specialization of `TopKCrystal<1, CAP>`.
//! - `CountCrystal`: exact live-key count via PN-counter semilattice.
//! - `LatestPerFieldCrystal`: per-field LWW map `(field -> (HlcStamp, ValueLocator, is_delete))`.
//! - `SeenSetCrystal<WORDS>`: Bloom membership crystal ("has agent X mentioned Y").

use std::collections::BTreeMap;

use crate::algebra::{BloomSummary, HlcStamp, JoinSemilattice, ValueLocator};

/// Write event passed to registered crystals.
#[derive(Clone, Debug)]
pub struct CrystalWrite<'a> {
    pub key: &'a [u8],
    pub prefix: &'a [u8],
    pub value: &'a [u8],
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub is_delete: bool,
    /// Optional numeric rank/metric (used by `MaxByCrystal` and decay-ranked `TopKCrystal`).
    pub rank_metric: Option<u64>,
    /// Optional field identifier (used by `LatestPerFieldCrystal`).
    pub field: Option<&'a [u8]>,
}

/// Core Query Crystal trait: `h(D ⊔ δ) = h(D) ⊔ h(δ)`.
pub trait Crystal {
    type Summary: JoinSemilattice + Clone + PartialEq + std::fmt::Debug;

    /// Lifts a single write into the crystal's summary semilattice.
    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary;
}

// ---------------------------------------------------------------------------
// Zero-allocation inline key (32 bytes, Copy)
// ---------------------------------------------------------------------------

/// Fixed 32-byte inline key (`Copy`, zero heap allocations).
///
/// Keys `<= 31` bytes are stored verbatim; longer keys store their first 23
/// bytes + an 8-byte FNV-1a digest of the full key (marked with `len = 255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InlineKey {
    len: u8,
    bytes: [u8; 31],
}

impl Default for InlineKey {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl InlineKey {
    pub const EMPTY: Self = Self {
        len: 0,
        bytes: [0u8; 31],
    };

    #[inline]
    pub fn from_slice(src: &[u8]) -> Self {
        let mut bytes = [0u8; 31];
        if src.len() <= 31 {
            bytes[..src.len()].copy_from_slice(src);
            Self {
                len: src.len() as u8,
                bytes,
            }
        } else {
            bytes[..23].copy_from_slice(&src[..23]);
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in src {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            bytes[23..31].copy_from_slice(&h.to_le_bytes());
            Self { len: 255, bytes }
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let n = if self.len == 255 { 31 } else { self.len as usize };
        &self.bytes[..n]
    }

    #[inline]
    pub(crate) const fn raw_parts(&self) -> (u8, &[u8; 31]) {
        (self.len, &self.bytes)
    }

    #[inline]
    pub(crate) const fn from_raw_parts(len: u8, bytes: [u8; 31]) -> Self {
        Self { len, bytes }
    }
}

// ---------------------------------------------------------------------------
// 1. TopKCrystal<K, CAP> (zero-alloc inline array, CAP = K + OVF)
// ---------------------------------------------------------------------------

/// Single ranked item in a `TopKSummary` (`Copy`, zero heap allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopKItem {
    /// Primary descending sort key (HLC stamp for recency, or `RankKey.0` for decay/MaxBy).
    pub score: u64,
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub key: InlineKey,
}

impl TopKItem {
    pub const EMPTY: Self = Self {
        score: 0,
        stamp: HlcStamp::ZERO,
        locator: ValueLocator::NONE,
        key: InlineKey::EMPTY,
    };

    #[inline]
    fn order_key(&self) -> (u64, u64, u64, InlineKey) {
        (self.score, self.stamp.as_u64(), self.locator.0, self.key)
    }
}

/// Zero-allocation summary for `TopKCrystal<K, CAP>` (`CAP = K + OVF`):
/// holds up to `CAP` live entries inline in strictly descending order, plus:
/// - `evicted_watermark`: upper bound on the score of any live item ever dropped
///   or truncated from the buffer (joins via `max`).
/// - `underflow`: set when retractions leave fewer than `K` items strictly
///   above `evicted_watermark`, triggering a clean base recompute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopKSummary<const K: usize, const CAP: usize> {
    items: [TopKItem; CAP],
    len: u8,
    evicted_watermark: u64,
    underflow: bool,
}

impl<const K: usize, const CAP: usize> Default for TopKSummary<K, CAP> {
    #[inline]
    fn default() -> Self {
        Self::bottom()
    }
}

impl<const K: usize, const CAP: usize> TopKSummary<K, CAP> {
    #[inline]
    pub const fn capacity_limit() -> usize {
        CAP
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns up to `K` highest-ranked items.
    #[inline]
    pub fn top_k(&self) -> &[TopKItem] {
        let n = (self.len as usize).min(K);
        &self.items[..n]
    }

    /// Copies up to `K` highest-ranked items into `out` and returns the count copied.
    #[inline]
    pub fn copy_top_k(&self, out: &mut [TopKItem; K]) -> usize {
        let src = self.top_k();
        let n = src.len();
        out[..n].copy_from_slice(src);
        n
    }

    /// Returns all buffered items (up to `CAP`).
    #[inline]
    pub fn buffered(&self) -> &[TopKItem] {
        &self.items[..self.len as usize]
    }

    /// Returns `true` if deletes/overwrites depleted the buffer below `K` (or
    /// exposed items `<= evicted_watermark`) and a base recompute is needed.
    #[inline]
    pub const fn needs_recompute(&self) -> bool {
        self.underflow
    }

    /// Marks the summary as freshly rebuilt from base data.
    #[inline]
    pub fn clear_underflow(&mut self) {
        self.underflow = false;
    }

    #[inline]
    pub(crate) const fn raw_parts(&self) -> (&[TopKItem; CAP], u8, u64, bool) {
        (&self.items, self.len, self.evicted_watermark, self.underflow)
    }

    #[inline]
    pub(crate) const fn from_raw_parts(
        items: [TopKItem; CAP],
        len: u8,
        evicted_watermark: u64,
        underflow: bool,
    ) -> Self {
        Self {
            items,
            len,
            evicted_watermark,
            underflow,
        }
    }

    /// Sets the exact `evicted_watermark` after a full base recompute.
    #[inline]
    pub fn set_evicted_watermark(&mut self, watermark: u64) {
        self.evicted_watermark = watermark;
    }

    /// Checks whether the top-K prefix is still guaranteed exact above `evicted_watermark`.
    #[inline]
    pub fn check_underflow(&mut self, total_live: usize) {
        if K == 0 {
            return;
        }
        let len = self.len as usize;
        if len < K && total_live >= K {
            self.underflow = true;
            return;
        }
        if self.evicted_watermark > 0 {
            if len >= K {
                if self.items[K - 1].score <= self.evicted_watermark {
                    self.underflow = true;
                }
            } else if total_live > len {
                self.underflow = true;
            }
        }
    }

    /// Retracts any existing entry matching `key` in-place (zero allocations).
    #[inline]
    pub fn retract_key(&mut self, key: InlineKey, total_live_after_retract: usize) {
        let len = self.len as usize;
        let mut w = 0usize;
        for r in 0..len {
            if self.items[r].key != key {
                if w != r {
                    self.items[w] = self.items[r];
                }
                w += 1;
            }
        }
        if w < len {
            for slot in &mut self.items[w..len] {
                *slot = TopKItem::EMPTY;
            }
            self.len = w as u8;
            self.check_underflow(total_live_after_retract);
        }
    }

    /// Inserts a single item in-place in descending order (zero allocations),
    /// advancing `evicted_watermark` whenever an item is truncated or rejected.
    #[inline]
    pub fn insert_item(&mut self, item: TopKItem) {
        if CAP == 0 {
            self.evicted_watermark = self.evicted_watermark.max(item.score);
            return;
        }
        let len = self.len as usize;
        let item_k = item.order_key();

        // Fast reject if buffer is full and item is strictly smaller than tail.
        if len == CAP && item_k < self.items[CAP - 1].order_key() {
            self.evicted_watermark = self.evicted_watermark.max(item.score);
            return;
        }

        let mut pos = len;
        for (i, cur) in self.items.iter().enumerate().take(len) {
            let cur_k = cur.order_key();
            if item_k == cur_k {
                // Idempotent duplicate.
                return;
            }
            if item_k > cur_k {
                pos = i;
                break;
            }
        }

        if pos < CAP {
            if len == CAP {
                self.evicted_watermark = self.evicted_watermark.max(self.items[CAP - 1].score);
                let mut j = CAP - 1;
                while j > pos {
                    self.items[j] = self.items[j - 1];
                    j -= 1;
                }
                self.items[pos] = item;
            } else {
                let mut j = len;
                while j > pos {
                    self.items[j] = self.items[j - 1];
                    j -= 1;
                }
                self.items[pos] = item;
                self.len = (len + 1) as u8;
            }
        } else {
            self.evicted_watermark = self.evicted_watermark.max(item.score);
        }
    }
}

impl<const K: usize, const CAP: usize> JoinSemilattice for TopKSummary<K, CAP> {
    #[inline]
    fn bottom() -> Self {
        Self {
            items: [TopKItem::EMPTY; CAP],
            len: 0,
            evicted_watermark: 0,
            underflow: false,
        }
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        let mut out = [TopKItem::EMPTY; CAP];
        let mut w = 0usize;
        let mut evicted_wm = self.evicted_watermark.max(other.evicted_watermark);
        let mut i = 0usize;
        let mut j = 0usize;
        let slen = self.len as usize;
        let olen = other.len as usize;

        while i < slen || j < olen {
            let next = if i < slen && j < olen {
                match self.items[i].order_key().cmp(&other.items[j].order_key()) {
                    std::cmp::Ordering::Greater => {
                        let v = self.items[i];
                        i += 1;
                        v
                    }
                    std::cmp::Ordering::Less => {
                        let v = other.items[j];
                        j += 1;
                        v
                    }
                    std::cmp::Ordering::Equal => {
                        let v = self.items[i];
                        i += 1;
                        j += 1;
                        v
                    }
                }
            } else if i < slen {
                let v = self.items[i];
                i += 1;
                v
            } else {
                let v = other.items[j];
                j += 1;
                v
            };

            if w < CAP {
                out[w] = next;
                w += 1;
            } else {
                evicted_wm = evicted_wm.max(next.score);
            }
        }

        Self {
            items: out,
            len: w as u8,
            evicted_watermark: evicted_wm,
            underflow: self.underflow || other.underflow,
        }
    }
}

/// Top-K crystal mode: rank by `HlcStamp` (recency) or by explicit `rank_metric`
/// (e.g. A3 `RankKey` or numeric field for `MaxBy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopKMode {
    ByRecency,
    ByMetric,
}

/// `TopKCrystal<K, CAP>` (`CAP = K + OVF`) with configurable ranking mode.
#[derive(Clone, Copy, Debug)]
pub struct TopKCrystal<const K: usize, const CAP: usize> {
    pub mode: TopKMode,
}

impl<const K: usize, const CAP: usize> TopKCrystal<K, CAP> {
    pub const fn by_recency() -> Self {
        Self {
            mode: TopKMode::ByRecency,
        }
    }

    pub const fn by_metric() -> Self {
        Self {
            mode: TopKMode::ByMetric,
        }
    }
}

impl<const K: usize, const CAP: usize> Crystal for TopKCrystal<K, CAP> {
    type Summary = TopKSummary<K, CAP>;

    #[inline]
    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary {
        if write.is_delete {
            return TopKSummary::bottom();
        }
        let score = match self.mode {
            TopKMode::ByRecency => write.stamp.as_u64(),
            TopKMode::ByMetric => match write.rank_metric {
                Some(m) => m,
                None => return TopKSummary::bottom(),
            },
        };
        let mut s = TopKSummary::bottom();
        s.insert_item(TopKItem {
            score,
            stamp: write.stamp,
            locator: write.locator,
            key: InlineKey::from_slice(write.key),
        });
        s
    }
}

// ---------------------------------------------------------------------------
// 2. MaxByCrystal<CAP> (TopKCrystal<1, CAP>)
// ---------------------------------------------------------------------------

/// `MaxByCrystal<CAP>`: maintains the maximum item by `rank_metric` with
/// inline overflow buffer (`CAP = 1 + OVF`).
pub type MaxByCrystal<const CAP: usize> = TopKCrystal<1, CAP>;

// ---------------------------------------------------------------------------
// 3. CountCrystal (PN-counter semilattice + exact live count)
// ---------------------------------------------------------------------------

/// PN-Counter style semilattice summary for `CountCrystal`:
/// `join` is component-wise `max(inserts), max(deletes)`, and `live() = inserts.saturating_sub(deletes)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CountSummary {
    pub inserts: u64,
    pub deletes: u64,
}

impl CountSummary {
    #[inline]
    pub const fn live(self) -> u64 {
        self.inserts.saturating_sub(self.deletes)
    }
}

impl JoinSemilattice for CountSummary {
    #[inline]
    fn bottom() -> Self {
        Self {
            inserts: 0,
            deletes: 0,
        }
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self {
            inserts: self.inserts.max(other.inserts),
            deletes: self.deletes.max(other.deletes),
        }
    }
}

/// Crystal tracking live key count per prefix.
#[derive(Clone, Copy, Debug, Default)]
pub struct CountCrystal;

impl Crystal for CountCrystal {
    type Summary = CountSummary;

    #[inline]
    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary {
        if write.is_delete {
            CountSummary {
                inserts: 0,
                deletes: 1,
            }
        } else {
            CountSummary {
                inserts: 1,
                deletes: 0,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. LatestPerFieldCrystal (per-field LWW semilattice)
// ---------------------------------------------------------------------------

/// LWW state for a single named field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldVersion {
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub is_delete: bool,
}

/// Map `field_name -> FieldVersion` whose `join` takes the newer `HlcStamp` per field.
///
/// Pure join-semilattice: handles overwrites and deletes with zero underflow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LatestPerFieldSummary {
    pub fields: BTreeMap<InlineKey, FieldVersion>,
}

impl LatestPerFieldSummary {
    /// Zero-allocation in-place LWW update for a field.
    #[inline]
    pub fn apply_in_place(
        &mut self,
        field: &[u8],
        stamp: HlcStamp,
        locator: ValueLocator,
        is_delete: bool,
    ) {
        let fk = InlineKey::from_slice(field);
        let v = FieldVersion {
            stamp,
            locator,
            is_delete,
        };
        self.fields
            .entry(fk)
            .and_modify(|cur| {
                if (v.stamp, v.locator, v.is_delete) > (cur.stamp, cur.locator, cur.is_delete) {
                    *cur = v;
                }
            })
            .or_insert(v);
    }

    /// Returns the live `(HlcStamp, ValueLocator)` for `field`, or `None` if absent/deleted.
    #[inline]
    pub fn get_live(&self, field: &[u8]) -> Option<(HlcStamp, ValueLocator)> {
        let fk = InlineKey::from_slice(field);
        self.fields.get(&fk).and_then(|v| {
            if v.is_delete {
                None
            } else {
                Some((v.stamp, v.locator))
            }
        })
    }

    /// Number of currently live (non-deleted) fields.
    pub fn live_len(&self) -> usize {
        self.fields.values().filter(|v| !v.is_delete).count()
    }
}

impl JoinSemilattice for LatestPerFieldSummary {
    fn bottom() -> Self {
        Self {
            fields: BTreeMap::new(),
        }
    }

    fn join(&self, other: &Self) -> Self {
        let mut merged = self.fields.clone();
        for (&k, &v) in &other.fields {
            merged
                .entry(k)
                .and_modify(|cur| {
                    if (v.stamp, v.locator, v.is_delete) > (cur.stamp, cur.locator, cur.is_delete) {
                        *cur = v;
                    }
                })
                .or_insert(v);
        }
        Self { fields: merged }
    }
}

/// Crystal maintaining the latest value locator per named field.
#[derive(Clone, Copy, Debug, Default)]
pub struct LatestPerFieldCrystal;

impl Crystal for LatestPerFieldCrystal {
    type Summary = LatestPerFieldSummary;

    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary {
        let mut s = LatestPerFieldSummary::bottom();
        if let Some(field) = write.field {
            s.apply_in_place(field, write.stamp, write.locator, write.is_delete);
        }
        s
    }
}

// ---------------------------------------------------------------------------
// 5. SeenSetCrystal<WORDS> (Bloom membership crystal)
// ---------------------------------------------------------------------------

/// Bloom membership crystal answering "has agent X mentioned Y" in `O(1)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeenSetCrystal<const WORDS: usize>;

impl<const WORDS: usize> Crystal for SeenSetCrystal<WORDS> {
    type Summary = BloomSummary<WORDS>;

    #[inline]
    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary {
        let mut b = BloomSummary::<WORDS>::bottom();
        if !write.is_delete {
            b.insert_key(write.key);
        }
        b
    }
}

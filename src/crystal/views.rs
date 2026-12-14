//! A2 — Query Crystals: homomorphic incremental views maintained in `O(1)` per write.
//!
//! A crystal lifts each write into a `JoinSemilattice` summary `h(D ⊔ δ) = h(D) ⊔ h(δ)`.
//! Built-ins:
//! - `TopKCrystal<K, OVF>`: top-K by recency or arbitrary `u64` rank metric (e.g. A3 `RankKey`),
//!   with a bounded overflow buffer `OVF` for deletes/overwrites and explicit underflow detection.
//! - `MaxByCrystal<OVF>`: specialization of `TopKCrystal<1, OVF>`.
//! - `CountCrystal`: exact live-key count via PN-counter semilattice + retraction support.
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
// 1. TopKCrystal<K, OVF> (with bounded overflow buffer & underflow fallback)
// ---------------------------------------------------------------------------

/// Single ranked item in a `TopKSummary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopKItem {
    /// Primary descending sort key (HLC stamp for recency, or `RankKey.0` for decay/MaxBy).
    pub score: u64,
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub key: Vec<u8>,
}

impl TopKItem {
    #[inline]
    fn order_key(&self) -> (u64, u64, u64, &[u8]) {
        (
            self.score,
            self.stamp.as_u64(),
            self.locator.0,
            self.key.as_slice(),
        )
    }
}

/// Summary for `TopKCrystal<K, OVF>`: holds up to `K + OVF` live entries in
/// strictly descending order, plus:
/// - `evicted_watermark`: upper bound on the score of any live item ever dropped
///   or truncated from the `K + OVF` buffer (joins via `max`).
/// - `underflow`: set when retractions cause fewer than `K` items to remain
///   strictly above `evicted_watermark`, triggering a clean base recompute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopKSummary<const K: usize, const OVF: usize> {
    items: Vec<TopKItem>,
    evicted_watermark: u64,
    underflow: bool,
}

impl<const K: usize, const OVF: usize> Default for TopKSummary<K, OVF> {
    fn default() -> Self {
        Self::bottom()
    }
}

impl<const K: usize, const OVF: usize> TopKSummary<K, OVF> {
    #[inline]
    pub const fn capacity_limit() -> usize {
        K + OVF
    }

    /// Returns up to `K` highest-ranked items.
    #[inline]
    pub fn top_k(&self) -> &[TopKItem] {
        let n = self.items.len().min(K);
        &self.items[..n]
    }

    /// Returns all buffered items (up to `K + OVF`).
    #[inline]
    pub fn buffered(&self) -> &[TopKItem] {
        &self.items
    }

    /// Returns `true` if deletes/overwrites depleted the buffer below `K` and
    /// a recompute from base data is needed.
    #[inline]
    pub const fn needs_recompute(&self) -> bool {
        self.underflow
    }

    /// Marks the summary as freshly rebuilt from base data.
    #[inline]
    pub fn clear_underflow(&mut self) {
        self.underflow = false;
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
        if self.items.len() < K && total_live >= K {
            self.underflow = true;
            return;
        }
        if self.evicted_watermark > 0 {
            if let Some(kth) = self.items.get(K - 1) {
                if kth.score <= self.evicted_watermark {
                    self.underflow = true;
                }
            } else if total_live > self.items.len() {
                self.underflow = true;
            }
        }
    }

    /// Retracts any existing entry for `key` (called on delete or overwrite).
    ///
    /// If removing `key` leaves fewer than `K` items or exposes an item at or
    /// below `evicted_watermark`, sets `underflow = true` so the registry
    /// triggers a clean fallback recompute from base data.
    pub fn retract_key(&mut self, key: &[u8], total_live_after_retract: usize) {
        let before = self.items.len();
        self.items.retain(|it| it.key.as_slice() != key);
        if self.items.len() < before {
            self.check_underflow(total_live_after_retract);
        }
    }

    /// Inserts or updates a single item in descending order, keeping at most `K + OVF`
    /// and advancing `evicted_watermark` whenever an item is truncated or rejected.
    pub fn insert_item(&mut self, item: TopKItem) {
        let limit = Self::capacity_limit();
        if limit == 0 {
            self.evicted_watermark = self.evicted_watermark.max(item.score);
            return;
        }
        // Idempotent dedup for exact same item.
        if self.items.contains(&item) {
            return;
        }
        let insert_pos = self
            .items
            .iter()
            .position(|cur| item.order_key() > cur.order_key())
            .unwrap_or(self.items.len());
        if insert_pos < limit {
            self.items.insert(insert_pos, item);
            if self.items.len() > limit
                && let Some(evicted) = self.items.pop()
            {
                self.evicted_watermark = self.evicted_watermark.max(evicted.score);
            }
        } else {
            self.evicted_watermark = self.evicted_watermark.max(item.score);
        }
    }
}

impl<const K: usize, const OVF: usize> JoinSemilattice for TopKSummary<K, OVF> {
    fn bottom() -> Self {
        Self {
            items: Vec::new(),
            evicted_watermark: 0,
            underflow: false,
        }
    }

    fn join(&self, other: &Self) -> Self {
        let limit = Self::capacity_limit();
        let mut out = Vec::with_capacity(limit.min(self.items.len() + other.items.len()));
        let mut evicted_wm = self.evicted_watermark.max(other.evicted_watermark);
        let mut i = 0;
        let mut j = 0;

        while i < self.items.len() || j < other.items.len() {
            let next = match (self.items.get(i), other.items.get(j)) {
                (Some(a), Some(b)) => match a.order_key().cmp(&b.order_key()) {
                    std::cmp::Ordering::Greater => {
                        i += 1;
                        a
                    }
                    std::cmp::Ordering::Less => {
                        j += 1;
                        b
                    }
                    std::cmp::Ordering::Equal => {
                        // Idempotent dedup.
                        i += 1;
                        j += 1;
                        a
                    }
                },
                (Some(a), None) => {
                    i += 1;
                    a
                }
                (None, Some(b)) => {
                    j += 1;
                    b
                }
                (None, None) => break,
            };
            if out.len() < limit {
                out.push(next.clone());
            } else {
                evicted_wm = evicted_wm.max(next.score);
            }
        }

        Self {
            items: out,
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

/// `TopKCrystal<K, OVF>` with configurable ranking mode and bounded overflow buffer.
#[derive(Clone, Copy, Debug)]
pub struct TopKCrystal<const K: usize, const OVF: usize> {
    pub mode: TopKMode,
}

impl<const K: usize, const OVF: usize> TopKCrystal<K, OVF> {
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

impl<const K: usize, const OVF: usize> Crystal for TopKCrystal<K, OVF> {
    type Summary = TopKSummary<K, OVF>;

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
            key: write.key.to_vec(),
        });
        s
    }
}

// ---------------------------------------------------------------------------
// 2. MaxByCrystal<OVF> (TopKCrystal<1, OVF>)
// ---------------------------------------------------------------------------

/// `MaxByCrystal<OVF>`: maintains the maximum item by `rank_metric` with an
/// overflow buffer of size `OVF` for delete/overwrite retraction.
pub type MaxByCrystal<const OVF: usize> = TopKCrystal<1, OVF>;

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
    pub fields: BTreeMap<Vec<u8>, FieldVersion>,
}

impl LatestPerFieldSummary {
    /// Returns the live `(HlcStamp, ValueLocator)` for `field`, or `None` if absent/deleted.
    #[inline]
    pub fn get_live(&self, field: &[u8]) -> Option<(HlcStamp, ValueLocator)> {
        self.fields.get(field).and_then(|v| {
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
        for (k, &v) in &other.fields {
            merged
                .entry(k.clone())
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
            s.fields.insert(
                field.to_vec(),
                FieldVersion {
                    stamp: write.stamp,
                    locator: write.locator,
                    is_delete: write.is_delete,
                },
            );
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

    fn lift(&self, write: &CrystalWrite<'_>) -> Self::Summary {
        let mut b = BloomSummary::<WORDS>::bottom();
        if !write.is_delete {
            b.insert_key(write.key);
        }
        b
    }
}

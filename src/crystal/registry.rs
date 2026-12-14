//! Per-prefix / per-agent `CrystalRegistry` coordinating O(1) incremental
//! crystal maintenance, delete/overwrite retraction with bounded overflow
//! buffers, fallback recompute from base data on underflow, snapshot queries,
//! and crash-recovery rebuild.

use std::collections::BTreeMap;

use crate::algebra::{BloomSummary, HlcStamp, JoinSemilattice, ValueLocator};
use crate::crystal::views::{
    CountSummary, Crystal, CrystalWrite, LatestPerFieldCrystal, LatestPerFieldSummary,
    SeenSetCrystal, TopKCrystal, TopKItem, TopKSummary,
};

/// Base key-value record used for fallback recompute and scratch-verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseEntry {
    pub key: Vec<u8>,
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub is_delete: bool,
    pub rank_metric: Option<u64>,
    pub field: Option<Vec<u8>>,
}

/// Complete crystal bundle maintained for a single agent / key prefix.
///
/// Uses `K = 10` with overflow buffer `OVF = 8` for `TopK` (recency & metric),
/// and `OVF = 8` for `MaxBy`.
#[derive(Clone, Debug)]
pub struct PrefixCrystals {
    pub top_recent: TopKSummary<10, 8>,
    pub top_ranked: TopKSummary<10, 8>,
    pub max_by: TopKSummary<1, 8>,
    pub count: CountSummary,
    pub latest_per_field: LatestPerFieldSummary,
    pub seen_set: BloomSummary<8>,
    /// Telemetry: number of times an underflow triggered a fallback recompute.
    pub recompute_count: u64,
}

impl Default for PrefixCrystals {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixCrystals {
    pub fn new() -> Self {
        Self {
            top_recent: TopKSummary::bottom(),
            top_ranked: TopKSummary::bottom(),
            max_by: TopKSummary::bottom(),
            count: CountSummary::bottom(),
            latest_per_field: LatestPerFieldSummary::bottom(),
            seen_set: BloomSummary::bottom(),
            recompute_count: 0,
        }
    }

    /// Approximate heap + inline memory footprint in bytes for this prefix's crystals.
    pub fn memory_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        let top_recent_heap: usize = self
            .top_recent
            .buffered()
            .iter()
            .map(|it| std::mem::size_of::<TopKItem>() + it.key.capacity())
            .sum();
        let top_ranked_heap: usize = self
            .top_ranked
            .buffered()
            .iter()
            .map(|it| std::mem::size_of::<TopKItem>() + it.key.capacity())
            .sum();
        let max_by_heap: usize = self
            .max_by
            .buffered()
            .iter()
            .map(|it| std::mem::size_of::<TopKItem>() + it.key.capacity())
            .sum();
        let fields_heap: usize = self
            .latest_per_field
            .fields
            .keys()
            .map(|k| k.capacity() + 64)
            .sum();
        base + top_recent_heap + top_ranked_heap + max_by_heap + fields_heap
    }
}

/// Registry maintaining incremental `PrefixCrystals` keyed by prefix/agent ID.
#[derive(Clone, Debug, Default)]
pub struct CrystalRegistry {
    prefixes: BTreeMap<Vec<u8>, PrefixCrystals>,
}

impl CrystalRegistry {
    pub fn new() -> Self {
        Self {
            prefixes: BTreeMap::new(),
        }
    }

    /// Returns the crystals for `prefix` in `O(1)` (single map lookup).
    #[inline]
    pub fn get(&self, prefix: &[u8]) -> Option<&PrefixCrystals> {
        self.prefixes.get(prefix)
    }

    /// Applies a single write to `prefix`'s crystals in `O(1)` (amortized),
    /// invoking `base_scan` ONLY if a delete/overwrite causes a TopK/MaxBy
    /// overflow buffer to underflow below `K`.
    ///
    /// - `existed_live_before`: whether `write.key` was live immediately before this write.
    /// - `live_count_after`: exact live key count in `prefix` after this write.
    pub fn apply_write<F>(
        &mut self,
        write: &CrystalWrite<'_>,
        existed_live_before: bool,
        live_count_after: usize,
        base_scan: F,
    ) where
        F: FnOnce() -> Vec<BaseEntry>,
    {
        let entry = self
            .prefixes
            .entry(write.prefix.to_vec())
            .or_default();

        // 1. Count crystal (exact live count via monotonic inserts/deletes counters).
        match (existed_live_before, write.is_delete) {
            (false, false) => entry.count.inserts += 1,
            (true, true) => entry.count.deletes += 1,
            (true, false) | (false, true) => {}
        }

        // 2. LatestPerField crystal (pure LWW semilattice — never underflows).
        if write.field.is_some() {
            let delta = LatestPerFieldCrystal.lift(write);
            entry.latest_per_field.join_assign(&delta);
        }

        // 3. SeenSet crystal (monotonic Bloom membership — never underflows).
        if !write.is_delete {
            let delta = SeenSetCrystal::<8>.lift(write);
            entry.seen_set.join_assign(&delta);
        }

        // 4. Retract old version of `write.key` from TopK / MaxBy buffers on overwrite or delete.
        if existed_live_before {
            entry.top_recent.retract_key(write.key, live_count_after);
            entry.top_ranked.retract_key(write.key, live_count_after);
            entry.max_by.retract_key(write.key, live_count_after);
        }

        // 5. Insert new live version via homomorphic lift + join.
        if !write.is_delete {
            let d_recent = TopKCrystal::<10, 8>::by_recency().lift(write);
            entry.top_recent.join_assign(&d_recent);
            entry.top_recent.check_underflow(live_count_after);

            if write.rank_metric.is_some() {
                let d_ranked = TopKCrystal::<10, 8>::by_metric().lift(write);
                entry.top_ranked.join_assign(&d_ranked);
                entry.top_ranked.check_underflow(live_count_after);

                let d_max = TopKCrystal::<1, 8>::by_metric().lift(write);
                entry.max_by.join_assign(&d_max);
                entry.max_by.check_underflow(live_count_after);
            }
        }

        // 6. Fallback recompute from base data ONLY when a buffer actually underflowed.
        if entry.top_recent.needs_recompute()
            || entry.top_ranked.needs_recompute()
            || entry.max_by.needs_recompute()
        {
            let base = base_scan();
            Self::recompute_retractable(entry, &base);
            entry.recompute_count += 1;
        }
    }

    /// Recomputes `top_recent`, `top_ranked`, and `max_by` from a slice of live
    /// base entries (used both for underflow fallback and crash recovery).
    fn recompute_retractable(crystals: &mut PrefixCrystals, base: &[BaseEntry]) {
        let mut recent = TopKSummary::<10, 8>::bottom();
        let mut ranked = TopKSummary::<10, 8>::bottom();
        let mut max_by = TopKSummary::<1, 8>::bottom();

        for e in base {
            if e.is_delete {
                continue;
            }
            recent.insert_item(TopKItem {
                score: e.stamp.as_u64(),
                stamp: e.stamp,
                locator: e.locator,
                key: e.key.clone(),
            });
            if let Some(m) = e.rank_metric {
                let item = TopKItem {
                    score: m,
                    stamp: e.stamp,
                    locator: e.locator,
                    key: e.key.clone(),
                };
                ranked.insert_item(item.clone());
                max_by.insert_item(item);
            }
        }

        recent.clear_underflow();
        ranked.clear_underflow();
        max_by.clear_underflow();
        crystals.top_recent = recent;
        crystals.top_ranked = ranked;
        crystals.max_by = max_by;
    }

    /// Rebuilds all crystals for `prefix` from scratch from a snapshot of base
    /// entries (e.g. after crash recovery or for snapshot-at-`HlcStamp` queries).
    pub fn rebuild_from_base(prefix: &[u8], base: &[BaseEntry], snapshot: Option<HlcStamp>) -> PrefixCrystals {
        let mut c = PrefixCrystals::new();
        let mut live_entries = Vec::new();
        for e in base {
            if let Some(snap) = snapshot
                && e.stamp > snap
            {
                continue;
            }
            if !e.is_delete {
                c.count.inserts += 1;
                c.seen_set.insert_key(&e.key);
                live_entries.push(e.clone());
            }
            if let Some(ref field) = e.field {
                let w = CrystalWrite {
                    key: &e.key,
                    prefix,
                    value: &[],
                    stamp: e.stamp,
                    locator: e.locator,
                    is_delete: e.is_delete,
                    rank_metric: e.rank_metric,
                    field: Some(field.as_slice()),
                };
                c.latest_per_field
                    .join_assign(&LatestPerFieldCrystal.lift(&w));
            }
        }
        Self::recompute_retractable(&mut c, &live_entries);
        c
    }
}

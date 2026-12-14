//! Per-prefix / per-agent `CrystalRegistry` coordinating zero-allocation O(1)
//! incremental crystal maintenance, delete/overwrite retraction with inline
//! overflow buffers, fallback recompute from base data on underflow, snapshot
//! queries, and rebuild-from-base equivalence.

use std::collections::HashMap;

use crate::algebra::{BloomSummary, HlcStamp, JoinSemilattice, ValueLocator};
use crate::crystal::views::{
    CountSummary, CrystalWrite, InlineKey, LatestPerFieldSummary, TopKItem, TopKSummary,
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
/// Uses `K = 10` with inline capacity `CAP = 18` (`OVF = 8`) for `TopK`
/// (recency & metric), and `CAP = 9` (`OVF = 8`) for `MaxBy`.
#[derive(Clone, Debug)]
pub struct PrefixCrystals {
    pub top_recent: TopKSummary<10, 18>,
    pub top_ranked: TopKSummary<10, 18>,
    pub max_by: TopKSummary<1, 9>,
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

    /// Approximate total memory footprint (inline + BTreeMap nodes) in bytes.
    pub fn memory_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        // Each BTreeMap entry holds InlineKey (32B) + FieldVersion (24B) + node overhead (~24B).
        let fields_heap = self.latest_per_field.fields.len() * 80;
        base + fields_heap
    }
}

/// Registry maintaining incremental `PrefixCrystals` keyed by prefix/agent ID.
#[derive(Clone, Debug, Default)]
pub struct CrystalRegistry {
    prefixes: HashMap<InlineKey, PrefixCrystals>,
}

impl CrystalRegistry {
    pub fn new() -> Self {
        Self {
            prefixes: HashMap::new(),
        }
    }

    pub fn with_capacity(num_prefixes: usize) -> Self {
        Self {
            prefixes: HashMap::with_capacity(num_prefixes),
        }
    }

    /// Returns the crystals for `prefix` in `O(1)` (zero allocations).
    #[inline]
    pub fn get(&self, prefix: &[u8]) -> Option<&PrefixCrystals> {
        let pk = InlineKey::from_slice(prefix);
        self.prefixes.get(&pk)
    }

    /// Applies a single write to `prefix`'s crystals in `O(1)` with **zero heap
    /// allocations** on the steady-state write path, invoking `base_scan` ONLY if
    /// a delete/overwrite causes a TopK/MaxBy overflow buffer to underflow.
    #[inline]
    pub fn apply_write<F>(
        &mut self,
        write: &CrystalWrite<'_>,
        existed_live_before: bool,
        live_count_after: usize,
        base_scan: F,
    ) where
        F: FnOnce() -> Vec<BaseEntry>,
    {
        let pk = InlineKey::from_slice(write.prefix);
        let entry = self.prefixes.entry(pk).or_default();

        // 1. Count crystal.
        match (existed_live_before, write.is_delete) {
            (false, false) => entry.count.inserts += 1,
            (true, true) => entry.count.deletes += 1,
            (true, false) | (false, true) => {}
        }

        // 2. LatestPerField crystal (zero-alloc in-place update for existing fields).
        if let Some(field) = write.field {
            entry
                .latest_per_field
                .apply_in_place(field, write.stamp, write.locator, write.is_delete);
        }

        // 3. SeenSet crystal (in-place Bloom bit set, zero allocations).
        if !write.is_delete {
            entry.seen_set.insert_key(write.key);
        }

        let ikey = InlineKey::from_slice(write.key);

        // 4. Retract old version of `write.key` on overwrite or delete.
        if existed_live_before {
            entry.top_recent.retract_key(ikey, live_count_after);
            entry.top_ranked.retract_key(ikey, live_count_after);
            entry.max_by.retract_key(ikey, live_count_after);
        }

        // 5. Insert new live version directly in-place (zero allocations,
        //    mathematically identical to `lift()` + `join_assign()`).
        if !write.is_delete {
            entry.top_recent.insert_item(TopKItem {
                score: write.stamp.as_u64(),
                stamp: write.stamp,
                locator: write.locator,
                key: ikey,
            });
            entry.top_recent.check_underflow(live_count_after);

            if let Some(m) = write.rank_metric {
                let item = TopKItem {
                    score: m,
                    stamp: write.stamp,
                    locator: write.locator,
                    key: ikey,
                };
                entry.top_ranked.insert_item(item);
                entry.top_ranked.check_underflow(live_count_after);

                entry.max_by.insert_item(item);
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

    /// Recomputes `top_recent`, `top_ranked`, and `max_by` from live base entries.
    fn recompute_retractable(crystals: &mut PrefixCrystals, base: &[BaseEntry]) {
        let mut recent = TopKSummary::<10, 18>::bottom();
        let mut ranked = TopKSummary::<10, 18>::bottom();
        let mut max_by = TopKSummary::<1, 9>::bottom();

        for e in base {
            if e.is_delete {
                continue;
            }
            let ikey = InlineKey::from_slice(&e.key);
            recent.insert_item(TopKItem {
                score: e.stamp.as_u64(),
                stamp: e.stamp,
                locator: e.locator,
                key: ikey,
            });
            if let Some(m) = e.rank_metric {
                let item = TopKItem {
                    score: m,
                    stamp: e.stamp,
                    locator: e.locator,
                    key: ikey,
                };
                ranked.insert_item(item);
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

    /// Rebuilds all crystals for `prefix` from scratch from base entries
    /// (used for snapshot-at-`HlcStamp` queries and rebuild-from-base verification).
    pub fn rebuild_from_base(
        _prefix: &[u8],
        base: &[BaseEntry],
        snapshot: Option<HlcStamp>,
    ) -> PrefixCrystals {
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
                c.latest_per_field
                    .apply_in_place(field, e.stamp, e.locator, e.is_delete);
            }
        }
        Self::recompute_retractable(&mut c, &live_entries);
        c
    }
}

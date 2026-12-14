//! Per-prefix / per-agent `CrystalRegistry` with a hot/cold lazy bundle layout:
//! - Write-hot header (`count`, `registered_mask`, `recompute_count`, and view
//!   pointers) fits in 1–2 cache lines (64–80 bytes).
//! - Cold view payloads (`TopKSummary`, `MaxBy`, `LatestPerField`, `SeenSet`)
//!   are lazily allocated ONLY for views explicitly registered for that prefix.

use std::collections::HashMap;

use crate::algebra::{BloomSummary, HlcStamp, JoinSemilattice, ValueLocator};
use crate::crystal::views::{
    CountSummary, CrystalWrite, InlineKey, LatestPerFieldSummary, TopKItem, TopKSummary,
};

/// Bitflags selecting which crystal views are registered for a prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrystalMask(pub u8);

impl CrystalMask {
    pub const COUNT: Self = Self(1 << 0);
    pub const TOP_RECENT: Self = Self(1 << 1);
    pub const TOP_RANKED: Self = Self(1 << 2);
    pub const MAX_BY: Self = Self(1 << 3);
    pub const LATEST_FIELD: Self = Self(1 << 4);
    pub const SEEN_SET: Self = Self(1 << 5);
    pub const ALL: Self = Self(0b0011_1111);
    pub const AGENT_DEFAULT: Self = Self((1 << 0) | (1 << 1) | (1 << 2));

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Base key-value record used for fallback recompute and recovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseEntry {
    pub key: Vec<u8>,
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
    pub is_delete: bool,
    pub rank_metric: Option<u64>,
    pub field: Option<Vec<u8>>,
    /// Exact `(s0.to_bits(), t0.to_bits())` decay metadata for A3 `DecayTopK` reopen fidelity.
    pub decay_meta: Option<(u64, u64)>,
}

/// Hot/cold crystal bundle for a single agent / key prefix.
///
/// Write-hot metadata (`count`, `mask`, `recompute_count`, and view handles)
/// resides in the first 1–2 cache lines; each view is lazily allocated only
/// when enabled in `mask`.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct PrefixCrystals {
    // --- Hot cache line (bytes 0..64) ---
    pub count: CountSummary,
    pub recompute_count: u64,
    pub mask: CrystalMask,
    // Lazily allocated cold views (8B each when Option<Box<T>>):
    pub top_recent: Option<Box<TopKSummary<10, 18>>>,
    pub top_ranked: Option<Box<TopKSummary<10, 18>>>,
    pub max_by: Option<Box<TopKSummary<1, 9>>>,
    pub latest_per_field: Option<Box<LatestPerFieldSummary>>,
    pub seen_set: Option<Box<BloomSummary<8>>>,
}

impl Default for PrefixCrystals {
    fn default() -> Self {
        Self::with_mask(CrystalMask::ALL)
    }
}

impl PrefixCrystals {
    pub fn new() -> Self {
        Self::with_mask(CrystalMask::ALL)
    }

    /// Creates a `PrefixCrystals` bundle allocating ONLY the views in `mask`.
    pub fn with_mask(mask: CrystalMask) -> Self {
        Self {
            count: CountSummary::bottom(),
            recompute_count: 0,
            mask,
            top_recent: mask
                .contains(CrystalMask::TOP_RECENT)
                .then(|| Box::new(TopKSummary::bottom())),
            top_ranked: mask
                .contains(CrystalMask::TOP_RANKED)
                .then(|| Box::new(TopKSummary::bottom())),
            max_by: mask
                .contains(CrystalMask::MAX_BY)
                .then(|| Box::new(TopKSummary::bottom())),
            latest_per_field: mask
                .contains(CrystalMask::LATEST_FIELD)
                .then(|| Box::new(LatestPerFieldSummary::bottom())),
            seen_set: mask
                .contains(CrystalMask::SEEN_SET)
                .then(|| Box::new(BloomSummary::bottom())),
        }
    }

    /// Total memory footprint (hot header + allocated cold views) in bytes.
    pub fn memory_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        if self.top_recent.is_some() {
            total += std::mem::size_of::<TopKSummary<10, 18>>();
        }
        if self.top_ranked.is_some() {
            total += std::mem::size_of::<TopKSummary<10, 18>>();
        }
        if self.max_by.is_some() {
            total += std::mem::size_of::<TopKSummary<1, 9>>();
        }
        if let Some(ref f) = self.latest_per_field {
            total += std::mem::size_of::<LatestPerFieldSummary>() + f.fields.len() * 80;
        }
        if self.seen_set.is_some() {
            total += std::mem::size_of::<BloomSummary<8>>();
        }
        total
    }
}

/// Registry maintaining incremental `PrefixCrystals` keyed by prefix/agent ID.
#[derive(Clone, Debug, Default)]
pub struct CrystalRegistry {
    prefixes: HashMap<InlineKey, PrefixCrystals>,
    default_mask: CrystalMask,
}

impl Default for CrystalMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl CrystalRegistry {
    pub fn new() -> Self {
        Self {
            prefixes: HashMap::new(),
            default_mask: CrystalMask::ALL,
        }
    }

    pub fn with_capacity(num_prefixes: usize) -> Self {
        Self::with_capacity_and_mask(num_prefixes, CrystalMask::ALL)
    }

    pub fn with_capacity_and_mask(num_prefixes: usize, default_mask: CrystalMask) -> Self {
        Self {
            prefixes: HashMap::with_capacity(num_prefixes),
            default_mask,
        }
    }

    /// Explicitly registers a prefix with a specific `CrystalMask`.
    pub fn register_prefix(&mut self, prefix: &[u8], mask: CrystalMask) {
        let pk = InlineKey::from_slice(prefix);
        self.prefixes
            .entry(pk)
            .or_insert_with(|| PrefixCrystals::with_mask(mask));
    }

    /// Returns the crystals for `prefix` in `O(1)` (zero allocations).
    #[inline]
    pub fn get(&self, prefix: &[u8]) -> Option<&PrefixCrystals> {
        let pk = InlineKey::from_slice(prefix);
        self.prefixes.get(&pk)
    }

    /// Applies a single write to `prefix`'s registered crystals in `O(1)` with
    /// zero heap allocations on the steady-state path.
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
        let default_mask = self.default_mask;
        let entry = self
            .prefixes
            .entry(pk)
            .or_insert_with(|| PrefixCrystals::with_mask(default_mask));

        // 1. Hot Count crystal (always in cache line 0).
        if entry.mask.contains(CrystalMask::COUNT) {
            match (existed_live_before, write.is_delete) {
                (false, false) => entry.count.inserts += 1,
                (true, true) => entry.count.deletes += 1,
                (true, false) | (false, true) => {}
            }
        }

        // 2. LatestPerField crystal (only if registered).
        if let (Some(field), Some(lpf)) = (write.field, entry.latest_per_field.as_deref_mut()) {
            lpf.apply_in_place(field, write.stamp, write.locator, write.is_delete);
        }

        // 3. SeenSet crystal (only if registered).
        if !write.is_delete
            && let Some(seen) = entry.seen_set.as_deref_mut()
        {
            seen.insert_key(write.key);
        }

        let has_topk = entry.top_recent.is_some()
            || entry.top_ranked.is_some()
            || entry.max_by.is_some();
        if !has_topk {
            return;
        }

        let ikey = InlineKey::from_slice(write.key);

        // 4. Retract old version on overwrite/delete.
        if existed_live_before {
            if let Some(tr) = entry.top_recent.as_deref_mut() {
                tr.retract_key(ikey, live_count_after);
            }
            if let Some(tk) = entry.top_ranked.as_deref_mut() {
                tk.retract_key(ikey, live_count_after);
            }
            if let Some(mb) = entry.max_by.as_deref_mut() {
                mb.retract_key(ikey, live_count_after);
            }
        }

        // 5. Insert new live version in-place.
        if !write.is_delete {
            if let Some(tr) = entry.top_recent.as_deref_mut() {
                tr.insert_item(TopKItem {
                    score: write.stamp.as_u64(),
                    stamp: write.stamp,
                    locator: write.locator,
                    key: ikey,
                });
                tr.check_underflow(live_count_after);
            }

            if let Some(m) = write.rank_metric {
                let item = TopKItem {
                    score: m,
                    stamp: write.stamp,
                    locator: write.locator,
                    key: ikey,
                };
                if let Some(tk) = entry.top_ranked.as_deref_mut() {
                    tk.insert_item(item);
                    tk.check_underflow(live_count_after);
                }
                if let Some(mb) = entry.max_by.as_deref_mut() {
                    mb.insert_item(item);
                    mb.check_underflow(live_count_after);
                }
            }
        }

        // 6. Fallback recompute from base data ONLY when a registered buffer underflowed.
        let underflowed = entry
            .top_recent
            .as_deref()
            .is_some_and(TopKSummary::needs_recompute)
            || entry
                .top_ranked
                .as_deref()
                .is_some_and(TopKSummary::needs_recompute)
            || entry
                .max_by
                .as_deref()
                .is_some_and(TopKSummary::needs_recompute);
        if underflowed {
            let base = base_scan();
            Self::recompute_retractable(entry, &base);
            entry.recompute_count += 1;
        }
    }

    fn recompute_retractable(crystals: &mut PrefixCrystals, base: &[BaseEntry]) {
        if let Some(tr) = crystals.top_recent.as_deref_mut() {
            *tr = TopKSummary::bottom();
        }
        if let Some(tk) = crystals.top_ranked.as_deref_mut() {
            *tk = TopKSummary::bottom();
        }
        if let Some(mb) = crystals.max_by.as_deref_mut() {
            *mb = TopKSummary::bottom();
        }

        for e in base {
            if e.is_delete {
                continue;
            }
            let ikey = InlineKey::from_slice(&e.key);
            if let Some(tr) = crystals.top_recent.as_deref_mut() {
                tr.insert_item(TopKItem {
                    score: e.stamp.as_u64(),
                    stamp: e.stamp,
                    locator: e.locator,
                    key: ikey,
                });
            }
            if let Some(m) = e.rank_metric {
                let item = TopKItem {
                    score: m,
                    stamp: e.stamp,
                    locator: e.locator,
                    key: ikey,
                };
                if let Some(tk) = crystals.top_ranked.as_deref_mut() {
                    tk.insert_item(item);
                }
                if let Some(mb) = crystals.max_by.as_deref_mut() {
                    mb.insert_item(item);
                }
            }
        }

        if let Some(tr) = crystals.top_recent.as_deref_mut() {
            tr.clear_underflow();
        }
        if let Some(tk) = crystals.top_ranked.as_deref_mut() {
            tk.clear_underflow();
        }
        if let Some(mb) = crystals.max_by.as_deref_mut() {
            mb.clear_underflow();
        }
    }

    /// Rebuilds all registered crystals for `prefix` from base entries.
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
                if let Some(seen) = c.seen_set.as_deref_mut() {
                    seen.insert_key(&e.key);
                }
                live_entries.push(e.clone());
            }
            if let (Some(field), Some(lpf)) = (&e.field, c.latest_per_field.as_deref_mut()) {
                lpf.apply_in_place(field, e.stamp, e.locator, e.is_delete);
            }
        }
        Self::recompute_retractable(&mut c, &live_entries);
        c
    }
}

//! Per-prefix / per-agent `CrystalRegistry` with a hot/cold lazy bundle layout:
//! - Write-hot header (`count`, `registered_mask`, `recompute_count`, and view
//!   pointers) fits in 1–2 cache lines (64–80 bytes).
//! - Cold view payloads (`TopKSummary`, `MaxBy`, `LatestPerField`, `SeenSet`)
//!   are lazily allocated ONLY for views explicitly registered for that prefix.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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
    const TOP_LISTS: Self = Self((1 << 1) | (1 << 2) | (1 << 3));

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

// Every write reads up to here, and it is on one cache line.
const _: () = assert!(std::mem::offset_of!(PrefixCrystals, mask) + size_of::<CrystalMask>() <= 64);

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

    fn clear_top_lists(&mut self) {
        if let Some(tr) = self.top_recent.as_deref_mut() {
            *tr = TopKSummary::bottom();
        }
        if let Some(tk) = self.top_ranked.as_deref_mut() {
            *tk = TopKSummary::bottom();
        }
        if let Some(mb) = self.max_by.as_deref_mut() {
            *mb = TopKSummary::bottom();
        }
    }

    fn add_to_top_lists(&mut self, e: &BaseEntry) {
        if e.is_delete {
            return;
        }
        let item = |score| TopKItem {
            score,
            stamp: e.stamp,
            locator: e.locator,
            key: InlineKey::from_slice(&e.key),
        };
        if let Some(tr) = self.top_recent.as_deref_mut() {
            tr.insert_item(item(e.stamp.as_u64()));
        }
        if let Some(m) = e.rank_metric {
            if let Some(tk) = self.top_ranked.as_deref_mut() {
                tk.insert_item(item(m));
            }
            if let Some(mb) = self.max_by.as_deref_mut() {
                mb.insert_item(item(m));
            }
        }
    }

    /// Whether a registered list ran short and has to be rebuilt from base data.
    #[inline]
    fn needs_recompute(&self) -> bool {
        self.top_recent.as_deref().is_some_and(TopKSummary::needs_recompute)
            || self.top_ranked.as_deref().is_some_and(TopKSummary::needs_recompute)
            || self.max_by.as_deref().is_some_and(TopKSummary::needs_recompute)
    }

    /// Whether the recent list holds fewer entries than it should. Version 0.1.0 emptied the
    /// lists of an agent when enough of its memories tied, and checkpoints kept them so.
    fn lost_recent_entries(&self) -> bool {
        self.mask.contains(CrystalMask::COUNT)
            && self.top_recent.as_deref().is_some_and(|t| (t.len() as u64) < self.count.live().min(10))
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

/// `KibanOmega` files every ordered key under this prefix, whatever the key itself looks like,
/// so the entries of a top list for it could never be found again by their keys. Nobody reads
/// such a list either, so there is none.
const ORDERED_KEYS_PREFIX: &[u8] = b"kv:";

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

    #[cfg(test)]
    pub(crate) fn lose_top_lists(&mut self, prefix: &[u8]) {
        self.prefixes.get_mut(&InlineKey::from_slice(prefix)).unwrap().clear_top_lists();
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
    ///
    /// `live_count_after` counts what is live under the prefix, not more: a higher count
    /// makes lists look incomplete that are not, and each such list costs a `base_scan`.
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
        let entry = self.update(write, existed_live_before, Some(live_count_after));
        if entry.needs_recompute() {
            Self::recompute_retractable(entry, &base_scan());
            entry.recompute_count += 1;
        }
    }

    /// [`Self::apply_write`] with the registry's own count of what is live under the prefix.
    #[inline]
    pub(crate) fn apply_counted<F>(
        &mut self,
        write: &CrystalWrite<'_>,
        existed_live_before: bool,
        base_scan: F,
    ) where
        F: FnOnce() -> Vec<BaseEntry>,
    {
        let entry = self.update(write, existed_live_before, None);
        if entry.needs_recompute() {
            Self::recompute_retractable(entry, &base_scan());
            entry.recompute_count += 1;
        }
    }

    /// [`Self::apply_counted`] for replay: lists that ran short stay that way until
    /// [`Self::finish_replay`], so that a prefix is scanned once and not once per record.
    #[inline]
    pub(crate) fn replay_write(&mut self, write: &CrystalWrite<'_>, existed_live_before: bool) {
        self.update(write, existed_live_before, None);
    }

    /// Rebuilds every list that ran short during replay, in one pass over `base`.
    /// `prefix_lens` are the lengths of the prefixes in the replayed records.
    pub(crate) fn finish_replay<'a>(
        &mut self,
        mut prefix_lens: BTreeSet<usize>,
        base: impl FnOnce() -> Box<dyn Iterator<Item = Cow<'a, BaseEntry>> + 'a>,
    ) {
        let short: HashSet<InlineKey> = self
            .prefixes
            .iter()
            .filter(|(_, c)| c.needs_recompute() || c.lost_recent_entries())
            .map(|(p, _)| *p)
            .collect();
        if short.is_empty() {
            return;
        }
        for p in &short {
            let c = self.prefixes.get_mut(p).expect("it was just listed");
            c.clear_top_lists();
            c.recompute_count += 1;
            // 255 marks a digest of a longer prefix. Those only come from replayed records.
            let (len, _) = p.raw_parts();
            if len != 255 {
                prefix_lens.insert(usize::from(len));
            }
        }
        for e in base() {
            for &len in &prefix_lens {
                let Some(prefix) = e.key.get(..len) else { break };
                let prefix = InlineKey::from_slice(prefix);
                if short.contains(&prefix) {
                    self.prefixes.get_mut(&prefix).expect("it was just listed").add_to_top_lists(&e);
                }
            }
        }
    }

    /// Updates the views in place. The result may need a recompute.
    #[inline]
    fn update(
        &mut self,
        write: &CrystalWrite<'_>,
        existed_live_before: bool,
        live_count_after: Option<usize>,
    ) -> &mut PrefixCrystals {
        let pk = InlineKey::from_slice(write.prefix);
        let default_mask = self.default_mask;
        let entry = self.prefixes.entry(pk).or_insert_with(|| {
            let mut mask = default_mask;
            if write.prefix == ORDERED_KEYS_PREFIX {
                mask.0 &= !CrystalMask::TOP_LISTS.0;
            }
            PrefixCrystals::with_mask(mask)
        });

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
            return entry;
        }

        let ikey = InlineKey::from_slice(write.key);

        // 4. Retract old version on overwrite/delete.
        if existed_live_before {
            let live_after = live_count_after.unwrap_or_else(|| {
                if entry.mask.contains(CrystalMask::COUNT) {
                    entry.count.live() as usize
                } else {
                    usize::MAX
                }
            });
            // Without the version that step 5 inserts.
            let others = live_after.saturating_sub(usize::from(!write.is_delete));
            if let Some(tr) = entry.top_recent.as_deref_mut() {
                tr.retract_key(ikey, others);
            }
            if let Some(tk) = entry.top_ranked.as_deref_mut() {
                tk.retract_key(ikey, others);
            }
            if let Some(mb) = entry.max_by.as_deref_mut() {
                mb.retract_key(ikey, others);
            }
        }

        // 5. Insert new live version in-place. That cannot make an exact list inexact: what
        //    it pushes out, or keeps out, ranks below everything in a full buffer. So only
        //    step 4 checks for underflow. Checking here as well took ties for underflows, and
        //    a batch with one timestamp and importance paid for a scan with every record.
        if !write.is_delete {
            if let Some(tr) = entry.top_recent.as_deref_mut() {
                tr.insert_item(TopKItem {
                    score: write.stamp.as_u64(),
                    stamp: write.stamp,
                    locator: write.locator,
                    key: ikey,
                });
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
                }
                if let Some(mb) = entry.max_by.as_deref_mut() {
                    mb.insert_item(item);
                }
            }
        }

        entry
    }

    fn recompute_retractable(crystals: &mut PrefixCrystals, base: &[BaseEntry]) {
        crystals.clear_top_lists();
        for e in base {
            crystals.add_to_top_lists(e);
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

    /// Serializes this `CrystalRegistry` into `out` for checkpoint persistence.
    pub(crate) fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        fn write_inline_key(out: &mut Vec<u8>, k: &InlineKey) {
            let (len, bytes) = k.raw_parts();
            out.push(len);
            out.extend_from_slice(bytes);
        }
        fn write_topk<const K: usize, const CAP: usize>(out: &mut Vec<u8>, s: &TopKSummary<K, CAP>) {
            let (items, len, watermark, underflow) = s.raw_parts();
            out.push(len);
            out.extend_from_slice(&watermark.to_le_bytes());
            out.push(u8::from(underflow));
            let n = (len as usize).min(CAP);
            for item in &items[..n] {
                out.extend_from_slice(&item.score.to_le_bytes());
                out.extend_from_slice(&item.stamp.as_u64().to_le_bytes());
                out.extend_from_slice(&item.locator.0.to_le_bytes());
                write_inline_key(out, &item.key);
            }
        }

        out.push(self.default_mask.0);
        out.extend_from_slice(&(self.prefixes.len() as u32).to_le_bytes());
        for (pk, pc) in &self.prefixes {
            write_inline_key(out, pk);
            out.extend_from_slice(&pc.count.inserts.to_le_bytes());
            out.extend_from_slice(&pc.count.deletes.to_le_bytes());
            out.extend_from_slice(&pc.recompute_count.to_le_bytes());
            out.push(pc.mask.0);
            let mut present = 0u8;
            if pc.top_recent.is_some() {
                present |= 1 << 0;
            }
            if pc.top_ranked.is_some() {
                present |= 1 << 1;
            }
            if pc.max_by.is_some() {
                present |= 1 << 2;
            }
            if pc.latest_per_field.is_some() {
                present |= 1 << 3;
            }
            if pc.seen_set.is_some() {
                present |= 1 << 4;
            }
            out.push(present);
            if let Some(ref tr) = pc.top_recent {
                write_topk(out, tr);
            }
            if let Some(ref tk) = pc.top_ranked {
                write_topk(out, tk);
            }
            if let Some(ref mb) = pc.max_by {
                write_topk(out, mb);
            }
            if let Some(ref lpf) = pc.latest_per_field {
                out.extend_from_slice(&(lpf.fields.len() as u32).to_le_bytes());
                for (fk, fv) in &lpf.fields {
                    write_inline_key(out, fk);
                    out.extend_from_slice(&fv.stamp.as_u64().to_le_bytes());
                    out.extend_from_slice(&fv.locator.0.to_le_bytes());
                    out.push(u8::from(fv.is_delete));
                }
            }
            if let Some(ref seen) = pc.seen_set {
                for &w in &seen.bits {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
    }

    /// Reconstructs a `CrystalRegistry` written by [`Self::encode_snapshot_into`].
    pub(crate) fn decode_snapshot(buf: &[u8]) -> Option<(Self, usize)> {
        fn read_u8(buf: &[u8], c: &mut usize) -> Option<u8> {
            let v = *buf.get(*c)?;
            *c += 1;
            Some(v)
        }
        fn read_u32(buf: &[u8], c: &mut usize) -> Option<u32> {
            let s = buf.get(*c..*c + 4)?;
            *c += 4;
            Some(u32::from_le_bytes(s.try_into().ok()?))
        }
        fn read_u64(buf: &[u8], c: &mut usize) -> Option<u64> {
            let s = buf.get(*c..*c + 8)?;
            *c += 8;
            Some(u64::from_le_bytes(s.try_into().ok()?))
        }
        fn read_inline_key(buf: &[u8], c: &mut usize) -> Option<InlineKey> {
            let len = read_u8(buf, c)?;
            if len > 31 && len != 255 {
                return None;
            }
            let bytes: [u8; 31] = buf.get(*c..*c + 31)?.try_into().ok()?;
            *c += 31;
            Some(InlineKey::from_raw_parts(len, bytes))
        }
        fn read_topk<const K: usize, const CAP: usize>(
            buf: &[u8],
            c: &mut usize,
        ) -> Option<TopKSummary<K, CAP>> {
            let len = read_u8(buf, c)?;
            if (len as usize) > CAP {
                return None;
            }
            let watermark = read_u64(buf, c)?;
            let underflow = match read_u8(buf, c)? {
                0 => false,
                1 => true,
                _ => return None,
            };
            let mut items = [TopKItem::EMPTY; CAP];
            for item in &mut items[..len as usize] {
                let score = read_u64(buf, c)?;
                let stamp = HlcStamp::from_u64(read_u64(buf, c)?);
                let locator = ValueLocator(read_u64(buf, c)?);
                let key = read_inline_key(buf, c)?;
                *item = TopKItem {
                    score,
                    stamp,
                    locator,
                    key,
                };
            }
            Some(TopKSummary::from_raw_parts(items, len, watermark, underflow))
        }

        let mut c = 0usize;
        let default_mask = CrystalMask(read_u8(buf, &mut c)?);
        let count = read_u32(buf, &mut c)? as usize;
        let mut prefixes = HashMap::with_capacity(count);
        for _ in 0..count {
            let pk = read_inline_key(buf, &mut c)?;
            let inserts = read_u64(buf, &mut c)?;
            let deletes = read_u64(buf, &mut c)?;
            let recompute_count = read_u64(buf, &mut c)?;
            let mut mask = CrystalMask(read_u8(buf, &mut c)?);
            let present = read_u8(buf, &mut c)?;
            let mut top_recent = if (present & (1 << 0)) != 0 {
                Some(Box::new(read_topk(buf, &mut c)?))
            } else {
                None
            };
            let mut top_ranked = if (present & (1 << 1)) != 0 {
                Some(Box::new(read_topk(buf, &mut c)?))
            } else {
                None
            };
            let mut max_by = if (present & (1 << 2)) != 0 {
                Some(Box::new(read_topk(buf, &mut c)?))
            } else {
                None
            };
            let latest_per_field = if (present & (1 << 3)) != 0 {
                let flen = read_u32(buf, &mut c)? as usize;
                let mut fields = BTreeMap::new();
                for _ in 0..flen {
                    let fk = read_inline_key(buf, &mut c)?;
                    let stamp = HlcStamp::from_u64(read_u64(buf, &mut c)?);
                    let locator = ValueLocator(read_u64(buf, &mut c)?);
                    let is_delete = match read_u8(buf, &mut c)? {
                        0 => false,
                        1 => true,
                        _ => return None,
                    };
                    fields.insert(
                        fk,
                        crate::crystal::views::FieldVersion {
                            stamp,
                            locator,
                            is_delete,
                        },
                    );
                }
                Some(Box::new(LatestPerFieldSummary { fields }))
            } else {
                None
            };
            let seen_set = if (present & (1 << 4)) != 0 {
                let mut bits = [0u64; 8];
                for w in &mut bits {
                    *w = read_u64(buf, &mut c)?;
                }
                Some(Box::new(BloomSummary { bits }))
            } else {
                None
            };
            // Checkpoints written by 0.1.0 have these.
            if pk == InlineKey::from_slice(ORDERED_KEYS_PREFIX) {
                mask.0 &= !CrystalMask::TOP_LISTS.0;
                (top_recent, top_ranked, max_by) = (None, None, None);
            }
            prefixes.insert(
                pk,
                PrefixCrystals {
                    count: CountSummary { inserts, deletes },
                    recompute_count,
                    mask,
                    top_recent,
                    top_ranked,
                    max_by,
                    latest_per_field,
                    seen_set,
                },
            );
        }
        Some((
            Self {
                prefixes,
                default_mask,
            },
            c,
        ))
    }
}

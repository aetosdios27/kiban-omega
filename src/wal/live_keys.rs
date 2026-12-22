//! Hash-indexed dense slab for per-lane `WiredState::live_keys`.
//!
//! Design:
//! - Entries live once in an append-only chunked slab (`Vec<Vec<BaseEntry>>`,
//!   1024 entries/chunk): zero reallocation copies on growth, stable `u32`
//!   slots, and only one heap copy of each key (inside `BaseEntry::key`).
//! - Keys are indexed by an extendible-hashing directory of small power-of-two
//!   open-addressing shards (`Bucket { tag: u32, slot1: u32 }`, 8 bytes/slot).
//!   When a shard reaches `SPLIT_CAP` it splits along the next hash bit, moving
//!   only ~24 KB of `Bucket` headers in L1/L2 cache instead of rehashing a
//!   multi-million-entry table. Degenerate hash collisions fall back to doubling
//!   the shard's bucket array so forced collisions remain correct.
//! - Lookups always verify the full key bytes (`entry.key == key`). Equal hashes
//!   are never treated as equal keys.

use std::fmt;
use std::ops::Index;

use crate::crystal::BaseEntry;
use crate::filter::monkey::hash_key_64;

const CHUNK_SHIFT: usize = 10;
const CHUNK_SIZE: usize = 1 << CHUNK_SHIFT; // 1024 entries (~104 KB per chunk)
const CHUNK_MASK: usize = CHUNK_SIZE - 1;

const INITIAL_SHARD_CAP: usize = 16;
const SPLIT_CAP: usize = 4096; // 4096 * 8B = 32 KB per shard
const MAX_LOCAL_DEPTH: u8 = 16; // up to 65,536 shards

#[inline(always)]
fn key_hash(key: &[u8]) -> u64 {
    hash_key_64(key).max(1)
}

#[inline(always)]
fn bucket_tag(hash: u64) -> u32 {
    (hash >> 32) as u32
}

#[inline(always)]
fn shard_grow_at(cap: usize) -> usize {
    // 87.5% max load factor keeps avg probe length low while bounding bucket memory.
    cap - (cap >> 3)
}

#[inline(always)]
fn cap_for_entries(count: usize) -> usize {
    // Choose a power-of-two capacity with headroom under the 87.5% load threshold.
    let needed = (count.saturating_mul(8) / 7).saturating_add(16);
    needed.next_power_of_two().max(INITIAL_SHARD_CAP)
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Bucket {
    /// Upper 32 bits of the 64-bit key hash (holds split bits + fingerprint).
    tag: u32,
    /// `slot + 1` in `ChunkedSlab`; `0` means empty.
    slot1: u32,
}

#[derive(Clone)]
struct BucketShard {
    buckets: Vec<Bucket>,
    len: usize,
    local_depth: u8,
    grow_at: usize,
}

impl BucketShard {
    fn new(cap: usize, local_depth: u8) -> Self {
        let cap = cap.next_power_of_two().max(INITIAL_SHARD_CAP);
        Self {
            buckets: vec![Bucket::default(); cap],
            len: 0,
            local_depth,
            grow_at: shard_grow_at(cap),
        }
    }

    #[inline(always)]
    fn insert_unique_bucket(&mut self, b: Bucket) {
        let mask = self.buckets.len() - 1;
        let mut pos = (b.tag as usize) & mask;
        loop {
            if self.buckets[pos].slot1 == 0 {
                self.buckets[pos] = b;
                self.len += 1;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn double(&mut self) {
        let new_cap = self.buckets.len() * 2;
        let old = std::mem::replace(&mut self.buckets, vec![Bucket::default(); new_cap]);
        self.len = 0;
        self.grow_at = shard_grow_at(new_cap);
        for b in old {
            if b.slot1 != 0 {
                self.insert_unique_bucket(b);
            }
        }
    }

    #[inline(always)]
    fn find_slot_or_empty(&self, slab: &ChunkedSlab, key: &[u8], tag: u32) -> Result<u32, usize> {
        let mask = self.buckets.len() - 1;
        let mut pos = (tag as usize) & mask;
        loop {
            let b = self.buckets[pos];
            if b.slot1 == 0 {
                return Err(pos);
            }
            if b.tag == tag {
                let slot = b.slot1 - 1;
                if slab.get(slot).key.as_slice() == key {
                    return Ok(slot);
                }
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[derive(Clone, Default)]
struct ChunkedSlab {
    chunks: Vec<Vec<BaseEntry>>,
    len: usize,
}

impl ChunkedSlab {
    fn with_capacity(cap: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(cap.div_ceil(CHUNK_SIZE)),
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, entry: BaseEntry) -> u32 {
        let slot = self.len;
        assert!(slot < u32::MAX as usize, "LiveKeyMap slab slot overflow");
        if self.chunks.last().is_none_or(|c| c.len() == CHUNK_SIZE) {
            self.chunks.push(Vec::with_capacity(CHUNK_SIZE));
        }
        self.chunks.last_mut().unwrap().push(entry);
        self.len += 1;
        slot as u32
    }

    #[inline(always)]
    fn get(&self, slot: u32) -> &BaseEntry {
        let idx = slot as usize;
        &self.chunks[idx >> CHUNK_SHIFT][idx & CHUNK_MASK]
    }

    #[inline(always)]
    fn get_mut(&mut self, slot: u32) -> &mut BaseEntry {
        let idx = slot as usize;
        &mut self.chunks[idx >> CHUNK_SHIFT][idx & CHUNK_MASK]
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &BaseEntry> {
        self.chunks.iter().flat_map(|c| c.iter())
    }

    #[inline]
    fn into_iter(self) -> impl Iterator<Item = BaseEntry> {
        self.chunks.into_iter().flat_map(|c| c.into_iter())
    }
}

/// Memory breakdown reported by [`LiveKeyMap::memory_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveKeyMapStats {
    pub len: usize,
    pub shards: usize,
    pub dir_entries: usize,
    pub bucket_slots: usize,
    pub dir_bytes: usize,
    pub shard_header_bytes: usize,
    pub bucket_bytes: usize,
    pub slab_inline_bytes: usize,
    pub key_heap_bytes: usize,
    pub field_heap_bytes: usize,
}

impl LiveKeyMapStats {
    pub fn total_bytes(&self) -> usize {
        self.dir_bytes
            + self.shard_header_bytes
            + self.bucket_bytes
            + self.slab_inline_bytes
            + self.key_heap_bytes
            + self.field_heap_bytes
    }

    pub fn index_overhead_bytes(&self) -> usize {
        self.dir_bytes + self.shard_header_bytes + self.bucket_bytes
    }
}

/// Hash-indexed dense slab replacing `BTreeMap<Vec<u8>, BaseEntry>` on each WAL lane.
///
/// Entries are append-only (deletes mark `BaseEntry::is_delete = true`), matching
/// the engine's tombstone semantics.
#[derive(Clone, Default)]
pub struct LiveKeyMap {
    dir: Vec<u32>,
    dir_bits: u8,
    shards: Vec<BucketShard>,
    slab: ChunkedSlab,
}

impl LiveKeyMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let target_shards = (cap / 2048)
            .next_power_of_two()
            .clamp(1, 1usize << MAX_LOCAL_DEPTH);
        let dir_bits = target_shards.trailing_zeros() as u8;
        let per_shard = cap.div_ceil(target_shards);
        let shard_cap = cap_for_entries(per_shard);
        let mut dir = Vec::with_capacity(target_shards);
        let mut shards = Vec::with_capacity(target_shards);
        for i in 0..target_shards {
            dir.push(i as u32);
            shards.push(BucketShard::new(shard_cap, dir_bits));
        }
        Self {
            dir,
            dir_bits,
            shards,
            slab: ChunkedSlab::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn dir_index(&self, hash: u64) -> usize {
        if self.dir_bits == 0 {
            0
        } else {
            (hash >> (64 - self.dir_bits)) as usize
        }
    }

    fn ensure_initialized(&mut self) {
        if self.dir.is_empty() {
            self.dir.push(0);
            self.dir_bits = 0;
            self.shards.push(BucketShard::new(INITIAL_SHARD_CAP, 0));
        }
    }

    /// Splits a full shard along the next bit of `tag` when possible, or doubles
    /// it in place if all entries share that split bit (e.g. forced hash collisions).
    fn grow_or_split(&mut self, dir_idx: usize) {
        let shard_idx = self.dir[dir_idx] as usize;
        let can_split = self.shards[shard_idx].local_depth < MAX_LOCAL_DEPTH
            && self.shards[shard_idx].buckets.len() >= SPLIT_CAP;
        if !can_split {
            self.shards[shard_idx].double();
            return;
        }

        let old_depth = self.shards[shard_idx].local_depth;
        let new_depth = old_depth + 1;
        let split_bit = 1u32 << (32 - new_depth);
        let mut left_count = 0usize;
        let mut right_count = 0usize;
        for b in &self.shards[shard_idx].buckets {
            if b.slot1 != 0 {
                if (b.tag & split_bit) == 0 {
                    left_count += 1;
                } else {
                    right_count += 1;
                }
            }
        }
        if left_count == 0 || right_count == 0 {
            // Forced collision or degenerate hash prefix: double instead of splitting.
            self.shards[shard_idx].double();
            return;
        }

        // Double the directory if this shard already matched the global depth.
        let mut cur_dir_idx = dir_idx;
        if old_depth == self.dir_bits {
            let mut new_dir = Vec::with_capacity(self.dir.len() * 2);
            for &idx in &self.dir {
                new_dir.push(idx);
                new_dir.push(idx);
            }
            self.dir = new_dir;
            self.dir_bits += 1;
            cur_dir_idx = dir_idx * 2;
        }

        let left_cap = cap_for_entries(left_count);
        let right_cap = cap_for_entries(right_count);
        let mut left = BucketShard::new(left_cap, new_depth);
        let mut right = BucketShard::new(right_cap, new_depth);

        let old_buckets = std::mem::take(&mut self.shards[shard_idx].buckets);
        for b in old_buckets {
            if b.slot1 != 0 {
                if (b.tag & split_bit) == 0 {
                    left.insert_unique_bucket(b);
                } else {
                    right.insert_unique_bucket(b);
                }
            }
        }

        self.shards[shard_idx] = left;
        let right_idx = self.shards.len() as u32;
        self.shards.push(right);

        let step = 1usize << (self.dir_bits - old_depth);
        let half = step >> 1;
        let base = cur_dir_idx & !(step - 1);
        for slot in &mut self.dir[base + half..base + step] {
            *slot = right_idx;
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slab.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slab.len == 0
    }

    #[inline]
    pub fn contains_key(&self, key: &[u8]) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&BaseEntry> {
        if self.dir.is_empty() {
            return None;
        }
        self.get_hashed(key, key_hash(key))
    }

    #[inline]
    pub fn get_hashed(&self, key: &[u8], hash: u64) -> Option<&BaseEntry> {
        if self.dir.is_empty() {
            return None;
        }
        let shard_idx = self.dir[self.dir_index(hash)] as usize;
        let shard = &self.shards[shard_idx];
        let slot = shard
            .find_slot_or_empty(&self.slab, key, bucket_tag(hash))
            .ok()?;
        Some(self.slab.get(slot))
    }

    #[inline]
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut BaseEntry> {
        if self.dir.is_empty() {
            return None;
        }
        self.get_mut_hashed(key, key_hash(key))
    }

    #[inline]
    pub fn get_mut_hashed(&mut self, key: &[u8], hash: u64) -> Option<&mut BaseEntry> {
        if self.dir.is_empty() {
            return None;
        }
        let shard_idx = self.dir[self.dir_index(hash)] as usize;
        let slot = self.shards[shard_idx]
            .find_slot_or_empty(&self.slab, key, bucket_tag(hash))
            .ok()?;
        Some(self.slab.get_mut(slot))
    }

    /// Single-probe upsert using a precomputed 64-bit hash.
    ///
    /// - If `key` exists, calls `on_existing(&mut entry)` and returns `Some(r)`.
    /// - If `key` is absent, calls `on_insert()` once (single key allocation),
    ///   stores the new `BaseEntry` in the slab, indexes it, and returns `None`.
    #[inline]
    pub fn upsert_hashed<R>(
        &mut self,
        key: &[u8],
        hash: u64,
        on_existing: impl FnOnce(&mut BaseEntry) -> R,
        on_insert: impl FnOnce() -> BaseEntry,
    ) -> Option<R> {
        self.ensure_initialized();
        let tag = bucket_tag(hash);
        let dir_idx = self.dir_index(hash);
        let shard_idx = self.dir[dir_idx] as usize;
        match self.shards[shard_idx].find_slot_or_empty(&self.slab, key, tag) {
            Ok(slot) => Some(on_existing(self.slab.get_mut(slot))),
            Err(pos) => {
                let entry = on_insert();
                debug_assert_eq!(entry.key.as_slice(), key);
                let slot = self.slab.push(entry);
                let bucket = Bucket {
                    tag,
                    slot1: slot + 1,
                };
                if self.shards[shard_idx].len < self.shards[shard_idx].grow_at {
                    let shard = &mut self.shards[shard_idx];
                    shard.buckets[pos] = bucket;
                    shard.len += 1;
                } else {
                    self.grow_or_split(dir_idx);
                    let new_dir_idx = self.dir_index(hash);
                    let new_shard_idx = self.dir[new_dir_idx] as usize;
                    // Handle rare case where one split half is still immediately at grow_at.
                    while self.shards[new_shard_idx].len >= self.shards[new_shard_idx].grow_at {
                        self.shards[new_shard_idx].double();
                    }
                    self.shards[new_shard_idx].insert_unique_bucket(bucket);
                }
                None
            }
        }
    }

    /// Inserts or replaces `entry`, keyed by `entry.key`, using a precomputed hash.
    #[inline]
    pub fn insert_entry_hashed(&mut self, hash: u64, entry: BaseEntry) -> Option<BaseEntry> {
        self.ensure_initialized();
        let tag = bucket_tag(hash);
        let dir_idx = self.dir_index(hash);
        let shard_idx = self.dir[dir_idx] as usize;
        match self.shards[shard_idx].find_slot_or_empty(&self.slab, entry.key.as_slice(), tag) {
            Ok(slot) => Some(std::mem::replace(self.slab.get_mut(slot), entry)),
            Err(pos) => {
                let slot = self.slab.push(entry);
                let bucket = Bucket {
                    tag,
                    slot1: slot + 1,
                };
                if self.shards[shard_idx].len < self.shards[shard_idx].grow_at {
                    let shard = &mut self.shards[shard_idx];
                    shard.buckets[pos] = bucket;
                    shard.len += 1;
                } else {
                    self.grow_or_split(dir_idx);
                    let new_dir_idx = self.dir_index(hash);
                    let new_shard_idx = self.dir[new_dir_idx] as usize;
                    while self.shards[new_shard_idx].len >= self.shards[new_shard_idx].grow_at {
                        self.shards[new_shard_idx].double();
                    }
                    self.shards[new_shard_idx].insert_unique_bucket(bucket);
                }
                None
            }
        }
    }

    /// Inserts or replaces `entry`, keyed by `entry.key`.
    #[inline]
    pub fn insert_entry(&mut self, entry: BaseEntry) -> Option<BaseEntry> {
        let hash = key_hash(entry.key.as_slice());
        self.insert_entry_hashed(hash, entry)
    }

    /// Map-compatible insert (keeps `entry.key`; `key` must match `entry.key`).
    #[inline]
    pub fn insert(&mut self, key: Vec<u8>, entry: BaseEntry) -> Option<BaseEntry> {
        debug_assert_eq!(key.as_slice(), entry.key.as_slice());
        self.insert_entry(entry)
    }

    /// The `idx`-th run of entries, or `None` past the end. Lets a caller walk the map in
    /// pieces without holding a lock for the whole walk.
    pub fn chunk(&self, idx: usize) -> Option<&[BaseEntry]> {
        self.slab.chunks.get(idx).map(Vec::as_slice)
    }

    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &BaseEntry> {
        self.slab.iter()
    }

    #[inline]
    pub fn into_values(self) -> impl Iterator<Item = BaseEntry> {
        self.slab.into_iter()
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&Vec<u8>, &BaseEntry)> {
        self.slab.iter().map(|e| (&e.key, e))
    }

    pub fn memory_stats(&self) -> LiveKeyMapStats {
        let bucket_slots: usize = self.shards.iter().map(|s| s.buckets.capacity()).sum();
        let slab_cap: usize = self
            .slab
            .chunks
            .iter()
            .map(|c| c.capacity())
            .sum();
        let mut key_heap_bytes = 0usize;
        let mut field_heap_bytes = 0usize;
        for e in self.slab.iter() {
            key_heap_bytes += e.key.capacity();
            if let Some(ref f) = e.field {
                field_heap_bytes += f.capacity();
            }
        }
        LiveKeyMapStats {
            len: self.slab.len,
            shards: self.shards.len(),
            dir_entries: self.dir.capacity(),
            bucket_slots,
            dir_bytes: self.dir.capacity() * std::mem::size_of::<u32>(),
            shard_header_bytes: self.shards.capacity() * std::mem::size_of::<BucketShard>(),
            bucket_bytes: bucket_slots * std::mem::size_of::<Bucket>(),
            slab_inline_bytes: slab_cap * std::mem::size_of::<BaseEntry>()
                + self.slab.chunks.capacity() * std::mem::size_of::<Vec<BaseEntry>>(),
            key_heap_bytes,
            field_heap_bytes,
        }
    }
}

impl<'a> IntoIterator for &'a LiveKeyMap {
    type Item = (&'a Vec<u8>, &'a BaseEntry);
    type IntoIter = std::iter::Map<
        std::iter::FlatMap<
            std::slice::Iter<'a, Vec<BaseEntry>>,
            std::slice::Iter<'a, BaseEntry>,
            fn(&'a Vec<BaseEntry>) -> std::slice::Iter<'a, BaseEntry>,
        >,
        fn(&'a BaseEntry) -> (&'a Vec<u8>, &'a BaseEntry),
    >;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        #[allow(clippy::ptr_arg)]
        fn chunk_iter(c: &Vec<BaseEntry>) -> std::slice::Iter<'_, BaseEntry> {
            c.iter()
        }
        fn map_entry(e: &BaseEntry) -> (&Vec<u8>, &BaseEntry) {
            (&e.key, e)
        }
        self.slab
            .chunks
            .iter()
            .flat_map(chunk_iter as fn(&'a Vec<BaseEntry>) -> std::slice::Iter<'a, BaseEntry>)
            .map(map_entry as fn(&'a BaseEntry) -> (&'a Vec<u8>, &'a BaseEntry))
    }
}

impl Index<&[u8]> for LiveKeyMap {
    type Output = BaseEntry;

    #[inline]
    fn index(&self, key: &[u8]) -> &Self::Output {
        self.get(key).expect("no entry found for key")
    }
}

impl PartialEq for LiveKeyMap {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        self.iter()
            .all(|(k, v)| other.get(k.as_slice()) == Some(v))
    }
}

impl Eq for LiveKeyMap {}

impl fmt::Debug for LiveKeyMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::algebra::{HlcStamp, ValueLocator};

    #[derive(Clone, Copy)]
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn make_entry(
        key: Vec<u8>,
        stamp: u64,
        loc: u64,
        is_delete: bool,
        field: Option<Vec<u8>>,
    ) -> BaseEntry {
        BaseEntry {
            key,
            stamp: HlcStamp::new(stamp, 0),
            locator: if is_delete {
                ValueLocator::NONE
            } else {
                ValueLocator::new(1, loc)
            },
            is_delete,
            rank_metric: (!is_delete).then_some(stamp),
            field,
            decay_meta: (!is_delete).then_some((stamp, stamp + 7)),
        }
    }

    fn assert_matches_btree(live: &LiveKeyMap, btree: &BTreeMap<Vec<u8>, BaseEntry>) {
        assert_eq!(live.len(), btree.len());
        assert_eq!(live.is_empty(), btree.is_empty());

        for (k, v) in btree {
            assert_eq!(live.get(k.as_slice()), Some(v));
            assert!(live.contains_key(k.as_slice()));
            assert_eq!(&live[k.as_slice()], v);
        }

        let mut live_sorted: Vec<(&[u8], &BaseEntry)> =
            live.iter().map(|(k, v)| (k.as_slice(), v)).collect();
        live_sorted.sort_unstable_by_key(|(k, _)| *k);
        let btree_vec: Vec<(&[u8], &BaseEntry)> =
            btree.iter().map(|(k, v)| (k.as_slice(), v)).collect();
        assert_eq!(live_sorted, btree_vec);

        let mut live_vals: Vec<&BaseEntry> = live.values().collect();
        live_vals.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        let btree_vals: Vec<&BaseEntry> = btree.values().collect();
        assert_eq!(live_vals, btree_vals);
    }

    #[test]
    fn randomized_against_btreemap_with_growth_and_collisions() {
        let mut rng = Rng(0xC0FF_EE42_1337_BEEF);
        let mut live = LiveKeyMap::new();
        let mut btree: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();

        // Force a mix of normal hashes, small-bucket collisions (shared top 32 bits),
        // and exact full 64-bit hash collisions (including hash = 0).
        let hash_for = |key: &[u8]| -> u64 {
            match key[0] % 4 {
                0 => 0,
                1 => 0xABCD_EF01_0000_0000 | ((key[1] as u64) & 3),
                2 => 0x1111_2222_3333_4444,
                _ => key_hash(key),
            }
        };

        let key_space = 12_000u64;
        for step in 0..40_000u64 {
            let op = rng.next_u64() % 10;
            let id = rng.next_u64() % key_space;
            let mut key = Vec::with_capacity(12);
            key.push((id % 16) as u8);
            key.extend_from_slice(&id.to_le_bytes());
            let h = hash_for(&key);

            match op {
                0..=3 => {
                    // Upsert (insert or overwrite).
                    let field = (step % 3 == 0).then(|| format!("f{step}").into_bytes());
                    let entry = make_entry(key.clone(), step + 1, step, false, field.clone());
                    let live_existed = live
                        .upsert_hashed(
                            &key,
                            h,
                            |slot| {
                                let was_live = !slot.is_delete;
                                *slot = entry.clone();
                                was_live
                            },
                            || entry.clone(),
                        )
                        .unwrap_or(false);
                    let bt_existed = btree.insert(key.clone(), entry).is_some_and(|old| !old.is_delete);
                    assert_eq!(live_existed, bt_existed, "step {step}");
                }
                4..=5 => {
                    // Delete-marking (including delete of missing key, delete then re-insert).
                    let entry = make_entry(key.clone(), step + 1, 0, true, None);
                    let live_old = live.insert_entry_hashed(h, entry.clone());
                    let bt_old = btree.insert(key.clone(), entry);
                    assert_eq!(live_old, bt_old, "step {step}");
                }
                6 => {
                    // get_mut_hashed path (only overwrite if present).
                    let bt_slot = btree.get_mut(&key);
                    let live_slot = live.get_mut_hashed(&key, h);
                    assert_eq!(live_slot.is_some(), bt_slot.is_some());
                    if let (Some(ls), Some(bs)) = (live_slot, bt_slot) {
                        ls.stamp = HlcStamp::new(step + 1, 1);
                        bs.stamp = HlcStamp::new(step + 1, 1);
                        ls.is_delete = false;
                        bs.is_delete = false;
                        ls.locator = ValueLocator::new(2, step);
                        bs.locator = ValueLocator::new(2, step);
                    }
                }
                7 => {
                    // Verify point lookup (hashed & unhashed). Note: unhashed get uses
                    // canonical key_hash, so only compare unhashed when h == key_hash.
                    assert_eq!(live.get_hashed(&key, h), btree.get(&key));
                }
                _ => {
                    // Insert via map-compatible insert_entry_hashed (non-zero/zero hash).
                    let entry = make_entry(key.clone(), step + 1, step, step % 5 == 0, None);
                    assert_eq!(live.insert_entry_hashed(h, entry.clone()), btree.insert(key, entry));
                }
            }

            if step % 10_000 == 9_999 {
                assert_matches_btree_hashed(&live, &btree, &hash_for);
            }
        }

        // Now also verify standard unhashed APIs (get, get_mut, insert, contains_key, eq, into_values).
        let mut std_live = LiveKeyMap::new();
        let mut std_btree = BTreeMap::new();
        for i in 0..10_000u64 {
            let k = format!("kv:{i:08}").into_bytes();
            let e = make_entry(k.clone(), i + 1, i, i % 11 == 0, None);
            assert_eq!(std_live.insert(k.clone(), e.clone()), std_btree.insert(k, e));
        }
        assert_matches_btree(&std_live, &std_btree);
        assert_eq!(std_live, std_live.clone());

        let mut with_cap = LiveKeyMap::with_capacity(10_000);
        for (k, e) in &std_btree {
            with_cap.insert(k.clone(), e.clone());
        }
        assert_eq!(std_live, with_cap);

        let mut consumed: Vec<BaseEntry> = std_live.into_values().collect();
        consumed.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        let expected: Vec<BaseEntry> = std_btree.into_values().collect();
        assert_eq!(consumed, expected);
    }

    fn assert_matches_btree_hashed(
        live: &LiveKeyMap,
        btree: &BTreeMap<Vec<u8>, BaseEntry>,
        hash_for: &impl Fn(&[u8]) -> u64,
    ) {
        assert_eq!(live.len(), btree.len());
        for (k, v) in btree {
            assert_eq!(live.get_hashed(k.as_slice(), hash_for(k)), Some(v));
        }
        let mut live_sorted: Vec<(&[u8], &BaseEntry)> =
            live.iter().map(|(k, v)| (k.as_slice(), v)).collect();
        live_sorted.sort_unstable_by_key(|(k, _)| *k);
        let btree_vec: Vec<(&[u8], &BaseEntry)> =
            btree.iter().map(|(k, v)| (k.as_slice(), v)).collect();
        assert_eq!(live_sorted, btree_vec);
    }

    #[test]
    fn forced_identical_hash_collision_many_keys() {
        // 10,000 distinct keys all sharing the exact same 64-bit hash.
        const FORCED_HASH: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        let mut live = LiveKeyMap::new();
        let mut btree = BTreeMap::new();
        for i in 0..10_000u64 {
            let k = format!("collision:{i:06}").into_bytes();
            let e = make_entry(k.clone(), i + 1, i, false, None);
            assert!(live.insert_entry_hashed(FORCED_HASH, e.clone()).is_none());
            btree.insert(k, e);
        }
        // Overwrite half and delete-mark a quarter.
        for i in 0..5_000u64 {
            let k = format!("collision:{i:06}").into_bytes();
            let is_del = i < 2_500;
            let e = make_entry(k.clone(), 20_000 + i, i * 2, is_del, None);
            let old = live.insert_entry_hashed(FORCED_HASH, e.clone());
            assert_eq!(old, btree.insert(k, e));
        }
        // Re-insert deleted keys.
        for i in 0..1_000u64 {
            let k = format!("collision:{i:06}").into_bytes();
            let e = make_entry(k.clone(), 40_000 + i, i * 3, false, Some(b"reborn".to_vec()));
            let old = live.insert_entry_hashed(FORCED_HASH, e.clone());
            assert_eq!(old, btree.insert(k, e));
        }
        // Missing key with the same forced hash must still return None.
        assert_eq!(live.get_hashed(b"collision:missing", FORCED_HASH), None);
        assert_matches_btree_hashed(&live, &btree, &|_| FORCED_HASH);
        // Should have doubled in place rather than splitting infinitely.
        assert_eq!(live.memory_stats().shards, 1);
    }

    #[test]
    fn empty_and_split_boundary_behavior() {
        let mut live = LiveKeyMap::new();
        assert!(live.is_empty());
        assert_eq!(live.get(b"missing"), None);
        assert_eq!(live.iter().count(), 0);
        assert_eq!(live.values().count(), 0);

        let mut btree = BTreeMap::new();
        // Grow past multiple shard splits (50K keys).
        for i in 0..50_000u64 {
            let k = format!("split:{i:08}").into_bytes();
            let e = make_entry(k.clone(), i + 1, i, false, None);
            live.insert_entry(e.clone());
            btree.insert(k, e);
        }
        assert_matches_btree(&live, &btree);
        let stats = live.memory_stats();
        assert!(stats.shards > 1, "expected shards to split, got {}", stats.shards);
        assert_eq!(stats.len, 50_000);
    }
}

//! SIEVE (NSDI '24 — Zhang et al.) cache eviction algorithm.
//!
//! A fast, low-overhead cache using a single FIFO queue, a moving eviction hand,
//! and a per-slot atomic 1-bit `visited` flag. Cache hits require only `&self`
//! and perform zero pointer or list mutations, making it well-suited to sit in
//! front of cold-compacted rANS arenas.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const NONE: u32 = u32::MAX;

struct Entry<K, V> {
    key: K,
    val: V,
    bytes: usize,
}

struct Slot<K, V> {
    entry: Option<Entry<K, V>>,
    visited: AtomicBool,
    /// Index toward the FIFO head (newer entries).
    prev: u32,
    /// Index toward the FIFO tail (older entries).
    next: u32,
}

/// Byte-budgeted SIEVE cache backed by an intrusive slot-arena doubly-linked FIFO list.
pub struct SieveCache<K: Eq + Hash + Copy, V, S: BuildHasher = RandomState> {
    slots: Vec<Slot<K, V>>,
    free_list: Vec<u32>,
    index: HashMap<K, u32, S>,
    head: u32,
    tail: u32,
    hand: u32,
    max_bytes: usize,
    current_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl<K: Eq + Hash + Copy, V> SieveCache<K, V, RandomState> {
    /// Creates an empty `SieveCache` with the given byte budget.
    pub fn new(max_bytes: usize) -> Self {
        Self::with_hasher(max_bytes, 0, RandomState::new())
    }

    /// Creates an empty `SieveCache` with the given byte budget and preallocated slot capacity.
    pub fn with_capacity(max_bytes: usize, initial_slots: usize) -> Self {
        Self::with_hasher(max_bytes, initial_slots, RandomState::new())
    }
}

impl<K: Eq + Hash + Copy, V, S: BuildHasher> SieveCache<K, V, S> {
    /// Creates an empty `SieveCache` with a custom hasher and preallocated slot capacity.
    pub fn with_hasher(max_bytes: usize, initial_slots: usize, hasher: S) -> Self {
        Self {
            slots: Vec::with_capacity(initial_slots),
            free_list: Vec::new(),
            index: HashMap::with_capacity_and_hasher(initial_slots, hasher),
            head: NONE,
            tail: NONE,
            hand: NONE,
            max_bytes,
            current_bytes: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Looks up `key` with shared `&self` access, setting the slot's atomic `visited` bit
    /// (zero list mutation on hit) and invoking `f` with a zero-copy reference to the value.
    pub fn get_with<R>(&self, key: &K, f: impl FnOnce(&V) -> R) -> Option<R> {
        if let Some(&idx) = self.index.get(key) {
            let slot = &self.slots[idx as usize];
            if !slot.visited.load(Ordering::Relaxed) {
                slot.visited.store(true, Ordering::Relaxed);
            }
            self.hits.fetch_add(1, Ordering::Relaxed);
            let entry = slot
                .entry
                .as_ref()
                .expect("indexed SIEVE slot must be occupied");
            Some(f(&entry.val))
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Like [`Self::get_with`], without updating hit/miss atomic counters (avoids cache-line
    /// invalidations under heavy concurrent read traffic).
    #[inline]
    pub fn get_with_quiet<R>(&self, key: &K, f: impl FnOnce(&V) -> R) -> Option<R> {
        let &idx = self.index.get(key)?;
        let slot = &self.slots[idx as usize];
        if !slot.visited.load(Ordering::Relaxed) {
            slot.visited.store(true, Ordering::Relaxed);
        }
        let entry = slot
            .entry
            .as_ref()
            .expect("indexed SIEVE slot must be occupied");
        Some(f(&entry.val))
    }

    /// Inserts or updates `key` with value `val` and accounting size `val_bytes`.
    ///
    /// - If `val_bytes > max_bytes`, the item cannot fit: any existing entry for `key` is
    ///   removed and the oversized item is not inserted.
    /// - If `key` is already present, its value and byte size are updated in place (evicting
    ///   other entries via the SIEVE hand if the entry grew beyond the remaining budget).
    /// - Otherwise, the SIEVE hand evicts entries until `current_bytes + val_bytes <= max_bytes`
    ///   and the new entry is inserted at the FIFO head with `visited = false`.
    pub fn insert(&mut self, key: K, val: V, val_bytes: usize) {
        if let Some(&idx) = self.index.get(&key) {
            if val_bytes > self.max_bytes {
                self.evict_slot(idx);
                return;
            }

            let old_bytes = self.slots[idx as usize]
                .entry
                .as_ref()
                .expect("indexed SIEVE slot must be occupied")
                .bytes;
            self.current_bytes -= old_bytes;

            while self.current_bytes + val_bytes > self.max_bytes {
                if !self.evict_one(idx) {
                    break;
                }
            }

            let slot = &mut self.slots[idx as usize];
            let entry = slot
                .entry
                .as_mut()
                .expect("updated SIEVE slot must remain occupied");
            entry.val = val;
            entry.bytes = val_bytes;
            slot.visited.store(true, Ordering::Relaxed);
            self.current_bytes += val_bytes;
            return;
        }

        if val_bytes > self.max_bytes {
            return;
        }

        while self.current_bytes + val_bytes > self.max_bytes {
            if !self.evict_one(NONE) {
                break;
            }
        }

        let idx = self.alloc_slot(Entry {
            key,
            val,
            bytes: val_bytes,
        });
        self.link_head(idx);
        self.index.insert(key, idx);
        self.current_bytes += val_bytes;
    }

    /// Removes `key` from the cache if present, returning its value.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.index.remove(key)?;
        if self.hand == idx {
            self.hand = self.slots[idx as usize].prev;
        }
        self.unlink(idx);
        let entry = self.slots[idx as usize]
            .entry
            .take()
            .expect("indexed SIEVE slot must be occupied");
        self.slots[idx as usize]
            .visited
            .store(false, Ordering::Relaxed);
        self.current_bytes -= entry.bytes;
        self.free_list.push(idx);
        Some(entry.val)
    }

    /// Returns `true` if `key` is currently cached (does not affect `visited` or hit/miss stats).
    pub fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    /// Removes all entries from the cache, preserving allocated arena capacity.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_list.clear();
        self.index.clear();
        self.head = NONE;
        self.tail = NONE;
        self.hand = NONE;
        self.current_bytes = 0;
    }

    /// Returns the number of cached entries.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the configured byte budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the total accounted bytes currently stored in the cache.
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    /// Returns the total number of cache hits recorded by `get_with`.
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Returns the total number of cache misses recorded by `get_with`.
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Returns the cache hit rate in `[0.0, 1.0]`, or `0.0` if no lookups have occurred.
    pub fn hit_rate(&self) -> f64 {
        let hits = self.hits();
        let misses = self.misses();
        let total = hits + misses;
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    /// Resets the hit and miss counters to zero.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Runs one SIEVE eviction step, optionally skipping `skip_idx` (used during in-place updates).
    fn evict_one(&mut self, skip_idx: u32) -> bool {
        if self.tail == NONE {
            return false;
        }
        if self.index.len() == 1 && self.tail == skip_idx {
            return false;
        }

        let mut cursor = if self.hand != NONE {
            self.hand
        } else {
            self.tail
        };

        loop {
            if cursor == skip_idx {
                cursor = self.slots[cursor as usize].prev;
                if cursor == NONE {
                    cursor = self.tail;
                }
                continue;
            }

            let slot = &self.slots[cursor as usize];
            if slot.visited.load(Ordering::Relaxed) {
                slot.visited.store(false, Ordering::Relaxed);
                cursor = slot.prev;
                if cursor == NONE {
                    cursor = self.tail;
                }
            } else {
                self.hand = slot.prev;
                self.evict_slot(cursor);
                return true;
            }
        }
    }

    fn evict_slot(&mut self, idx: u32) {
        if self.hand == idx {
            self.hand = self.slots[idx as usize].prev;
        }
        self.unlink(idx);
        let entry = self.slots[idx as usize]
            .entry
            .take()
            .expect("evicted SIEVE slot must be occupied");
        self.slots[idx as usize]
            .visited
            .store(false, Ordering::Relaxed);
        self.index.remove(&entry.key);
        self.current_bytes -= entry.bytes;
        self.free_list.push(idx);
    }

    fn alloc_slot(&mut self, entry: Entry<K, V>) -> u32 {
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            slot.entry = Some(entry);
            slot.visited.store(false, Ordering::Relaxed);
            slot.prev = NONE;
            slot.next = NONE;
            idx
        } else {
            assert!(
                self.slots.len() < u32::MAX as usize,
                "SieveCache slot arena exceeded u32::MAX"
            );
            let idx = self.slots.len() as u32;
            self.slots.push(Slot {
                entry: Some(entry),
                visited: AtomicBool::new(false),
                prev: NONE,
                next: NONE,
            });
            idx
        }
    }

    fn link_head(&mut self, idx: u32) {
        let old_head = self.head;
        self.slots[idx as usize].prev = NONE;
        self.slots[idx as usize].next = old_head;
        if old_head != NONE {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn unlink(&mut self, idx: u32) {
        let prev = self.slots[idx as usize].prev;
        let next = self.slots[idx as usize].next;
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].prev = NONE;
        self.slots[idx as usize].next = NONE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_byte_budget_enforcement() {
        let max_bytes = 256;
        let mut cache = SieveCache::new(max_bytes);
        assert!(cache.is_empty());
        assert_eq!(cache.max_bytes(), max_bytes);
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.hit_rate(), 0.0);

        // Insert variable-sized items and check strict budget invariant after every step.
        let sizes = [64, 80, 100, 40, 128, 32, 256, 0, 17, 95, 144];
        for (i, &sz) in sizes.iter().enumerate() {
            let key = i as u64;
            cache.insert(key, vec![i as u8; sz], sz);
            assert!(
                cache.current_bytes() <= max_bytes,
                "budget exceeded after inserting key {key} ({sz}B): {} > {max_bytes}",
                cache.current_bytes()
            );
        }

        // Verify exact byte accounting matches sum of resident payload lengths.
        let mut sum = 0usize;
        for i in 0..sizes.len() {
            let key = i as u64;
            if let Some(len) = cache.get_with(&key, |v| v.len()) {
                sum += len;
            }
        }
        assert_eq!(cache.current_bytes(), sum);

        // Oversized item (> max_bytes) must not be inserted and must not corrupt the cache.
        let prev_len = cache.len();
        let prev_bytes = cache.current_bytes();
        cache.insert(999, vec![0xAA; max_bytes + 1], max_bytes + 1);
        assert!(!cache.contains_key(&999));
        assert_eq!(cache.len(), prev_len);
        assert_eq!(cache.current_bytes(), prev_bytes);

        // Updating an existing key with an oversized value evicts the stale key.
        cache.insert(1000, vec![1u8; 64], 64);
        assert!(cache.contains_key(&1000));
        assert!(cache.current_bytes() <= max_bytes);
        cache.insert(1000, vec![2u8; max_bytes + 10], max_bytes + 10);
        assert!(!cache.contains_key(&1000));
        assert!(cache.current_bytes() <= max_bytes);
    }

    #[test]
    fn sieve_lazy_promotion_semantics() {
        // Budget fits exactly 3 items of 100 bytes each.
        let mut cache = SieveCache::with_capacity(300, 4);
        cache.insert(1u32, "A", 100);
        cache.insert(2u32, "B", 100);
        cache.insert(3u32, "C", 100);
        // FIFO order (head -> tail): 3(C) -> 2(B) -> 1(A), all visited = false.

        // Access oldest item (1) via &self (no &mut self): sets visited = true without moving it.
        let cache_ref: &SieveCache<u32, &str> = &cache;
        assert_eq!(cache_ref.get_with(&1, |&v| v), Some("A"));
        assert_eq!(cache_ref.hits(), 1);
        assert_eq!(cache_ref.misses(), 0);

        // Insert 4(D): hand starts at tail 1(A) -> visited is true, clears it and advances to 2(B).
        // 2(B) has visited = false -> evicted! Hand advances to 3(C).
        cache.insert(4u32, "D", 100);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.current_bytes(), 300);
        assert!(cache.contains_key(&1), "visited item 1 must survive one sweep");
        assert!(!cache.contains_key(&2), "unvisited item 2 must be evicted first");
        assert!(cache.contains_key(&3));
        assert!(cache.contains_key(&4));

        // Insert 5(E): hand is at 3(C) (visited = false) -> evicts 3(C)! Hand advances to 4(D).
        cache.insert(5u32, "E", 100);
        assert!(cache.contains_key(&1));
        assert!(!cache.contains_key(&3));
        assert!(cache.contains_key(&4));
        assert!(cache.contains_key(&5));

        // Insert 6(F): hand is at 4(D) (visited = false) -> evicts 4(D)! Hand advances to 5(E).
        cache.insert(6u32, "F", 100);
        assert!(cache.contains_key(&1));
        assert!(!cache.contains_key(&4));
        assert!(cache.contains_key(&5));
        assert!(cache.contains_key(&6));

        // Insert 7(G): hand is at 5(E) (visited = false) -> evicts 5(E)! Hand advances to 6(F).
        // Insert 8(H): hand is at 6(F) (visited = false) -> evicts 6(F)! Hand advances to 7(G).
        // Eventually hand wraps back to tail 1(A) whose visited bit was cleared on the first sweep.
        cache.insert(7u32, "G", 100);
        cache.insert(8u32, "H", 100);
        assert!(cache.contains_key(&1));
        // Now queue (head -> tail): 8 -> 7 -> 1, hand is at 7.
        // Insert 9(I): evicts 7 (hand -> 8).
        cache.insert(9u32, "I", 100);
        assert!(!cache.contains_key(&7));
        assert!(cache.contains_key(&1));
        // Insert 10(J): evicts 8 (hand -> 9).
        cache.insert(10u32, "J", 100);
        assert!(!cache.contains_key(&8));
        assert!(cache.contains_key(&1));
        // Access 9 and 10 so only 1 has visited = false, then insert 11(K):
        // hand scans 9 (clears), 10 (clears), wraps to tail 1 (visited = false) -> evicts 1!
        assert_eq!(cache.get_with(&9, |&v| v), Some("I"));
        assert_eq!(cache.get_with(&10, |&v| v), Some("J"));
        cache.insert(11u32, "K", 100);
        assert!(!cache.contains_key(&1), "item 1 must be evicted on second sweep if not re-accessed");
        assert!(cache.contains_key(&9));
        assert!(cache.contains_key(&10));
        assert!(cache.contains_key(&11));
    }

    #[test]
    fn update_in_place_remove_and_clear() {
        let mut cache = SieveCache::new(100);
        cache.insert(1u32, vec![1u8; 40], 40);
        cache.insert(2u32, vec![2u8; 40], 40);
        assert_eq!(cache.current_bytes(), 80);

        // Grow key 1 in place from 40B to 80B: must evict key 2 and keep key 1 intact.
        cache.insert(1u32, vec![9u8; 80], 80);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.current_bytes(), 80);
        assert!(!cache.contains_key(&2));
        assert_eq!(cache.get_with(&1, |v| (v.len(), v[0])), Some((80, 9)));

        // Remove key 1 explicitly.
        let removed = cache.remove(&1);
        assert_eq!(removed.as_ref().map(|v| v.len()), Some(80));
        assert!(cache.is_empty());
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.remove(&1), None);

        // Stats reset and clear.
        cache.insert(3u32, vec![3u8; 10], 10);
        assert_eq!(cache.get_with(&99, |v| v.len()), None);
        assert!(cache.hits() > 0 && cache.misses() > 0);
        cache.reset_stats();
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.hit_rate(), 0.0);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.current_bytes(), 0);
    }

    #[test]
    fn concurrent_shared_reads_zero_mut() {
        let mut cache = SieveCache::new(4096);
        for k in 0..64u32 {
            cache.insert(k, k.wrapping_mul(2654435761), 64);
        }

        // Multiple threads perform hits concurrently through `&SieveCache` (no Mutex, no `&mut`).
        let cache_ref = &cache;
        std::thread::scope(|s| {
            for t in 0..4u32 {
                s.spawn(move || {
                    for round in 0..200u32 {
                        let k = (round + t * 13) % 64;
                        let val = cache_ref.get_with(&k, |&v| v);
                        assert_eq!(val, Some(k.wrapping_mul(2654435761)));
                    }
                });
            }
        });
        assert_eq!(cache.hits(), 800);
        assert_eq!(cache.misses(), 0);
        assert!((cache.hit_rate() - 1.0).abs() < f64::EPSILON);
    }

    /// Deterministic SplitMix64 PRNG for reproducible Zipfian workload testing.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            // Map top 53 bits to [0, 1).
            (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        }
    }

    fn make_payload(key: u32, len: usize) -> Vec<u8> {
        let kb = key.to_le_bytes();
        let mut buf = vec![0u8; len];
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte = kb[i & 3].wrapping_add((i as u8).wrapping_mul(31));
        }
        buf
    }

    #[test]
    fn zipfian_hot_over_cold_workload() {
        const NUM_KEYS: usize = 10_000;
        const NUM_QUERIES: usize = 50_000;
        const ENTRY_BYTES: usize = 64;
        const ALPHA: f64 = 1.0;

        // 20% RAM budget (2,000 of 10,000 keys).
        let max_bytes = (NUM_KEYS / 5) * ENTRY_BYTES;
        let mut cache: SieveCache<u32, Vec<u8>> = SieveCache::with_capacity(max_bytes, NUM_KEYS / 5);

        // Precompute exact Zipfian CDF for ranks 1..=NUM_KEYS.
        let mut cdf = Vec::with_capacity(NUM_KEYS);
        let mut harmonic = 0.0f64;
        for rank in 1..=NUM_KEYS {
            harmonic += 1.0 / (rank as f64).powf(ALPHA);
            cdf.push(harmonic);
        }
        for p in &mut cdf {
            *p /= harmonic;
        }

        let mut rng = SplitMix64(0x51E7_ECAC_AE00_2024);

        for _ in 0..NUM_QUERIES {
            let u = rng.next_f64();
            let key = cdf.partition_point(|&p| p < u).min(NUM_KEYS - 1) as u32;

            let hit = cache.get_with(&key, |val| {
                // Verify zero data corruption on every cache hit.
                let expected = make_payload(key, ENTRY_BYTES);
                assert_eq!(val.as_slice(), expected.as_slice(), "corrupted payload for key {key}");
            });

            if hit.is_none() {
                cache.insert(key, make_payload(key, ENTRY_BYTES), ENTRY_BYTES);
                assert!(
                    cache.current_bytes() <= max_bytes,
                    "byte budget exceeded: {} > {max_bytes}",
                    cache.current_bytes()
                );
            }
        }

        assert_eq!(cache.hits() + cache.misses(), NUM_QUERIES as u64);
        assert!(cache.current_bytes() <= max_bytes);

        let hr = cache.hit_rate();
        assert!(
            hr > 0.65,
            "expected high Zipfian hit rate (> 0.65) with 20% RAM budget, got {hr:.4} (hits={}, misses={})",
            cache.hits(),
            cache.misses()
        );
    }
}

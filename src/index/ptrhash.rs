//! PtrHash (SEA 2025 — Ragnar Groot Koerkamp): Minimal Perfect Hash Function
//! using fixed 8-bit pilots, cuckoo-style pilot eviction, and a compact remap table.
//!
//! Targets ~2.4–3.2 bits/key at full RAM throughput with a single pilot lookup
//! and a highly predictable overflow remap check.

use std::collections::BinaryHeap;

/// Sentinel value in the slot occupancy table indicating an empty slot.
const EMPTY_SLOT: u32 = u32::MAX;

/// Golden-ratio / FxHash 64-bit odd multiplier for pilot mixing.
const PILOT_MULT: u64 = 0x517c_c1b7_2722_0a95;

/// Secondary 64-bit odd multiplier to decorrelate slot hash from bucket hash.
const SLOT_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Load factor `alpha = n / num_slots`.
/// At `0.98`, the remap table uses `~0.0204 * 32 = 0.65` bits/key.
const ALPHA: f64 = 0.98;

/// Average number of keys per bucket `c = n / num_buckets`.
/// At `3.25`, the 8-bit pilot table uses `8 / 3.25 = 2.46` bits/key,
/// giving `~3.11` bits/key total with `ALPHA = 0.98`.
const KEYS_PER_BUCKET: f64 = 3.25;

/// Maximum number of random seeds to attempt during construction.
const MAX_SEEDS: u64 = 64;

/// Size of the recent-eviction ring buffer used to break cuckoo cycles.
const RECENT_LEN: usize = 16;

/// Minimal Perfect Hash Function (PtrHash).
///
/// Maps `n` distinct `u64` keys bijectively onto `0..n` using:
/// - a quadratic-skewed bucket mapping `b = ((h^2 >> 64) * num_buckets) >> 64`,
/// - one 8-bit pilot per bucket (`pilots`),
/// - a compact `u32` remap table (`remap`) mapping occupied overflow slots `>= n`
///   into unoccupied slots `< n`.
#[derive(Debug, Clone)]
pub struct PtrHash {
    seed: u64,
    n: usize,
    num_buckets: usize,
    num_slots: usize,
    pilots: Box<[u8]>,
    remap: Box<[u32]>,
}

/// SplitMix64 / MurmurHash3 `fmix64` finalizer.
#[inline]
fn hash_key(key: u64, seed: u64) -> u64 {
    let mut x = key.wrapping_add(seed);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Decorrelated 64-bit key hash used for slot placement.
#[inline]
fn slot_hash(h: u64) -> u64 {
    h.wrapping_mul(SLOT_MULT)
}

/// Fast 64-bit hash of an 8-bit pilot.
#[inline]
fn hash_pilot(pilot: u8) -> u64 {
    (pilot as u64).wrapping_mul(PILOT_MULT)
}

/// Quadratic-skewed bucket index in `0..num_buckets`.
///
/// Maps `h` via `gamma(x) = x^2` so early buckets are larger (placed while the
/// table is sparse) and late buckets are mostly size 1 (easy to place at 98% load).
#[inline]
fn bucket_index(h: u64, num_buckets: usize) -> usize {
    let h_sq_hi = ((h as u128).wrapping_mul(h as u128) >> 64) as u64;
    ((h_sq_hi as u128 * num_buckets as u128) >> 64) as usize
}

/// Fast range-reduced slot index in `0..num_slots` from decorrelated key hash `hx`
/// and pre-hashed pilot `hp`.
#[inline]
fn slot_index(hx: u64, hp: u64, num_slots: usize) -> usize {
    (((hx ^ hp) as u128 * num_slots as u128) >> 64) as usize
}

impl PtrHash {
    /// Builds a `PtrHash` minimal perfect hash function over `keys`.
    ///
    /// Duplicate keys in the input slice are deduplicated before construction.
    /// Returns an error if no valid pilot assignment is found within the seed budget.
    pub fn build(keys: &[u64]) -> Result<Self, &'static str> {
        if keys.is_empty() {
            return Ok(Self {
                seed: 0,
                n: 0,
                num_buckets: 0,
                num_slots: 0,
                pilots: Box::new([]),
                remap: Box::new([]),
            });
        }

        // Deduplicate keys so every key in `unique` is distinct.
        let mut unique = keys.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let n = unique.len();

        let num_slots = ((n as f64) / ALPHA).ceil() as usize;
        let num_slots = num_slots.max(n);
        let num_buckets = ((n as f64) / KEYS_PER_BUCKET).ceil() as usize;
        let num_buckets = num_buckets.max(1);

        for seed_idx in 0..MAX_SEEDS {
            let seed = hash_key(seed_idx, 0x243f_6a88_85a3_08d3);
            if let Some(mphf) = Self::try_build(&unique, seed, num_buckets, num_slots) {
                return Ok(mphf);
            }
        }

        Err("PtrHash::build failed to find a collision-free pilot assignment within seed budget")
    }

    /// Attempts to build a `PtrHash` for a specific `seed`.
    fn try_build(
        keys: &[u64],
        seed: u64,
        num_buckets: usize,
        num_slots: usize,
    ) -> Option<Self> {
        let n = keys.len();

        // 1. Count keys per bucket.
        let mut counts = vec![0u32; num_buckets];
        for &k in keys {
            let h = hash_key(k, seed);
            let b = bucket_index(h, num_buckets);
            counts[b] += 1;
        }

        // 2. Build CSR offsets and populate flat bucket_hxs array.
        let mut offsets = vec![0usize; num_buckets + 1];
        for b in 0..num_buckets {
            offsets[b + 1] = offsets[b] + counts[b] as usize;
        }
        let mut cursors = offsets[..num_buckets].to_vec();
        let mut bucket_hxs = vec![0u64; n];
        for &k in keys {
            let h = hash_key(k, seed);
            let b = bucket_index(h, num_buckets);
            let pos = cursors[b];
            bucket_hxs[pos] = slot_hash(h);
            cursors[b] = pos + 1;
        }

        // 3. Order non-empty buckets by descending size.
        let mut order: Vec<usize> = (0..num_buckets)
            .filter(|&b| offsets[b + 1] > offsets[b])
            .collect();
        order.sort_unstable_by(|&a, &b| {
            let la = offsets[a + 1] - offsets[a];
            let lb = offsets[b + 1] - offsets[b];
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        // 4. Assign 8-bit pilots with bounded cuckoo eviction.
        let mut pilots = vec![0u8; num_buckets];
        let mut taken = vec![EMPTY_SLOT; num_slots];

        // Stamp array for O(k) internal-collision detection during eviction scoring.
        let mut stamp = vec![0u32; num_slots];
        let mut cur_stamp: u32 = 0;

        // Max-heap of (bucket_size, bucket_id) for buckets needing (re-)placement.
        let mut queue: BinaryHeap<(usize, usize)> = BinaryHeap::new();
        let mut recent = [EMPTY_SLOT; RECENT_LEN];
        let mut recent_pos = 0usize;

        let max_evictions = (10 * num_buckets).max(1024);
        let mut evictions = 0usize;
        let mut evict_list: Vec<usize> = Vec::with_capacity(16);

        for &initial_b in &order {
            let init_len = offsets[initial_b + 1] - offsets[initial_b];
            queue.push((init_len, initial_b));

            while let Some((_blen, b)) = queue.pop() {
                let hxs = &bucket_hxs[offsets[b]..offsets[b + 1]];

                // Fast path: search for a completely collision-free pilot in 0..=255.
                let mut placed = false;
                for p in 0u8..=255 {
                    let hp = hash_pilot(p);
                    let mut ok = true;
                    let mut written = 0usize;
                    for &hx in hxs {
                        let s = slot_index(hx, hp, num_slots);
                        if taken[s] != EMPTY_SLOT {
                            ok = false;
                            break;
                        }
                        taken[s] = b as u32;
                        written += 1;
                    }
                    if ok {
                        pilots[b] = p;
                        placed = true;
                        break;
                    }
                    for &hx in &hxs[..written] {
                        let s = slot_index(hx, hp, num_slots);
                        taken[s] = EMPTY_SLOT;
                    }
                }

                if placed {
                    continue;
                }

                // Slow path: bounded cuckoo eviction.
                evictions += 1;
                if evictions > max_evictions {
                    return None;
                }

                // Rotate pilot start to diversify tie-breaking across evictions.
                let p_start = (evictions.wrapping_mul(37)) as u8;
                let mut best_p: Option<u8> = None;
                let mut best_cost: u64 = u64::MAX;

                for offset in 0u8..=255 {
                    let p = p_start.wrapping_add(offset);
                    let hp = hash_pilot(p);

                    cur_stamp = cur_stamp.wrapping_add(1);
                    if cur_stamp == 0 {
                        stamp.fill(0);
                        cur_stamp = 1;
                    }

                    let mut cost: u64 = 0;
                    let mut valid = true;

                    for &hx in hxs {
                        let s = slot_index(hx, hp, num_slots);
                        // Reject pilots with internal collisions inside bucket `b`.
                        if stamp[s] == cur_stamp {
                            valid = false;
                            break;
                        }
                        stamp[s] = cur_stamp;

                        let owner = taken[s];
                        if owner != EMPTY_SLOT {
                            if recent.contains(&owner) {
                                // Strongly discourage evicting a recently evicted bucket.
                                cost = cost.saturating_add(1 << 40);
                            } else {
                                let ob = owner as usize;
                                let olen = (offsets[ob + 1] - offsets[ob]) as u64;
                                cost = cost.saturating_add(olen * olen);
                            }
                            if cost >= best_cost {
                                valid = false;
                                break;
                            }
                        }
                    }

                    if valid && cost < best_cost {
                        best_cost = cost;
                        best_p = Some(p);
                        if best_cost <= 1 {
                            break;
                        }
                    }
                }

                let chosen_p = best_p?;
                let hp = hash_pilot(chosen_p);

                // Collect unique colliding buckets and clear their slots.
                evict_list.clear();
                for &hx in hxs {
                    let s = slot_index(hx, hp, num_slots);
                    let owner = taken[s];
                    if owner != EMPTY_SLOT {
                        let ob = owner as usize;
                        if !evict_list.contains(&ob) {
                            evict_list.push(ob);
                        }
                    }
                }

                for &ob in &evict_list {
                    let ohp = hash_pilot(pilots[ob]);
                    let ohxs = &bucket_hxs[offsets[ob]..offsets[ob + 1]];
                    for &ohx in ohxs {
                        let os = slot_index(ohx, ohp, num_slots);
                        taken[os] = EMPTY_SLOT;
                    }
                    queue.push((ohxs.len(), ob));
                }

                // Place bucket `b` with `chosen_p`.
                for &hx in hxs {
                    let s = slot_index(hx, hp, num_slots);
                    taken[s] = b as u32;
                }
                pilots[b] = chosen_p;

                // Record `b` in the recent ring buffer.
                recent[recent_pos] = b as u32;
                recent_pos = (recent_pos + 1) % RECENT_LEN;
            }
        }

        // 5. Build compact remap table for occupied overflow slots `>= n`.
        let overflow_len = num_slots - n;
        let mut remap = vec![0u32; overflow_len];
        let mut free_cursor = 0usize;

        for s in n..num_slots {
            if taken[s] != EMPTY_SLOT {
                while free_cursor < n && taken[free_cursor] != EMPTY_SLOT {
                    free_cursor += 1;
                }
                debug_assert!(free_cursor < n, "overflow slot must have a matching free slot < n");
                remap[s - n] = free_cursor as u32;
                free_cursor += 1;
            }
        }

        Some(Self {
            seed,
            n,
            num_buckets,
            num_slots,
            pilots: pilots.into_boxed_slice(),
            remap: remap.into_boxed_slice(),
        })
    }

    /// Returns the minimal perfect hash index in `0..self.len()` for `key`.
    ///
    /// Forms a bijection over the `n` distinct keys passed to [`PtrHash::build`].
    #[inline]
    pub fn index(&self, key: u64) -> usize {
        if self.n == 0 {
            return 0;
        }
        let h = hash_key(key, self.seed);
        let b = bucket_index(h, self.num_buckets);
        let p = self.pilots[b];
        let slot = slot_index(slot_hash(h), hash_pilot(p), self.num_slots);
        if slot < self.n {
            slot
        } else {
            self.remap[slot - self.n] as usize
        }
    }

    /// Returns the space usage in bits per key (pilot table + remap table).
    pub fn bits_per_key(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let total_bits = self.pilots.len() * 8 + self.remap.len() * 32;
        total_bits as f64 / self.n as f64
    }

    /// Returns the number of distinct keys indexed by this `PtrHash`.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if this `PtrHash` indexes zero keys.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

#[cfg(test)]
mod tests {
    use super::PtrHash;

    /// Deterministic xorshift64* PRNG for reproducible tests without external crates.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    fn generate_random_keys(n: usize, seed: u64) -> Vec<u64> {
        let mut rng = Rng::new(seed);
        let mut keys = Vec::with_capacity(n);
        for _ in 0..n {
            keys.push(rng.next_u64());
        }
        // Ensure exact count of distinct keys.
        keys.sort_unstable();
        keys.dedup();
        while keys.len() < n {
            keys.push(rng.next_u64());
            keys.sort_unstable();
            keys.dedup();
        }
        keys
    }

    fn assert_exact_bijection(keys: &[u64]) -> PtrHash {
        let mphf = PtrHash::build(keys).expect("PtrHash::build should succeed");
        assert_eq!(mphf.len(), keys.len());
        assert_eq!(mphf.is_empty(), keys.is_empty());

        let mut seen = vec![false; keys.len()];
        for &k in keys {
            let idx = mphf.index(k);
            assert!(idx < keys.len(), "index {idx} out of bounds for n={}", keys.len());
            assert!(!seen[idx], "duplicate slot {idx} for key {k}");
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&s| s), "not every slot in 0..n was hit");
        mphf
    }

    #[test]
    fn test_empty_and_singleton() {
        let empty = PtrHash::build(&[]).expect("empty build");
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.bits_per_key(), 0.0);
        assert_eq!(empty.index(42), 0);

        let one = assert_exact_bijection(&[0xdead_beef_cafe_babe]);
        assert_eq!(one.index(0xdead_beef_cafe_babe), 0);
    }

    #[test]
    fn test_dedup_keys() {
        let keys = [10u64, 20, 10, 30, 20, 40];
        let mphf = PtrHash::build(&keys).expect("dedup build");
        assert_eq!(mphf.len(), 4);
        let mut seen = [false; 4];
        for &k in &[10u64, 20, 30, 40] {
            let idx = mphf.index(k);
            assert!(!seen[idx]);
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn test_bijection_100() {
        let keys = generate_random_keys(100, 0x100);
        let mphf = assert_exact_bijection(&keys);
        assert!(mphf.bits_per_key() > 0.0);
    }

    #[test]
    fn test_bijection_10_000() {
        let keys = generate_random_keys(10_000, 0x10_000);
        let mphf = assert_exact_bijection(&keys);
        let bpk = mphf.bits_per_key();
        assert!(bpk < 4.0, "expected bits_per_key < 4.0, got {bpk:.3}");
    }

    #[test]
    fn test_bijection_100_000_and_space_budget() {
        let keys = generate_random_keys(100_000, 0x100_000);
        let mphf = assert_exact_bijection(&keys);
        let bpk = mphf.bits_per_key();
        assert!(
            bpk < 4.0,
            "expected bits_per_key < 4.0 on N=100_000, got {bpk:.3}"
        );
    }
}

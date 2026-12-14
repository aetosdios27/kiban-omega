//! B1 — Monkey Lagrangian-Optimal Filter Allocation & Cache-Line-Blocked Bloom Filter.
//!
//! Given `L` LSM levels with key counts `n_0, ..., n_{L-1}` and total memory
//! budget `M` bits, Monkey allocates bits/key `b_i` so that false-positive rates
//! satisfy `p_i ∝ n_i` (the Lagrangian optimum minimizing `Σ p_i`), giving small
//! upper levels ultra-low FPR and the huge bottom level fewer bits.

/// Fast deterministic 64-bit key hash (FNV-1a + SplitMix64 finalizer).
#[inline]
pub fn hash_key_64(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// 512-bit (64-byte) cache-line-blocked Bloom filter: every probe touches
/// **at most 1 cache line**.
#[derive(Clone, Debug)]
pub struct BlockedBloom {
    /// Each block is 8 × `u64` = 512 bits = 64 bytes (1 cache line).
    blocks: Vec<[u64; 8]>,
    num_probes: u32,
}

impl BlockedBloom {
    /// Builds a `BlockedBloom` for `num_keys` with `bits_per_key` budget.
    /// If `bits_per_key <= 0.0`, constructs an empty always-true (0-byte) filter.
    pub fn new(num_keys: usize, bits_per_key: f64) -> Self {
        if num_keys == 0 || bits_per_key <= 0.0 {
            return Self {
                blocks: Vec::new(),
                num_probes: 0,
            };
        }
        let total_bits = ((num_keys as f64) * bits_per_key).ceil() as usize;
        let num_blocks = total_bits.div_ceil(512).max(1);
        let actual_bpk = (num_blocks * 512) as f64 / (num_keys as f64);
        let k = (actual_bpk * std::f64::consts::LN_2).round().clamp(1.0, 12.0) as u32;
        Self {
            blocks: vec![[0u64; 8]; num_blocks],
            num_probes: k,
        }
    }

    /// Memory usage in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * 64
    }

    #[inline]
    pub fn insert_hash(&mut self, h: u64) {
        if self.blocks.is_empty() {
            return;
        }
        let blk_idx = ((h as u128 * self.blocks.len() as u128) >> 64) as usize;
        let blk = &mut self.blocks[blk_idx];
        let mut h1 = (h as u32).wrapping_mul(0x9E37_79B9);
        let h2 = ((h >> 32) as u32) | 1;
        for _ in 0..self.num_probes {
            let bit = (h1 >> 23) as usize; // 9 bits -> 0..512
            blk[bit >> 6] |= 1u64 << (bit & 63);
            h1 = h1.wrapping_add(h2);
        }
    }

    #[inline]
    pub fn insert(&mut self, key: &[u8]) {
        self.insert_hash(hash_key_64(key));
    }

    #[inline]
    pub fn may_contain_hash(&self, h: u64) -> bool {
        if self.blocks.is_empty() {
            return true;
        }
        let blk_idx = ((h as u128 * self.blocks.len() as u128) >> 64) as usize;
        let blk = &self.blocks[blk_idx];
        let mut h1 = (h as u32).wrapping_mul(0x9E37_79B9);
        let h2 = ((h >> 32) as u32) | 1;
        for _ in 0..self.num_probes {
            let bit = (h1 >> 23) as usize;
            if (blk[bit >> 6] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
            h1 = h1.wrapping_add(h2);
        }
        true
    }

    #[inline]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        self.may_contain_hash(hash_key_64(key))
    }
}

/// Uniform baseline: allocates `total_bits / sum(level_sizes)` bits/key to every level.
pub fn uniform_allocate_bits(level_sizes: &[usize], avg_bits_per_key: f64) -> Vec<f64> {
    vec![avg_bits_per_key; level_sizes.len()]
}

/// Monkey (Dayan et al., SIGMOD 2017) Lagrangian-optimal bit allocation across levels.
///
/// Solves `min Σ exp(-b_i * (ln 2)^2)` subject to `Σ n_i * b_i <= M` and `b_i >= 0`
/// via exact binary search on the Lagrange multiplier `λ`.
pub fn monkey_allocate_bits(level_sizes: &[usize], avg_bits_per_key: f64) -> Vec<f64> {
    let total_keys: usize = level_sizes.iter().sum();
    if total_keys == 0 || avg_bits_per_key <= 0.0 {
        return vec![0.0; level_sizes.len()];
    }
    let budget_bits = (total_keys as f64) * avg_bits_per_key;
    let c = std::f64::consts::LN_2 * std::f64::consts::LN_2; // (ln 2)^2 ≈ 0.480453

    // Given multiplier `mu`, optimal bits/key for level i is:
    //   b_i(mu) = max(0.0, (-ln(mu * n_i)) / c)
    // Smaller `mu` => larger `b_i`. Binary search `log_mu = ln(mu)`.
    let mut lo = -100.0f64;
    let mut hi = 40.0f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let used: f64 = level_sizes
            .iter()
            .filter(|&&n| n > 0)
            .map(|&n| {
                let bi = (-(mid + (n as f64).ln()) / c).max(0.0);
                bi * (n as f64)
            })
            .sum();
        if used > budget_bits {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let log_mu = 0.5 * (lo + hi);
    level_sizes
        .iter()
        .map(|&n| {
            if n == 0 {
                0.0
            } else {
                (-(log_mu + (n as f64).ln()) / c).max(0.0)
            }
        })
        .collect()
}

/// Multi-level filter container supporting both Uniform and Monkey allocations.
#[derive(Clone, Debug)]
pub struct MultiLevelFilter {
    pub levels: Vec<BlockedBloom>,
}

impl MultiLevelFilter {
    pub fn new(level_sizes: &[usize], bits_per_level: &[f64]) -> Self {
        assert_eq!(level_sizes.len(), bits_per_level.len());
        let levels = level_sizes
            .iter()
            .zip(bits_per_level.iter())
            .map(|(&n, &b)| BlockedBloom::new(n, b))
            .collect();
        Self { levels }
    }

    #[inline]
    pub fn insert(&mut self, level: usize, key: &[u8]) {
        self.levels[level].insert(key);
    }

    /// Probes levels `0..L` in order and returns a bitmask of candidate levels that passed.
    #[inline]
    pub fn probe_levels(&self, key: &[u8]) -> u8 {
        let h = hash_key_64(key);
        let mut mask = 0u8;
        for (i, flt) in self.levels.iter().enumerate() {
            if flt.may_contain_hash(h) {
                mask |= 1u8 << i;
            }
        }
        mask
    }

    pub fn memory_bytes(&self) -> usize {
        self.levels.iter().map(BlockedBloom::memory_bytes).sum()
    }
}

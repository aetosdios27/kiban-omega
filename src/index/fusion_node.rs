//! Fredman–Willard Fusion-Node Search via hardware `BMI2 PEXT`.
//!
//! A [`FusionNode16`] stores up to 16 sorted `u64` keys together with their exact
//! distinguishing bitmask (`<= 15` bits) and 16-bit compressed sketches
//! (`pext_u64(key, mask) as u16`). All 16 sketches fit in a single 256-bit AVX2
//! register (32 bytes, within the first 64-byte cache line of the node).
//!
//! On lookup, `lower_bound(q)` compresses `q` with `PEXT`, performs a parallel
//! sketch comparison to find the candidate bracket, and resolves the exact rank
//! in at most two key comparisons using the Fredman–Willard Fusion Tree theorem.
//!
//! [`FusionIndex`] builds a static 16-ary B+ tree of [`FusionNode16`]s over any
//! sorted `&[u64]` slice, matching `slice.partition_point(|&k| k < q)` identically
//! (including duplicate keys, empty slices, and extreme boundary values).

/// Portable, 100% bit-identical scalar reference implementation of x86 BMI2 `PEXT`.
///
/// Extracts bits from `src` at every bit position where `mask` has a `1`,
/// packing them contiguously into the least-significant bits of the return value
/// in their original relative order.
#[inline]
pub fn pext_u64_scalar(src: u64, mut mask: u64) -> u64 {
    let mut res = 0u64;
    let mut dst_bit = 1u64;
    while mask != 0 {
        let lsb = mask & mask.wrapping_neg();
        if (src & lsb) != 0 {
            res |= dst_bit;
        }
        dst_bit <<= 1;
        mask &= mask - 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext_u64_bmi2(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pext_u64(src, mask)
}

/// Parallel bit extract (`PEXT`) on `u64`.
///
/// Uses hardware `BMI2` (`_pext_u64`) on `x86_64` CPUs that support it,
/// transparently falling back to [`pext_u64_scalar`] otherwise.
#[inline]
pub fn pext_u64(src: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: Runtime feature detection verified BMI2 availability.
            return unsafe { pext_u64_bmi2(src, mask) };
        }
    }
    pext_u64_scalar(src, mask)
}

/// A 64-byte-aligned Fredman–Willard fusion node holding up to 16 sorted `u64` keys.
///
/// Layout (192 bytes = 3 cache lines):
/// - Cache line 0: `sketches: [u16; 16]` (32B), `mask: u64` (8B), `len: u8` (1B), padding (23B)
/// - Cache lines 1–2: `keys: [u64; 16]` (128B)
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct FusionNode16 {
    sketches: [u16; 16],
    mask: u64,
    len: u8,
    _pad: [u8; 23],
    keys: [u64; 16],
}

impl FusionNode16 {
    /// Maximum number of keys stored in a single fusion node.
    pub const CAPACITY: usize = 16;

    /// Builds a `FusionNode16` from up to 16 sorted `u64` keys.
    ///
    /// # Panics
    /// Panics if `sorted_keys.len() > 16`.
    pub fn new(sorted_keys: &[u64]) -> Self {
        assert!(
            sorted_keys.len() <= Self::CAPACITY,
            "FusionNode16 supports at most 16 keys, got {}",
            sorted_keys.len()
        );
        debug_assert!(
            sorted_keys.windows(2).all(|w| w[0] <= w[1]),
            "FusionNode16::new requires sorted keys"
        );

        let len = sorted_keys.len();
        let mut keys = [0u64; Self::CAPACITY];
        keys[..len].copy_from_slice(sorted_keys);

        // Compute the exact distinguishing bitmask of the `k - 1 <= 15` highest
        // differing bits across adjacent sorted keys.
        let mut mask = 0u64;
        if len > 1 {
            for i in 0..len - 1 {
                let diff = keys[i] ^ keys[i + 1];
                if diff != 0 {
                    let msb = 63 - diff.leading_zeros();
                    mask |= 1u64 << msb;
                }
            }
        }
        debug_assert!(mask.count_ones() <= 15);

        // Compress each key into a 15-bit sketch stored as `u16` (`0..=0x7FFF`).
        let mut sketches = [0x7FFFu16; Self::CAPACITY];
        for i in 0..len {
            sketches[i] = pext_u64(keys[i], mask) as u16;
        }

        Self {
            sketches,
            mask,
            len: len as u8,
            _pad: [0u8; 23],
            keys,
        }
    }

    /// Number of valid keys stored in this node (`0..=16`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if this node contains no keys.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the distinguishing bitmask (`mask.count_ones() <= 15`).
    #[inline]
    pub fn mask(&self) -> u64 {
        self.mask
    }

    /// Returns the slice of valid keys in this node.
    #[inline]
    pub fn keys(&self) -> &[u64] {
        &self.keys[..self.len as usize]
    }

    /// Returns the slice of valid 16-bit compressed sketches in this node.
    #[inline]
    pub fn sketches(&self) -> &[u16] {
        &self.sketches[..self.len as usize]
    }

    /// Counts how many valid sketches are strictly less than `target`.
    #[inline]
    fn sketch_lt_count(&self, target: u16) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection verified AVX2 availability.
                return unsafe { self.sketch_lt_count_avx2(target) };
            }
        }
        self.sketch_lt_count_scalar(target)
    }

    /// Counts how many valid sketches are less than or equal to `target`.
    #[inline]
    fn sketch_le_count(&self, target: u16) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection verified AVX2 availability.
                return unsafe { self.sketch_le_count_avx2(target) };
            }
        }
        self.sketch_le_count_scalar(target)
    }

    #[inline]
    fn sketch_lt_count_scalar(&self, target: u16) -> usize {
        let len = self.len as usize;
        let mut count = 0usize;
        for &s in &self.sketches[..len] {
            count += usize::from(s < target);
        }
        count
    }

    #[inline]
    fn sketch_le_count_scalar(&self, target: u16) -> usize {
        let len = self.len as usize;
        let mut count = 0usize;
        for &s in &self.sketches[..len] {
            count += usize::from(s <= target);
        }
        count
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sketch_lt_count_avx2(&self, target: u16) -> usize {
        use std::arch::x86_64::{
            __m256i, _mm256_cmpgt_epi16, _mm256_load_si256, _mm256_movemask_epi8, _mm256_set1_epi16,
        };

        // All valid sketches and targets fit in 15 bits (`0..=0x7FFF`), so signed
        // 16-bit comparison matches unsigned comparison with no sign bias.
        // SAFETY: `self.sketches` is 32 bytes at offset 0 of a 64-byte-aligned struct.
        let v_sketches = unsafe { _mm256_load_si256(self.sketches.as_ptr() as *const __m256i) };
        let v_target = _mm256_set1_epi16(target as i16);
        let cmp = _mm256_cmpgt_epi16(v_target, v_sketches);
        let valid_byte_mask = ((1u64 << (2 * self.len as u32)) - 1) as u32;
        let mask = (_mm256_movemask_epi8(cmp) as u32) & valid_byte_mask;
        (mask.count_ones() >> 1) as usize
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sketch_le_count_avx2(&self, target: u16) -> usize {
        use std::arch::x86_64::{
            __m256i, _mm256_cmpgt_epi16, _mm256_load_si256, _mm256_movemask_epi8, _mm256_set1_epi16,
        };

        // SAFETY: `self.sketches` is 32 bytes at offset 0 of a 64-byte-aligned struct.
        let v_sketches = unsafe { _mm256_load_si256(self.sketches.as_ptr() as *const __m256i) };
        let v_target = _mm256_set1_epi16(target as i16);
        let gt = _mm256_cmpgt_epi16(v_sketches, v_target);
        let valid_byte_mask = ((1u64 << (2 * self.len as u32)) - 1) as u32;
        let gt_mask = (_mm256_movemask_epi8(gt) as u32) & valid_byte_mask;
        (self.len as usize) - ((gt_mask.count_ones() >> 1) as usize)
    }

    /// Returns the smallest index `i` in `0..=self.len()` such that
    /// `i == self.len() || self.keys[i] >= q` (identical to `keys.partition_point(|&k| k < q)`).
    #[inline]
    pub fn lower_bound(&self, q: u64) -> usize {
        let len = self.len as usize;
        if len == 0 {
            return 0;
        }

        // 1. Compress `q` into a 15-bit sketch via BMI2 PEXT.
        let qs = pext_u64(q, self.mask) as u16;

        // 2. Parallel sketch compare to find the candidate bracket `[s - 1, s]`.
        let s = self.sketch_lt_count(qs);

        // 3. Pick the neighbor with the longest common prefix with `q` (smallest `q ^ key`).
        let c = if s == 0 {
            0
        } else if s == len {
            len - 1
        } else {
            let d_prev = q ^ self.keys[s - 1];
            let d_curr = q ^ self.keys[s];
            if d_prev < d_curr { s - 1 } else { s }
        };

        let kc = self.keys[c];
        let diff = q ^ kc;
        if diff == 0 {
            return c;
        }

        // 4. Fredman–Willard Fusion Tree theorem: jump directly to the exact rank
        // using the highest differing bit `h = msb(q ^ kc)`.
        let h = 63 - diff.leading_zeros();
        let low_mask = (1u64 << h) - 1;

        if q > kc {
            let e = kc | low_mask;
            let es = pext_u64(e, self.mask) as u16;
            self.sketch_le_count(es)
        } else {
            let e = kc & !low_mask;
            let es = pext_u64(e, self.mask) as u16;
            self.sketch_lt_count(es)
        }
    }
}

/// Static 16-ary B+ tree of [`FusionNode16`]s over a sorted `&[u64]` slice.
///
/// Every level is stored contiguously from root (level `0`) down to leaves
/// (level `height - 1`), supporting `O(log_16 N)` `lower_bound` queries.
#[derive(Clone, Debug)]
pub struct FusionIndex {
    nodes: Vec<FusionNode16>,
    level_offsets: Vec<usize>,
    len: usize,
}

impl FusionIndex {
    /// Builds a static 16-ary `FusionIndex` over `sorted_keys`.
    ///
    /// `sorted_keys` must be sorted in non-decreasing order.
    pub fn build(sorted_keys: &[u64]) -> Self {
        debug_assert!(
            sorted_keys.windows(2).all(|w| w[0] <= w[1]),
            "FusionIndex::build requires sorted keys"
        );

        let len = sorted_keys.len();
        if len == 0 {
            return Self {
                nodes: Vec::new(),
                level_offsets: Vec::new(),
                len: 0,
            };
        }

        // Build levels bottom-up: leaf level first, then internal separator levels.
        let mut bottom_up_levels: Vec<Vec<FusionNode16>> = Vec::new();

        // Leaf level: chunks of 16 keys.
        let num_leaves = len.div_ceil(FusionNode16::CAPACITY);
        let mut leaf_nodes = Vec::with_capacity(num_leaves);
        let mut child_first_keys = Vec::with_capacity(num_leaves);

        for chunk in sorted_keys.chunks(FusionNode16::CAPACITY) {
            leaf_nodes.push(FusionNode16::new(chunk));
            child_first_keys.push(chunk[0]);
        }
        bottom_up_levels.push(leaf_nodes);

        // Internal levels: each node routes to up to 16 children using `m - 1 <= 15`
        // separator keys `sep[j] = first_key(child[j + 1])`.
        while child_first_keys.len() > 1 {
            let num_parents = child_first_keys.len().div_ceil(FusionNode16::CAPACITY);
            let mut parent_nodes = Vec::with_capacity(num_parents);
            let mut next_first_keys = Vec::with_capacity(num_parents);

            for group in child_first_keys.chunks(FusionNode16::CAPACITY) {
                next_first_keys.push(group[0]);
                // Separator keys are `group[1..]`, which has length `0..=15`.
                parent_nodes.push(FusionNode16::new(&group[1..]));
            }

            bottom_up_levels.push(parent_nodes);
            child_first_keys = next_first_keys;
        }

        // Flatten levels top-down (root at index 0) into a single contiguous Vec.
        let total_nodes: usize = bottom_up_levels.iter().map(Vec::len).sum();
        let mut nodes = Vec::with_capacity(total_nodes);
        let mut level_offsets = Vec::with_capacity(bottom_up_levels.len());

        for level in bottom_up_levels.into_iter().rev() {
            level_offsets.push(nodes.len());
            nodes.extend(level);
        }

        Self {
            nodes,
            level_offsets,
            len,
        }
    }

    /// Number of indexed keys.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the index contains no keys.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of tree levels (0 if empty).
    #[inline]
    pub fn height(&self) -> usize {
        self.level_offsets.len()
    }

    /// Total number of [`FusionNode16`]s allocated in the tree.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the smallest index `i` in `0..=self.len()` such that
    /// `i == self.len() || sorted_keys[i] >= q`.
    ///
    /// Exact match to `sorted_keys.partition_point(|&k| k < q)`.
    #[inline]
    pub fn lower_bound(&self, q: u64) -> usize {
        if self.len == 0 {
            return 0;
        }

        let num_levels = self.level_offsets.len();
        let mut idx = 0usize;

        for level in 0..num_levels - 1 {
            let node = &self.nodes[self.level_offsets[level] + idx];
            let child_offset = node.lower_bound(q);
            idx = (idx << 4) + child_offset;
        }

        let leaf = &self.nodes[self.level_offsets[num_levels - 1] + idx];
        let local = leaf.lower_bound(q);
        (idx << 4) + local
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG (zero external dependencies).
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn fusion_node16_alignment_and_layout() {
        assert_eq!(std::mem::align_of::<FusionNode16>(), 64);
        assert_eq!(std::mem::size_of::<FusionNode16>(), 192);
    }

    #[test]
    fn pext_u64_differential_10000_random_pairs() {
        // Boundary masks and inputs
        let edge_values = [
            0u64,
            1,
            2,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0000_FFFF_0000_FFFF,
            0xFFFF_0000_FFFF_0000,
            1u64 << 63,
            (1u64 << 63) - 1,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &x in &edge_values {
            for &m in &edge_values {
                assert_eq!(
                    pext_u64(x, m),
                    pext_u64_scalar(x, m),
                    "edge mismatch for x={x:#018x}, m={m:#018x}"
                );
            }
        }

        // 10,000 random (x, m) pairs (including sparse and dense masks)
        let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABE);
        for i in 0..10_000 {
            let x = rng.next_u64();
            let m = match i % 4 {
                0 => rng.next_u64(),
                1 => rng.next_u64() & rng.next_u64() & rng.next_u64(), // sparse
                2 => rng.next_u64() | rng.next_u64(),                   // dense
                _ => 1u64 << (rng.next_u64() & 63),                     // single-bit
            };
            assert_eq!(
                pext_u64(x, m),
                pext_u64_scalar(x, m),
                "random mismatch at iter {i}: x={x:#018x}, m={m:#018x}"
            );
        }
    }

    fn verify_dataset(name: &str, sorted: &[u64], queries: &[u64]) {
        let index = FusionIndex::build(sorted);
        assert_eq!(index.len(), sorted.len(), "{name}: len mismatch");
        assert_eq!(index.is_empty(), sorted.is_empty(), "{name}: is_empty mismatch");

        for &q in queries {
            let got = index.lower_bound(q);
            let expected = sorted.partition_point(|&k| k < q);
            assert_eq!(
                got, expected,
                "{name}: lower_bound({q:#018x}) = {got}, expected {expected} (n={})",
                sorted.len()
            );
        }
    }

    fn build_queries(sorted: &[u64], total: usize, seed: u64) -> Vec<u64> {
        let mut rng = SplitMix64::new(seed);
        let mut queries = Vec::with_capacity(total);

        // Boundary powers of 2 and extremes
        queries.push(0);
        queries.push(1);
        queries.push(u64::MAX - 1);
        queries.push(u64::MAX);
        for bit in 0..64 {
            let p = 1u64 << bit;
            queries.push(p.wrapping_sub(1));
            queries.push(p);
            queries.push(p.wrapping_add(1));
        }

        // < min and > max
        if let Some(&min_k) = sorted.first() {
            queries.push(min_k.saturating_sub(1));
            queries.push(min_k);
            queries.push(min_k.saturating_add(1));
        }
        if let Some(&max_k) = sorted.last() {
            queries.push(max_k.saturating_sub(1));
            queries.push(max_k);
            queries.push(max_k.saturating_add(1));
        }

        // Fill remaining up to `total` with exact hits, near-misses, and uniform random queries
        while queries.len() < total {
            let r = rng.next_u64();
            if sorted.is_empty() {
                queries.push(r);
                continue;
            }
            match queries.len() % 5 {
                0 => {
                    // Exact hit
                    let k = sorted[(r as usize) % sorted.len()];
                    queries.push(k);
                }
                1 => {
                    // Key - 1
                    let k = sorted[(r as usize) % sorted.len()];
                    queries.push(k.saturating_sub(1));
                }
                2 => {
                    // Key + 1
                    let k = sorted[(r as usize) % sorted.len()];
                    queries.push(k.saturating_add(1));
                }
                3 => {
                    // Midpoint / perturbed key sharing high prefix
                    let k = sorted[(r as usize) % sorted.len()];
                    let delta = rng.next_u64() & 0xFFFF;
                    queries.push(k ^ delta);
                }
                _ => {
                    // Uniform full-range u64
                    queries.push(r);
                }
            }
        }
        queries.truncate(total);
        queries
    }

    #[test]
    fn fusion_index_uniform_10000_queries() {
        let mut rng = SplitMix64::new(0x1111_2222_3333_4444);
        let mut data: Vec<u64> = (0..4097).map(|_| rng.next_u64()).collect();
        data.sort_unstable();
        let queries = build_queries(&data, 10_000, 0xAAAA_0001);
        verify_dataset("uniform-4097", &data, &queries);
    }

    #[test]
    fn fusion_index_clustered_10000_queries() {
        let mut rng = SplitMix64::new(0x5555_6666_7777_8888);
        let mut data = Vec::with_capacity(5000);
        // 25 tight clusters scattered across the 64-bit space
        for _ in 0..25 {
            let base = rng.next_u64() & !0xFFFFu64;
            for _ in 0..200 {
                data.push(base | (rng.next_u64() & 0x3FFF));
            }
        }
        data.sort_unstable();
        let queries = build_queries(&data, 10_000, 0xBBBB_0002);
        verify_dataset("clustered-5000", &data, &queries);
    }

    #[test]
    fn fusion_index_adversarial_high_shared_prefix_10000_queries() {
        let mut rng = SplitMix64::new(0x9999_AAAA_BBBB_CCCC);
        let prefix = 0xFEDC_BA98_7654_0000u64;
        let mut data = Vec::with_capacity(4100);
        // Keys sharing top 48 bits, plus sparse power-of-2 bit perturbations
        for i in 0..4000u64 {
            let low = (i * 13) ^ (rng.next_u64() & 0xF);
            data.push(prefix | (low & 0xFFFF));
        }
        // Add keys differing only in the very highest bits and very lowest bits
        for bit in 0..64 {
            data.push(1u64 << bit);
            data.push((1u64 << bit).wrapping_sub(1));
        }
        data.sort_unstable();
        let queries = build_queries(&data, 10_000, 0xCCCC_0003);
        verify_dataset("adversarial-prefix", &data, &queries);
    }

    #[test]
    fn fusion_index_boundary_sizes_and_duplicates() {
        let mut rng = SplitMix64::new(0x7777_1234_5678_9ABC);
        for &n in &[0usize, 1, 2, 3, 15, 16, 17, 31, 32, 33, 255, 256, 257, 513] {
            let mut data: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
            data.sort_unstable();
            let queries = build_queries(&data, 500, 0xDDDD_0000 + n as u64);
            verify_dataset(&format!("size-{n}"), &data, &queries);
        }

        // Heavy duplicates crossing 16-key leaf and 256-key subtree boundaries
        let mut dups = Vec::new();
        for &(val, count) in &[
            (0u64, 20usize),
            (42, 300),
            (43, 1),
            (1u64 << 62, 50),
            (u64::MAX, 35),
        ] {
            dups.extend(std::iter::repeat_n(val, count));
        }
        let queries = build_queries(&dups, 1_000, 0xEEEE_0004);
        verify_dataset("heavy-duplicates", &dups, &queries);
    }

    #[test]
    fn fusion_node16_all_15_distinguishing_bits_saturation() {
        // Construct 16 keys whose adjacent XOR MSBs span 15 distinct bit positions
        // (including bit 63 and bit 0), so `mask.count_ones() == 15` and max sketch is `0x7FFF`.
        let mut keys = [0u64; 16];
        let mut acc = 0u64;
        let bits = [0u32, 1, 2, 5, 9, 13, 17, 21, 27, 33, 39, 45, 51, 57, 63];
        keys[0] = 0;
        for (i, &b) in bits.iter().enumerate() {
            acc |= 1u64 << b;
            keys[i + 1] = acc;
        }
        let node = FusionNode16::new(&keys);
        assert_eq!(node.mask().count_ones(), 15);
        assert_eq!(node.sketches()[15], 0x7FFF);

        let queries = build_queries(&keys, 2_000, 0xFFFF_0005);
        for q in queries {
            assert_eq!(
                node.lower_bound(q),
                keys.partition_point(|&k| k < q),
                "saturated 15-bit node mismatch for q={q:#018x}"
            );
        }
    }
}

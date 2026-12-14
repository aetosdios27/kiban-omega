//! B4 — Branchless Eytzinger Static Search over `u64` keys with 4-level-ahead
//! software prefetch (`_mm_prefetch`).
//!
//! Used both as a standalone high-speed static sorted index AND as the exact
//! fallback/baseline that the 1D Optimal Transport Index must compete against.

use crate::simd::pocket::prefetch_read;

/// Branchless Eytzinger BFS-laid-out static search array over sorted `u64` keys.
#[derive(Clone, Debug)]
pub struct EytzingerIndex {
    /// 1-indexed Eytzinger array (`nodes[0]` unused sentinel, `nodes[1..=n]` active).
    nodes: Vec<u64>,
    /// Maps Eytzinger position `k` (`1..=n`) back to the original sorted index `0..n`.
    orig_idx: Vec<u32>,
    len: usize,
}

impl EytzingerIndex {
    /// Builds an Eytzinger layout from a **sorted** slice of `u64` keys in `O(n)`.
    pub fn build(sorted_keys: &[u64]) -> Self {
        let n = sorted_keys.len();
        let mut nodes = vec![u64::MAX; n + 1];
        let mut orig_idx = vec![u32::MAX; n + 1];

        fn fill(
            sorted: &[u64],
            nodes: &mut [u64],
            orig_idx: &mut [u32],
            k: usize,
            i: &mut usize,
        ) {
            if k <= sorted.len() {
                fill(sorted, nodes, orig_idx, k << 1, i);
                nodes[k] = sorted[*i];
                orig_idx[k] = *i as u32;
                *i += 1;
                fill(sorted, nodes, orig_idx, (k << 1) | 1, i);
            }
        }

        let mut cursor = 0usize;
        fill(sorted_keys, &mut nodes, &mut orig_idx, 1, &mut cursor);
        debug_assert_eq!(cursor, n);

        Self {
            nodes,
            orig_idx,
            len: n,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Memory usage in bytes (`12 B/key`: 8B key + 4B sorted-rank index).
    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * 8 + self.orig_idx.len() * 4
    }

    /// Branchless `lower_bound(target)` with 4-level-ahead prefetch:
    /// returns the sorted index `0..n` of the smallest key `>= target`,
    /// or `None` if `target` is greater than all keys.
    #[inline]
    pub fn lower_bound(&self, target: u64) -> Option<usize> {
        let n = self.len;
        if n == 0 {
            return None;
        }
        let mut k = 1usize;
        let ptr = self.nodes.as_ptr();
        while k <= n {
            // Prefetch 4 levels ahead (16-way child subtree = 2 cache lines).
            let pf = k << 4;
            if pf <= n {
                // SAFETY: `pf <= n` is within `self.nodes` (length `n + 1`).
                prefetch_read(unsafe { ptr.add(pf) });
            }
            // SAFETY: `1 <= k <= n < self.nodes.len()`.
            let v = unsafe { *ptr.add(k) };
            // Branchless step: left (`2k`) if `v >= target`, right (`2k + 1`) if `v < target`.
            k = (k << 1) + usize::from(v < target);
        }
        // Recover the last ancestor where we stepped LEFT (i.e. `v >= target`).
        k >>= (!k).trailing_zeros() + 1;
        if k == 0 {
            None
        } else {
            // SAFETY: `1 <= k <= n`.
            Some(unsafe { *self.orig_idx.get_unchecked(k) as usize })
        }
    }

    /// Exact point lookup: returns the sorted index `0..n` if `target` exists.
    #[inline]
    pub fn find(&self, target: u64) -> Option<usize> {
        let n = self.len;
        if n == 0 {
            return None;
        }
        let mut k = 1usize;
        let ptr = self.nodes.as_ptr();
        while k <= n {
            let pf = k << 4;
            if pf <= n {
                prefetch_read(unsafe { ptr.add(pf) });
            }
            let v = unsafe { *ptr.add(k) };
            k = (k << 1) + usize::from(v < target);
        }
        k >>= (!k).trailing_zeros() + 1;
        if k == 0 {
            return None;
        }
        // SAFETY: `1 <= k <= n`.
        let found = unsafe { *ptr.add(k) };
        if found == target {
            Some(unsafe { *self.orig_idx.get_unchecked(k) as usize })
        } else {
            None
        }
    }
}

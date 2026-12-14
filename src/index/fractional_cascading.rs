//! B6 — Fractional Cascading Across `L` Sorted Levels (`O(log n + L)` Range Seek).
//!
//! Replaces `L` independent binary searches (`O(L log n)`) with ONE binary search
//! in the top augmented catalogue `M_0` followed by `L - 1` `O(1)` bridge pointer
//! hops down to `M_{L-1}`.

/// Promotion stride `D`: promote every `D`-th element from `M_{i+1}` into `M_i`.
/// `D = 4` keeps space overhead low (~33% extra catalogue entries max) while
/// bounding the backward refinement step at each level to at most `3` comparisons!
const PROMOTE_STRIDE: usize = 4;

/// Single entry inside an augmented catalogue `M_i`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct CascadeNode {
    key: u64,
    /// `lower_bound` index in the original level `A_i`.
    own_idx: u32,
    /// `lower_bound` index in the next lower augmented catalogue `M_{i+1}`.
    down_idx: u32,
}

/// Multi-level Fractional Cascading index over `L` sorted `u64` levels.
#[derive(Clone, Debug)]
pub struct FractionalCascade {
    catalogues: Vec<Vec<CascadeNode>>,
    level_lens: Vec<usize>,
}

impl FractionalCascade {
    /// Builds a Fractional Cascading structure over `levels` (each slice must be sorted).
    pub fn build(levels: &[&[u64]]) -> Self {
        let num_levels = levels.len();
        assert!(num_levels > 0);
        let level_lens: Vec<usize> = levels.iter().map(|l| l.len()).collect();
        let mut catalogues: Vec<Vec<CascadeNode>> = vec![Vec::new(); num_levels];

        // Bottom level `M_{L-1}` is simply `A_{L-1}` with `own_idx = j`, `down_idx = 0`.
        let last = num_levels - 1;
        catalogues[last] = levels[last]
            .iter()
            .enumerate()
            .map(|(j, &k)| CascadeNode {
                key: k,
                own_idx: j as u32,
                down_idx: 0,
            })
            .collect();

        // Build `M_{L-2}` down to `M_0` by merging `A_i` with every `PROMOTE_STRIDE`-th
        // element of `M_{i+1}`.
        for lvl in (0..last).rev() {
            let own = levels[lvl];
            let next_cat = &catalogues[lvl + 1];

            // Collect promoted keys from `M_{lvl+1}` (indices `0, D, 2D, ...` plus last element).
            let mut promoted: Vec<(u64, u32)> =
                Vec::with_capacity(next_cat.len().div_ceil(PROMOTE_STRIDE) + 1);
            let mut idx = 0usize;
            while idx < next_cat.len() {
                promoted.push((next_cat[idx].key, idx as u32));
                idx += PROMOTE_STRIDE;
            }

            let mut cat = Vec::with_capacity(own.len() + promoted.len());
            let mut i = 0usize; // cursor in `own`
            let mut p = 0usize; // cursor in `promoted`

            // Merge `own` and `promoted` in sorted key order, maintaining exact
            // `own_idx = lower_bound(own, key)` and `down_idx = lower_bound(next_cat, key)`.
            while i < own.len() || p < promoted.len() {
                let take_own = match (own.get(i), promoted.get(p)) {
                    (Some(&ok), Some(&(pk, _))) => ok <= pk,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => break,
                };
                let key = if take_own {
                    let k = own[i];
                    i += 1;
                    k
                } else {
                    let k = promoted[p].0;
                    p += 1;
                    k
                };
                // Deduplicate identical keys in `cat`? Keeping strictly increasing keys
                // makes `lower_bound` unambiguous and smaller!
                if cat.last().is_some_and(|prev: &CascadeNode| prev.key == key) {
                    continue;
                }
                cat.push(CascadeNode {
                    key,
                    own_idx: 0,
                    down_idx: 0,
                });
            }

            // Fill exact `own_idx` and `down_idx` in one linear sweep (`O(|M_lvl| + |A_lvl| + |M_{lvl+1}|)`).
            let mut o_cur = 0usize;
            let mut d_cur = 0usize;
            for node in &mut cat {
                while o_cur < own.len() && own[o_cur] < node.key {
                    o_cur += 1;
                }
                while d_cur < next_cat.len() && next_cat[d_cur].key < node.key {
                    d_cur += 1;
                }
                node.own_idx = o_cur as u32;
                node.down_idx = d_cur as u32;
            }

            catalogues[lvl] = cat;
        }

        Self {
            catalogues,
            level_lens,
        }
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.catalogues.len()
    }

    /// Total memory occupied by all augmented catalogues in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.catalogues
            .iter()
            .map(|c| c.len() * std::mem::size_of::<CascadeNode>())
            .sum()
    }

    /// Extra space overhead above raw `Vec<u64>` levels, in bytes per original key.
    pub fn extra_bytes_per_key(&self) -> f64 {
        let total_keys: usize = self.level_lens.iter().sum();
        if total_keys == 0 {
            return 0.0;
        }
        let raw_bytes = total_keys * 8;
        (self.memory_bytes().saturating_sub(raw_bytes) as f64) / (total_keys as f64)
    }

    /// Seeks `lower_bound(target)` across ALL `L` levels in `O(log n + L)` time,
    /// writing each level's cursor (`0..=level_len`) into `out_cursors[0..L]`.
    #[inline]
    pub fn seek_all(&self, target: u64, out_cursors: &mut [usize]) {
        let l = self.catalogues.len();
        debug_assert_eq!(out_cursors.len(), l);

        // Step 1: ONE binary search in top catalogue `M_0`.
        let cat0 = &self.catalogues[0];
        let mut pos = cat0.partition_point(|n| n.key < target);

        if pos < cat0.len() {
            let node = unsafe { *cat0.get_unchecked(pos) };
            out_cursors[0] = node.own_idx as usize;
            pos = node.down_idx as usize;
        } else {
            // `target` is greater than every key in `M_0` (including all promoted bridges).
            out_cursors[0] = self.level_lens[0];
            pos = self.catalogues.get(1).map_or(0, Vec::len);
        }

        // Step 2: `L - 1` O(1) bridge hops + at most `PROMOTE_STRIDE - 1` backward steps.
        for lvl in 1..l {
            let cat = &self.catalogues[lvl];
            // Refine `pos` backward within the `[pos - (D - 1), pos]` bridge window.
            while pos > 0 && unsafe { cat.get_unchecked(pos - 1).key } >= target {
                pos -= 1;
            }
            if pos < cat.len() {
                let node = unsafe { *cat.get_unchecked(pos) };
                out_cursors[lvl] = node.own_idx as usize;
                pos = node.down_idx as usize;
            } else {
                out_cursors[lvl] = self.level_lens[lvl];
                pos = self.catalogues.get(lvl + 1).map_or(0, Vec::len);
            }
        }
    }
}

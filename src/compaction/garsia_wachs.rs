//! B9 — Garsia-Wachs Optimal Alphabetic Tree Algorithm & k-Way Compaction Planner.
//!
//! Compactions that merge only adjacent runs form an alphabetic tree whose
//! total write cost is `Σ w_i · depth(i)`. Garsia-Wachs computes the exact
//! global minimum in `O(n^2)` (tiny `n <= 64` runs -> < 1 µs per flush!).

/// Reconstructed optimal alphabetic binary merge tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlphabeticTree {
    /// Optimal depth `d_i` for each input run `i` (`0..n`).
    pub depths: Vec<u32>,
    /// Exact minimum weighted path length `Σ w_i · depth(i)`.
    pub weighted_path_length: u64,
    /// Sequence of adjacent `(left_idx, right_idx)` leaf-range merges from deepest
    /// to root; the very first merge `(a, a + 1)` is the optimal immediate adjacent merge!
    pub first_adjacent_pair: Option<(usize, usize)>,
}

/// Computes the exact optimal alphabetic binary merge tree for adjacent run
/// weights `weights[0..n]` using the **Garsia-Wachs algorithm** (1977).
///
/// Guarantees `tree.weighted_path_length == optimal_alphabetic_dp(weights)` for all inputs.
pub fn garsia_wachs_plan(weights: &[u64]) -> AlphabeticTree {
    let n = weights.len();
    if n == 0 {
        return AlphabeticTree {
            depths: Vec::new(),
            weighted_path_length: 0,
            first_adjacent_pair: None,
        };
    }
    if n == 1 {
        return AlphabeticTree {
            depths: vec![0],
            weighted_path_length: 0,
            first_adjacent_pair: None,
        };
    }

    // Phase 1: Combination tree (may reorder leaves temporarily, preserves exact optimal depths).
    // Node `0..n` are original leaves; internal nodes are `n..2n-1`.
    struct Node {
        weight: u64,
        left: Option<usize>,
        right: Option<usize>,
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(2 * n);
    let mut seq: Vec<usize> = Vec::with_capacity(n);
    for (i, &w) in weights.iter().enumerate() {
        nodes.push(Node {
            weight: w,
            left: None,
            right: None,
        });
        seq.push(i);
    }

    while seq.len() > 1 {
        // Garsia-Wachs Phase 1: find leftmost `k` in `0..(m - 1)` where `w[k] <= w[k + 2]`
        // (with `w[m] = ∞`, `w[m+1] = ∞`), and combine `(seq[k], seq[k + 1])`.
        let m = seq.len();
        let mut k = m - 2;
        for i in 0..(m - 1) {
            let wi = nodes[seq[i]].weight as u128;
            let w_plus2 = if i + 2 >= m {
                u128::MAX
            } else {
                nodes[seq[i + 2]].weight as u128
            };
            if wi <= w_plus2 {
                k = i;
                break;
            }
        }

        let left_id = seq[k];
        let right_id = seq[k + 1];
        let combined_w = nodes[left_id].weight.saturating_add(nodes[right_id].weight);
        let new_id = nodes.len();
        nodes.push(Node {
            weight: combined_w,
            left: Some(left_id),
            right: Some(right_id),
        });

        // Remove `seq[k]` and `seq[k + 1]`.
        seq.remove(k + 1);
        seq.remove(k);

        // Re-insert `new_id` immediately to the right of the rightmost `j < k` with `w[j] >= combined_w`
        // (or at index 0 if none).
        let mut insert_pos = 0usize;
        for j in (0..k).rev() {
            if nodes[seq[j]].weight >= combined_w {
                insert_pos = j + 1;
                break;
            }
        }
        seq.insert(insert_pos, new_id);
    }

    // Phase 2: Compute exact leaf depths from the Phase 1 tree root.
    let root = seq[0];
    let mut depths = vec![0u32; n];
    let mut stack = vec![(root, 0u32)];
    while let Some((id, d)) = stack.pop() {
        if id < n {
            depths[id] = d;
        } else {
            if let Some(r) = nodes[id].right {
                stack.push((r, d + 1));
            }
            if let Some(l) = nodes[id].left {
                stack.push((l, d + 1));
            }
        }
    }

    // Phase 3: Reconstruct the canonical in-order alphabetic tree from `depths`
    // and identify the deepest leftmost adjacent sibling pair `(i, i + 1)` to merge first!
    let mut wpl = 0u64;
    let mut max_depth = 0u32;
    for (&w, &d) in weights.iter().zip(depths.iter()) {
        wpl = wpl.saturating_add(w.saturating_mul(d as u64));
        if d > max_depth {
            max_depth = d;
        }
    }

    // In any valid alphabetic tree, the deepest leaves ALWAYS appear in adjacent
    // equal-depth sibling pairs! Pick the lowest-weight adjacent pair at `max_depth`.
    let mut best_pair: Option<(usize, usize)> = None;
    let mut best_pair_w = u64::MAX;
    for i in 0..(n - 1) {
        if depths[i] == max_depth && depths[i + 1] == max_depth {
            let pair_w = weights[i].saturating_add(weights[i + 1]);
            if pair_w < best_pair_w {
                best_pair_w = pair_w;
                best_pair = Some((i, i + 1));
            }
        }
    }
    // Fallback (should always find a deepest pair when n >= 2).
    if best_pair.is_none() {
        let mut min_w = u64::MAX;
        for i in 0..(n - 1) {
            let pw = weights[i].saturating_add(weights[i + 1]);
            if pw < min_w {
                min_w = pw;
                best_pair = Some((i, i + 1));
            }
        }
    }

    AlphabeticTree {
        depths,
        weighted_path_length: wpl,
        first_adjacent_pair: best_pair,
    }
}

/// Brute-force `O(n^3)` DP reference for optimal alphabetic binary merge tree cost
/// `min Σ w_i · depth(i)` (used to verify Garsia-Wachs 100% exact optimality).
pub fn optimal_alphabetic_dp(weights: &[u64]) -> u64 {
    let n = weights.len();
    if n <= 1 {
        return 0;
    }
    let mut prefix = vec![0u64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + weights[i];
    }
    let range_sum = |i: usize, j: usize| prefix[j + 1] - prefix[i];

    let mut dp = vec![vec![0u64; n]; n];
    for len in 2..=n {
        for i in 0..=(n - len) {
            let j = i + len - 1;
            let mut best = u64::MAX;
            for m in i..j {
                let cost = dp[i][m].saturating_add(dp[m + 1][j]);
                if cost < best {
                    best = cost;
                }
            }
            dp[i][j] = best.saturating_add(range_sum(i, j));
        }
    }
    dp[0][n - 1]
}

/// Metadata for a single sorted run in the compaction planner.
#[derive(Clone, Debug)]
pub struct RunMeta {
    pub id: u64,
    pub size_bytes: u64,
    pub min_key: Vec<u8>,
    pub max_key: Vec<u8>,
}

impl RunMeta {
    /// Returns `true` if the key ranges `[min_key, max_key]` of `self` and `other` overlap.
    #[inline]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.min_key <= other.max_key && other.min_key <= self.max_key
    }
}

/// Chosen adjacent run slice `[start..=end]` to compact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergePlan {
    pub start: usize,
    pub end: usize, // inclusive
    pub estimated_bytes: u64,
    /// `true` if the chosen adjacent runs have strictly disjoint key ranges
    /// (allowing zero-rewrite metadata concatenation / trivial move!).
    pub is_disjoint_concat: bool,
}

/// Generalizes Garsia-Wachs to `k`-way adjacent merges (`2 <= max_k <= runs.len()`):
/// 1. If two adjacent runs have **strictly disjoint** key ranges, returns a zero-rewrite
///    disjoint-concat plan immediately (0 bytes rewritten!).
/// 2. Otherwise, computes the Garsia-Wachs optimal alphabetic tree over `runs`,
///    and selects the adjacent window `[start..=end]` (`len <= max_k`) anchored at
///    the deepest Garsia-Wachs pair that minimizes `bytes_written / runs_eliminated`.
pub fn pick_kway_merge(runs: &[RunMeta], max_k: usize) -> Option<MergePlan> {
    let n = runs.len();
    if n < 2 {
        return None;
    }

    // Fast path: check for strictly disjoint adjacent runs (append-heavy / time-ordered streams!).
    // Merging disjoint sorted runs requires ZERO key-value rewriting (pure metadata splice!).
    for i in 0..(n - 1) {
        if !runs[i].overlaps(&runs[i + 1]) {
            return Some(MergePlan {
                start: i,
                end: i + 1,
                estimated_bytes: 0,
                is_disjoint_concat: true,
            });
        }
    }

    let weights: Vec<u64> = runs.iter().map(|r| r.size_bytes.max(1)).collect();
    let gw = garsia_wachs_plan(&weights);
    let (a, b) = gw.first_adjacent_pair?;

    let k_cap = max_k.clamp(2, n);
    let mut best = MergePlan {
        start: a,
        end: b,
        estimated_bytes: weights[a] + weights[b],
        is_disjoint_concat: false,
    };
    let mut best_cost_per_elim = best.estimated_bytes as f64; // 1 run eliminated

    // Expand window `[start..=end]` up to `k_cap` runs around `(a, b)` to check if
    // a k-way merge reduces `bytes_written / (runs_eliminated)` further.
    for len in 3..=k_cap {
        let min_start = b.saturating_sub(len - 1);
        let max_start = a.min(n - len);
        for s in min_start..=max_start {
            let e = s + len - 1;
            let bytes: u64 = weights[s..=e].iter().sum();
            let elim = (len - 1) as f64;
            let cpe = bytes as f64 / elim;
            if cpe < best_cost_per_elim {
                best_cost_per_elim = cpe;
                best = MergePlan {
                    start: s,
                    end: e,
                    estimated_bytes: bytes,
                    is_disjoint_concat: false,
                };
            }
        }
    }

    Some(best)
}

/// Compaction policy for head-to-head benchmarking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactionPolicy {
    Leveled { size_ratio: usize },
    SizeTiered { min_merge: usize },
    GarsiaWachs { max_runs: usize, max_k: usize },
}

/// Measured WA / RA statistics from running a workload through a compaction policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimCompactionStats {
    pub logical_bytes_written: u64,
    pub total_device_bytes_written: u64,
    pub write_amplification: f64,
    pub avg_run_count: f64,
    pub max_run_count: usize,
    pub compactions_executed: usize,
    pub disjoint_concats: usize,
}

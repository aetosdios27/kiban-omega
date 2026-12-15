//! Tropical Geometry + Legendre–Fenchel Kinetic Multi-`λ` Decay.
//!
//! # Mathematical Model
//!
//! Each memory `i` has initial importance `s_0 > 0`, creation timestamp `t_0`,
//! and its own heterogeneous exponential decay rate `λ_i > 0` (e.g.,
//! `λ_i = ln(2) / half_life_i`, spanning from minutes to decades).
//!
//! Its log-importance at arbitrary query time `t` is the affine function:
//!
//! ```text
//! L_i(t) = ln(s_0 * exp(-λ_i * (t - t_0))) = a_i - λ_i * t
//! where a_i = ln(s_0) + λ_i * t_0
//! ```
//!
//! In the **Tropical Semiring** `(ℝ ∪ {-∞}, max, +)`, the maximum log-importance
//! across all `N` memories:
//!
//! ```text
//! F(t) = ⊕_i L_i(t) = max_i (a_i - λ_i * t)
//! ```
//!
//! is the **upper envelope** of the family of lines `{L_i}` — equivalently, the
//! **Legendre–Fenchel convex conjugate** of the dual point set `{(λ_i, -a_i)}`.
//!
//! # Complexity
//!
//! - [`TropicalUpperEnvelope`]: built in `O(N log N)` via Andrew's monotone chain
//!   sorted by decreasing `λ` (strictly increasing slope `-λ`). Answers exact
//!   `top_1_at(t)` in **`O(log h)`** via binary search on the `h - 1` crossover
//!   timestamps `t*(i, j) = (a_j - a_i) / (λ_j - λ_i)`, where hull size `h << N`
//!   in practice.
//! - [`KineticTopK`] (aliased as [`TropicalDecayIndex`]): peels up to `K` disjoint
//!   convex hull layers `H_0, H_1, ..., H_{K-1}` in `O(N log N + K N)`. Because
//!   `idx -> H_r[idx].score_at(t)` is **unimodal** around the binary-searched peak
//!   `w_r` on every convex hull layer `H_r`, a max-heap tree expansion over the
//!   peeled layers returns the **100% exact** global top-`k` at any arbitrary time
//!   `t` in **`O(k log h + k log k)`** time (for all `k <= K`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::LN_2;

/// An affine log-importance decay line `L(t) = a - lambda * t` for a single memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayLine {
    /// Unique memory identifier.
    pub id: u64,
    /// Log-intercept `a = ln(s0) + lambda * t0`.
    pub a: f64,
    /// Positive decay rate `lambda > 0.0` (e.g., `ln(2) / half_life`).
    pub lambda: f64,
    /// Initial importance `s0 > 0.0` at timestamp `t0`.
    pub s0: f64,
    /// Creation / reference timestamp `t0`.
    pub t0: f64,
}

impl DecayLine {
    /// Constructs a decay line from `(id, s0, t0, lambda)`.
    ///
    /// # Panics
    ///
    /// Panics if `s0 <= 0.0`, `lambda <= 0.0`, or any parameter is non-finite.
    #[inline]
    pub fn new(id: u64, s0: f64, t0: f64, lambda: f64) -> Self {
        assert!(
            s0.is_finite() && s0 > 0.0,
            "s0 must be finite and > 0.0, got {s0}"
        );
        assert!(t0.is_finite(), "t0 must be finite, got {t0}");
        assert!(
            lambda.is_finite() && lambda > 0.0,
            "lambda must be finite and > 0.0, got {lambda}"
        );
        let a = s0.ln() + lambda * t0;
        assert!(
            a.is_finite(),
            "computed log-intercept a = ln(s0) + lambda * t0 overflowed: {a}"
        );
        Self {
            id,
            a,
            lambda,
            s0,
            t0,
        }
    }

    /// Constructs a decay line from `(id, s0, t0, half_life)` where
    /// `lambda = ln(2) / half_life`.
    ///
    /// # Panics
    ///
    /// Panics if `half_life <= 0.0` or any parameter is non-finite.
    #[inline]
    pub fn from_half_life(id: u64, s0: f64, t0: f64, half_life: f64) -> Self {
        assert!(
            half_life.is_finite() && half_life > 0.0,
            "half_life must be finite and > 0.0, got {half_life}"
        );
        Self::new(id, s0, t0, LN_2 / half_life)
    }

    /// Evaluates the log-importance `L(t) = a - lambda * t` at query time `t`.
    #[inline]
    pub fn score_at(&self, t: f64) -> f64 {
        self.a - self.lambda * t
    }

    /// Evaluates the linear importance `exp(L(t)) = s0 * exp(-lambda * (t - t0))`.
    #[inline]
    pub fn importance_at(&self, t: f64) -> f64 {
        self.score_at(t).exp()
    }

    /// Exact crossover timestamp `t*(self, other) = (a_j - a_i) / (lambda_j - lambda_i)`
    /// where `self.score_at(t*) == other.score_at(t*)`.
    ///
    /// Requires `self.lambda != other.lambda`.
    #[inline]
    pub fn crossover(&self, other: &Self) -> f64 {
        (other.a - self.a) / (other.lambda - self.lambda)
    }
}

/// Sorts decay lines by:
/// 1. Decreasing `lambda` (so slopes `-lambda` are non-decreasing),
/// 2. Decreasing `a` (highest intercept first among parallel lines),
/// 3. Ascending `id` (deterministic tie-breaking).
#[inline]
fn sort_decay_lines(lines: &mut [DecayLine]) {
    lines.sort_unstable_by(|lhs, rhs| {
        rhs.lambda
            .total_cmp(&lhs.lambda)
            .then_with(|| rhs.a.total_cmp(&lhs.a))
            .then_with(|| lhs.id.cmp(&rhs.id))
    });
}

/// Exact upper convex hull of affine decay lines in the Tropical Semiring
/// `(ℝ ∪ {-∞}, max, +)` (Legendre–Fenchel convex conjugate).
///
/// Hull lines are stored in order of strictly decreasing `lambda` (strictly
/// increasing slope `-lambda`), with strictly increasing crossover timestamps
/// `crossovers[i] = t*(lines[i], lines[i + 1])`.
#[derive(Clone, Debug)]
pub struct TropicalUpperEnvelope {
    lines: Vec<DecayLine>,
    crossovers: Vec<f64>,
}

impl TropicalUpperEnvelope {
    /// Builds the exact upper envelope from an arbitrary collection of lines in
    /// `O(n log n)` time, discarding dominated lines.
    pub fn build(lines: impl IntoIterator<Item = DecayLine>) -> Self {
        let mut sorted: Vec<DecayLine> = lines.into_iter().collect();
        sort_decay_lines(&mut sorted);
        let (env, _) = Self::build_partition_sorted(sorted);
        env
    }

    /// Builds the exact upper envelope and returns `(envelope, remaining)`, where
    /// `remaining` contains all lines not on the upper envelope.
    pub fn build_partition(mut lines: Vec<DecayLine>) -> (Self, Vec<DecayLine>) {
        sort_decay_lines(&mut lines);
        Self::build_partition_sorted(lines)
    }

    /// Linear-time `O(n)` hull construction on an already-sorted slice of lines,
    /// returning `(envelope, remaining)` with `remaining` preserving the exact
    /// sorted order for subsequent peeling passes.
    fn build_partition_sorted(sorted_lines: Vec<DecayLine>) -> (Self, Vec<DecayLine>) {
        let n = sorted_lines.len();
        if n == 0 {
            return (
                Self {
                    lines: Vec::new(),
                    crossovers: Vec::new(),
                },
                Vec::new(),
            );
        }

        let mut hull_indices: Vec<usize> = Vec::new();
        let mut crossovers: Vec<f64> = Vec::new();
        let mut in_hull = vec![false; n];

        for (idx, line) in sorted_lines.iter().enumerate() {
            // Parallel line with identical `lambda`: since `sorted_lines` is ordered
            // by decreasing `a`, the existing hull top dominates or ties this line
            // everywhere. Leave it in `remaining` for the next peeled layer.
            if let Some(&top_idx) = hull_indices.last()
                && sorted_lines[top_idx].lambda == line.lambda
            {
                continue;
            }

            // Pop any hull line whose active interval becomes empty or degenerate
            // (`x_new <= x_prev`), returning it to `remaining`.
            while hull_indices.len() >= 2 {
                let top_idx = *hull_indices.last().unwrap();
                let x_new = sorted_lines[top_idx].crossover(line);
                let x_prev = *crossovers.last().unwrap();
                if x_new <= x_prev {
                    let popped = hull_indices.pop().unwrap();
                    in_hull[popped] = false;
                    crossovers.pop();
                } else {
                    break;
                }
            }

            if let Some(&top_idx) = hull_indices.last() {
                let x_new = sorted_lines[top_idx].crossover(line);
                crossovers.push(x_new);
            }

            hull_indices.push(idx);
            in_hull[idx] = true;
        }

        let hull_lines: Vec<DecayLine> = hull_indices.iter().map(|&i| sorted_lines[i]).collect();
        let mut remaining = Vec::with_capacity(n - hull_lines.len());
        for (idx, line) in sorted_lines.into_iter().enumerate() {
            if !in_hull[idx] {
                remaining.push(line);
            }
        }

        debug_assert_eq!(hull_lines.len(), crossovers.len() + 1);
        debug_assert!(crossovers.windows(2).all(|w| w[0] < w[1]));

        (
            Self {
                lines: hull_lines,
                crossovers,
            },
            remaining,
        )
    }

    /// Returns `true` if the envelope contains no lines.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Number of lines on the upper convex hull (`h`).
    #[inline]
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// The lines forming the upper convex hull, sorted by strictly decreasing `lambda`.
    #[inline]
    pub fn lines(&self) -> &[DecayLine] {
        &self.lines
    }

    /// The `h - 1` strictly increasing crossover timestamps between adjacent hull lines.
    #[inline]
    pub fn crossovers(&self) -> &[f64] {
        &self.crossovers
    }

    /// Finds the index of the winning line at query time `t` in `O(log h)` time.
    ///
    /// Performs binary search on the crossover timestamps followed by a local
    /// 1-ULP floating-point refinement so that exact `f64` boundary evaluations
    /// near `t ≈ x_i` always select the true `score_at(t)` maximum.
    #[inline]
    pub fn winner_index_at(&self, t: f64) -> Option<usize> {
        let len = self.lines.len();
        if len == 0 {
            return None;
        }
        if len == 1 {
            return Some(0);
        }

        // `partition_point` returns the count of crossovers strictly less than `t`,
        // which is the exact index of the active segment in exact real arithmetic.
        let mut idx = self.crossovers.partition_point(|&x| x < t);
        let mut best_score = self.lines[idx].score_at(t);

        // Local floating-point boundary refinement: at `t ≈ crossover`, IEEE-754
        // rounding in `a - lambda * t` can differ by 1 ULP from the analytical
        // crossover. Hill-climbing guarantees `idx` is the exact `f64` peak.
        while idx > 0 {
            let left_score = self.lines[idx - 1].score_at(t);
            if left_score.total_cmp(&best_score).is_gt() {
                idx -= 1;
                best_score = left_score;
            } else {
                break;
            }
        }
        while idx + 1 < len {
            let right_score = self.lines[idx + 1].score_at(t);
            if right_score.total_cmp(&best_score).is_gt() {
                idx += 1;
                best_score = right_score;
            } else {
                break;
            }
        }

        Some(idx)
    }

    /// Returns the winning `(DecayLine, log_score)` at query time `t` in `O(log h)`.
    #[inline]
    pub fn top_1_at(&self, t: f64) -> Option<(DecayLine, f64)> {
        let idx = self.winner_index_at(t)?;
        let line = self.lines[idx];
        Some((line, line.score_at(t)))
    }

    /// Evaluates the tropical upper envelope `F(t) = max_i L_i(t)` in `O(log h)`.
    ///
    /// Returns `f64::NEG_INFINITY` (the tropical additive identity) if empty.
    #[inline]
    pub fn max_score_at(&self, t: f64) -> f64 {
        self.top_1_at(t)
            .map_or(f64::NEG_INFINITY, |(_, score)| score)
    }
}

/// Priority-queue node for the peeled-hull unimodal tree expansion in [`KineticTopK`].
#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    score: f64,
    id: u64,
    layer: usize,
    idx: usize,
    winner_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.id == other.id
            && self.layer == other.layer
            && self.idx == other.idx
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
            .then_with(|| other.layer.cmp(&self.layer))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Kinetic multi-`λ` top-`K` decay index built on peeled tropical convex hull layers.
///
/// Peels up to `max_layers` disjoint upper envelopes `H_0, H_1, ..., H_{L-1}`:
/// - `H_0` is the upper convex hull of all lines `S`.
/// - `H_r` is the upper convex hull of `S \ (H_0 ∪ ... ∪ H_{r-1})`.
///
/// For any `k <= max_layers` and any arbitrary query timestamp `t`, `top_k_at(t, k)`
/// explores the implicit unimodal search tree across `H_0..H_{k-1}` using a max-heap,
/// returning the **100% exact** global top-`k` in **`O(k log h + k log k)`** time.
#[derive(Clone, Debug)]
pub struct KineticTopK {
    layers: Vec<TropicalUpperEnvelope>,
    total_lines: usize,
    max_layers: usize,
}

/// Alias matching the tropical decay index name.
pub type TropicalDecayIndex = KineticTopK;

impl KineticTopK {
    /// Builds a peeled-hull index with at most `max_layers` convex hull layers.
    ///
    /// Guarantees 100% exact `top_k_at(t, k)` results for all `k <= max_layers`
    /// across all `N` input lines at any query timestamp `t`.
    ///
    /// Time complexity: `O(N log N + max_layers * N)`.
    pub fn build(lines: impl IntoIterator<Item = DecayLine>, max_layers: usize) -> Self {
        let mut remaining: Vec<DecayLine> = lines.into_iter().collect();
        let total_lines = remaining.len();
        if total_lines == 0 || max_layers == 0 {
            return Self {
                layers: Vec::new(),
                total_lines,
                max_layers,
            };
        }

        sort_decay_lines(&mut remaining);

        let mut layers = Vec::with_capacity(max_layers.min(total_lines));
        while !remaining.is_empty() && layers.len() < max_layers {
            let (env, next_remaining) = TropicalUpperEnvelope::build_partition_sorted(remaining);
            layers.push(env);
            remaining = next_remaining;
        }

        Self {
            layers,
            total_lines,
            max_layers,
        }
    }

    /// Builds all peeled layers until every line is placed on a hull layer,
    /// supporting exact `top_k_at(t, k)` for any `k` up to `N`.
    pub fn build_full(lines: impl IntoIterator<Item = DecayLine>) -> Self {
        Self::build(lines, usize::MAX)
    }

    /// Number of peeled convex hull layers currently stored.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Total number of input lines indexed (including lines beyond `max_layers`).
    #[inline]
    pub fn total_lines(&self) -> usize {
        self.total_lines
    }

    /// Configured maximum number of peeled layers (`K`).
    #[inline]
    pub fn max_layers(&self) -> usize {
        self.max_layers
    }

    /// Slice of peeled convex hull layers `H_0, H_1, ...`.
    #[inline]
    pub fn layers(&self) -> &[TropicalUpperEnvelope] {
        &self.layers
    }

    /// Returns the hull size `h_r` of each peeled layer.
    pub fn hull_sizes(&self) -> Vec<usize> {
        self.layers.iter().map(TropicalUpperEnvelope::len).collect()
    }

    /// Returns the exact global top-1 `(DecayLine, log_score)` at time `t` in `O(log h_0)`.
    #[inline]
    pub fn top_1_at(&self, t: f64) -> Option<(DecayLine, f64)> {
        self.layers.first()?.top_1_at(t)
    }

    /// Returns the exact global top-`k` `(DecayLine, log_score)` pairs at arbitrary
    /// query time `t`, ordered from highest to lowest log-score, in
    /// **`O(k log h + k log k)`** time.
    ///
    /// Exactness is mathematically guaranteed for every `k <= self.max_layers()`.
    pub fn top_k_at(&self, t: f64, k: usize) -> Vec<(DecayLine, f64)> {
        if k == 0 || self.layers.is_empty() {
            return Vec::new();
        }

        let target = k.min(self.total_lines);
        let mut result = Vec::with_capacity(target);
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(target.saturating_mul(2) + 1);

        // Seed the root of the implicit unimodal tree: winner of layer 0.
        if let Some(w0) = self.layers[0].winner_index_at(t) {
            let line = self.layers[0].lines[w0];
            heap.push(HeapEntry {
                score: line.score_at(t),
                id: line.id,
                layer: 0,
                idx: w0,
                winner_idx: w0,
            });
        }

        while result.len() < target {
            let Some(entry) = heap.pop() else {
                break;
            };

            let env = &self.layers[entry.layer];
            let line = env.lines[entry.idx];
            result.push((line, entry.score));

            if result.len() == target {
                break;
            }

            // On convex hull layer `H_r`, `idx -> H_r[idx].score_at(t)` is unimodal
            // around `winner_idx`: monotonically non-increasing moving left and right.
            // Expanding outward from `winner_idx` visits every node at most once.
            if entry.idx <= entry.winner_idx && entry.idx > 0 {
                let left = entry.idx - 1;
                let left_line = env.lines[left];
                heap.push(HeapEntry {
                    score: left_line.score_at(t),
                    id: left_line.id,
                    layer: entry.layer,
                    idx: left,
                    winner_idx: entry.winner_idx,
                });
            }

            if entry.idx >= entry.winner_idx && entry.idx + 1 < env.lines.len() {
                let right = entry.idx + 1;
                let right_line = env.lines[right];
                heap.push(HeapEntry {
                    score: right_line.score_at(t),
                    id: right_line.id,
                    layer: entry.layer,
                    idx: right,
                    winner_idx: entry.winner_idx,
                });
            }

            // When the peak of `layer` is popped, seed the peak of `layer + 1`.
            if entry.idx == entry.winner_idx && entry.layer + 1 < self.layers.len() {
                let next_layer = entry.layer + 1;
                if let Some(w_next) = self.layers[next_layer].winner_index_at(t) {
                    let next_line = self.layers[next_layer].lines[w_next];
                    heap.push(HeapEntry {
                        score: next_line.score_at(t),
                        id: next_line.id,
                        layer: next_layer,
                        idx: w_next,
                        winner_idx: w_next,
                    });
                }
            }
        }

        result
    }
}

/// Brute-force `O(N log N)` reference oracle for exact multi-`λ` top-`k` decay.
pub fn brute_force_top_k(lines: &[DecayLine], t: f64, k: usize) -> Vec<(DecayLine, f64)> {
    if k == 0 || lines.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(DecayLine, f64)> = lines.iter().map(|&l| (l, l.score_at(t))).collect();
    scored.sort_by(|(la, sa), (lb, sb)| sb.total_cmp(sa).then_with(|| la.id.cmp(&lb.id)));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG for reproducible fuzz/property tests without external crates.
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform `f64` in `[0.0, 1.0)`.
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
        }

        /// Uniform `f64` in `[lo, hi)`.
        fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
            lo + self.next_f64() * (hi - lo)
        }
    }

    /// Asserts that `actual` top-`k` matches `expected` brute-force top-`k` exactly.
    ///
    /// When scores are distinct, both the ID sequence and scores must match identically.
    /// If exact floating-point score ties exist at the `k`-th boundary, every position's
    /// score must still match identically and every returned ID must be a valid line with
    /// that exact score.
    fn assert_top_k_exact(
        all_lines: &[DecayLine],
        actual: &[(DecayLine, f64)],
        expected: &[(DecayLine, f64)],
        t: f64,
    ) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "top-k length mismatch at t={t}"
        );

        // Check no duplicate IDs in `actual`.
        for i in 0..actual.len() {
            for j in (i + 1)..actual.len() {
                assert_ne!(
                    actual[i].0.id, actual[j].0.id,
                    "duplicate id {} in top-k at t={t}",
                    actual[i].0.id
                );
            }
        }

        for (rank, ((act_line, act_score), (exp_line, exp_score))) in
            actual.iter().zip(expected.iter()).enumerate()
        {
            assert_eq!(
                act_score.to_bits(),
                act_line.score_at(t).to_bits(),
                "reported score does not match line.score_at(t) at rank={rank}, t={t}"
            );
            assert!(
                (act_score - exp_score).abs() <= 1e-12 * exp_score.abs().max(1.0),
                "score mismatch at rank={rank}, t={t}: actual={act_score} (id={}), expected={exp_score} (id={})",
                act_line.id,
                exp_line.id
            );

            // If this rank is not tied in score with any neighbor, IDs must match strictly.
            let prev_tied = rank > 0
                && (expected[rank - 1].1 - exp_score).abs() <= 1e-12 * exp_score.abs().max(1.0);
            let next_tied = rank + 1 < expected.len()
                && (expected[rank + 1].1 - exp_score).abs() <= 1e-12 * exp_score.abs().max(1.0);
            let boundary_tied = rank + 1 == expected.len()
                && all_lines.iter().any(|l| {
                    l.id != exp_line.id
                        && (l.score_at(t) - exp_score).abs() <= 1e-12 * exp_score.abs().max(1.0)
                });
            if !prev_tied && !next_tied && !boundary_tied {
                assert_eq!(
                    act_line.id, exp_line.id,
                    "ID mismatch at unambiguous rank={rank}, t={t}: actual={}, expected={}",
                    act_line.id, exp_line.id
                );
            }
        }
    }

    #[test]
    fn empty_and_single_line() {
        let empty_env = TropicalUpperEnvelope::build(Vec::new());
        assert!(empty_env.is_empty());
        assert_eq!(empty_env.len(), 0);
        assert_eq!(empty_env.top_1_at(0.0), None);
        assert_eq!(empty_env.max_score_at(0.0), f64::NEG_INFINITY);

        let empty_idx = TropicalDecayIndex::build(Vec::new(), 10);
        assert_eq!(empty_idx.layer_count(), 0);
        assert_eq!(empty_idx.total_lines(), 0);
        assert_eq!(empty_idx.top_1_at(100.0), None);
        assert!(empty_idx.top_k_at(100.0, 5).is_empty());

        let one = DecayLine::from_half_life(42, 10.0, 1000.0, 3600.0);
        let env = TropicalUpperEnvelope::build([one]);
        assert_eq!(env.len(), 1);
        assert!(env.crossovers().is_empty());
        let (winner, score) = env.top_1_at(2000.0).unwrap();
        assert_eq!(winner.id, 42);
        assert_eq!(score, one.score_at(2000.0));

        let idx = TropicalDecayIndex::build([one], 10);
        assert_eq!(idx.layer_count(), 1);
        assert_eq!(idx.top_k_at(2000.0, 10), vec![(one, one.score_at(2000.0))]);
        assert!(idx.top_k_at(2000.0, 0).is_empty());
    }

    #[test]
    fn analytical_crossover_and_domination() {
        // Line 1: fast decay (lambda = 2.0), high initial score at t = 0: L1(t) = 10 - 2t
        // Line 2: medium decay (lambda = 1.0), dominated at t=2 (L1(2)=6, L3(2)=6, L2(2)=5): L2(t) = 7 - t
        // Line 3: slow decay (lambda = 0.5), L3(t) = 7 - 0.5t
        // Crossover(L1, L3): 10 - 2t = 7 - 0.5t => 1.5t = 3 => t* = 2.0.
        let l1 = DecayLine::new(1, 10.0_f64.exp(), 0.0, 2.0);
        let l2 = DecayLine::new(2, 7.0_f64.exp(), 0.0, 1.0);
        let l3 = DecayLine::new(3, 7.0_f64.exp(), 0.0, 0.5);

        let env = TropicalUpperEnvelope::build([l3, l2, l1]);
        assert_eq!(env.len(), 2, "L2 must be eliminated from layer-0 hull");
        assert_eq!(env.lines()[0].id, 1);
        assert_eq!(env.lines()[1].id, 3);
        assert!((env.crossovers()[0] - 2.0).abs() < 1e-12);

        // Before crossover: L1 wins
        assert_eq!(env.top_1_at(1.999).unwrap().0.id, 1);
        // After crossover: L3 wins
        assert_eq!(env.top_1_at(2.001).unwrap().0.id, 3);

        // In KineticTopK, L2 lives on layer 1 and appears in top-3 everywhere!
        let idx = KineticTopK::build([l1, l2, l3], 3);
        assert_eq!(idx.layer_count(), 2);
        assert_eq!(idx.hull_sizes(), vec![2, 1]);

        for &t in &[-10.0, 0.0, 1.0, 2.0, 3.0, 10.0] {
            let actual = idx.top_k_at(t, 3);
            let expected = brute_force_top_k(&[l1, l2, l3], t, 3);
            assert_top_k_exact(&[l1, l2, l3], &actual, &expected, t);
        }
    }

    #[test]
    fn duplicate_lambdas_and_identical_lines() {
        // Multiple lines sharing exact same lambda, plus exact duplicate (lambda, a) pairs.
        let mut lines = Vec::new();
        let shared_lambdas = [
            LN_2 / 60.0,          // 1 minute
            LN_2 / 3600.0,        // 1 hour
            LN_2 / 86_400.0,      // 1 day
            LN_2 / (365.0 * 86_400.0), // 1 year
        ];

        let mut id = 1u64;
        for &lam in &shared_lambdas {
            // 5 lines with distinct s0 at same lambda
            for j in 0..5 {
                let s0 = (j + 1) as f64 * 2.5;
                lines.push(DecayLine::new(id, s0, 1000.0, lam));
                id += 1;
            }
            // 3 lines with IDENTICAL (s0, t0, lambda) and different IDs
            for _ in 0..3 {
                lines.push(DecayLine::new(id, 7.5, 1000.0, lam));
                id += 1;
            }
        }

        let idx = KineticTopK::build(lines.clone(), 12);
        for &t in &[
            -1e6,
            0.0,
            999.0,
            1000.0,
            1060.0,
            4600.0,
            87_400.0,
            1_000_000.0,
            5e8,
        ] {
            let actual = idx.top_k_at(t, 10);
            let expected = brute_force_top_k(&lines, t, 10);
            assert_top_k_exact(&lines, &actual, &expected, t);
        }
    }

    #[test]
    fn boundary_and_crossover_timestamps() {
        let mut rng = SplitMix64::new(0x00C0_FFEE_1234_5678);
        let mut lines = Vec::with_capacity(200);
        for id in 0..200u64 {
            let log_hl = rng.range_f64(60.0_f64.ln(), (10.0 * 365.25 * 86_400.0_f64).ln());
            let half_life = log_hl.exp();
            let s0 = rng.range_f64(-10.0, 10.0).exp();
            let t0 = rng.range_f64(0.0, 1e6);
            lines.push(DecayLine::from_half_life(id, s0, t0, half_life));
        }

        let idx = KineticTopK::build(lines.clone(), 10);

        // Query at every exact crossover timestamp (and +/- eps around it) across all layers!
        let mut probe_times = vec![-1e9, -1e6, 0.0, 5e5, 1e6, 1e9, 1e12];
        for layer in idx.layers() {
            for &x in layer.crossovers() {
                if x.is_finite() {
                    probe_times.push(x);
                    probe_times.push(f64::from_bits(x.to_bits().wrapping_add(1)));
                    probe_times.push(f64::from_bits(x.to_bits().wrapping_sub(1)));
                    probe_times.push(x - 1e-6);
                    probe_times.push(x + 1e-6);
                }
            }
        }

        for t in probe_times {
            let actual = idx.top_k_at(t, 10);
            let expected = brute_force_top_k(&lines, t, 10);
            assert_top_k_exact(&lines, &actual, &expected, t);
        }
    }

    #[test]
    fn fuzz_1000_random_mixed_halflife_datasets_exact_top_10() {
        let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABE);

        let min_hl_ln = 60.0_f64.ln(); // 1 minute
        let max_hl_ln = (10.0 * 365.25 * 86_400.0_f64).ln(); // 10 years

        // 1,000+ independent random datasets covering mixed half-lives (1 min to 10 years),
        // occasional duplicate lambdas, and diverse query timestamps.
        for trial in 0..1_050usize {
            let n = 15 + (rng.next_u64() as usize % 85); // 15..99 lines per dataset
            let mut lines = Vec::with_capacity(n);

            // Pick a small pool of shared lambdas for 15% of lines to stress duplicate-lambda peeling.
            let shared_lam_a = LN_2 / rng.range_f64(min_hl_ln, max_hl_ln).exp();
            let shared_lam_b = LN_2 / rng.range_f64(min_hl_ln, max_hl_ln).exp();

            for i in 0..n {
                let r = rng.next_u64() % 20;
                let lambda = if r == 0 {
                    shared_lam_a
                } else if r == 1 {
                    shared_lam_b
                } else {
                    LN_2 / rng.range_f64(min_hl_ln, max_hl_ln).exp()
                };
                let s0 = rng.range_f64(-8.0, 12.0).exp();
                let t0 = rng.range_f64(0.0, 10_000_000.0);
                lines.push(DecayLine::new((trial * 1000 + i) as u64, s0, t0, lambda));
            }

            let idx = KineticTopK::build(lines.clone(), 10);

            // Verify 5 distinct query times spanning past, active window, and far future.
            let query_times = [
                -100_000.0,
                rng.range_f64(0.0, 10_000_000.0),
                rng.range_f64(0.0, 10_000_000.0),
                10_000_000.0 + rng.range_f64(0.0, 50_000_000.0),
                500_000_000.0,
            ];

            for &t in &query_times {
                let actual = idx.top_k_at(t, 10);
                let expected = brute_force_top_k(&lines, t, 10);
                assert_top_k_exact(&lines, &actual, &expected, t);

                // Also verify top_1_at agrees with top_k_at(t, 10)[0].
                let top1 = idx.top_1_at(t).unwrap();
                assert_eq!(top1.0.id, actual[0].0.id);
                assert_eq!(top1.1.to_bits(), actual[0].1.to_bits());
            }
        }
    }

    #[test]
    fn large_n_hull_compression_and_exactness() {
        // 50,000 memories with heterogeneous half-lives from 1 minute to 10 years.
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        let min_hl_ln = 60.0_f64.ln();
        let max_hl_ln = (10.0 * 365.25 * 86_400.0_f64).ln();

        let n = 50_000usize;
        let mut lines = Vec::with_capacity(n);
        for id in 0..n as u64 {
            let half_life = rng.range_f64(min_hl_ln, max_hl_ln).exp();
            let s0 = rng.range_f64(-5.0, 10.0).exp();
            let t0 = rng.range_f64(0.0, 31_536_000.0); // 1 year creation window
            lines.push(DecayLine::from_half_life(id, s0, t0, half_life));
        }

        let idx = TropicalDecayIndex::build(lines.clone(), 10);
        assert_eq!(idx.layer_count(), 10);
        // Hull compression: layer-0 hull should be drastically smaller than N.
        assert!(
            idx.layers()[0].len() < 200,
            "expected strong tropical hull compression, got h_0 = {}",
            idx.layers()[0].len()
        );

        for &t in &[
            0.0,
            1_000_000.0,
            15_000_000.0,
            31_536_000.0,
            100_000_000.0,
            1_000_000_000.0,
        ] {
            let actual = idx.top_k_at(t, 10);
            let expected = brute_force_top_k(&lines, t, 10);
            assert_top_k_exact(&lines, &actual, &expected, t);
        }
    }
}

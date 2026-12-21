//! A3 — Time-Invariant Decay Ranking.
//!
//! For exponential decay `score(t) = s0 * exp(-λ * (t - t0))`:
//!   `ln(score(t)) = (ln(s0) + λ * t0) - λ * t`
//!
//! Because `-λ * t` is identical for every memory sharing `λ`, the relative
//! ranking **never changes over time**. Storing the static rank key
//! `r = ln(s0) + λ * (t0 - t_base)` encoded as an order-preserving `u64`
//! reduces "top-K most important right now, with decay" from an `O(N log K)`
//! full rescore to an `O(1)` crystal read.
//!
//! Periodic rebasing shifts `t_base` forward and subtracts `λ * Δt_base` from
//! every stored `r`, preserving exact order and full `f64` precision across
//! multi-decade spans of `t0`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::algebra::{HlcStamp, ValueLocator};

/// Order-preserving IEEE-754 `f64` encoded into `u64`.
///
/// For all finite (non-NaN) `a, b: f64`:
/// `encode_f64_ordered(a) < encode_f64_ordered(b)  <=>  a < b`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RankKey(pub u64);

/// Encodes a finite `f64` into an order-preserving `u64`.
///
/// Panics if `v.is_nan()`.
#[inline]
pub fn encode_f64_ordered(v: f64) -> u64 {
    assert!(!v.is_nan(), "RankKey cannot encode NaN");
    // Normalize -0.0 to +0.0 so -0.0 and +0.0 have identical bit encodings.
    let norm = if v == 0.0 { 0.0 } else { v };
    let bits = norm.to_bits();
    if (bits >> 63) != 0 {
        // Negative: flip all bits so more-negative values sort smaller.
        !bits
    } else {
        // Non-negative: flip sign bit so all non-negatives sort above negatives.
        bits ^ (1u64 << 63)
    }
}

/// Decodes an order-preserving `u64` back into the original `f64`.
#[inline]
pub fn decode_f64_ordered(code: u64) -> f64 {
    let bits = if (code >> 63) != 0 {
        code ^ (1u64 << 63)
    } else {
        !code
    };
    f64::from_bits(bits)
}

impl RankKey {
    /// Bottom sentinel (smaller than any finite `f64`).
    pub const MIN: Self = Self(0);

    #[inline]
    pub fn from_f64(r: f64) -> Self {
        Self(encode_f64_ordered(r))
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        decode_f64_ordered(self.0)
    }
}

/// Per-agent / per-namespace decay configuration (`λ` and current rebase epoch `t_base`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayNamespace {
    /// Decay rate `λ >= 0.0` (e.g., `ln(2) / half_life_secs`).
    lambda: f64,
    /// Current rebase epoch `t_base` (same units as `t0`, e.g., seconds).
    t_base: f64,
}

impl DecayNamespace {
    /// Creates a new decay namespace with decay rate `lambda >= 0.0` and initial `t_base`.
    pub fn new(lambda: f64, t_base: f64) -> Self {
        assert!(
            lambda.is_finite() && lambda >= 0.0,
            "lambda must be finite and >= 0"
        );
        assert!(t_base.is_finite(), "t_base must be finite");
        Self { lambda, t_base }
    }

    /// Convenience constructor from a half-life in seconds (`λ = ln(2) / half_life`).
    pub fn from_half_life(half_life_secs: f64, t_base: f64) -> Self {
        assert!(half_life_secs.is_finite() && half_life_secs > 0.0);
        Self::new(std::f64::consts::LN_2 / half_life_secs, t_base)
    }

    #[inline]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    #[inline]
    pub const fn t_base(&self) -> f64 {
        self.t_base
    }

    /// Computes the time-invariant static rank key `r = ln(s0) + λ * (t0 - t_base)`.
    ///
    /// Requires `s0 > 0.0` and finite `s0, t0`.
    #[inline]
    pub fn rank_key(&self, s0: f64, t0: f64) -> RankKey {
        assert!(s0.is_finite() && s0 > 0.0, "initial importance s0 must be > 0");
        assert!(t0.is_finite(), "timestamp t0 must be finite");
        let r = s0.ln() + self.lambda * (t0 - self.t_base);
        RankKey::from_f64(r)
    }

    /// Evaluates the true decayed score `s0 * exp(-λ * (now - t0))` from a stored `RankKey`.
    #[inline]
    pub fn score_at(&self, rank: RankKey, now: f64) -> f64 {
        let log_score = rank.to_f64() - self.lambda * (now - self.t_base);
        log_score.exp()
    }

    /// Shifts `t_base` to `new_t_base` and rebases a slice of stored `RankKey`s in-place:
    /// `r_new = r_old - λ * (new_t_base - old_t_base)`.
    ///
    /// Strictly order-preserving; keeps `t0 - t_base` bounded so `f64` retains
    /// full significand precision over multi-year lifetimes.
    pub fn rebase(&mut self, new_t_base: f64, keys: &mut [RankKey]) {
        assert!(new_t_base.is_finite(), "new_t_base must be finite");
        let delta = self.lambda * (new_t_base - self.t_base);
        for k in keys.iter_mut() {
            if *k != RankKey::MIN {
                *k = RankKey::from_f64(k.to_f64() - delta);
            }
        }
        self.t_base = new_t_base;
    }

    /// Rebases a single `RankKey` from `old_t_base` to `self.t_base`.
    #[inline]
    pub fn rebase_one(&self, old_t_base: f64, key: RankKey) -> RankKey {
        if key == RankKey::MIN {
            return key;
        }
        let delta = self.lambda * (self.t_base - old_t_base);
        RankKey::from_f64(key.to_f64() - delta)
    }

    /// Explicitly changes `λ` and re-ranks all memories from their original `(s0, t0)`.
    ///
    /// Changing `λ` invalidates static rank order, so callers must invoke this
    /// explicit re-rank path rather than mutating `λ` silently.
    pub fn rerank_with_new_lambda<I>(
        &mut self,
        new_lambda: f64,
        new_t_base: f64,
        items: I,
    ) -> Vec<(RankKey, HlcStamp, ValueLocator)>
    where
        I: IntoIterator<Item = (f64, f64, HlcStamp, ValueLocator)>,
    {
        assert!(new_lambda.is_finite() && new_lambda >= 0.0);
        assert!(new_t_base.is_finite());
        self.lambda = new_lambda;
        self.t_base = new_t_base;
        items
            .into_iter()
            .map(|(s0, t0, stamp, loc)| (self.rank_key(s0, t0), stamp, loc))
            .collect()
    }
}

/// Entry stored inside a `DecayTopK<K>` crystal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DecayTopKEntry {
    pub rank: RankKey,
    pub s0: f64,
    pub t0: f64,
    pub stamp: HlcStamp,
    pub locator: ValueLocator,
}

impl DecayTopKEntry {
    pub const EMPTY: Self = Self {
        rank: RankKey::MIN,
        s0: 0.0,
        t0: 0.0,
        stamp: HlcStamp::ZERO,
        locator: ValueLocator::NONE,
    };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.stamp.is_zero()
    }

    #[inline]
    const fn order_key(self) -> (u64, u64, u64) {
        (self.rank.0, self.stamp.as_u64(), self.locator.0)
    }
}

/// Time-invariant Top-K decay ranking crystal (`O(1)` read, `O(K)` insert, zero heap alloc).
#[derive(Clone, Debug)]
pub struct DecayTopK<const K: usize> {
    ns: DecayNamespace,
    entries: [DecayTopKEntry; K],
}

impl<const K: usize> DecayTopK<K> {
    pub fn new(ns: DecayNamespace) -> Self {
        Self {
            ns,
            entries: [DecayTopKEntry::EMPTY; K],
        }
    }

    #[inline]
    pub const fn namespace(&self) -> &DecayNamespace {
        &self.ns
    }

    /// Inserts a memory with initial importance `s0` at creation time `t0`.
    #[inline]
    pub fn insert(&mut self, s0: f64, t0: f64, stamp: HlcStamp, locator: ValueLocator) -> RankKey {
        let rank = self.ns.rank_key(s0, t0);
        self.insert_ranked(rank, s0, t0, stamp, locator);
        rank
    }

    /// Inserts an already-computed `RankKey` in `O(K)`.
    #[inline]
    pub fn insert_ranked(
        &mut self,
        rank: RankKey,
        s0: f64,
        t0: f64,
        stamp: HlcStamp,
        locator: ValueLocator,
    ) {
        if K == 0 || stamp.is_zero() {
            return;
        }
        let cand = DecayTopKEntry {
            rank,
            s0,
            t0,
            stamp,
            locator,
        };
        let ck = cand.order_key();
        let mut pos = K;
        for (i, &cur) in self.entries.iter().enumerate() {
            if cur.is_empty() {
                pos = i;
                break;
            }
            let cur_k = cur.order_key();
            if ck == cur_k {
                return;
            }
            if ck > cur_k {
                pos = i;
                break;
            }
        }
        if pos < K {
            let mut j = K - 1;
            while j > pos {
                self.entries[j] = self.entries[j - 1];
                j -= 1;
            }
            self.entries[pos] = cand;
        }
    }

    /// Rebases the crystal's `t_base` forward to maintain `f64` precision.
    pub fn rebase(&mut self, new_t_base: f64) {
        let old_base = self.ns.t_base();
        let delta = self.ns.lambda() * (new_t_base - old_base);
        self.ns.t_base = new_t_base;
        for e in &mut self.entries {
            if !e.is_empty() {
                e.rank = RankKey::from_f64(e.rank.to_f64() - delta);
            }
        }
    }

    /// Returns the top-K entries (highest decayed score first) in `O(1)`.
    #[inline]
    pub fn top_k(&self) -> &[DecayTopKEntry] {
        let mut n = 0;
        while n < K && !self.entries[n].is_empty() {
            n += 1;
        }
        &self.entries[..n]
    }

    /// Copies all populated top-K entries into `out` and returns the count copied.
    #[inline]
    pub fn copy_top_k(&self, out: &mut [DecayTopKEntry; K]) -> usize {
        let src = self.top_k();
        let n = src.len();
        out[..n].copy_from_slice(src);
        n
    }

    /// Raw entry array for checkpoint serialization.
    #[inline]
    pub(crate) const fn raw_entries(&self) -> &[DecayTopKEntry; K] {
        &self.entries
    }

    /// Reconstructs a `DecayTopK` directly from checkpointed raw entries.
    #[inline]
    pub(crate) const fn from_raw_entries(ns: DecayNamespace, entries: [DecayTopKEntry; K]) -> Self {
        Self { ns, entries }
    }
}

/// Scalar baseline: rescore all `N` memories at `now` using `s0 * exp(-λ*(now - t0))`
/// and extract top `k` via a min-heap (`O(N log k)`).
pub fn naive_decay_topk(
    items: &[(f64, f64, HlcStamp, ValueLocator)],
    lambda: f64,
    now: f64,
    k: usize,
) -> Vec<(f64, HlcStamp, ValueLocator)> {
    if k == 0 {
        return Vec::new();
    }
    // Min-heap of size k keyed by (order_encoded_score, stamp, locator).
    let mut heap: BinaryHeap<Reverse<(u64, u64, u64)>> = BinaryHeap::with_capacity(k + 1);
    for &(s0, t0, stamp, loc) in items {
        let score = s0 * (-lambda * (now - t0)).exp();
        let key = (encode_f64_ordered(score), stamp.as_u64(), loc.0);
        if heap.len() < k {
            heap.push(Reverse(key));
        } else if let Some(&Reverse(min_k)) = heap.peek()
            && key > min_k
        {
            heap.pop();
            heap.push(Reverse(key));
        }
    }
    let mut out: Vec<(f64, HlcStamp, ValueLocator)> = heap
        .into_iter()
        .map(|Reverse((sc, st, loc))| {
            (
                decode_f64_ordered(sc),
                HlcStamp::from_u64(st),
                ValueLocator(loc),
            )
        })
        .collect();
    // Sort descending by (score, stamp, locator).
    out.sort_by(|a, b| {
        encode_f64_ordered(b.0)
            .cmp(&encode_f64_ordered(a.0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    out
}

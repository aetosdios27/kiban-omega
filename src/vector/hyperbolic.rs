//! Lorentz-Hyperbolic (`H^d`) Vector Index over `TurboQuant + QJL` + Hyperbolic Cone Pruning.
//!
//! Embeds hierarchical data on the upper sheet of the `d`-dimensional Lorentz hyperboloid
//! `H_c^d = { (x_0, x_s) ∈ R × R^d : -x_0^2 + ||x_s||^2 = -1/c, x_0 > 0 }` (isometric to the
//! Poincaré ball `B_c^d` of constant negative curvature `-c`):
//!
//! 1. **Lorentz ↔ Poincaré Isometry & Origin Exponential Map:**
//!    Exact stereographic isometry with safe boundary clamping and bounded hyperbolic radius
//!    to prevent catastrophic cancellation in `f32` Lorentzian inner products.
//! 2. **`HyperbolicIndex` over `TurboQuant + QJL`:**
//!    Stores the spatial coordinates `x_s` in Kiban-Omega's online 2-bit `TurboQuant + 1-bit QJL`
//!    index (`TurboQuantIndex`) while keeping the time/abstraction coordinate `x_0` exact in `f32`,
//!    scoring candidates via `score = q_0 x_0 - <q_s, x_s>_hat` with optional exact Lorentz rerank
//!    and `search_by_abstraction` radius zooming.
//! 3. **`HyperbolicConeIndex` (Exact Branch-and-Bound Pruning):**
//!    Partitions Lorentz points into hierarchical subtree cones with Lorentzian centroids and
//!    exact bounding radii, pruning entire subtrees via the hyperbolic triangle inequality
//!    `d_H(q, x) >= max(0, d_H(q, c) - max_radius(c))` with 100% exact recall.

use std::collections::HashMap;

use crate::simd::vector::dot_f32;
use crate::vector::mobius::sq_diff_f32;
use crate::vector::turboquant::{TurboQuantConfig, TurboQuantIndex};

/// Safety margin away from the Poincaré ball boundary `c * ||u||^2 = 1` to avoid NaN/Inf.
const POINCARE_BOUNDARY_EPS: f32 = 1e-5;

/// Default maximum scaled hyperbolic radius `sqrt(c) * r_max` for [`exp_map_origin`].
/// Bounds `cosh(sqrt(c) * r) <= cosh(6.0) ≈ 201.7` to prevent catastrophic cancellation in `f32`.
pub const DEFAULT_MAX_SCALED_RADIUS: f32 = 6.0;

/// Small additive safety slack on cone bounding radii so floating-point rounding never
/// causes a false branch-and-bound prune.
const CONE_RADIUS_EPS: f32 = 1e-5;

#[inline]
fn validate_curvature(curvature: f32) {
    assert!(
        curvature.is_finite() && curvature > 0.0,
        "curvature must be finite and strictly positive (got {curvature})"
    );
}

// ---------------------------------------------------------------------------
// 1. Lorentz Hyperboloid & Poincaré Ball Isometry
// ---------------------------------------------------------------------------

/// Maps a point `u` in the Poincaré ball `B_c^d` (`||u|| < 1/sqrt(c)`) onto the upper sheet
/// of the Lorentz hyperboloid `H_c^d`, returning `(x_0, x_s)` with `x_0 = sqrt(1/c + ||x_s||^2)`.
///
/// Points on or outside the boundary `||u|| >= 1/sqrt(c)` are safely clamped inside the ball
/// so the output is always finite and free of `NaN`/`Inf`.
pub fn poincare_to_lorentz(u: &[f32], curvature: f32) -> (f32, Vec<f32>) {
    validate_curvature(curvature);
    let norm_sq = dot_f32(u, u);
    let max_c_norm_sq = 1.0 - POINCARE_BOUNDARY_EPS;
    let c_norm_sq = curvature * norm_sq;

    let (scale_u, effective_c_norm_sq) = if c_norm_sq > max_c_norm_sq {
        let clamped_norm = (max_c_norm_sq / curvature).sqrt();
        let norm = norm_sq.sqrt().max(1e-12);
        (clamped_norm / norm, max_c_norm_sq)
    } else {
        (1.0, c_norm_sq)
    };

    let denom = (1.0 - effective_c_norm_sq).max(POINCARE_BOUNDARY_EPS);
    let factor = (2.0 * scale_u) / denom;
    let xs: Vec<f32> = u.iter().map(|&v| v * factor).collect();
    let xs_norm_sq = dot_f32(&xs, &xs);
    let x0 = (1.0 / curvature + xs_norm_sq).sqrt();
    (x0, xs)
}

/// Maps a point `(x_0, x_s)` on the upper sheet of the Lorentz hyperboloid `H_c^d`
/// back to the Poincaré ball `B_c^d`: `u = x_s / (1 + sqrt(c) * x_0)`.
pub fn lorentz_to_poincare(x0: f32, xs: &[f32], curvature: f32) -> Vec<f32> {
    validate_curvature(curvature);
    let sqrt_c = curvature.sqrt();
    let denom = (1.0 + sqrt_c * x0).max(1e-12);
    let inv = 1.0 / denom;
    xs.iter().map(|&v| v * inv).collect()
}

/// Exponential map at the hyperboloid origin `o = (1/sqrt(c), 0, ..., 0)` with an explicit
/// upper bound `max_scaled_radius` on `sqrt(c) * ||tangent||`.
pub fn exp_map_origin_clamped(
    tangent: &[f32],
    curvature: f32,
    max_scaled_radius: f32,
) -> (f32, Vec<f32>) {
    validate_curvature(curvature);
    assert!(
        max_scaled_radius.is_finite() && max_scaled_radius > 0.0,
        "max_scaled_radius must be finite and positive"
    );
    let sqrt_c = curvature.sqrt();
    let norm_sq = dot_f32(tangent, tangent);
    let norm = norm_sq.sqrt();
    if norm < 1e-7 {
        let xs = tangent.to_vec();
        let x0 = (1.0 / curvature + dot_f32(&xs, &xs)).sqrt();
        return (x0, xs);
    }

    let max_r = max_scaled_radius / sqrt_c;
    let r = norm.min(max_r);
    let sr = sqrt_c * r;
    let factor = sr.sinh() / (sqrt_c * norm);
    let xs: Vec<f32> = tangent.iter().map(|&v| v * factor).collect();
    let x0 = (1.0 / curvature + dot_f32(&xs, &xs)).sqrt();
    (x0, xs)
}

/// Exponential map at the origin `o = (1/sqrt(c), 0, ..., 0)` mapping a Euclidean tangent vector
/// onto the Lorentz hyperboloid `H_c^d`, clamped to [`DEFAULT_MAX_SCALED_RADIUS`] to prevent
/// catastrophic cancellation.
pub fn exp_map_origin(tangent: &[f32], curvature: f32) -> (f32, Vec<f32>) {
    exp_map_origin_clamped(tangent, curvature, DEFAULT_MAX_SCALED_RADIUS)
}

/// Minkowski / Lorentzian inner product: `<x, y>_L = -x_0 * y_0 + <x_s, y_s>`.
#[inline]
pub fn lorentz_inner(x0: f32, xs: &[f32], y0: f32, ys: &[f32]) -> f32 {
    assert_eq!(
        xs.len(),
        ys.len(),
        "lorentz spatial dimension mismatch ({} vs {})",
        xs.len(),
        ys.len()
    );
    -x0 * y0 + dot_f32(xs, ys)
}

/// Geodesic distance on the Lorentz hyperboloid `H_c^d`:
/// `d_L(x, y) = (1 / sqrt(c)) * acosh(max(1.0, -c * <x, y>_L))`.
#[inline]
pub fn lorentz_distance(x0: f32, xs: &[f32], y0: f32, ys: &[f32], curvature: f32) -> f32 {
    validate_curvature(curvature);
    let inner = lorentz_inner(x0, xs, y0, ys);
    let arg = (-curvature * inner).max(1.0);
    arg.acosh() / curvature.sqrt()
}

/// Geodesic distance in the Poincaré ball `B_c^d` of constant negative curvature `-c`.
pub fn poincare_distance(u: &[f32], v: &[f32], curvature: f32) -> f32 {
    validate_curvature(curvature);
    assert_eq!(
        u.len(),
        v.len(),
        "poincare dimension mismatch ({} vs {})",
        u.len(),
        v.len()
    );
    let u_sq = dot_f32(u, u);
    let v_sq = dot_f32(v, v);
    let mut diff_sq = 0.0f32;
    for (&a, &b) in u.iter().zip(v.iter()) {
        let d = a - b;
        diff_sq += d * d;
    }
    let denom = ((1.0 - curvature * u_sq) * (1.0 - curvature * v_sq)).max(POINCARE_BOUNDARY_EPS);
    let arg = (1.0 + (2.0 * curvature * diff_sq) / denom).max(1.0);
    arg.acosh() / curvature.sqrt()
}

/// Hyperbolic radius (abstraction / hierarchy depth coordinate) from the origin:
/// `R(x) = acosh(max(1.0, sqrt(c) * x_0)) / sqrt(c)`.
#[inline]
pub fn hyperbolic_radius(x0: f32, curvature: f32) -> f32 {
    validate_curvature(curvature);
    let sqrt_c = curvature.sqrt();
    (sqrt_c * x0).max(1.0).acosh() / sqrt_c
}

#[inline]
fn distance_from_positive_score(score: f32, curvature: f32) -> f32 {
    (curvature * score).max(1.0).acosh() / curvature.sqrt()
}

// ---------------------------------------------------------------------------
// 2. HyperbolicConfig, HyperbolicHit & HyperbolicIndex
// ---------------------------------------------------------------------------

/// Configuration for [`HyperbolicIndex`].
#[derive(Clone, Copy, Debug)]
pub struct HyperbolicConfig {
    /// Spatial dimension `d` of `H_c^d`.
    pub dim: usize,
    /// Positive curvature parameter `c` (sectional curvature is `-c`).
    pub curvature: f32,
    /// Stage-1 scalar quantization bits for the inner [`TurboQuantIndex`] (`1..=4`).
    pub stage1_bits: u8,
    /// Enable Stage-2 1-bit QJL unbiased residual sketch in the inner [`TurboQuantIndex`].
    pub enable_qjl: bool,
    /// Store exact `f32` spatial vectors for optional exact Lorentz reranking.
    pub store_exact: bool,
    /// Maximum scaled hyperbolic radius `sqrt(c) * r_max` for tangent insertions.
    pub max_scaled_radius: f32,
    /// Deterministic PRNG seed for FWHT orthogonal rotations.
    pub seed: u64,
}

impl HyperbolicConfig {
    /// Creates a default configuration (`curvature = 1.0`, 2-bit TurboQuant + 1-bit QJL, exact rerank enabled).
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            curvature: 1.0,
            stage1_bits: 2,
            enable_qjl: true,
            store_exact: true,
            max_scaled_radius: DEFAULT_MAX_SCALED_RADIUS,
            seed: 0x4859_5045_5242_0001,
        }
    }

    pub fn with_curvature(mut self, curvature: f32) -> Self {
        validate_curvature(curvature);
        self.curvature = curvature;
        self
    }

    pub fn with_stage1_bits(mut self, bits: u8) -> Self {
        assert!(matches!(bits, 1..=4), "stage1_bits must be 1, 2, 3, or 4");
        self.stage1_bits = bits;
        self
    }

    pub fn with_qjl(mut self, enable_qjl: bool) -> Self {
        self.enable_qjl = enable_qjl;
        self
    }

    pub fn with_store_exact(mut self, store_exact: bool) -> Self {
        self.store_exact = store_exact;
        self
    }

    pub fn with_max_scaled_radius(mut self, max_scaled_radius: f32) -> Self {
        assert!(
            max_scaled_radius.is_finite() && max_scaled_radius > 0.0,
            "max_scaled_radius must be finite and positive"
        );
        self.max_scaled_radius = max_scaled_radius;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Search hit returned by [`HyperbolicIndex`] and [`HyperbolicConeIndex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperbolicHit {
    pub id: u64,
    /// Hyperbolic geodesic distance `d_L(q, x)`.
    pub distance: f32,
    /// Negative Lorentz inner product `q_0 * x_0 - <q_s, x_s>` (smaller is closer).
    pub score: f32,
    /// Hyperbolic abstraction radius `R(x)` of this point.
    pub radius: f32,
}

/// Lorentz-Hyperbolic (`H_c^d`) vector index backed by [`TurboQuantIndex`] for spatial coordinates.
///
/// The codes are of coordinates as large as `sinh(radius)`, and so is their error. For neighbours far
/// from the origin use [`MobiusConeIndex`](super::mobius::MobiusConeIndex), which finds almost all of
/// them where this finds one in ten, and also works beyond [`DEFAULT_MAX_SCALED_RADIUS`].
#[derive(Clone, Debug)]
pub struct HyperbolicIndex {
    cfg: HyperbolicConfig,
    tq: TurboQuantIndex,
    slot_ids: Vec<u64>,
    live: Vec<bool>,
    x0: Vec<f32>,
    radii: Vec<f32>,
    exact_xs: Vec<Vec<f32>>,
    id_to_slot: HashMap<u64, usize>,
    live_count: usize,
    /// The live slots by radius, for searches in a narrow band of radii: bucket after bucket
    /// covers the next part of the radii, in no order within. So a band can be counted without
    /// reading it, and a slot comes and goes in constant time.
    by_radius: Vec<Vec<u32>>,
    /// Where in its bucket each live slot is.
    bucket_pos: Vec<u32>,
}

const RADIUS_BUCKETS: usize = 256;

/// A band with up to one in so many of the vectors is searched by comparing all of them exactly,
/// without a look at the quantized ones, which cannot be limited to a band. Each exact comparison
/// costs more: with 768 dimensions the two are even at about one in 12.
const NARROW_BAND: usize = 14;

impl HyperbolicIndex {
    pub fn new(cfg: HyperbolicConfig) -> Self {
        validate_curvature(cfg.curvature);
        let mut tq_cfg = TurboQuantConfig::new(cfg.dim, cfg.stage1_bits, cfg.enable_qjl);
        tq_cfg.seed = cfg.seed;
        Self {
            cfg,
            tq: TurboQuantIndex::new(tq_cfg),
            slot_ids: Vec::new(),
            live: Vec::new(),
            x0: Vec::new(),
            radii: Vec::new(),
            exact_xs: Vec::new(),
            id_to_slot: HashMap::new(),
            live_count: 0,
            by_radius: vec![Vec::new(); RADIUS_BUCKETS],
            bucket_pos: Vec::new(),
        }
    }

    #[inline]
    pub fn config(&self) -> HyperbolicConfig {
        self.cfg
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.cfg.dim
    }

    #[inline]
    pub fn curvature(&self) -> f32 {
        self.cfg.curvature
    }

    /// Inserts or updates a point `(x_0, x_s)` directly on the Lorentz hyperboloid `H_c^d`.
    pub fn insert_lorentz(&mut self, id: u64, x0: f32, xs: &[f32]) {
        assert_eq!(
            xs.len(),
            self.cfg.dim,
            "hyperbolic spatial dimension mismatch"
        );
        let radius = hyperbolic_radius(x0, self.cfg.curvature);
        self.tq.upsert(id, xs);

        let slot = self.id_to_slot.get(&id).copied().unwrap_or(self.slot_ids.len());
        if slot < self.slot_ids.len() {
            if self.live[slot] {
                self.leave_bucket(slot);
            } else {
                self.live[slot] = true;
                self.live_count += 1;
            }
            self.x0[slot] = x0;
            self.radii[slot] = radius;
            if self.cfg.store_exact {
                self.exact_xs[slot].clear();
                self.exact_xs[slot].extend_from_slice(xs);
            }
        } else {
            self.slot_ids.push(id);
            self.live.push(true);
            self.x0.push(x0);
            self.radii.push(radius);
            self.bucket_pos.push(0);
            if self.cfg.store_exact {
                self.exact_xs.push(xs.to_vec());
            }
            self.id_to_slot.insert(id, slot);
            self.live_count += 1;
        }
        let bucket = self.bucket_of(radius);
        self.bucket_pos[slot] = self.by_radius[bucket].len() as u32;
        self.by_radius[bucket].push(slot as u32);
    }

    /// Never less for a larger radius.
    #[inline]
    fn bucket_of(&self, radius: f32) -> usize {
        let part = radius * self.cfg.curvature.sqrt() / self.cfg.max_scaled_radius;
        ((part * RADIUS_BUCKETS as f32) as usize).min(RADIUS_BUCKETS - 1)
    }

    fn leave_bucket(&mut self, slot: usize) {
        let bucket = self.bucket_of(self.radii[slot]);
        let pos = self.bucket_pos[slot];
        self.by_radius[bucket].swap_remove(pos as usize);
        if let Some(&moved) = self.by_radius[bucket].get(pos as usize) {
            self.bucket_pos[moved as usize] = pos;
        }
    }

    /// Inserts or updates a point `u` given in the Poincaré ball `B_c^d`.
    pub fn insert_poincare(&mut self, id: u64, u: &[f32]) {
        assert_eq!(u.len(), self.cfg.dim, "poincare dimension mismatch");
        let (x0, xs) = poincare_to_lorentz(u, self.cfg.curvature);
        self.insert_lorentz(id, x0, &xs);
    }

    /// Inserts or updates a Euclidean tangent vector `v` at the origin via [`exp_map_origin`].
    ///
    /// If `abstraction_radius` is `Some(r)`, `v` is rescaled to hyperbolic radius `r` (clamped
    /// to `max_scaled_radius / sqrt(c)`) before applying the exponential map.
    pub fn insert_tangent(&mut self, id: u64, v: &[f32], abstraction_radius: Option<f32>) {
        assert_eq!(v.len(), self.cfg.dim, "tangent dimension mismatch");
        let (x0, xs) = match abstraction_radius {
            Some(r) => {
                let r_clamped = r.max(0.0);
                let norm = dot_f32(v, v).sqrt();
                if norm < 1e-12 || r_clamped == 0.0 {
                    (1.0 / self.cfg.curvature.sqrt(), vec![0.0f32; self.cfg.dim])
                } else {
                    let scale = r_clamped / norm;
                    let scaled: Vec<f32> = v.iter().map(|&x| x * scale).collect();
                    exp_map_origin_clamped(
                        &scaled,
                        self.cfg.curvature,
                        self.cfg.max_scaled_radius,
                    )
                }
            }
            None => exp_map_origin_clamped(v, self.cfg.curvature, self.cfg.max_scaled_radius),
        };
        self.insert_lorentz(id, x0, &xs);
    }

    /// `O(1)` tombstone delete matching [`TurboQuantIndex::delete`].
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(&slot) = self.id_to_slot.get(&id)
            && self.live[slot]
        {
            self.live[slot] = false;
            self.live_count -= 1;
            self.leave_bucket(slot);
            self.tq.delete(id);
            return true;
        }
        false
    }

    /// Top-`k` nearest neighbor search on `H_c^d` using `TurboQuant + QJL` spatial inner-product
    /// estimation (`score = q_0 * x_0 - <q_s, x_s>_hat`) and optional exact Lorentz reranking
    /// over the top `rerank_candidates` slots.
    ///
    /// `rerank_candidates` is a number of slots and not a multiple of `k`: with 4 and `k = 10`, ten
    /// are chosen by their codes and then only sorted.
    pub fn search_lorentz(
        &self,
        q0: f32,
        qs: &[f32],
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        self.search_filtered(q0, qs, k, rerank_candidates, None)
    }

    /// Convenience wrapper searching from a Poincaré ball query `u`.
    pub fn search_poincare(
        &self,
        u: &[f32],
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        let (q0, qs) = poincare_to_lorentz(u, self.cfg.curvature);
        self.search_lorentz(q0, &qs, k, rerank_candidates)
    }

    /// Abstraction-zoom search: returns top-`k` nearest Lorentz neighbors whose hyperbolic radius
    /// lies within `[min_radius, max_radius]`.
    ///
    /// Exact if the index stores exact vectors and at most a fourteenth of them, or `4 * k`, are
    /// in the band. The time is then that of the band and not of the whole index.
    pub fn search_by_abstraction(
        &self,
        q0: f32,
        qs: &[f32],
        min_radius: f32,
        max_radius: f32,
        k: usize,
    ) -> Vec<HyperbolicHit> {
        if min_radius > max_radius {
            return Vec::new();
        }
        let rerank_k = if self.cfg.store_exact { k.saturating_mul(4) } else { 0 };
        if self.cfg.store_exact
            && let Some(slots) =
                self.slots_in_band(min_radius, max_radius, rerank_k.max(self.live_count / NARROW_BAND))
        {
            assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
            return nearest(slots.into_iter().map(|slot| self.exact_hit(q0, qs, slot)).collect(), k);
        }
        self.search_filtered(q0, qs, k, rerank_k, Some((min_radius, max_radius)))
    }

    /// The live slots with a radius in the band, or `None` if there are more than `most`.
    fn slots_in_band(&self, min_radius: f32, max_radius: f32, most: usize) -> Option<Vec<usize>> {
        // Like the comparisons below, take a limit that is NaN for none.
        let first = self.bucket_of(min_radius);
        let last = if max_radius.is_nan() { RADIUS_BUCKETS - 1 } else { self.bucket_of(max_radius) };
        // Only the outer two buckets can have slots outside of the band.
        let inner = self.by_radius.get(first + 1..last).unwrap_or_default();
        if inner.iter().map(Vec::len).sum::<usize>() > most {
            return None;
        }
        let mut slots = Vec::new();
        for &slot in self.by_radius[first..=last].iter().flatten() {
            let r = self.radii[slot as usize];
            if r < min_radius || r > max_radius {
                continue;
            }
            if slots.len() == most {
                return None;
            }
            slots.push(slot as usize);
        }
        Some(slots)
    }

    fn exact_hit(&self, q0: f32, qs: &[f32], slot: usize) -> HyperbolicHit {
        let score = -lorentz_inner(q0, qs, self.x0[slot], &self.exact_xs[slot]);
        HyperbolicHit {
            id: self.slot_ids[slot],
            distance: distance_from_positive_score(score, self.cfg.curvature),
            score,
            radius: self.radii[slot],
        }
    }

    fn search_filtered(
        &self,
        q0: f32,
        qs: &[f32],
        k: usize,
        rerank_candidates: usize,
        radius_band: Option<(f32, f32)>,
    ) -> Vec<HyperbolicHit> {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        if k == 0 || self.live_count == 0 {
            return Vec::new();
        }

        let do_exact_rerank = self.cfg.store_exact && rerank_candidates > 0;
        let cand_k = if do_exact_rerank {
            rerank_candidates.max(k)
        } else {
            k
        };

        let pq = self.tq.prepare_query(qs);
        let spatial_dots = self.tq.score_all_stage1_prepared(&pq);
        debug_assert_eq!(spatial_dots.len(), self.slot_ids.len());

        let stage1_k = if self.cfg.enable_qjl {
            cand_k.saturating_mul(4).max(64)
        } else {
            cand_k
        };
        let flush_len = stage1_k.saturating_mul(2) + 64;
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(flush_len.min(self.live_count) + 1);
        let mut max_cand_score = f32::INFINITY;

        if let Some((min_r, max_r)) = radius_band {
            for (slot, &est_spatial_dot) in spatial_dots.iter().enumerate() {
                if !self.live[slot] {
                    continue;
                }
                let r = self.radii[slot];
                if r < min_r || r > max_r {
                    continue;
                }
                let score = q0 * self.x0[slot] - est_spatial_dot;
                if cands.len() < stage1_k || score < max_cand_score {
                    cands.push((slot as u32, score));
                    if cands.len() >= flush_len {
                        cands.select_nth_unstable_by(stage1_k - 1, |a, b| a.1.total_cmp(&b.1));
                        cands.truncate(stage1_k);
                        max_cand_score = cands
                            .iter()
                            .map(|x| x.1)
                            .fold(f32::NEG_INFINITY, f32::max);
                    }
                }
            }
        } else {
            for (slot, &est_spatial_dot) in spatial_dots.iter().enumerate() {
                if !self.live[slot] {
                    continue;
                }
                let score = q0 * self.x0[slot] - est_spatial_dot;
                if cands.len() < stage1_k || score < max_cand_score {
                    cands.push((slot as u32, score));
                    if cands.len() >= flush_len {
                        cands.select_nth_unstable_by(stage1_k - 1, |a, b| a.1.total_cmp(&b.1));
                        cands.truncate(stage1_k);
                        max_cand_score = cands
                            .iter()
                            .map(|x| x.1)
                            .fold(f32::NEG_INFINITY, f32::max);
                    }
                }
            }
        }

        if self.cfg.enable_qjl {
            if cands.len() > stage1_k {
                cands.select_nth_unstable_by(stage1_k - 1, |a, b| a.1.total_cmp(&b.1));
                cands.truncate(stage1_k);
            }
            // Stage-2 unbiased QJL residual correction on top FastScan shortlist.
            for (slot_u32, score) in &mut cands {
                let slot = *slot_u32 as usize;
                *score -= self.tq.qjl_correction_slot(slot, &pq);
            }
        }

        if cands.len() > cand_k {
            cands.select_nth_unstable_by(cand_k - 1, |a, b| a.1.total_cmp(&b.1));
            cands.truncate(cand_k);
        }

        let curvature = self.cfg.curvature;
        let hits: Vec<HyperbolicHit> = if do_exact_rerank {
            cands.into_iter().map(|(slot, _)| self.exact_hit(q0, qs, slot as usize)).collect()
        } else {
            cands
                .into_iter()
                .map(|(slot_u32, score)| {
                    let slot = slot_u32 as usize;
                    HyperbolicHit {
                        id: self.slot_ids[slot],
                        distance: distance_from_positive_score(score, curvature),
                        score,
                        radius: self.radii[slot],
                    }
                })
                .collect()
        };

        nearest(hits, k)
    }
}

/// The `k` nearest of `hits`, nearest first.
fn nearest(mut hits: Vec<HyperbolicHit>, k: usize) -> Vec<HyperbolicHit> {
    let order = |a: &HyperbolicHit, b: &HyperbolicHit| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.score.total_cmp(&b.score))
            .then_with(|| a.id.cmp(&b.id))
    };
    if k < hits.len() {
        hits.select_nth_unstable_by(k, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
    hits
}

// ---------------------------------------------------------------------------
// 3. Hyperbolic Cone Branch-and-Bound Index
// ---------------------------------------------------------------------------

/// Pruning statistics returned alongside exact search results by [`HyperbolicConeIndex`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConeSearchStats {
    pub cones_checked: usize,
    pub cones_pruned: usize,
    pub vectors_scanned: usize,
    pub total_vectors: usize,
}

/// A single hyperbolic subtree cone storing its centroid (both Lorentz and Polar),
/// exact bounding radius, radial span, and member vector indices.
#[derive(Clone, Debug)]
pub struct HyperbolicCone {
    pub c0: f32,
    pub cs: Vec<f32>,
    pub max_radius: f32,
    pub members: Vec<usize>,
    /// Scaled polar centroid `(r_c, sinh(r_c), u_c)` for cancellation-free `f32` Haversine.
    c_r: f32,
    c_sinh: f32,
    c_u: Vec<f32>,
    /// `[min_r, max_r]` scaled radial span for `O(1)` radial pruning.
    r_span: [f32; 2],
}

/// Exact branch-and-bound Hyperbolic cone index partitioning points into hierarchical
/// subtree cones and pruning via the hyperbolic triangle inequality and `O(1)` radial bounds,
/// evaluated via the cancellation-free `f32` Hyperbolic Haversine identity.
#[derive(Clone, Debug)]
pub struct HyperbolicConeIndex {
    dim: usize,
    curvature: f32,
    num_cones: usize,
    ids: Vec<u64>,
    x0: Vec<f32>,
    xs: Vec<Vec<f32>>,
    radii: Vec<f32>,
    /// Scaled polar radius `sqrt(c) * r` and `sinh(sqrt(c) * r)` + unit directions in `f32`.
    scaled_r: Vec<f32>,
    sinh_r: Vec<f32>,
    units: Vec<Vec<f32>>,
    cones: Vec<HyperbolicCone>,
    built: bool,
}

#[inline]
fn lorentz_to_polar_f32(xs: &[f32], sqrt_c: f32) -> (f32, f32, Vec<f32>) {
    let norm = xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    let rho = norm * f64::from(sqrt_c);
    if norm == 0.0 || rho == 0.0 {
        return (0.0, 0.0, vec![0.0; xs.len()]);
    }
    let r = rho.asinh() as f32;
    let s = rho as f32;
    let inv = 1.0 / norm;
    let u = xs.iter().map(|&v| (f64::from(v) * inv) as f32).collect();
    (r, s, u)
}

#[inline]
fn hav_f32(rq: f32, sq: f32, uq: &[f32], rx: f32, sx: f32, ux: &[f32]) -> f32 {
    let dr = (0.5 * (rq - rx)).sinh();
    dr * dr + 0.25 * sq * sx * sq_diff_f32(uq, ux)
}

impl HyperbolicConeIndex {
    pub fn new(dim: usize, curvature: f32, num_cones: usize) -> Self {
        validate_curvature(curvature);
        assert!(num_cones >= 1, "num_cones must be at least 1");
        Self {
            dim,
            curvature,
            num_cones,
            ids: Vec::new(),
            x0: Vec::new(),
            xs: Vec::new(),
            radii: Vec::new(),
            scaled_r: Vec::new(),
            sinh_r: Vec::new(),
            units: Vec::new(),
            cones: Vec::new(),
            built: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn cones(&self) -> &[HyperbolicCone] {
        &self.cones
    }

    /// Inserts a Lorentz point `(x_0, x_s)`. Call [`Self::build`] after batch insertions
    /// to partition points into cones for branch-and-bound pruning.
    pub fn insert_lorentz(&mut self, id: u64, x0: f32, xs: &[f32]) {
        assert_eq!(xs.len(), self.dim, "cone spatial dimension mismatch");
        let sqrt_c = self.curvature.sqrt();
        let (sr, sh, u) = lorentz_to_polar_f32(xs, sqrt_c);
        self.ids.push(id);
        self.x0.push(x0);
        self.xs.push(xs.to_vec());
        self.radii.push(sr / sqrt_c);
        self.scaled_r.push(sr);
        self.sinh_r.push(sh);
        self.units.push(u);
        self.built = false;
    }

    /// Inserts a point given in the Poincaré ball `B_c^d`.
    pub fn insert_poincare(&mut self, id: u64, u: &[f32]) {
        let (x0, xs) = poincare_to_lorentz(u, self.curvature);
        self.insert_lorentz(id, x0, &xs);
    }

    /// Partitions all inserted points into up to `num_cones` tight hyperbolic cones using
    /// deterministic farthest-first seeding followed by Polar Haversine Lloyd refinement.
    pub fn build(&mut self) {
        let n = self.ids.len();
        self.cones.clear();
        if n == 0 {
            self.built = true;
            return;
        }

        let k = self.num_cones.min(n);
        let sqrt_c = self.curvature.sqrt();

        // 1. Deterministic farthest-first traversal via cancellation-free Haversine.
        let mut c_r: Vec<f32> = Vec::with_capacity(k);
        let mut c_s: Vec<f32> = Vec::with_capacity(k);
        let mut c_u: Vec<Vec<f32>> = Vec::with_capacity(k);
        c_r.push(self.scaled_r[0]);
        c_s.push(self.sinh_r[0]);
        c_u.push(self.units[0].clone());

        let mut min_hav = vec![f32::INFINITY; n];
        for _ in 1..k {
            let last = c_r.len() - 1;
            let mut farthest_idx = 0usize;
            let mut farthest_h = -1.0f32;
            for i in 0..n {
                let h = hav_f32(
                    self.scaled_r[i],
                    self.sinh_r[i],
                    &self.units[i],
                    c_r[last],
                    c_s[last],
                    &c_u[last],
                );
                if h < min_hav[i] {
                    min_hav[i] = h;
                }
                if min_hav[i] > farthest_h {
                    farthest_h = min_hav[i];
                    farthest_idx = i;
                }
            }
            c_r.push(self.scaled_r[farthest_idx]);
            c_s.push(self.sinh_r[farthest_idx]);
            c_u.push(self.units[farthest_idx].clone());
        }

        // 2. Polar Lloyd refinement iterations (cancellation-free at any depth).
        let mut assignments = vec![0usize; n];
        const MAX_ITERS: usize = 8;
        for _ in 0..MAX_ITERS {
            let mut changed = false;
            for i in 0..n {
                let mut best_c = 0usize;
                let mut best_h = f32::INFINITY;
                for ci in 0..k {
                    let h = hav_f32(
                        self.scaled_r[i],
                        self.sinh_r[i],
                        &self.units[i],
                        c_r[ci],
                        c_s[ci],
                        &c_u[ci],
                    );
                    if h < best_h {
                        best_h = h;
                        best_c = ci;
                    }
                }
                if assignments[i] != best_c {
                    assignments[i] = best_c;
                    changed = true;
                }
            }

            if !changed {
                break;
            }

            let mut sum_r = vec![0.0f64; k];
            let mut sum_u = vec![vec![0.0f64; self.dim]; k];
            let mut counts = vec![0usize; k];
            for i in 0..n {
                let ci = assignments[i];
                counts[ci] += 1;
                sum_r[ci] += f64::from(self.scaled_r[i]);
                if self.scaled_r[i] > 0.0 {
                    for d in 0..self.dim {
                        sum_u[ci][d] += f64::from(self.units[i][d]);
                    }
                }
            }

            for ci in 0..k {
                if counts[ci] == 0 {
                    continue;
                }
                let mean_r = sum_r[ci] / counts[ci] as f64;
                let norm = sum_u[ci].iter().map(|&v| v * v).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for d in 0..self.dim {
                        c_u[ci][d] = (sum_u[ci][d] * inv) as f32;
                    }
                    let mut half_var = 0.0f64;
                    for i in 0..n {
                        if assignments[i] == ci {
                            half_var += if self.scaled_r[i] > 0.0 {
                                0.5 * f64::from(sq_diff_f32(&self.units[i], &c_u[ci]))
                            } else {
                                1.0
                            };
                        }
                    }
                    half_var /= counts[ci] as f64;
                    let r_new = crate::vector::mobius::frechet_centroid_radius(mean_r, half_var) as f32;
                    c_r[ci] = r_new;
                    c_s[ci] = r_new.sinh();
                } else {
                    c_r[ci] = 0.0;
                    c_s[ci] = 0.0;
                    c_u[ci].fill(0.0);
                }
            }
        }

        // 3. Final assignment, radial span, and exact bounding radius per non-empty cone.
        let mut members_by_cone: Vec<Vec<usize>> = vec![Vec::new(); k];
        for i in 0..n {
            let mut best_c = 0usize;
            let mut best_h = f32::INFINITY;
            for ci in 0..k {
                let h = hav_f32(
                    self.scaled_r[i],
                    self.sinh_r[i],
                    &self.units[i],
                    c_r[ci],
                    c_s[ci],
                    &c_u[ci],
                );
                if h < best_h {
                    best_h = h;
                    best_c = ci;
                }
            }
            members_by_cone[best_c].push(i);
        }

        for (ci, members) in members_by_cone.into_iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let mut max_r = 0.0f32;
            let mut r_min = f32::INFINITY;
            let mut r_max = f32::NEG_INFINITY;
            for &idx in &members {
                let h = hav_f32(
                    c_r[ci],
                    c_s[ci],
                    &c_u[ci],
                    self.scaled_r[idx],
                    self.sinh_r[idx],
                    &self.units[idx],
                );
                let d = 2.0 * h.max(0.0).sqrt().asinh() / sqrt_c;
                if d > max_r {
                    max_r = d;
                }
                r_min = r_min.min(self.scaled_r[idx]);
                r_max = r_max.max(self.scaled_r[idx]);
            }
            let cs: Vec<f32> = c_u[ci].iter().map(|&v| v * (c_s[ci] / sqrt_c)).collect();
            let c0 = c_r[ci].cosh() / sqrt_c;
            self.cones.push(HyperbolicCone {
                c0,
                cs,
                max_radius: max_r + CONE_RADIUS_EPS,
                members,
                c_r: c_r[ci],
                c_sinh: c_s[ci],
                c_u: c_u[ci].clone(),
                r_span: [r_min, r_max],
            });
        }

        self.built = true;
    }

    /// Exact branch-and-bound top-`k` search using the hyperbolic triangle inequality and `O(1)`
    /// radial pruning, evaluated via cancellation-free `f32` Hyperbolic Haversine.
    pub fn search_lorentz(
        &self,
        _q0: f32,
        qs: &[f32],
        k: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        assert_eq!(qs.len(), self.dim, "cone query spatial dimension mismatch");
        let total_vectors = self.ids.len();
        if k == 0 || total_vectors == 0 {
            return (
                Vec::new(),
                ConeSearchStats {
                    cones_checked: 0,
                    cones_pruned: 0,
                    vectors_scanned: 0,
                    total_vectors,
                },
            );
        }

        let sqrt_c = self.curvature.sqrt();
        let (rq, sq, uq) = lorentz_to_polar_f32(qs, sqrt_c);

        if !self.built || self.cones.is_empty() {
            let mut hits: Vec<HyperbolicHit> = (0..total_vectors)
                .map(|idx| {
                    let h = hav_f32(rq, sq, &uq, self.scaled_r[idx], self.sinh_r[idx], &self.units[idx]);
                    HyperbolicHit {
                        id: self.ids[idx],
                        distance: 2.0 * h.max(0.0).sqrt().asinh() / sqrt_c,
                        score: (1.0 + 2.0 * h) / self.curvature,
                        radius: self.radii[idx],
                    }
                })
                .collect();
            hits.sort_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then_with(|| a.score.total_cmp(&b.score))
                    .then_with(|| a.id.cmp(&b.id))
            });
            hits.truncate(k);
            return (
                hits,
                ConeSearchStats {
                    cones_checked: 0,
                    cones_pruned: 0,
                    vectors_scanned: total_vectors,
                    total_vectors,
                },
            );
        }

        // Compute combined triangle-inequality + radial lower bound for every cone, visit best-first.
        let mut cone_order: Vec<(usize, f32)> = self
            .cones
            .iter()
            .enumerate()
            .map(|(ci, cone)| {
                let h_qc = hav_f32(rq, sq, &uq, cone.c_r, cone.c_sinh, &cone.c_u);
                let d_qc = 2.0 * h_qc.max(0.0).sqrt().asinh() / sqrt_c;
                let rad_gap = if rq < cone.r_span[0] {
                    (cone.r_span[0] - rq) / sqrt_c
                } else if rq > cone.r_span[1] {
                    (rq - cone.r_span[1]) / sqrt_c
                } else {
                    0.0
                };
                let lb = (d_qc - cone.max_radius).max(rad_gap);
                (ci, lb)
            })
            .collect();
        cone_order.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut top: Vec<HyperbolicHit> = Vec::with_capacity(k + 1);
        let mut tau_dist = f32::INFINITY;
        let mut tau_hav = f32::INFINITY;
        let mut stats = ConeSearchStats {
            cones_checked: 0,
            cones_pruned: 0,
            vectors_scanned: 0,
            total_vectors,
        };

        for (pos, &(ci, lb)) in cone_order.iter().enumerate() {
            if top.len() == k && lb > tau_dist {
                stats.cones_pruned += cone_order.len() - pos;
                break;
            }
            stats.cones_checked += 1;
            let cone = &self.cones[ci];
            for &idx in &cone.members {
                // O(1) per-point radial prune before touching vector coordinates.
                let dr = (0.5 * (rq - self.scaled_r[idx])).sinh();
                let rad_term = dr * dr;
                if top.len() == k && rad_term > tau_hav {
                    continue;
                }
                stats.vectors_scanned += 1;
                let h = rad_term + 0.25 * sq * self.sinh_r[idx] * sq_diff_f32(&uq, &self.units[idx]);
                if top.len() < k || h < tau_hav {
                    let distance = 2.0 * h.max(0.0).sqrt().asinh() / sqrt_c;
                    let score = (1.0 + 2.0 * h) / self.curvature;
                    let hit = HyperbolicHit {
                        id: self.ids[idx],
                        distance,
                        score,
                        radius: self.radii[idx],
                    };
                    top.push(hit);
                    top.sort_by(|a, b| {
                        a.distance
                            .total_cmp(&b.distance)
                            .then_with(|| a.score.total_cmp(&b.score))
                            .then_with(|| a.id.cmp(&b.id))
                    });
                    if top.len() > k {
                        top.pop();
                    }
                    if top.len() == k {
                        tau_dist = top[k - 1].distance;
                        let half = 0.5 * sqrt_c * tau_dist;
                        tau_hav = half.sinh().powi(2);
                    }
                }
            }
        }

        (top, stats)
    }
}

// ---------------------------------------------------------------------------
// 4. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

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
        fn next_f32(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
        }
        fn next_normal(&mut self) -> f32 {
            let mut s = 0.0f32;
            for _ in 0..12 {
                s += self.next_f32();
            }
            s - 6.0
        }
        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| self.next_normal()).collect();
            let n = dot_f32(&v, &v).sqrt().max(1e-12);
            for x in &mut v {
                *x /= n;
            }
            v
        }
    }

    #[test]
    fn poincare_lorentz_isometry_round_trip_and_distance() {
        let mut rng = Rng(0x150A_E731_CAFE_BABE);
        let dim = 32usize;

        for &c in &[0.5f32, 1.0, 2.5] {
            let max_r = 0.85 / c.sqrt();
            let mut pts_b = Vec::new();
            let mut pts_l = Vec::new();

            for _ in 0..40 {
                let dir = rng.unit_vec(dim);
                let r = rng.next_f32() * max_r;
                let u: Vec<f32> = dir.iter().map(|&x| x * r).collect();
                let (x0, xs) = poincare_to_lorentz(&u, c);

                // Upper sheet invariant: -x0^2 + ||xs||^2 == -1/c
                let sheet_err = (lorentz_inner(x0, &xs, x0, &xs) + 1.0 / c).abs();
                assert!(sheet_err < 1e-4, "sheet error too large: {sheet_err}");

                // Round-trip: lorentz_to_poincare(poincare_to_lorentz(u)) ≈ u
                let u_rt = lorentz_to_poincare(x0, &xs, c);
                for (&a, &b) in u.iter().zip(u_rt.iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "round-trip mismatch: {a} vs {b} (c={c})"
                    );
                }

                pts_b.push(u);
                pts_l.push((x0, xs));
            }

            // Exact distance isometry: d_B(u, v) == d_L(phi(u), phi(v)) to < 1e-4
            for i in 0..pts_b.len() {
                for j in (i + 1)..pts_b.len() {
                    let db = poincare_distance(&pts_b[i], &pts_b[j], c);
                    let dl = lorentz_distance(
                        pts_l[i].0,
                        &pts_l[i].1,
                        pts_l[j].0,
                        &pts_l[j].1,
                        c,
                    );
                    assert!(
                        (db - dl).abs() < 1e-4,
                        "isometry distance mismatch at c={c}: d_B={db}, d_L={dl}"
                    );
                }
            }
        }

        // Boundary safety: ||u|| >= 1/sqrt(c) must not produce NaN or Inf.
        let boundary = vec![10.0f32; dim];
        let (x0, xs) = poincare_to_lorentz(&boundary, 1.0);
        assert!(x0.is_finite() && x0 >= 1.0);
        assert!(xs.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn lorentz_distance_metric_axioms_and_exp_map() {
        let mut rng = Rng(0x781A_A61E_1234_5678);
        let dim = 24usize;
        let c = 1.0f32;

        let mut pts = Vec::new();
        for _ in 0..30 {
            let dir = rng.unit_vec(dim);
            let r = rng.next_f32() * 3.5;
            let tangent: Vec<f32> = dir.iter().map(|&x| x * r).collect();
            let (x0, xs) = exp_map_origin(&tangent, c);
            let measured_r = hyperbolic_radius(x0, c);
            assert!(
                (measured_r - r).abs() < 1e-3,
                "exp_map_origin radius mismatch: expected {r}, got {measured_r}"
            );
            pts.push((x0, xs));
        }

        // Non-negativity, symmetry, and triangle inequality
        for i in 0..pts.len() {
            let d_ii = lorentz_distance(pts[i].0, &pts[i].1, pts[i].0, &pts[i].1, c);
            assert!((0.0..1e-2).contains(&d_ii), "d(x, x) = {d_ii}");
            for j in 0..pts.len() {
                let d_ij = lorentz_distance(pts[i].0, &pts[i].1, pts[j].0, &pts[j].1, c);
                let d_ji = lorentz_distance(pts[j].0, &pts[j].1, pts[i].0, &pts[i].1, c);
                assert!(d_ij >= 0.0);
                assert!((d_ij - d_ji).abs() < 1e-4);
                for k in 0..pts.len() {
                    let d_ik = lorentz_distance(pts[i].0, &pts[i].1, pts[k].0, &pts[k].1, c);
                    let d_jk = lorentz_distance(pts[j].0, &pts[j].1, pts[k].0, &pts[k].1, c);
                    assert!(
                        d_ik <= d_ij + d_jk + 1e-3,
                        "triangle inequality violated: {d_ik} > {d_ij} + {d_jk}"
                    );
                }
            }
        }

        // Huge tangent norm is clamped cleanly (no NaN/Inf).
        let huge = vec![1_000.0f32; dim];
        let (x0, xs) = exp_map_origin(&huge, c);
        assert!(x0.is_finite() && xs.iter().all(|v| v.is_finite()));
        assert!(hyperbolic_radius(x0, c) <= DEFAULT_MAX_SCALED_RADIUS / c.sqrt() + 1e-2);
    }

    /// Generates a synthetic 4-level hierarchical tree embedded on the Lorentz hyperboloid `H_1^d`.
    /// Level 0 (roots): r ≈ 0.6, Level 1: r ≈ 1.4, Level 2: r ≈ 2.2, Level 3 (leaves): r ≈ 3.0.
    fn build_synthetic_4_level_tree(
        dim: usize,
        seed: u64,
    ) -> Vec<(u64, f32, Vec<f32>, usize)> {
        let mut rng = Rng(seed);
        let c = 1.0f32;
        let level_radii = [0.6f32, 1.4, 2.2, 3.0];
        let branching = [4usize, 4, 4, 4]; // 4 + 16 + 64 + 256 = 340 nodes

        let mut nodes: Vec<(u64, f32, Vec<f32>, usize)> = Vec::new();
        let mut next_id = 1u64;

        // Track unit directions per parent node
        let mut prev_dirs: Vec<Vec<f32>> = Vec::new();

        // Level 0: well-separated roots
        for _ in 0..branching[0] {
            let dir = rng.unit_vec(dim);
            let r = level_radii[0] + (rng.next_f32() - 0.5) * 0.1;
            let tang: Vec<f32> = dir.iter().map(|&x| x * r).collect();
            let (x0, xs) = exp_map_origin(&tang, c);
            nodes.push((next_id, x0, xs, 0));
            prev_dirs.push(dir);
            next_id += 1;
        }

        // Levels 1..=3: perturb parent direction and push outward in hyperbolic radius
        for level in 1..4usize {
            let mut curr_dirs = Vec::new();
            let noise_scale = 0.45f32 / (level as f32);
            for p_dir in &prev_dirs {
                for _ in 0..branching[level] {
                    let noise = rng.unit_vec(dim);
                    let mut child_dir: Vec<f32> = p_dir
                        .iter()
                        .zip(noise.iter())
                        .map(|(&p, &n)| p + noise_scale * n)
                        .collect();
                    let norm = dot_f32(&child_dir, &child_dir).sqrt().max(1e-12);
                    for v in &mut child_dir {
                        *v /= norm;
                    }
                    let r = level_radii[level] + (rng.next_f32() - 0.5) * 0.15;
                    let tang: Vec<f32> = child_dir.iter().map(|&x| x * r).collect();
                    let (x0, xs) = exp_map_origin(&tang, c);
                    nodes.push((next_id, x0, xs, level));
                    curr_dirs.push(child_dir);
                    next_id += 1;
                }
            }
            prev_dirs = curr_dirs;
        }

        nodes
    }

    #[test]
    fn hyperbolic_index_recall_at_10_on_4_level_tree_and_abstraction_zoom() {
        let dim = 64usize;
        let c = 1.0f32;
        let nodes = build_synthetic_4_level_tree(dim, 0x78EE_41E0_0001);

        let cfg = HyperbolicConfig::new(dim)
            .with_curvature(c)
            .with_stage1_bits(2)
            .with_qjl(true)
            .with_store_exact(true);
        let mut index = HyperbolicIndex::new(cfg);

        for &(id, x0, ref xs, _) in &nodes {
            index.insert_lorentz(id, x0, xs);
        }
        assert_eq!(index.len(), nodes.len());

        // Evaluate Recall@10 across 40 queries sampled from all levels (perturbed slightly)
        let mut rng = Rng(0x90E8_1E50_4321);
        let k = 10usize;
        let rerank_candidates = 64usize;
        let num_queries = 40usize;
        let mut total_hits = 0usize;

        for qi in 0..num_queries {
            let &(_, bx0, ref bxs, _) = &nodes[(qi * 7) % nodes.len()];
            let base_u = lorentz_to_poincare(bx0, bxs, c);
            let noise = rng.unit_vec(dim);
            let q_u: Vec<f32> = base_u
                .iter()
                .zip(noise.iter())
                .map(|(&u, &n)| u + 0.02 * n)
                .collect();
            let (q0, qs) = poincare_to_lorentz(&q_u, c);

            // Ground-truth exact top-k
            let mut truth: Vec<(u64, f32)> = nodes
                .iter()
                .map(|&(id, x0, ref xs, _)| (id, lorentz_distance(q0, &qs, x0, xs, c)))
                .collect();
            truth.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let truth_ids: Vec<u64> = truth.into_iter().take(k).map(|(id, _)| id).collect();

            let approx = index.search_lorentz(q0, &qs, k, rerank_candidates);
            assert_eq!(approx.len(), k);
            let hits = approx.iter().filter(|h| truth_ids.contains(&h.id)).count();
            total_hits += hits;
        }

        let recall = total_hits as f64 / (num_queries * k) as f64;
        assert!(
            recall >= 0.90,
            "HyperbolicIndex Recall@10 too low: {recall:.4} (expected >= 0.90)"
        );

        // Verify search_by_abstraction returns ONLY points inside the requested radius band
        let &(_, q0, ref qs, _) = nodes.last().unwrap();
        let zoom_hits = index.search_by_abstraction(q0, qs, 0.3, 1.1, 10);
        assert!(!zoom_hits.is_empty());
        for h in &zoom_hits {
            assert!(
                h.radius >= 0.3 && h.radius <= 1.1,
                "abstraction zoom returned radius {} outside [0.3, 1.1]",
                h.radius
            );
        }

        // Verify insert_tangent with explicit abstraction_radius and O(1) delete
        let dir = rng.unit_vec(dim);
        index.insert_tangent(999_999, &dir, Some(1.75));
        assert_eq!(index.len(), nodes.len() + 1);
        let tangent_hits = index.search_by_abstraction(q0, qs, 1.70, 1.80, 50);
        assert!(tangent_hits.iter().any(|h| h.id == 999_999));
        assert!(index.delete(999_999));
        assert_eq!(index.len(), nodes.len());
    }

    #[test]
    fn a_narrow_band_gives_the_exact_neighbours_after_moves_and_deletes() {
        let (dim, n) = (24usize, 3000u64);
        let mut rng = Rng(0x5EED_0BAD_F00D);
        let mut index = HyperbolicIndex::new(HyperbolicConfig::new(dim));
        let mut live: std::collections::BTreeMap<u64, (f32, Vec<f32>)> = Default::default();
        // Radii in steps, so that many are equal and band limits hit them exactly.
        for step in 0..3 * n {
            let id = (step * 7919) % n;
            if step >= n && step % 3 == 0 {
                assert_eq!(index.delete(id), live.remove(&id).is_some());
                continue;
            }
            let r = 0.05 * ((step * 31) % 80) as f32;
            let v: Vec<f32> = rng.unit_vec(dim).iter().map(|x| x * r).collect();
            let (x0, xs) = exp_map_origin(&v, 1.0);
            index.insert_lorentz(id, x0, &xs);
            live.insert(id, (x0, xs));
        }
        assert_eq!(index.len(), live.len());
        let radius = |step: u32| hyperbolic_radius(exp_map_origin(&[0.05 * step as f32], 1.0).0, 1.0);
        // Too few for `k`, one radius, a few radii, all up to and all from some radius.
        let bands = [
            (radius(20) + 1e-3, radius(21) - 1e-3),
            (-1.0, -0.5),
            (-1.0, 0.0),
            (radius(40) - 1e-3, radius(40) + 1e-3),
            (radius(10) - 1e-3, radius(14) + 1e-3),
            (-1.0, radius(4)),
            (f32::NAN, radius(4)),
            (radius(76), f32::INFINITY),
            (radius(76), f32::NAN),
        ];
        for q in 0..20 {
            let v: Vec<f32> = rng.unit_vec(dim).iter().map(|x| x * 0.2 * q as f32).collect();
            let (q0, qs) = exp_map_origin(&v, 1.0);
            for (low, high) in bands {
                let mut want: Vec<(f32, f32, u64)> = live
                    .iter()
                    .map(|(&id, (x0, xs))| (hyperbolic_radius(*x0, 1.0), id, x0, xs))
                    .filter(|p| (low.is_nan() || p.0 >= low) && (high.is_nan() || p.0 <= high))
                    .map(|(_, id, x0, xs)| {
                        (lorentz_distance(q0, &qs, *x0, xs, 1.0), -lorentz_inner(q0, &qs, *x0, xs), id)
                    })
                    .collect();
                want.sort_by(|a, b| a.partial_cmp(b).unwrap());
                want.truncate(10);
                let got: Vec<_> = index
                    .search_by_abstraction(q0, &qs, low, high, 10)
                    .iter()
                    .map(|h| (h.distance, h.score, h.id))
                    .collect();
                assert_eq!(got, want, "query {q}, band {low}..{high}");
            }
        }
    }

    #[test]
    fn hyperbolic_cone_index_exact_recall_and_genuine_pruning() {
        let dim = 32usize;
        let c = 1.0f32;
        let nodes = build_synthetic_4_level_tree(dim, 0xC0AE_5EED_9999);

        let mut cone_idx = HyperbolicConeIndex::new(dim, c, 16);
        for &(id, x0, ref xs, _) in &nodes {
            cone_idx.insert_lorentz(id, x0, xs);
        }
        cone_idx.build();
        assert!(!cone_idx.cones().is_empty());

        let k = 10usize;
        let mut total_scanned = 0usize;
        let mut total_possible = 0usize;
        let mut total_pruned_cones = 0usize;

        // Test 30 leaf/branch queries against brute-force ground truth
        for qi in 0..30usize {
            let &(_, q0, ref qs, _) = &nodes[nodes.len() - 1 - qi * 5];

            // Ground truth via exact f64 Haversine (zero f32 Minkowski cancellation).
            let qs64: Vec<f64> = qs.iter().map(|&v| f64::from(v)).collect();
            let mut truth: Vec<(u64, f32)> = nodes
                .iter()
                .map(|&(id, _x0, ref xs, _)| {
                    let xs64: Vec<f64> = xs.iter().map(|&v| f64::from(v)).collect();
                    (id, crate::vector::mobius::lorentz_distance_f64(&qs64, &xs64, f64::from(c)) as f32)
                })
                .collect();
            truth.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            truth.truncate(k);

            let (hits, stats) = cone_idx.search_lorentz(q0, qs, k);
            assert_eq!(hits.len(), k);
            assert_eq!(stats.total_vectors, nodes.len());

            // Exact 100% recall vs brute-force
            for (h, &(tid, tdist)) in hits.iter().zip(truth.iter()) {
                assert_eq!(
                    h.id, tid,
                    "cone index missed exact neighbor at query {qi}: got {} (d={}), expected {} (d={})",
                    h.id, h.distance, tid, tdist
                );
                assert!((h.distance - tdist).abs() < 1e-5);
            }

            total_scanned += stats.vectors_scanned;
            total_possible += stats.total_vectors;
            total_pruned_cones += stats.cones_pruned;
        }

        assert!(
            total_pruned_cones > 0,
            "expected HyperbolicConeIndex to prune cones"
        );
        assert!(
            total_scanned < total_possible,
            "expected genuine pruning speedup: vectors_scanned ({total_scanned}) < total_vectors ({total_possible})"
        );
    }
}

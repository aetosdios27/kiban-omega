//! Accelerator's Vector Reflection — Orthogonal Subspace Deflation & Semantic Negation (`(I - P_U) q`).
//!
//! Provides numerically stable linear-algebra primitives (twice-orthogonalized Modified
//! Gram–Schmidt, orthogonal subspace projection, and Householder reflection), zero-latency
//! semantic negation ([`NegatedQuery`] / [`negate_concepts`]), and an Orthogonal Subspace
//! Deflation reranker ([`deflate_select`] / [`deflate_rerank_ids`]) that eliminates
//! near-duplicate collapse in multi-fact retrieval.

/// Default numerical tolerance for norm/collinearity checks.
pub const DEFAULT_EPS: f32 = 1e-6;

/// Minimum internal floor used when a caller supplies a non-positive or non-finite epsilon.
const MIN_EPS: f32 = 1e-12;

// ---------------------------------------------------------------------------
// Core Linear Algebra Primitives (zero-alloc helpers + allocating API)
// ---------------------------------------------------------------------------

/// Computes the Euclidean inner product `<a, b>` using `f64` accumulation for stability.
///
/// If the slices differ in length, iterates over the shared prefix `a.len().min(b.len())`.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc as f32
}

/// Computes the squared Euclidean norm `||v||^2` using `f64` accumulation.
#[inline]
pub fn l2_norm_sq(v: &[f32]) -> f32 {
    let mut acc = 0.0_f64;
    for &x in v {
        let xf = x as f64;
        acc += xf * xf;
    }
    acc as f32
}

/// Computes the Euclidean norm `||v||_2` using `f64` accumulation.
#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    let mut acc = 0.0_f64;
    for &x in v {
        let xf = x as f64;
        acc += xf * xf;
    }
    acc.sqrt() as f32
}

/// Zero-alloc in-place axpy update: `target[i] -= coeff * basis_vec[i]`.
#[inline]
pub fn subtract_scaled_in_place(target: &mut [f32], basis_vec: &[f32], coeff: f32) {
    if coeff == 0.0 || !coeff.is_finite() {
        return;
    }
    let c = coeff as f64;
    for (t, &b) in target.iter_mut().zip(basis_vec.iter()) {
        *t = (*t as f64 - c * (b as f64)) as f32;
    }
}

/// Zero-alloc in-place L2 normalization.
///
/// If `||v||_2 > eps` (and finite), divides `v` by its norm and returns the original norm.
/// Otherwise zeros `v` cleanly and returns `0.0` (never produces `NaN`).
#[inline]
pub fn normalize_in_place(v: &mut [f32], eps: f32) -> f32 {
    let tol = sanitize_eps(eps, MIN_EPS);
    let norm = l2_norm(v);
    if norm > tol && norm.is_finite() {
        let inv = 1.0_f64 / (norm as f64);
        for x in v.iter_mut() {
            *x = ((*x as f64) * inv) as f32;
        }
        norm
    } else {
        v.fill(0.0);
        0.0
    }
}

/// Zero-alloc in-place projection onto the orthogonal complement of an orthonormal `basis`:
/// `v <- (I - P_U) v = v - sum_i <v, u_i> u_i`.
///
/// Performs two Modified Gram–Schmidt passes ("twice is enough") so residual inner products
/// against `basis` remain near machine epsilon even when `v` is nearly collinear with `span(U)`.
pub fn project_out_in_place(v: &mut [f32], basis: &[Vec<f32>]) {
    let dim = v.len();
    if dim == 0 || basis.is_empty() {
        return;
    }
    for _pass in 0..2 {
        for u in basis {
            if u.len() != dim {
                continue;
            }
            let coeff = dot(v, u);
            subtract_scaled_in_place(v, u, coeff);
        }
    }
}

/// Zero-alloc in-place Householder reflection across the hyperplane orthogonal to `normal`:
/// `v <- v - 2 (<v, n> / ||n||^2) n`.
///
/// If `normal` is zero, non-finite, or has a different length from `v`, leaves `v` unchanged.
pub fn householder_reflect_in_place(v: &mut [f32], normal: &[f32]) {
    if v.is_empty() || v.len() != normal.len() {
        return;
    }
    let norm_sq = l2_norm_sq_f64(normal);
    if norm_sq <= (MIN_EPS as f64) * (MIN_EPS as f64) || !norm_sq.is_finite() {
        return;
    }
    let vn = dot_f64(v, normal);
    let factor = 2.0 * (vn / norm_sq);
    if !factor.is_finite() {
        return;
    }
    for (vi, &ni) in v.iter_mut().zip(normal.iter()) {
        *vi = (*vi as f64 - factor * (ni as f64)) as f32;
    }
}

/// Constructs an orthonormal basis `U` spanning the input `vectors` using twice-orthogonalized
/// Modified Gram–Schmidt (Kahan–Parlett reorthogonalization).
///
/// Vectors whose residual norm after orthogonalization is `<= eps` (zero or linearly dependent
/// vectors), or whose dimension mismatches the first non-empty vector, are discarded.
pub fn orthonormalize_basis(vectors: &[&[f32]], eps: f32) -> Vec<Vec<f32>> {
    let tol = sanitize_eps(eps, MIN_EPS);
    let dim = match vectors.iter().find(|v| !v.is_empty()) {
        Some(v) => v.len(),
        None => return Vec::new(),
    };

    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(vectors.len().min(dim));
    for &vec in vectors {
        if vec.len() != dim || !vec.iter().all(|x| x.is_finite()) {
            continue;
        }
        let mut candidate = vec.to_vec();
        if try_append_orthonormal(&mut basis, &mut candidate, tol) && basis.len() == dim {
            break;
        }
    }
    basis
}

/// Projects `query` onto the orthogonal complement of the orthonormal `basis`:
/// `q_perp = q - sum_i <q, u_i> u_i`, then renormalizes to unit length if `||q_perp|| > eps`.
///
/// If `query` lies completely inside `span(basis)` (or is zero), returns a zero vector of length
/// `query.len()` cleanly without `NaN`.
pub fn project_out_subspace(query: &[f32], basis: &[Vec<f32>]) -> Vec<f32> {
    if query.is_empty() {
        return Vec::new();
    }
    let q_norm = l2_norm(query);
    if q_norm <= DEFAULT_EPS || !q_norm.is_finite() {
        return vec![0.0; query.len()];
    }

    let mut q_perp = query.to_vec();
    project_out_in_place(&mut q_perp, basis);

    let tol = (DEFAULT_EPS * q_norm).max(DEFAULT_EPS);
    normalize_in_place(&mut q_perp, tol);
    q_perp
}

/// Computes the Householder reflection of `v` across the hyperplane with normal `normal`:
/// `v' = v - 2 (<v, n> / ||n||^2) n`.
///
/// Reflection is an isometric involution: `householder_reflect(&householder_reflect(v, n), n) ≈ v`
/// and `||v'||_2 ≈ ||v||_2`. If `normal` is zero or mismatched in length, returns `v.to_vec()`.
pub fn householder_reflect(v: &[f32], normal: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    householder_reflect_in_place(&mut out, normal);
    out
}

// ---------------------------------------------------------------------------
// Zero-Latency Semantic Negation
// ---------------------------------------------------------------------------

/// A query vector projected onto the orthogonal complement of a concept subspace.
///
/// Any vector `c` in `span(forbidden_basis)` satisfies `<negated.vector, c> == 0` up to
/// floating-point precision, erasing the forbidden subspace's inner-product contribution
/// with zero extra latency at scan time. (Note: orthogonal projection removes positive
/// scoring along `span(U)` rather than hard-filtering documents that contain `c` alongside
/// other matching components; use [`NegatedQuery::score_with_penalty`] for active penalty.)
#[derive(Debug, Clone, PartialEq)]
pub struct NegatedQuery {
    /// Unit-normalized projected query `(I - P_U) q / ||(I - P_U) q||`, or zero vector if `q`
    /// lies completely within the forbidden subspace.
    pub vector: Vec<f32>,
    /// Orthonormal basis `U` spanning the forbidden concepts.
    pub forbidden_basis: Vec<Vec<f32>>,
    /// Fraction of query energy (`||q_perp||^2 / ||q||^2`) retained after negation, in `[0, 1]`.
    pub retained_energy: f32,
}

impl NegatedQuery {
    /// Builds a [`NegatedQuery`] using [`DEFAULT_EPS`].
    pub fn new(query: &[f32], forbidden: &[&[f32]]) -> Self {
        Self::with_eps(query, forbidden, DEFAULT_EPS)
    }

    /// Builds a [`NegatedQuery`] with a custom orthonormalization tolerance `eps`.
    pub fn with_eps(query: &[f32], forbidden: &[&[f32]], eps: f32) -> Self {
        let tol = sanitize_eps(eps, DEFAULT_EPS);
        let forbidden_basis = orthonormalize_basis(forbidden, tol);

        if query.is_empty() {
            return Self {
                vector: Vec::new(),
                forbidden_basis,
                retained_energy: 0.0,
            };
        }

        let q_norm = l2_norm(query);
        if q_norm <= tol || !q_norm.is_finite() {
            return Self {
                vector: vec![0.0; query.len()],
                forbidden_basis,
                retained_energy: 0.0,
            };
        }

        let mut q_perp = query.to_vec();
        project_out_in_place(&mut q_perp, &forbidden_basis);

        let perp_tol = (tol * q_norm).max(tol);
        let perp_norm = normalize_in_place(&mut q_perp, perp_tol);
        let retained_energy = if perp_norm > 0.0 {
            let ratio = (perp_norm as f64) / (q_norm as f64);
            (ratio * ratio).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        Self {
            vector: q_perp,
            forbidden_basis,
            retained_energy,
        }
    }

    /// Returns the negated query vector slice.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.vector
    }

    /// Returns `true` when `query` lay completely inside the forbidden subspace (or was zero).
    #[inline]
    pub fn is_collapsed(&self) -> bool {
        self.retained_energy == 0.0
    }

    /// Dimension of the orthonormalized forbidden subspace.
    #[inline]
    pub fn subspace_dim(&self) -> usize {
        self.forbidden_basis.len()
    }

    /// Computes `<self.vector, candidate>`.
    #[inline]
    pub fn score(&self, candidate: &[f32]) -> f32 {
        dot(&self.vector, candidate)
    }

    /// Computes `<self.vector, candidate> - penalty * ||P_U candidate||_2`, actively penalizing
    /// documents with strong projection onto the forbidden subspace `span(U)`.
    #[inline]
    pub fn score_with_penalty(&self, candidate: &[f32], penalty: f32) -> f32 {
        let base = dot(&self.vector, candidate);
        if penalty <= 0.0 || self.forbidden_basis.is_empty() {
            return base;
        }
        let mut proj_sq = 0.0f64;
        for u in &self.forbidden_basis {
            let p = f64::from(dot(candidate, u));
            proj_sq += p * p;
        }
        base - penalty * (proj_sq.sqrt() as f32)
    }
}

/// Projects `query` onto the orthogonal complement of `forbidden` concepts and renormalizes.
///
/// Convenience wrapper around [`NegatedQuery::new`] returning just the negated query vector,
/// ready to pass directly into `TurboQuant` FastScan or exact inner-product search.
pub fn negate_concepts(query: &[f32], forbidden: &[&[f32]]) -> Vec<f32> {
    NegatedQuery::new(query, forbidden).vector
}

// ---------------------------------------------------------------------------
// Orthogonal Subspace Deflation Reranker
// ---------------------------------------------------------------------------

/// Configuration for [`deflate_select`] and [`deflate_rerank_ids`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeflationConfig {
    /// Deflation strength `alpha` in `(0.0, 1.0]`:
    /// - `1.0`: full Orthogonal Matching Pursuit / Gram–Schmidt deflation (`q <- (I - P_U) q`)
    /// - `< 1.0`: soft deflation (`q <- (I - alpha * P_U) q`) trading off relevance vs. diversity
    pub deflation_strength: f32,
    /// Additive weight for the candidate's `base_score` (e.g., RRF, BM25, or HippoRAG PPR).
    /// Set to `0.0` for pure orthogonal subspace deflation over dense vectors.
    pub base_score_weight: f32,
    /// Collinearity / zero-norm tolerance for incremental basis orthogonalization.
    pub eps: f32,
}

impl Default for DeflationConfig {
    fn default() -> Self {
        Self {
            deflation_strength: 1.0,
            base_score_weight: 0.0,
            eps: DEFAULT_EPS,
        }
    }
}

impl DeflationConfig {
    /// Sets `deflation_strength`, clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.deflation_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Sets `base_score_weight` for combining with lexical/graph/RRF scores.
    #[inline]
    pub fn with_base_score_weight(mut self, weight: f32) -> Self {
        self.base_score_weight = if weight.is_finite() { weight } else { 0.0 };
        self
    }

    /// Sets the numerical tolerance `eps`.
    #[inline]
    pub fn with_eps(mut self, eps: f32) -> Self {
        self.eps = sanitize_eps(eps, DEFAULT_EPS);
        self
    }
}

/// A single item selected by [`deflate_select`] or [`deflate_rerank_ids`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeflatedHit {
    /// Candidate identifier.
    pub id: u64,
    /// Combined selection score at the step this candidate was picked
    /// (`marginal_gain + base_score_weight * base_score`).
    pub score: f32,
    /// Residual query inner product `<q_residual, x_hat>` (marginal semantic gain).
    pub marginal_gain: f32,
    /// Original cosine similarity `<q_hat, x_hat>` prior to deflation.
    pub original_similarity: f32,
}

/// Reranks and selects up to `k` diverse, relevant candidates using Orthogonal Subspace Deflation.
///
/// Each candidate tuple is `(id, vector, base_score)`. At every step `t`:
/// 1. Scores every unselected candidate by `<q_residual, x_hat> + base_score_weight * base_score`.
/// 2. Selects the highest-scoring candidate.
/// 3. Incrementally extends an orthonormal basis `U_t = span{x_1, ..., x_t}` via twice-orthogonalized
///    Modified Gram–Schmidt and updates `q_residual = (I - alpha * P_{U_t}) q_hat` without drift.
pub fn deflate_select(
    query: &[f32],
    candidates: &[(u64, &[f32], f32)],
    k: usize,
    config: DeflationConfig,
) -> Vec<DeflatedHit> {
    let target_k = k.min(candidates.len());
    if target_k == 0 || query.is_empty() {
        return Vec::new();
    }

    let dim = query.len();
    let eps = sanitize_eps(config.eps, DEFAULT_EPS);
    let alpha = if config.deflation_strength.is_finite() {
        config.deflation_strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let base_weight = if config.base_score_weight.is_finite() {
        config.base_score_weight
    } else {
        0.0
    };

    let mut q_hat = query.to_vec();
    normalize_in_place(&mut q_hat, eps);

    // Precompute inverse norms and original cosine similarities for all candidates.
    let mut inv_norms = Vec::with_capacity(candidates.len());
    let mut orig_sims = Vec::with_capacity(candidates.len());
    for &(_, vec, _) in candidates {
        if vec.len() == dim && vec.iter().all(|x| x.is_finite()) {
            let norm = l2_norm(vec);
            if norm > eps && norm.is_finite() {
                let inv = 1.0 / norm;
                let sim = dot(&q_hat, vec) * inv;
                inv_norms.push(inv);
                orig_sims.push(sim);
            } else {
                inv_norms.push(0.0);
                orig_sims.push(0.0);
            }
        } else {
            inv_norms.push(0.0);
            orig_sims.push(0.0);
        }
    }

    let mut selected = vec![false; candidates.len()];
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(target_k.min(dim));
    let mut q_res = q_hat.clone();
    let mut scratch_perp = vec![0.0_f32; dim];
    let mut results = Vec::with_capacity(target_k);

    for _step in 0..target_k {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_gain = 0.0_f32;

        for (i, &(_, vec, base_score)) in candidates.iter().enumerate() {
            if selected[i] {
                continue;
            }
            let inv = inv_norms[i];
            let gain = if inv > 0.0 {
                dot(&q_res, vec) * inv
            } else {
                0.0
            };
            let b_score = if base_score.is_finite() {
                base_score
            } else {
                0.0
            };
            let score = gain + base_weight * b_score;

            if best_idx.is_none() || score > best_score {
                best_idx = Some(i);
                best_score = score;
                best_gain = gain;
            }
        }

        let Some(idx) = best_idx else {
            break;
        };
        selected[idx] = true;

        let (id, vec, _) = candidates[idx];
        results.push(DeflatedHit {
            id,
            score: best_score,
            marginal_gain: best_gain,
            original_similarity: orig_sims[idx],
        });

        // No need to update the basis/residual after the final selection.
        if results.len() == target_k || alpha == 0.0 {
            continue;
        }

        if inv_norms[idx] > 0.0 && basis.len() < dim {
            let mut basis_vec = vec.to_vec();
            if try_append_orthonormal(&mut basis, &mut basis_vec, eps) {
                // Recompute q_res = (I - alpha * P_U) q_hat from q_hat to avoid cumulative drift.
                scratch_perp.copy_from_slice(&q_hat);
                project_out_in_place(&mut scratch_perp, &basis);
                if alpha >= 1.0 {
                    q_res.copy_from_slice(&scratch_perp);
                } else {
                    let one_minus_alpha = 1.0 - alpha;
                    for ((qr, &qh), &qp) in q_res
                        .iter_mut()
                        .zip(q_hat.iter())
                        .zip(scratch_perp.iter())
                    {
                        *qr = one_minus_alpha * qh + alpha * qp;
                    }
                }
            }
        }
    }

    results
}

/// Ergonomic wrapper around [`deflate_select`] for `(id, vector)` candidate pools without
/// external base scores (e.g., direct integration with `CognitiveStore`).
pub fn deflate_rerank_ids(
    query: &[f32],
    candidates: &[(u64, &[f32])],
    k: usize,
    config: DeflationConfig,
) -> Vec<DeflatedHit> {
    let wrapped: Vec<(u64, &[f32], f32)> = candidates
        .iter()
        .map(|&(id, vec)| (id, vec, 0.0))
        .collect();
    deflate_select(query, &wrapped, k, config)
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_eps(eps: f32, fallback: f32) -> f32 {
    if eps.is_finite() && eps > 0.0 {
        eps.max(MIN_EPS)
    } else {
        fallback
    }
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc
}

#[inline]
fn l2_norm_sq_f64(v: &[f32]) -> f64 {
    let mut acc = 0.0_f64;
    for &x in v {
        let xf = x as f64;
        acc += xf * xf;
    }
    acc
}

/// Twice-orthogonalizes `candidate` against `basis`, normalizes it if its residual norm
/// exceeds `tol`, and appends it to `basis`. Returns `true` if a new basis vector was added.
fn try_append_orthonormal(basis: &mut Vec<Vec<f32>>, candidate: &mut Vec<f32>, tol: f32) -> bool {
    let orig_norm = l2_norm(candidate);
    if orig_norm <= tol || !orig_norm.is_finite() {
        return false;
    }
    project_out_in_place(candidate, basis);
    let eff_tol = (tol * orig_norm).max(tol);
    let res_norm = normalize_in_place(candidate, eff_tol);
    if res_norm > 0.0 {
        basis.push(std::mem::take(candidate));
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Deterministic xorshift64 PRNG for reproducible tests without external dependencies.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        /// Uniform in `[-1.0, 1.0]`.
        fn next_f32(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            2.0 * u - 1.0
        }

        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| self.next_f32()).collect();
            normalize_in_place(&mut v, DEFAULT_EPS);
            v
        }
    }

    #[test]
    fn test_orthonormalize_and_project_out_orthogonality() {
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
        let dim = 64;
        // Build 12 correlated vectors (including near-collinear combinations).
        let raw: Vec<Vec<f32>> = (0..10).map(|_| rng.unit_vec(dim)).collect();
        let mut combined = raw[0].clone();
        for (c, &r) in combined.iter_mut().zip(raw[1].iter()) {
            *c = 0.7 * *c + 0.3 * r;
        }
        let mut near_dup = raw[2].clone();
        for x in &mut near_dup {
            *x += 1e-4 * rng.next_f32();
        }

        let mut refs: Vec<&[f32]> = raw.iter().map(Vec::as_slice).collect();
        refs.push(&combined); // linearly dependent -> should be dropped
        refs.push(&near_dup); // independent perturbation -> kept

        let basis = orthonormalize_basis(&refs, 1e-5);
        assert_eq!(basis.len(), 11, "exact linear combination must be dropped");

        // Verify orthonormality of U: <u_i, u_j> == delta_ij.
        for (i, ui) in basis.iter().enumerate() {
            assert!((l2_norm(ui) - 1.0).abs() < 1e-5);
            for (j, uj) in basis.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (dot(ui, uj) - expected).abs();
                assert!(err < 1e-5, "basis not orthonormal at ({i}, {j}): err={err}");
            }
        }

        // Verify <project_out_subspace(q, U), u_i>.abs() < 1e-5 for all u_i.
        let q = rng.unit_vec(dim);
        let q_perp = project_out_subspace(&q, &basis);
        assert!((l2_norm(&q_perp) - 1.0).abs() < 1e-5);
        for (i, ui) in basis.iter().enumerate() {
            let ip = dot(&q_perp, ui).abs();
            assert!(
                ip < 1e-5,
                "projected query not orthogonal to basis[{i}]: |<q_perp, u_i>| = {ip}"
            );
        }
    }

    #[test]
    fn test_negate_concepts_zeroes_forbidden_inner_products() {
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
        let dim = 32;
        let f1 = rng.unit_vec(dim);
        let f2 = rng.unit_vec(dim);
        let f3 = rng.unit_vec(dim);

        // Query has strong components along all forbidden concepts plus an orthogonal signal.
        let signal = rng.unit_vec(dim);
        let mut q = vec![0.0_f32; dim];
        for i in 0..dim {
            q[i] = 2.0 * f1[i] - 1.5 * f2[i] + 0.8 * f3[i] + 0.5 * signal[i];
        }

        let forbidden = [f1.as_slice(), f2.as_slice(), f3.as_slice()];
        let negated = NegatedQuery::new(&q, &forbidden);
        assert!(!negated.is_collapsed());
        assert_eq!(negated.subspace_dim(), 3);
        assert!(negated.retained_energy > 0.0 && negated.retained_energy < 1.0);

        let q_neg = negate_concepts(&q, &forbidden);
        assert_eq!(q_neg, negated.as_slice());
        assert!((l2_norm(&q_neg) - 1.0).abs() < 1e-5);

        for (idx, f) in forbidden.iter().enumerate() {
            let ip = dot(&q_neg, f).abs();
            assert!(ip < 1e-5, "forbidden[{idx}] residual inner product = {ip}");
        }
    }

    #[test]
    fn test_householder_reflection_involution_and_norm_preservation() {
        let mut rng = Rng::new(0xA1B2_C3D4_E5F6_0718);
        let dim = 48;
        for _ in 0..20 {
            let mut v: Vec<f32> = (0..dim).map(|_| 5.0 * rng.next_f32()).collect();
            let normal: Vec<f32> = (0..dim).map(|_| 3.0 * rng.next_f32()).collect();
            let orig_norm = l2_norm(&v);

            let reflected = householder_reflect(&v, &normal);
            let ref_norm = l2_norm(&reflected);
            assert!(
                (ref_norm - orig_norm).abs() < 1e-4,
                "norm not preserved: orig={orig_norm}, reflected={ref_norm}"
            );

            // Reflection flips the component along `normal`.
            let ip_before = dot(&v, &normal);
            let ip_after = dot(&reflected, &normal);
            assert!(
                (ip_before + ip_after).abs() < 1e-3,
                "normal component not negated: before={ip_before}, after={ip_after}"
            );

            // Involution: reflect(reflect(v, n), n) ≈ v.
            let double_reflected = householder_reflect(&reflected, &normal);
            for (a, b) in v.iter().zip(double_reflected.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "involution violated: orig={a}, double={b}"
                );
            }

            // In-place variant matches allocating variant.
            householder_reflect_in_place(&mut v, &normal);
            assert_eq!(v, reflected);
        }

        // Zero normal is a no-op without NaN.
        let v = vec![1.0, -2.0, 3.0];
        let zero = vec![0.0, 0.0, 0.0];
        assert_eq!(householder_reflect(&v, &zero), v);
    }

    #[test]
    fn test_multi_fact_coverage_beats_top5_cosine_by_at_least_20pp() {
        let mut rng = Rng::new(0xFACE_B00C_1337_2026);
        let dim = 64;

        // 3 mutually orthogonal ground-truth facts.
        let mut fact_a = vec![0.0_f32; dim];
        let mut fact_b = vec![0.0_f32; dim];
        let mut fact_c = vec![0.0_f32; dim];
        fact_a[0] = 1.0;
        fact_b[1] = 1.0;
        fact_c[2] = 1.0;

        // Composite multi-fact query with uneven fact weights (A > B > C).
        let mut query = vec![0.0_f32; dim];
        query[0] = 0.78;
        query[1] = 0.48;
        query[2] = 0.40;
        normalize_in_place(&mut query, DEFAULT_EPS);

        let mut pool_vecs: Vec<(u64, Vec<f32>, Option<usize>)> = Vec::new();
        let mut next_id = 1u64;

        // Fact A: 10 near-duplicate copies.
        for _ in 0..10 {
            let mut v = fact_a.clone();
            for x in v.iter_mut().skip(3) {
                *x = 0.02 * rng.next_f32();
            }
            normalize_in_place(&mut v, DEFAULT_EPS);
            pool_vecs.push((next_id, v, Some(0)));
            next_id += 1;
        }

        // Fact B: 5 near-duplicate copies.
        for _ in 0..5 {
            let mut v = fact_b.clone();
            for x in v.iter_mut().skip(3) {
                *x = 0.02 * rng.next_f32();
            }
            normalize_in_place(&mut v, DEFAULT_EPS);
            pool_vecs.push((next_id, v, Some(1)));
            next_id += 1;
        }

        // Fact C: 1 single copy.
        pool_vecs.push((next_id, fact_c.clone(), Some(2)));
        next_id += 1;

        // 200 distractors living in the orthogonal 61-D subspace (with tiny random bleed).
        for _ in 0..200 {
            let mut v = vec![0.0_f32; dim];
            v[0] = 0.05 * rng.next_f32();
            v[1] = 0.05 * rng.next_f32();
            v[2] = 0.05 * rng.next_f32();
            for x in v.iter_mut().skip(3) {
                *x = rng.next_f32();
            }
            normalize_in_place(&mut v, DEFAULT_EPS);
            pool_vecs.push((next_id, v, None));
            next_id += 1;
        }

        let k = 5;

        // Baseline: standard top-5 cosine similarity.
        let mut cosine_ranked: Vec<(u64, f32, Option<usize>)> = pool_vecs
            .iter()
            .map(|(id, v, fact)| (*id, dot(&query, v), *fact))
            .collect();
        cosine_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let cosine_facts: HashSet<usize> = cosine_ranked
            .iter()
            .take(k)
            .filter_map(|&(_, _, f)| f)
            .collect();
        let cosine_coverage = (cosine_facts.len() as f32) / 3.0;

        // Orthogonal Subspace Deflation top-5.
        let candidates: Vec<(u64, &[f32])> = pool_vecs
            .iter()
            .map(|(id, v, _)| (*id, v.as_slice()))
            .collect();
        let deflated = deflate_rerank_ids(&query, &candidates, k, DeflationConfig::default());
        assert_eq!(deflated.len(), k);

        let deflated_facts: HashSet<usize> = deflated
            .iter()
            .filter_map(|hit| {
                pool_vecs
                    .iter()
                    .find(|(id, _, _)| *id == hit.id)
                    .and_then(|(_, _, f)| *f)
            })
            .collect();
        let deflated_coverage = (deflated_facts.len() as f32) / 3.0;

        let gain_pp = (deflated_coverage - cosine_coverage) * 100.0;
        assert_eq!(cosine_facts.len(), 1, "top-5 cosine collapses onto Fact A");
        assert_eq!(
            deflated_facts.len(),
            3,
            "deflate_select must cover all 3 orthogonal facts"
        );
        assert!(
            gain_pp >= 20.0,
            "expected >= +20pp multi-fact coverage gain, got +{gain_pp:.1}pp \
             (cosine={cosine_coverage:.2}, deflated={deflated_coverage:.2})"
        );
    }

    #[test]
    fn test_soft_deflation_and_base_score_weighting() {
        let q = vec![1.0, 0.6, 0.0];
        let v1 = vec![1.0, 0.0, 0.0];
        let v2 = vec![1.0, 0.0, 0.0]; // duplicate of v1
        let v3 = vec![0.0, 1.0, 0.0]; // orthogonal fact

        // Step 0: v2 wins because base_score_weight * 0.5 boosts it above v1.
        // Step 1 with alpha = 0.6: v1 retains 0.4 * 1.0 = 0.4 < 0.6, so orthogonal v3 wins.
        let cands = [
            (1, v1.as_slice(), 0.0),
            (2, v2.as_slice(), 0.5),
            (3, v3.as_slice(), 0.0),
        ];
        let cfg_diverse = DeflationConfig::default()
            .with_strength(0.6)
            .with_base_score_weight(0.5);
        let hits = deflate_select(&q, &cands, 2, cfg_diverse);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, 2); // boosted by base_score on step 0
        assert_eq!(hits[1].id, 3); // after soft deflation (alpha=0.6), orthogonal v3 wins

        // Step 1 with alpha = 0.2 (weak deflation): v1 retains 0.8 * 1.0 = 0.8 > 0.6, so v1 wins.
        let cfg_rel = DeflationConfig::default()
            .with_strength(0.2)
            .with_base_score_weight(0.5);
        let hits_rel = deflate_select(&q, &cands, 2, cfg_rel);
        assert_eq!(hits_rel[0].id, 2);
        assert_eq!(hits_rel[1].id, 1);

        // Full deflation (alpha = 1.0, base_score_weight = 0.0) drops duplicate v2's marginal gain to ~0.
        let cands_no_base = [
            (1, v1.as_slice(), 0.0),
            (2, v2.as_slice(), 0.0),
            (3, v3.as_slice(), 0.0),
        ];
        let hits_full = deflate_select(&q, &cands_no_base, 3, DeflationConfig::default());
        assert_eq!(hits_full[0].id, 1);
        assert_eq!(hits_full[1].id, 3);
        assert!(hits_full[2].marginal_gain.abs() < 1e-5);
    }

    #[test]
    fn test_edge_cases_no_nan_or_panic() {
        let q = vec![1.0, 2.0, 3.0];

        // 1. Empty candidates & k = 0.
        assert!(deflate_select(&q, &[], 5, DeflationConfig::default()).is_empty());
        assert!(deflate_rerank_ids(&q, &[], 5, DeflationConfig::default()).is_empty());
        let v1 = vec![1.0, 0.0, 0.0];
        assert!(deflate_select(&q, &[(1, v1.as_slice(), 0.0)], 0, DeflationConfig::default()).is_empty());

        // 2. k > candidates.len() returns all candidates without panic.
        let v2 = vec![0.0, 1.0, 0.0];
        let hits = deflate_rerank_ids(
            &q,
            &[(10, v1.as_slice()), (20, v2.as_slice())],
            100,
            DeflationConfig::default(),
        );
        assert_eq!(hits.len(), 2);

        // 3. Collinear and zero vectors.
        let zero = vec![0.0, 0.0, 0.0];
        let col = vec![2.0, 0.0, 0.0];
        let basis = orthonormalize_basis(&[&zero, &v1, &col, &zero], DEFAULT_EPS);
        assert_eq!(basis.len(), 1);
        assert!((l2_norm(&basis[0]) - 1.0).abs() < 1e-6);

        let hits_with_zeros = deflate_rerank_ids(
            &q,
            &[(1, zero.as_slice()), (2, v1.as_slice()), (3, col.as_slice())],
            3,
            DeflationConfig::default(),
        );
        assert_eq!(hits_with_zeros.len(), 3);
        for h in &hits_with_zeros {
            assert!(h.score.is_finite());
            assert!(h.marginal_gain.is_finite());
            assert!(h.original_similarity.is_finite());
        }

        // 4. Query completely inside forbidden subspace -> clean zero vector, no NaN.
        let u1 = vec![1.0, 0.0, 0.0];
        let u2 = vec![0.0, 1.0, 0.0];
        let q_in_span = vec![3.5, -2.25, 0.0];
        let forb_basis = orthonormalize_basis(&[&u1, &u2], DEFAULT_EPS);
        let projected = project_out_subspace(&q_in_span, &forb_basis);
        assert_eq!(projected, vec![0.0, 0.0, 0.0]);
        assert!(projected.iter().all(|x| x.is_finite()));

        let neg = NegatedQuery::new(&q_in_span, &[&u1, &u2]);
        assert!(neg.is_collapsed());
        assert_eq!(neg.retained_energy, 0.0);
        assert_eq!(neg.vector, vec![0.0, 0.0, 0.0]);

        // 5. Empty query / empty basis.
        assert!(project_out_subspace(&[], &forb_basis).is_empty());
        assert!(orthonormalize_basis(&[], DEFAULT_EPS).is_empty());
        assert!(deflate_select(&[], &[(1, v1.as_slice(), 1.0)], 1, DeflationConfig::default()).is_empty());
    }
}

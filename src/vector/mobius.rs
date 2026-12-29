//! Hyperbolic search via Polar Haversine + Adaptive Local Residual Cones.
//!
//! In global Lorentz coordinates `(x_0, x_s)` on `H_c^d`, the Minkowski inner product
//! `q_0 x_0 - <q_s, x_s>` subtracts two numbers of size `O(cosh^2(sqrt(c) * r))`, losing
//! `O(exp(2 sqrt(c) r))` precision to catastrophic cancellation: `f32` collapses past `r ~ 6`
//! and even `f64` collapses past `r ~ 16`.
//!
//! Instead, we represent points in scaled Polar coordinates `(r, u_hat)` where `r = sqrt(c) * d(o, x)`
//! and `u_hat = x_s / ||x_s||_2` lies on the unit sphere `S^{d-1}`, and evaluate distance via the
//! **Hyperbolic Haversine** identity:
//!
//! ```text
//! sinh^2(d(q, x) / 2) = sinh^2((r_q - r_x) / 2) + (sinh(r_q) * sinh(r_x) / 4) * ||u_q - u_x||_2^2
//! ```
//!
//! Both terms are strictly non-negative, eliminating `O(exp(2r))` subtraction and reducing precision
//! amplification from `O(exp(2r))` to `O(exp(r))`. This keeps `f32` accurate past `r = 12` and
//! extends `f64` from `r = 16` past `r = 30`.
//!
//! For 1/2/4-bit SIMD quantization, global codes on `u_hat` still lose angular resolution at large
//! radii because a unit hyperbolic step spans `Delta theta ~ 2 exp(-r)`. [`MobiusConeIndex`]
//! therefore partitions points into hyperbolic cones and quantizes each cone's **adaptive local
//! angular residual**:
//!
//! ```text
//! w_x = (u_x - c_hat) * S_c,    S_c = max(sinh(r_c), 1.0)
//! ```
//!
//! Inside a cone of hyperbolic radius `O(1)`, `||w_x||_2 = O(1)` at every depth `r` (even `r = 22+`),
//! and the exact Haversine angular term reduces to scaled Euclidean squared distance on `w_x` —
//! plugging directly into 1/2/4-bit AVX2 FastScan LUTs with `f16` or 1-bit QJL reranking, plus:
//!
//! - **Exact cancellation-free hyperbolic centroids:** computes the analytic Fréchet radius
//!   `r_c* = atanh(R * tanh(r_bar))` directly from half-angle variance `sigma^2 = mean(||u_i - c_hat||^2)`
//!   and `1 - tanh(r_bar) = 2 exp(-2 r_bar) / (1 + exp(-2 r_bar))` (zero cancellation at `r = 30+`,
//!   placing subtree centroids at their true hyperbolic LCA).
//! - **One FWHT rotation per query:** orthogonal rotations preserve `||u_q - u_x||_2^2` and commute
//!   with adaptive residual scaling, so points and queries are rotated once.
//! - **Rigorous `f32` cone screening + `O(1)` radial pruning:** whole cones are skipped via
//!   `|r_q - span| > d_k` and reverse-triangle-inequality bounds on `||u_q - c_hat||_2` in `f32`,
//!   only evaluating `f64` Haversine on surviving candidate cones.
//! - **Zero-transcendental hot loop:** inside each cone, `sinh((r_q - r_x)/2)` uses precomputed
//!   relative `sinh/cosh((r_x - r_c)/2)` FMAs.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::simd::pocket::prefetch_read;
use crate::simd::select::{find_at_least, guess_least};
use crate::simd::vector::{
    f16_to_f32_slice, f32_to_f16_slice, fastscan_4bit_small_lut_32, fastscan_scores_32,
    qjl_asymmetric_dot,
};
use crate::vector::fwht::RandomHadamardRotation;
use crate::vector::hyperbolic::{ConeSearchStats, HyperbolicHit};
use crate::vector::turboquant::{LANES, encode, residual, tabulate, write_lane};

/// `build` makes at most one cone for so many points, ..
const POINTS_PER_CONE: usize = 128;
/// .. and at most so many at once, but may make a few of any number of points: a small group can be
/// far apart too.
const MOST_CONES: usize = 512;
const FEWEST_CONES: usize = 4;
/// It looks for clusters in a sample with so many points for each cone it could make.
const SAMPLE_PER_CONE: usize = 16;
const LEAST_SAMPLE: usize = 256;
/// For compact clusters, stop adding cones once spread is within `GOOD_ENOUGH` of `most` cones.
/// When that picks 1 giant cone (`mean > COMPACT_MEAN`), a 2-step angular-seeded Lloyd check
/// splits top-level hierarchies (like deep trees) if subtree LCA centroids cut mean distance below
/// `TREE_LLOYD_GAIN`.
const GOOD_ENOUGH: f64 = 1.25;
const COMPACT_MEAN: f64 = 2.5;
const TREE_LLOYD_GAIN: f64 = 0.88;
const REFINEMENTS: usize = 4;
/// Points so many times farther from a centroid than others are, on average, get other cones.
const STRAY: f64 = 3.0;
/// In a cone with at most one in so many of its points in the band of radii that a search is for,
/// those are compared by their local coordinates without a look at the codes.
const NARROW_BAND: usize = 14;
/// Maximum scaled hyperbolic radius `sqrt(c) * r` for tangent/polar insertions. Polar Haversine
/// in `f64` amplifies rounding by `O(exp(r))` instead of `O(exp(2r))`, staying accurate past `30`.
pub(crate) const MAX_TANGENT_RADIUS: f64 = 30.0;
/// Room for rounding in the comparison of a cone's distance lower bound with the `k`-th distance.
const BOUND_SLACK: f64 = 1e-4;
/// Relative radius offset threshold below which precomputed `sinh/cosh(dx)` FMA stays exact.
const FAST_DR_LIMIT: f64 = 10.0;

// ---------------------------------------------------------------------------
// SIMD-accelerated f64 & f32 kernels
// ---------------------------------------------------------------------------

/// Compiles a function a second time for CPUs with AVX2, and calls the one that fits.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $type:ty),*) $(-> $out:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn plain($($arg: $type),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn faster($($arg: $type),*) $(-> $out)? {
                    plain($($arg),*)
                }
                // SAFETY: AVX2 is verified at runtime.
                return unsafe { faster($($arg),*) };
            }
            plain($($arg),*)
        }
    };
}

with_avx2! {
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
        let mut sums = [0.0f64; 16];
        for (a, b) in a.iter().zip(b) {
            for i in 0..16 {
                sums[i] += a[i] * b[i];
            }
        }
        sums.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f64>()
    }
}

with_avx2! {
    /// Squared Euclidean distance `sum_i (a[i] - b[i])^2` in `f64` (zero dot-product cancellation).
    pub(crate) fn sq_diff_f64(a: &[f64], b: &[f64]) -> f64 {
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
        let mut sums = [0.0f64; 16];
        for (a, b) in a.iter().zip(b) {
            for i in 0..16 {
                let d = a[i] - b[i];
                sums[i] += d * d;
            }
        }
        let rest = a_rest.iter().zip(b_rest).map(|(a, b)| {
            let d = a - b;
            d * d
        });
        sums.iter().sum::<f64>() + rest.sum::<f64>()
    }
}

with_avx2! {
    /// Squared Euclidean distance `sum_i (a[i] - b[i])^2` in `f32` (zero dot-product cancellation).
    pub(crate) fn sq_diff_f32(a: &[f32], b: &[f32]) -> f32 {
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
        let mut sums = [0.0f32; 16];
        for (a, b) in a.iter().zip(b) {
            for i in 0..16 {
                let d = a[i] - b[i];
                sums[i] += d * d;
            }
        }
        let rest = a_rest.iter().zip(b_rest).map(|(a, b)| {
            let d = a - b;
            d * d
        });
        sums.iter().sum::<f32>() + rest.sum::<f32>()
    }
}

with_avx2! {
    /// Squared Euclidean distance `sum_i (a[i] * scale - b[i])^2` in `f32`.
    fn sq_diff_scaled_f32(a: &[f32], scale: f32, b: &[f32]) -> f32 {
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
        let mut sums = [0.0f32; 16];
        for (a, b) in a.iter().zip(b) {
            for i in 0..16 {
                let d = a[i] * scale - b[i];
                sums[i] += d * d;
            }
        }
        let rest = a_rest.iter().zip(b_rest).map(|(&a, &b)| {
            let d = a * scale - b;
            d * d
        });
        sums.iter().sum::<f32>() + rest.sum::<f32>()
    }
}

with_avx2! {
    /// `sum_i (a[i] * scale - b[i])^2` in `f64` for exact polar unit-vector comparison from `f32`.
    pub(crate) fn square_distance(v: &[f32], times: f64, q: &[f64]) -> f64 {
        let ((v, v_rest), (q, q_rest)) = (v.as_chunks::<16>(), q.as_chunks::<16>());
        let mut sums = [0.0f64; 16];
        for (v, q) in v.iter().zip(q) {
            for i in 0..16 {
                let by = f64::from(v[i]) * times - q[i];
                sums[i] += by * by;
            }
        }
        let rest = v_rest.iter().zip(q_rest).map(|(v, q)| (f64::from(*v) * times - q).powi(2));
        sums.iter().sum::<f64>() + rest.sum::<f64>()
    }
}

with_avx2! {
    /// Adaptive local angular residual `out[i] = ((x[i] - c[i]) * scale) as f32`.
    fn sub_scaled_f32(x: &[f64], c: &[f64], scale: f64, out: &mut [f32]) {
        for ((x, c), out) in x.iter().zip(c).zip(out) {
            *out = ((x - c) * scale) as f32;
        }
    }
}

with_avx2! {
    fn narrow_unit(x: &[f64], out: &mut [f32]) {
        for (x, out) in x.iter().zip(out) {
            *out = *x as f32;
        }
    }
}

with_avx2! {
    /// Orthogonal FWHT rotation in `f64` (exact norm & pairwise difference preservation).
    fn rotate(x: &mut [f64], signs: &[f64]) {
        for (x, sign) in x.iter_mut().zip(signs) {
            *x *= sign;
        }
        let size = if x.len().is_power_of_two() { x.len() } else { x.len() / 3 };
        for part in x.chunks_exact_mut(size) {
            let mut h = 1;
            while h < part.len() {
                for both in part.chunks_exact_mut(h * 2) {
                    let (left, right) = both.split_at_mut(h);
                    for (l, r) in left.iter_mut().zip(right) {
                        (*l, *r) = (*l + *r, *l - *r);
                    }
                }
                h *= 2;
            }
        }
        if size < x.len() {
            let (a, rest) = x.split_at_mut(size);
            let (b, c) = rest.split_at_mut(size);
            for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
                let mean = (*a + *b + *c) * (2.0 / 3.0);
                *a -= mean;
                *b -= mean;
                *c -= mean;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hyperbolic Haversine & Lorentz Boosts
// ---------------------------------------------------------------------------

fn check(a: &[f64], b: &[f64], curvature: f64) {
    assert_eq!(a.len(), b.len(), "lorentz spatial dimension mismatch");
    assert!(curvature.is_finite() && curvature > 0.0, "curvature must be finite and strictly positive");
}

/// Hyperbolic Haversine `sinh^2(d / 2)` for curvature `-1` given radii, `sinh(r)`, and unit vectors.
#[inline]
fn hav_unit(rq: f64, sq: f64, uq: &[f64], rx: f64, sx: f64, ux: &[f64]) -> f64 {
    let dr = (0.5 * (rq - rx)).sinh();
    dr * dr + 0.25 * sq * sx * sq_diff_f64(uq, ux)
}

/// Geodesic distance `d = 2 * asinh(sqrt(hav))` for curvature `-1`.
#[inline]
fn hav_to_dist(h: f64) -> f64 {
    2.0 * h.max(0.0).sqrt().asinh()
}

/// Cancellation-free hyperbolic Fréchet centroid radius `r_c* = atanh(R * tanh(mean_r))`,
/// computed directly from half-angle variance `half_var = 0.5 * mean(||u_i - c_hat||^2) = 1 - R`
/// and `1 - tanh(mean_r) = 2 exp(-2 mean_r) / (1 + exp(-2 mean_r))`.
///
/// Exact to full `f64` precision at `r = 30+` (zero `1 - R` or `1 - tanh` cancellation), and
/// places wide hierarchical subtree centroids at their true hyperbolic LCA instead of the rim.
#[inline]
pub(crate) fn frechet_centroid_radius(mean_r: f64, half_angular_var: f64) -> f64 {
    if mean_r <= 0.0 {
        return 0.0;
    }
    let one_minus_r = half_angular_var.clamp(0.0, 1.0);
    let r_conc = (1.0 - one_minus_r).max(0.0);
    if r_conc == 0.0 {
        return 0.0;
    }
    let e_neg2r = (-2.0 * mean_r).exp();
    let one_minus_tanh = (2.0 * e_neg2r) / (1.0 + e_neg2r);
    let tanh_r = (1.0 - e_neg2r) / (1.0 + e_neg2r);
    let denom = one_minus_r + r_conc * one_minus_tanh;
    let numer = 1.0 + r_conc * tanh_r;
    if denom <= 0.0 {
        mean_r
    } else {
        (0.5 * (numer / denom).ln()).clamp(0.0, mean_r)
    }
}

/// Exact geodesic distance on `H_c^d` from Polar coordinates `(r, u_hat)` via the Hyperbolic
/// Haversine identity:
///
/// `sinh^2(sqrt(c) * d / 2) = sinh^2(sqrt(c) * (r_q - r_x) / 2) + (sinh(sqrt(c) * r_q) * sinh(sqrt(c) * r_x) / 4) * ||u_q - u_x||_2^2`
///
/// Both terms are strictly non-negative (zero `O(exp(2r))` subtraction), preserving `f64` accuracy
/// well past `sqrt(c) * r = 30`.
pub fn haversine_distance_f64(rq: f64, uq: &[f64], rx: f64, ux: &[f64], curvature: f64) -> f64 {
    check(uq, ux, curvature);
    let scale = curvature.sqrt();
    let (rq_s, rx_s) = (rq * scale, rx * scale);
    let h = hav_unit(rq_s, rq_s.sinh(), uq, rx_s, rx_s.sinh(), ux);
    hav_to_dist(h) / scale
}

/// Pure `f32` geodesic distance on `H_c^d` from Polar coordinates `(r, u_hat)` via the Hyperbolic
/// Haversine identity. Cuts floating-point cancellation from `O(exp(2r))` to `O(exp(r))`, keeping
/// `f32` accurate past `sqrt(c) * r = 12` where `q_0 x_0 - <q_s, x_s>` collapses completely.
pub fn haversine_distance_f32(rq: f32, uq: &[f32], rx: f32, ux: &[f32], curvature: f32) -> f32 {
    assert_eq!(uq.len(), ux.len(), "hyperbolic polar dimension mismatch");
    assert!(curvature.is_finite() && curvature > 0.0, "curvature must be finite and strictly positive");
    let scale = curvature.sqrt();
    let (rq_s, rx_s) = (rq * scale, rx * scale);
    let dr = (0.5 * (rq_s - rx_s)).sinh();
    let h = dr * dr + 0.25 * rq_s.sinh() * rx_s.sinh() * sq_diff_f32(uq, ux);
    2.0 * h.max(0.0).sqrt().asinh() / scale
}

#[inline]
fn boost_factor(c0: f64, product: f64, x0: f64, sign: f64) -> f64 {
    product / (1.0 + c0) - sign * x0
}

fn boost(center: &[f64], xs: &[f64], curvature: f64, sign: f64) -> (f64, Vec<f64>) {
    check(center, xs, curvature);
    let c0 = (1.0 + curvature * dot(center, center)).sqrt();
    let x0 = (1.0 + curvature * dot(xs, xs)).sqrt();
    let times = boost_factor(c0, curvature * dot(center, xs), x0, sign);
    let out: Vec<f64> = xs.iter().zip(center).map(|(x, c)| x + times * c).collect();
    ((1.0 / curvature + dot(&out, &out)).sqrt(), out)
}

/// The Lorentz boost that takes the point `center` to the origin, applied to the point `xs`.
pub fn lorentz_boost_to_origin(center: &[f64], xs: &[f64], curvature: f64) -> (f64, Vec<f64>) {
    boost(center, xs, curvature, 1.0)
}

/// The inverse of [`lorentz_boost_to_origin`]: takes the origin to `center`.
pub fn lorentz_boost_from_origin(center: &[f64], xs: &[f64], curvature: f64) -> (f64, Vec<f64>) {
    boost(center, xs, curvature, -1.0)
}

/// Exact geodesic distance of two points on `H_c^d` given by their Lorentz spatial coordinates `xs`, `ys`.
///
/// Evaluates via the cancellation-free Hyperbolic Haversine identity (`O(exp(r))` conditioning
/// instead of `q_0 x_0 - <q_s, x_s>`'s `O(exp(2r))`), staying accurate well past `sqrt(c) * r = 30`.
pub fn lorentz_distance_f64(xs: &[f64], ys: &[f64], curvature: f64) -> f64 {
    check(xs, ys, curvature);
    let scale = curvature.sqrt();
    let nx = dot(xs, xs).sqrt();
    let ny = dot(ys, ys).sqrt();
    let rho_x = nx * scale;
    let rho_y = ny * scale;
    let rx = rho_x.asinh();
    let ry = rho_y.asinh();
    if nx == 0.0 || ny == 0.0 {
        return (rx - ry).abs() / scale;
    }
    let (inv_x, inv_y) = (1.0 / nx, 1.0 / ny);
    let mut diff_sq = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys) {
        let d = x * inv_x - y * inv_y;
        diff_sq += d * d;
    }
    let dr = (0.5 * (rx - ry)).sinh();
    let h = dr * dr + 0.25 * rho_x * rho_y * diff_sq;
    hav_to_dist(h) / scale
}

/// Cancellation-free boost of a local polar point `(r_loc, u_loc)` from the origin to `(r_c, c_hat)`
/// on `H_1^d` (curvature `-1`), returning `(r, u_hat)`. Accurate past `r_c = 30` in `f64`.
pub fn polar_boost_from_origin(r_c: f64, c_hat: &[f64], r_loc: f64, u_loc: &[f64]) -> (f64, Vec<f64>) {
    assert_eq!(c_hat.len(), u_loc.len(), "polar boost dimension mismatch");
    if r_c == 0.0 {
        return (r_loc, u_loc.to_vec());
    }
    if r_loc == 0.0 {
        return (r_c, c_hat.to_vec());
    }
    let alpha = dot(u_loc, c_hat).clamp(-1.0, 1.0);
    let cos_half_sq = 0.5 * (1.0 + alpha);
    let sin_half_sq = 0.5 * (1.0 - alpha);
    let x_par = (r_c + r_loc).sinh() * cos_half_sq + (r_c - r_loc).sinh() * sin_half_sq;
    let s_loc = r_loc.sinh();
    let mut perp = vec![0.0f64; c_hat.len()];
    let mut perp_sq = 0.0f64;
    for i in 0..c_hat.len() {
        let p = s_loc * (u_loc[i] - alpha * c_hat[i]);
        perp[i] = p;
        perp_sq += p * p;
    }
    let rho = x_par.hypot(perp_sq.sqrt());
    let r = rho.asinh();
    let mut u = vec![0.0f64; c_hat.len()];
    if rho > 1e-15 {
        let inv = 1.0 / rho;
        for i in 0..c_hat.len() {
            u[i] = (x_par * c_hat[i] + perp[i]) * inv;
        }
    } else {
        u.copy_from_slice(c_hat);
    }
    (r, u)
}

// ---------------------------------------------------------------------------
// Centers (Polar Haversine)
// ---------------------------------------------------------------------------

/// Cone centroids in scaled Polar coordinates `(r, u_hat)` for curvature `-1`.
#[derive(Clone, Debug, Default)]
struct Centers {
    dim: usize,
    radii: Vec<f64>,
    sinhs: Vec<f64>,
    scales: Vec<f64>,
    units: Vec<f64>,
    units_f32: Vec<f32>,
}

impl Centers {
    fn new(dim: usize) -> Self {
        Self { dim, ..Self::default() }
    }

    fn len(&self) -> usize {
        self.radii.len()
    }

    fn unit(&self, i: usize) -> &[f64] {
        &self.units[i * self.dim..][..self.dim]
    }

    fn unit_f32(&self, i: usize) -> &[f32] {
        &self.units_f32[i * self.dim..][..self.dim]
    }

    fn push(&mut self, r: f64, u: &[f64]) {
        let s = r.sinh();
        self.radii.push(r);
        self.sinhs.push(s);
        self.scales.push(s.max(1.0));
        self.units.extend_from_slice(u);
        self.units_f32.extend(u.iter().map(|&v| v as f32));
    }

    fn swap_remove(&mut self, i: usize) {
        let last = self.len() - 1;
        self.radii.swap_remove(i);
        self.sinhs.swap_remove(i);
        self.scales.swap_remove(i);
        self.units.copy_within(last * self.dim.., i * self.dim);
        self.units_f32.copy_within(last * self.dim.., i * self.dim);
        self.truncate(last);
    }

    fn truncate(&mut self, len: usize) {
        self.radii.truncate(len);
        self.sinhs.truncate(len);
        self.scales.truncate(len);
        self.units.truncate(len * self.dim);
        self.units_f32.truncate(len * self.dim);
    }

    /// Proven upper bound on `| ||u_q_f32 - c_f32||_2 - ||u_q - c||_2 |` from `f32` narrowing and
    /// summation rounding. Guarantees zero false cone pruning at any radius.
    #[inline]
    fn screen_norm_delta(&self) -> f64 {
        2.5 * (self.dim as f64).sqrt() * f64::from(f32::EPSILON)
    }

    /// Rigorous `(d_lower, d_upper)` geodesic distance bounds from `f32` Haversine screening.
    #[inline]
    fn roughly_bounds(&self, i: usize, rq: f64, sq: f64, q_u_f32: &[f32]) -> (f64, f64) {
        let dr = (0.5 * (rq - self.radii[i])).sinh();
        let rad = dr * dr;
        let ang_scale = 0.25 * sq * self.sinhs[i];
        if ang_scale == 0.0 {
            let d = (rq - self.radii[i]).abs();
            return (d, d);
        }
        let norm_est = f64::from(sq_diff_f32(self.unit_f32(i), q_u_f32)).max(0.0).sqrt();
        let delta = self.screen_norm_delta();
        let norm_lo = (norm_est - delta).max(0.0);
        let norm_hi = norm_est + delta;
        let d_lo = hav_to_dist(rad + ang_scale * norm_lo * norm_lo);
        let d_hi = hav_to_dist(rad + ang_scale * norm_hi * norm_hi);
        (d_lo, d_hi)
    }

    #[inline]
    fn exact_dist(&self, i: usize, rq: f64, sq: f64, q_u: &[f64]) -> f64 {
        hav_to_dist(hav_unit(rq, sq, q_u, self.radii[i], self.sinhs[i], self.unit(i)))
    }

    fn closest(&self, rx: f64, ux: &[f64], u_f32: &mut Vec<f32>, rough: &mut Vec<(f64, f64)>) -> (usize, f64) {
        let sx = rx.sinh();
        u_f32.resize(self.dim, 0.0);
        narrow_unit(ux, u_f32);
        rough.clear();
        rough.extend((0..self.len()).map(|i| self.roughly_bounds(i, rx, sx, u_f32)));
        let surely = rough.iter().map(|&(_, hi)| hi).fold(f64::INFINITY, f64::min);
        let mut closest = (0, f64::INFINITY);
        for (i, &(lo, _)) in rough.iter().enumerate() {
            if lo <= surely {
                let d = self.exact_dist(i, rx, sx, ux);
                if d < closest.1 {
                    closest = (i, d);
                }
            }
        }
        closest
    }
}

// ---------------------------------------------------------------------------
// Cones (Adaptive Local Angular Residual Quantization)
// ---------------------------------------------------------------------------

/// Per-32-lane precomputed factors for zero-transcendental FastScan Haversine scoring.
#[derive(Clone, Copy, Debug)]
struct BlockFactors {
    prod: [f32; LANES],
    x_quarter_ratio: [f32; LANES],
    w_sq: [f32; LANES],
    sinh_dx: [f32; LANES],
    cosh_dx: [f32; LANES],
}

impl Default for BlockFactors {
    fn default() -> Self {
        Self {
            prod: [0.0; LANES],
            x_quarter_ratio: [0.0; LANES],
            w_sq: [0.0; LANES],
            sinh_dx: [0.0; LANES],
            cosh_dx: [1.0; LANES],
        }
    }
}

/// Points around a centroid, quantized via adaptive local angular residuals `w_x = (u_x - c_hat) * S_c`.
#[derive(Clone, Debug)]
struct Cone {
    reach: f64,
    max_dr: f64,
    ids: Vec<u64>,
    radii: Vec<f32>,
    span: [f32; 2],
    codes: Vec<u8>,
    factors: Vec<BlockFactors>,
    signs: Vec<u64>,
    fine: Vec<[f32; 2]>,
    exact: Vec<u16>,
    largest: Vec<f32>,
}

impl Cone {
    fn new() -> Self {
        Self {
            reach: 0.0,
            max_dr: 0.0,
            ids: Vec::new(),
            radii: Vec::new(),
            span: [f32::INFINITY, f32::NEG_INFINITY],
            codes: Vec::new(),
            factors: Vec::new(),
            signs: Vec::new(),
            fine: Vec::new(),
            exact: Vec::new(),
            largest: Vec::new(),
        }
    }

    fn shrink_to_fit(&mut self) {
        self.ids.shrink_to_fit();
        self.radii.shrink_to_fit();
        self.codes.shrink_to_fit();
        self.factors.shrink_to_fit();
        self.signs.shrink_to_fit();
        self.fine.shrink_to_fit();
        self.exact.shrink_to_fit();
        self.largest.shrink_to_fit();
    }
}

/// The radii that a search is for, in the units of the caller.
#[derive(Clone, Copy, Debug)]
struct Band {
    min: f32,
    max: f32,
    scale: f32,
}

impl Band {
    fn new((min, max): (f32, f32), scale: f64) -> Self {
        let min = if min.is_nan() { f32::NEG_INFINITY } else { min };
        let max = if max.is_nan() { f32::INFINITY } else { max };
        Self { min, max, scale: scale as f32 }
    }

    #[inline(always)]
    fn has(&self, scaled_radius: f32) -> bool {
        let radius = scaled_radius / self.scale;
        (radius >= self.min) & (radius <= self.max)
    }

    fn has_all_of(&self, span: [f32; 2]) -> bool {
        self.has(span[0]) && self.has(span[1])
    }

    fn has_none_of(&self, span: [f32; 2]) -> bool {
        span[1] / self.scale < self.min || span[0] / self.scale > self.max
    }
}

/// Converts a tangent vector `(v, radius)` to scaled polar `(r, inv_norm)` without `sinh` round-trip.
pub(crate) fn tangent_polar(v: &[f32], radius: Option<f32>, scale: f64) -> (f64, f64) {
    let norm = v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let r = radius.map_or(norm, |r| f64::from(r.max(0.0))) * scale;
    if norm > 0.0 && r > 0.0 {
        (r.min(MAX_TANGENT_RADIUS), 1.0 / norm)
    } else {
        (0.0, 0.0)
    }
}

#[derive(Clone, Copy, Debug)]
enum Place {
    Cone(u32, u32),
    Pending(u32),
}

/// Configuration for [`MobiusConeIndex`].
#[derive(Clone, Copy, Debug)]
pub struct MobiusConfig {
    pub dim: usize,
    pub curvature: f32,
    pub stage1_bits: u8,
    pub store_exact: bool,
    pub num_cones: Option<usize>,
    pub seed: u64,
}

impl MobiusConfig {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            curvature: 1.0,
            stage1_bits: 2,
            store_exact: true,
            num_cones: None,
            seed: 0x4D4F_4249_5553_0001,
        }
    }

    pub fn with_curvature(mut self, curvature: f32) -> Self {
        assert!(curvature.is_finite() && curvature > 0.0, "curvature must be finite and strictly positive");
        self.curvature = curvature;
        self
    }

    pub fn with_stage1_bits(mut self, bits: u8) -> Self {
        assert!(matches!(bits, 1 | 2 | 4), "stage1_bits must be 1, 2, or 4");
        self.stage1_bits = bits;
        self
    }

    pub fn with_store_exact(mut self, store_exact: bool) -> Self {
        self.store_exact = store_exact;
        self
    }

    pub fn with_num_cones(mut self, num_cones: usize) -> Self {
        assert!(num_cones >= 1, "num_cones must be at least 1");
        self.num_cones = Some(num_cones);
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

#[derive(Debug, Default)]
struct Scratch {
    query_u: Vec<f64>,
    query_u_f32: Vec<f32>,
    rough: Vec<(f64, f64, u32)>,
    order: Vec<(f64, f64, u32)>,
    local: Vec<f32>,
    rerank_buf: Vec<f32>,
    luts: Vec<[u8; 16]>,
    scores: Vec<f32>,
    found: Vec<u32>,
    inside: Vec<u32>,
    pool: Vec<(f32, u32)>,
    top: Vec<(f64, u64, f32)>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

const ELSEWHERE: u32 = u32::MAX;

/// Hyperbolic (`H_c^d`) cone index using Polar Haversine distance and adaptive local angular
/// residual quantization (`w_x = (u_x - c_hat) * max(sinh(r_c), 1)`).
#[derive(Clone, Debug)]
pub struct MobiusConeIndex {
    cfg: MobiusConfig,
    d_pad: usize,
    signs: Vec<f64>,
    centers: Centers,
    cones: Vec<Cone>,
    pending_ids: Vec<u64>,
    pending_r: Vec<f64>,
    pending_u: Vec<f64>,
    places: HashMap<u64, Place>,
}

impl MobiusConeIndex {
    pub fn new(cfg: MobiusConfig) -> Self {
        let cfg = cfg.with_curvature(cfg.curvature).with_stage1_bits(cfg.stage1_bits);
        let rotation = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed, 8);
        Self {
            cfg,
            d_pad: rotation.padded_dim(),
            signs: rotation.scaled_signs(),
            centers: Centers::new(rotation.padded_dim()),
            cones: Vec::new(),
            pending_ids: Vec::new(),
            pending_r: Vec::new(),
            pending_u: Vec::new(),
            places: HashMap::new(),
        }
    }

    #[inline]
    pub fn config(&self) -> MobiusConfig {
        self.cfg
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.places.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    pub fn num_cones(&self) -> usize {
        self.cones.iter().filter(|cone| !cone.ids.is_empty()).count()
    }

    #[inline]
    pub fn pending_len(&self) -> usize {
        self.pending_ids.len()
    }

    pub fn memory_bytes(&self) -> usize {
        let cones: usize = self
            .cones
            .iter()
            .map(|c| {
                size_of::<Cone>()
                    + c.ids.len() * 8
                    + c.radii.len() * 4
                    + c.codes.len()
                    + size_of_val(c.factors.as_slice())
                    + c.signs.len() * 8
                    + c.fine.len() * 8
                    + c.exact.len() * 2
                    + c.largest.len() * 4
            })
            .sum();
        cones
            + self.centers.len() * (24 + self.d_pad * (8 + 4))
            + self.pending_ids.len() * 16
            + self.pending_u.len() * 8
    }

    fn scale(&self) -> f64 {
        f64::from(self.cfg.curvature).sqrt()
    }

    pub fn insert_polar(&mut self, id: u64, radius: f64, unit_dir: &[f64]) {
        assert_eq!(unit_dir.len(), self.cfg.dim, "hyperbolic polar dimension mismatch");
        if !radius.is_finite() || radius < 0.0 || unit_dir.iter().any(|x| !x.is_finite()) {
            self.delete(id);
            return;
        }
        let r_scaled = (radius * self.scale()).min(MAX_TANGENT_RADIUS);
        let norm = dot(unit_dir, unit_dir).sqrt();
        if r_scaled == 0.0 || norm == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            let inv = 1.0 / norm;
            self.insert_scaled_polar(id, r_scaled, unit_dir.iter().map(|&x| x * inv));
        }
    }

    pub fn insert_polar_f32(&mut self, id: u64, radius: f32, unit_dir: &[f32]) {
        assert_eq!(unit_dir.len(), self.cfg.dim, "hyperbolic polar dimension mismatch");
        if !radius.is_finite() || radius < 0.0 || unit_dir.iter().any(|x| !x.is_finite()) {
            self.delete(id);
            return;
        }
        let r_scaled = (f64::from(radius) * self.scale()).min(MAX_TANGENT_RADIUS);
        let norm = unit_dir.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        if r_scaled == 0.0 || norm == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            let inv = 1.0 / norm;
            self.insert_scaled_polar(id, r_scaled, unit_dir.iter().map(|&x| f64::from(x) * inv));
        }
    }

    pub fn insert_lorentz(&mut self, id: u64, _x0: f32, xs: &[f32]) {
        assert_eq!(xs.len(), self.cfg.dim, "hyperbolic spatial dimension mismatch");
        if xs.iter().any(|x| !x.is_finite()) {
            self.delete(id);
            return;
        }
        let norm = xs.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let rho = norm * self.scale();
        if norm == 0.0 || rho == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            let inv = 1.0 / norm;
            self.insert_scaled_polar(id, rho.asinh(), xs.iter().map(|&x| f64::from(x) * inv));
        }
    }

    pub fn insert_lorentz_f64(&mut self, id: u64, xs: &[f64]) {
        assert_eq!(xs.len(), self.cfg.dim, "hyperbolic spatial dimension mismatch");
        if xs.iter().any(|x| !x.is_finite()) {
            self.delete(id);
            return;
        }
        let norm = dot(xs, xs).sqrt();
        let rho = norm * self.scale();
        if norm == 0.0 || rho == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            let inv = 1.0 / norm;
            self.insert_scaled_polar(id, rho.asinh(), xs.iter().map(|&x| x * inv));
        }
    }

    pub fn insert_poincare(&mut self, id: u64, u: &[f32]) {
        assert_eq!(u.len(), self.cfg.dim, "poincare dimension mismatch");
        if u.iter().any(|x| !x.is_finite()) {
            self.delete(id);
            return;
        }
        let (r_scaled, inv) = self.poincare_polar(u);
        if inv == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            self.insert_scaled_polar(id, r_scaled, u.iter().map(|&x| f64::from(x) * inv));
        }
    }

    pub fn insert_tangent(&mut self, id: u64, v: &[f32], abstraction_radius: Option<f32>) {
        assert_eq!(v.len(), self.cfg.dim, "tangent dimension mismatch");
        if v.iter().any(|x| !x.is_finite()) || abstraction_radius.is_some_and(|r| !r.is_finite()) {
            self.delete(id);
            return;
        }
        let (r_scaled, inv) = tangent_polar(v, abstraction_radius, self.scale());
        if inv == 0.0 {
            self.insert_scaled_polar(id, 0.0, std::iter::repeat_n(0.0, self.cfg.dim));
        } else {
            self.insert_scaled_polar(id, r_scaled, v.iter().map(|&x| f64::from(x) * inv));
        }
    }

    fn poincare_polar(&self, u: &[f32]) -> (f64, f64) {
        let norm = u.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        if norm == 0.0 {
            return (0.0, 0.0);
        }
        let scaled_norm = (norm * self.scale()).min(1.0 - 1e-7);
        let r_scaled = (2.0 * scaled_norm.atanh()).min(MAX_TANGENT_RADIUS);
        (r_scaled, 1.0 / norm)
    }

    fn prepare_unit(&self, u_iter: impl Iterator<Item = f64>, out: &mut Vec<f64>) {
        out.clear();
        out.extend(u_iter);
        out.resize(self.d_pad, 0.0);
        rotate(out, &self.signs);
    }

    fn insert_scaled_polar(&mut self, id: u64, r_scaled: f64, u_iter: impl Iterator<Item = f64>) {
        self.delete(id);
        if !r_scaled.is_finite() {
            return;
        }
        let mut u = Vec::with_capacity(self.d_pad);
        self.prepare_unit(u_iter, &mut u);
        if u.iter().any(|x| !x.is_finite()) {
            return;
        }
        if !self.cones.is_empty() {
            let (cone, dist) = self.centers.closest(r_scaled, &u, &mut Vec::new(), &mut Vec::new());
            if dist <= self.cones[cone].reach {
                self.add(cone, id, r_scaled, &u);
                return;
            }
        }
        self.wait(id, r_scaled, &u);
    }

    fn wait(&mut self, id: u64, r_scaled: f64, u: &[f64]) {
        self.places.insert(id, Place::Pending(self.pending_ids.len() as u32));
        self.pending_ids.push(id);
        self.pending_r.push(r_scaled);
        self.pending_u.extend_from_slice(u);
    }

    fn add(&mut self, c: usize, id: u64, r_scaled: f64, u: &[f64]) {
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        let (r_c, s_c, c_hat) = (self.centers.radii[c], self.centers.scales[c], self.centers.unit(c));

        let dist = self.centers.exact_dist(c, r_scaled, r_scaled.sinh(), u);
        let mut local = vec![0.0f32; d];
        sub_scaled_f32(u, c_hat, s_c, &mut local);
        let w_sq: f64 = local.iter().map(|&x| f64::from(x).powi(2)).sum();
        let norm = w_sq.sqrt();

        let cone = &mut self.cones[c];
        if dist > cone.reach {
            cone.reach = dist + 1e-5;
        }
        let dr = r_scaled - r_c;
        cone.max_dr = cone.max_dr.max(dr.abs());

        let at = cone.ids.len();
        let (block, lane) = (at / LANES, at % LANES);
        if lane == 0 {
            cone.codes.resize((block + 1) * d / 8 * bits * LANES, 0);
            cone.factors.push(BlockFactors::default());
        }

        let mut unit = vec![0.0f32; d];
        if norm > 1e-12 {
            let inv = 1.0 / norm as f32;
            for (dst, &x) in unit.iter_mut().zip(&local) {
                *dst = x * inv;
            }
        }
        let mut code = vec![0u8; d / 8 * bits];
        let kept = match bits {
            1 => encode::<1>(&unit, &mut code),
            2 => encode::<2>(&unit, &mut code),
            _ => encode::<4>(&unit, &mut code),
        };
        write_lane(&mut cone.codes[block * d / 8 * bits * LANES..], lane, &code);

        let x_ratio = (r_scaled.sinh() / s_c) as f32;
        let bf = &mut cone.factors[block];
        bf.prod[lane] = if kept > 0.0 { (0.5 * f64::from(x_ratio) * norm / f64::from(kept)) as f32 } else { 0.0 };
        bf.x_quarter_ratio[lane] = 0.25 * x_ratio;
        bf.w_sq[lane] = w_sq as f32;
        let half_dr = 0.5 * dr;
        bf.sinh_dx[lane] = half_dr.sinh() as f32;
        bf.cosh_dx[lane] = half_dr.cosh() as f32;

        if self.cfg.store_exact {
            let largest = local.iter().fold(0.0f32, |most, x| most.max(x.abs())).max(1e-20);
            let inv_largest = 1.0 / largest;
            for x in &mut local {
                *x *= inv_largest;
            }
            cone.exact.resize((at + 1) * d, 0);
            f32_to_f16_slice(&local, &mut cone.exact[at * d..]);
            cone.largest.push(largest);
        } else {
            let mut left = vec![0.0f32; d];
            match bits {
                1 => residual::<1>(&unit, &code, &mut left),
                2 => residual::<2>(&unit, &code, &mut left),
                _ => residual::<4>(&unit, &code, &mut left),
            }
            cone.signs.extend(left.chunks(64).map(|left| {
                left.iter().rev().fold(0, |word, &x| word << 1 | u64::from(x >= 0.0))
            }));
            let (mut code_code, mut code_signs, mut x_signs) = (0.0f64, 0.0f64, 0.0f64);
            for (x, left) in unit.iter().zip(&left) {
                let (code, sign) = (f64::from(x - left), if *left >= 0.0 { 1.0 } else { -1.0 });
                code_code += code * code;
                code_signs += code * sign;
                x_signs += f64::from(*x) * sign;
            }
            let (signs_signs, kept_f64) = (d as f64, f64::from(kept));
            let determinant = code_code * signs_signs - code_signs * code_signs;
            let raw_prod = if kept > 0.0 { (norm / kept_f64) as f32 } else { 0.0 };
            let mut fine = [raw_prod, 0.0];
            if determinant > 1e-9 {
                let a = (kept_f64 * signs_signs - x_signs * code_signs) / determinant;
                let b = (x_signs * code_code - kept_f64 * code_signs) / determinant;
                let kept_comb = a * kept_f64 + b * x_signs;
                if kept_comb > 1e-9 {
                    fine = [a, b].map(|times| (times * norm / kept_comb) as f32);
                }
            }
            cone.fine.push(fine);
        }

        cone.ids.push(id);
        let rf = r_scaled as f32;
        cone.radii.push(rf);
        cone.span = [cone.span[0].min(rf), cone.span[1].max(rf)];
        self.places.insert(id, Place::Cone(c as u32, at as u32));
    }

    pub fn delete(&mut self, id: u64) -> bool {
        let Some(place) = self.places.remove(&id) else {
            return false;
        };
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        match place {
            Place::Pending(at) => {
                let at = at as usize;
                self.pending_ids.swap_remove(at);
                self.pending_r.swap_remove(at);
                let last = self.pending_ids.len();
                self.pending_u.copy_within(last * d.., at * d);
                self.pending_u.truncate(last * d);
                if at < last {
                    self.places.insert(self.pending_ids[at], Place::Pending(at as u32));
                }
            }
            Place::Cone(c, at) => {
                let (cone, at) = (&mut self.cones[c as usize], at as usize);
                cone.ids.swap_remove(at);
                cone.radii.swap_remove(at);
                let last = cone.ids.len();
                let block = d / 8 * bits * LANES;
                for row in 0..block / LANES {
                    let from = last / LANES * block + row * LANES + last % LANES;
                    cone.codes[at / LANES * block + row * LANES + at % LANES] = cone.codes[from];
                }
                let (dst_b, dst_l) = (at / LANES, at % LANES);
                let (src_b, src_l) = (last / LANES, last % LANES);
                cone.factors[dst_b].prod[dst_l] = cone.factors[src_b].prod[src_l];
                cone.factors[dst_b].x_quarter_ratio[dst_l] = cone.factors[src_b].x_quarter_ratio[src_l];
                cone.factors[dst_b].w_sq[dst_l] = cone.factors[src_b].w_sq[src_l];
                cone.factors[dst_b].sinh_dx[dst_l] = cone.factors[src_b].sinh_dx[src_l];
                cone.factors[dst_b].cosh_dx[dst_l] = cone.factors[src_b].cosh_dx[src_l];
                cone.codes.truncate(last.div_ceil(LANES) * block);
                cone.factors.truncate(last.div_ceil(LANES));
                if self.cfg.store_exact {
                    cone.largest.swap_remove(at);
                    cone.exact.copy_within(last * d.., at * d);
                    cone.exact.truncate(last * d);
                } else {
                    let words = d.div_ceil(64);
                    cone.fine.swap_remove(at);
                    cone.signs.copy_within(last * words.., at * words);
                    cone.signs.truncate(last * words);
                }
                if at < last {
                    self.places.insert(cone.ids[at], Place::Cone(c, at as u32));
                }
            }
        }
        true
    }

    pub fn build(&mut self) {
        for c in (0..self.cones.len()).rev().filter(|&c| self.cones[c].ids.is_empty()).collect::<Vec<_>>() {
            self.cones.swap_remove(c);
            self.centers.swap_remove(c);
            if let Some(moved) = self.cones.get(c) {
                for (at, &id) in moved.ids.iter().enumerate() {
                    self.places.insert(id, Place::Cone(c as u32, at as u32));
                }
            }
        }
        let ids = std::mem::take(&mut self.pending_ids);
        let radii = std::mem::take(&mut self.pending_r);
        let units = std::mem::take(&mut self.pending_u);
        let unit = |i: u32| &units[i as usize * self.d_pad..][..self.d_pad];
        let (mut u_f32, mut rough) = (Vec::new(), Vec::new());
        let mut cones: Vec<(f64, Vec<f64>, Vec<u32>)> = Vec::new();
        let mut groups: Vec<(Vec<u32>, usize)> = vec![((0..ids.len() as u32).collect(), 0)];
        while let Some((group, depth)) = groups.pop() {
            if group.is_empty() {
                continue;
            }
            let sample_pts: Vec<(f64, &[f64])> = group.iter().map(|&i| (radii[i as usize], unit(i))).collect();
            let (centers, stop_here) = self.find_centers(&sample_pts, depth);
            if centers.len() == 1 {
                let far: Vec<f64> = group
                    .iter()
                    .map(|&i| {
                        let r = radii[i as usize];
                        centers.exact_dist(0, r, r.sinh(), unit(i))
                    })
                    .collect();
                let most = STRAY * far.iter().sum::<f64>() / far.len() as f64 + 1e-6;
                let may_split = self.cfg.num_cones.is_none() && depth < 3;
                let (strays, group): (Vec<_>, Vec<_>) =
                    group.into_iter().zip(far).partition(|&(_, far)| may_split && far > most);
                cones.push((centers.radii[0], centers.unit(0).to_vec(), group.into_iter().map(|(i, _)| i).collect()));
                if !strays.is_empty() {
                    let stray_ids: Vec<u32> = strays.into_iter().map(|(i, _)| i).collect();
                    let isolated = stray_ids.len() <= 64
                        && stray_ids.iter().all(|&si| {
                            let (r0, u0) = (radii[si as usize], unit(si));
                            let s0 = r0.sinh();
                            stray_ids
                                .iter()
                                .filter(|&&sj| sj != si)
                                .all(|&sj| {
                                    hav_to_dist(hav_unit(
                                        r0,
                                        s0,
                                        u0,
                                        radii[sj as usize],
                                        radii[sj as usize].sinh(),
                                        unit(sj),
                                    )) >= 6.0
                                })
                        });
                    if isolated {
                        for si in stray_ids {
                            cones.push((radii[si as usize], unit(si).to_vec(), vec![si]));
                        }
                    } else {
                        groups.push((stray_ids, depth + 1));
                    }
                }
                continue;
            }
            let mut parts = vec![Vec::new(); centers.len()];
            let whole = group.len();
            for i in group {
                let r = radii[i as usize];
                parts[centers.closest(r, unit(i), &mut u_f32, &mut rough).0].push(i);
            }
            for (c, part) in parts.into_iter().enumerate() {
                if part.is_empty() {
                    continue;
                }
                // Peel off extreme radial/geodesic outliers from a tight core in one pass so
                // e.g. `r = 30` spikes never get quantized inside an `r = 8` cone's `S_c` frame.
                let mut part = part;
                if self.cfg.num_cones.is_none() && !stop_here && part.len() > 1 {
                    let dists: Vec<f64> = part
                        .iter()
                        .map(|&i| {
                            let r = radii[i as usize];
                            centers.exact_dist(c, r, r.sinh(), unit(i))
                        })
                        .collect();
                    let mut sorted = dists.clone();
                    let mid = sorted.len() / 2;
                    let median = *sorted.select_nth_unstable_by(mid, f64::total_cmp).1;
                    if median < 3.0 {
                        let cutoff = (STRAY * median).max(6.0);
                        let (strays, core): (Vec<_>, Vec<_>) =
                            part.iter().copied().zip(dists).partition(|&(_, d)| d > cutoff);
                        if !strays.is_empty() && !core.is_empty() {
                            part = core.into_iter().map(|(i, _)| i).collect();
                            let stray_ids: Vec<u32> = strays.into_iter().map(|(i, _)| i).collect();
                            // If strays are mutually isolated (huge pairwise distances), give each
                            // its own exact frame instead of forcing them into one coarse cone.
                            if stray_ids.len() <= 64 {
                                let mut isolated = true;
                                for &si in &stray_ids {
                                    let r0 = radii[si as usize];
                                    let s0 = r0.sinh();
                                    let u0 = unit(si);
                                    let nearest_other = stray_ids
                                        .iter()
                                        .filter(|&&sj| sj != si)
                                        .map(|&sj| hav_to_dist(hav_unit(r0, s0, u0, radii[sj as usize], radii[sj as usize].sinh(), unit(sj))))
                                        .fold(f64::INFINITY, f64::min);
                                    if nearest_other < 6.0 {
                                        isolated = false;
                                        break;
                                    }
                                }
                                if isolated {
                                    for si in stray_ids {
                                        cones.push((radii[si as usize], unit(si).to_vec(), vec![si]));
                                    }
                                } else {
                                    groups.push((stray_ids, depth + 1));
                                }
                            } else {
                                groups.push((stray_ids, depth + 1));
                            }
                        }
                    }
                }
                if part.len() == whole
                    || stop_here
                    || depth >= 2
                    || part.len() <= POINTS_PER_CONE
                    || self.cfg.num_cones.is_some()
                {
                    cones.push((centers.radii[c], centers.unit(c).to_vec(), part));
                } else {
                    groups.push((part, depth + 1));
                }
            }
        }
        for (r_c, c_hat, members) in cones {
            let cone = self.cones.len();
            self.centers.push(r_c, &c_hat);
            self.cones.push(Cone::new());
            for i in members {
                self.add(cone, ids[i as usize], radii[i as usize], &units[i as usize * self.d_pad..][..self.d_pad]);
            }
            self.cones[cone].shrink_to_fit();
        }
    }

    pub fn rebuild(&mut self) -> bool {
        if self.cfg.store_exact {
            let centers = std::mem::replace(&mut self.centers, Centers::new(self.d_pad));
            for (c, cone) in std::mem::take(&mut self.cones).into_iter().enumerate() {
                let c_hat = centers.unit(c);
                let inv_s = 1.0 / centers.scales[c];
                let mut local = vec![0.0f32; self.d_pad];
                for (((&id, &rf), x), &largest) in cone
                    .ids
                    .iter()
                    .zip(&cone.radii)
                    .zip(cone.exact.chunks_exact(self.d_pad))
                    .zip(&cone.largest)
                {
                    f16_to_f32_slice(x, &mut local);
                    let r = f64::from(rf);
                    let mut u = vec![0.0f64; self.d_pad];
                    if r > 0.0 {
                        for i in 0..self.d_pad {
                            u[i] = c_hat[i] + f64::from(local[i] * largest) * inv_s;
                        }
                        let norm = dot(&u, &u).sqrt();
                        if norm > 1e-15 {
                            let inv = 1.0 / norm;
                            for v in &mut u {
                                *v *= inv;
                            }
                        }
                    }
                    self.wait(id, r, &u);
                }
            }
        }
        self.build();
        self.cfg.store_exact
    }

    /// Computes the exact cancellation-free hyperbolic Fréchet centroid `(r_c*, c_hat)` of `sample`.
    fn polar_centroid(d: usize, sample: &[(f64, &[f64])]) -> (f64, Vec<f64>) {
        let mut sum_u = vec![0.0f64; d];
        let mut sum_r = 0.0f64;
        let mut nonzero = 0usize;
        for &(r, u) in sample {
            sum_r += r;
            if r > 0.0 {
                nonzero += 1;
                for (s, &x) in sum_u.iter_mut().zip(u) {
                    *s += x;
                }
            }
        }
        let mean_r = sum_r / sample.len() as f64;
        if nonzero == 0 {
            return (0.0, sum_u);
        }
        let norm = dot(&sum_u, &sum_u).sqrt();
        if norm <= 1e-12 {
            return (0.0, vec![0.0f64; d]);
        }
        let inv = 1.0 / norm;
        for x in &mut sum_u {
            *x *= inv;
        }
        // Cancellation-free half angular variance: 0.5 * mean(||u_i - c_hat||^2) = 1 - R.
        // Origin points (r = 0) contribute 1.0 (zero angular concentration).
        let mut half_var = 0.0f64;
        for &(r, u) in sample {
            half_var += if r > 0.0 { 0.5 * sq_diff_f64(u, &sum_u) } else { 1.0 };
        }
        half_var /= sample.len() as f64;
        (frechet_centroid_radius(mean_r, half_var), sum_u)
    }

    /// Runs `iters` iterations of cancellation-free hyperbolic Fréchet Lloyd refinement.
    fn refine_centers(d: usize, mut centers: Centers, sample: &[(f64, &[f64])], iters: usize) -> Centers {
        let (mut u_f32, mut rough) = (Vec::new(), Vec::new());
        let mut before = Vec::new();
        for _ in 0..iters {
            let closest: Vec<usize> = sample
                .iter()
                .map(|&(r, u)| centers.closest(r, u, &mut u_f32, &mut rough).0)
                .collect();
            if closest == before {
                break;
            }
            let k = centers.len();
            let mut buckets: Vec<Vec<(f64, &[f64])>> = vec![Vec::new(); k];
            for (&c, &pt) in closest.iter().zip(sample) {
                buckets[c].push(pt);
            }
            let old = std::mem::replace(&mut centers, Centers::new(d));
            for (c, bucket) in buckets.iter().enumerate() {
                if bucket.is_empty() {
                    centers.push(old.radii[c], old.unit(c));
                } else {
                    let (rc, uc) = Self::polar_centroid(d, bucket);
                    centers.push(rc, &uc);
                }
            }
            before = closest;
        }
        centers
    }

    fn find_centers(&self, points: &[(f64, &[f64])], depth: usize) -> (Centers, bool) {
        let (d, n) = (self.d_pad, points.len());
        let most = self.cfg.num_cones.unwrap_or((n / POINTS_PER_CONE).clamp(FEWEST_CONES, MOST_CONES)).min(n);
        let sample_len = n.min((most * SAMPLE_PER_CONE).max(LEAST_SAMPLE));
        let sample: Vec<(f64, &[f64])> = if sample_len == n {
            points.to_vec()
        } else {
            let mut step = (n / sample_len).max(1);
            let gcd = |mut a: usize, mut b: usize| {
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            };
            while gcd(step, n) != 1 {
                step += 1;
            }
            (0..sample_len).map(|i| points[(i * step) % n]).collect()
        };
        let sinhs: Vec<f64> = sample.iter().map(|&(r, _)| r.sinh()).collect();

        let mut centers = Centers::new(d);
        let mut nearest_hav = vec![f64::INFINITY; sample_len];
        let mut distances = vec![0.0f64; sample_len];
        let mut spreads: Vec<[f64; 2]> = Vec::new();
        let mut next = 0usize;
        while centers.len() < most {
            let (cr, cu) = sample[next];
            let cs = sinhs[next];
            centers.push(cr, cu);
            next = 0;
            for (i, &(r, u)) in sample.iter().enumerate() {
                let h = hav_unit(cr, cs, cu, r, sinhs[i], u);
                if h < nearest_hav[i] {
                    nearest_hav[i] = h;
                    distances[i] = hav_to_dist(h);
                }
                if nearest_hav[i] > nearest_hav[next] {
                    next = i;
                }
            }
            spreads.push([distances.iter().sum::<f64>() / sample_len as f64, distances[next]]);
        }

        let mut stop_here = false;
        if self.cfg.num_cones.is_none() {
            let single_mean = spreads[0][0];
            let best = *spreads.last().unwrap();
            let enough = best.map(|spread| spread * GOOD_ENOUGH + 1e-9);
            let chosen = if n <= 32 && single_mean <= COMPACT_MEAN {
                1
            } else {
                1 + spreads
                    .iter()
                    .position(|s| s[0] <= enough[0] && s[1] <= enough[1])
                    .unwrap_or(spreads.len() - 1)
            };
            if chosen == 1 && depth == 0 && n >= POINTS_PER_CONE * 2 && single_mean > COMPACT_MEAN {
                // Distinguish genuine hierarchies (whose subtrees form angular cones on S^{d-1}
                // with Fréchet centroids at their hyperbolic LCAs) from isotropic `flat` balls.
                let (r1, u1) = Self::polar_centroid(d, &sample);
                let s1 = r1.sinh();
                let mean_1 = sample
                    .iter()
                    .zip(&sinhs)
                    .map(|(&(r, u), &s)| hav_to_dist(hav_unit(r1, s1, &u1, r, s, u)))
                    .sum::<f64>()
                    / sample_len as f64;
                let k_test = (n / POINTS_PER_CONE).clamp(8, 32).min(sample_len);
                let nonzero: Vec<usize> = (0..sample_len).filter(|&i| sample[i].0 > 0.0).collect();
                if nonzero.len() >= k_test {
                    let mut ang_seeds: Vec<usize> = Vec::with_capacity(k_test);
                    let mut min_ang = vec![f64::INFINITY; nonzero.len()];
                    let mut pick = 0usize;
                    while ang_seeds.len() < k_test {
                        let s_idx = nonzero[pick];
                        ang_seeds.push(s_idx);
                        let su = sample[s_idx].1;
                        pick = 0;
                        for (pos, &idx) in nonzero.iter().enumerate() {
                            let d2 = sq_diff_f64(su, sample[idx].1);
                            if d2 < min_ang[pos] {
                                min_ang[pos] = d2;
                            }
                            if min_ang[pos] > min_ang[pick] {
                                pick = pos;
                            }
                        }
                    }
                    let mut buckets: Vec<Vec<(f64, &[f64])>> = vec![Vec::new(); k_test];
                    for &(r, u) in &sample {
                        let mut best_c = 0usize;
                        let mut best_d2 = f64::INFINITY;
                        for (ci, &si) in ang_seeds.iter().enumerate() {
                            let d2 = sq_diff_f64(u, sample[si].1);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_c = ci;
                            }
                        }
                        buckets[best_c].push((r, u));
                    }
                    let mut probe = Centers::new(d);
                    for b in &buckets {
                        if !b.is_empty() {
                            let (rc, uc) = Self::polar_centroid(d, b);
                            probe.push(rc, &uc);
                        }
                    }
                    let probe = Self::refine_centers(d, probe, &sample, 2);
                    let (mut u_f32, mut rough) = (Vec::new(), Vec::new());
                    let mean_k = sample
                        .iter()
                        .map(|&(r, u)| probe.closest(r, u, &mut u_f32, &mut rough).1)
                        .sum::<f64>()
                        / sample_len as f64;
                    if mean_k < mean_1 * TREE_LLOYD_GAIN {
                        return (Self::refine_centers(d, probe, &sample, REFINEMENTS - 2), true);
                    }
                }
                centers.truncate(1);
                stop_here = true;
            } else {
                centers.truncate(chosen);
            }
        }

        (Self::refine_centers(d, centers, &sample, REFINEMENTS), stop_here)
    }

    pub fn search_polar(
        &self,
        radius: f64,
        unit_dir: &[f64],
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        self.search_polar_with_stats(radius, unit_dir, k, rerank_candidates, 0).0
    }

    pub fn search_polar_with_stats(
        &self,
        radius: f64,
        unit_dir: &[f64],
        k: usize,
        rerank_candidates: usize,
        nprobe: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        assert_eq!(unit_dir.len(), self.cfg.dim, "query polar dimension mismatch");
        if !radius.is_finite() || radius < 0.0 || unit_dir.iter().any(|x| !x.is_finite()) {
            return (Vec::new(), ConeSearchStats { total_vectors: self.len(), ..Default::default() });
        }
        let r_scaled = (radius * self.scale()).min(MAX_TANGENT_RADIUS);
        let norm = dot(unit_dir, unit_dir).sqrt();
        if r_scaled == 0.0 || norm == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), None, k, rerank_candidates, nprobe)
        } else {
            let inv = 1.0 / norm;
            self.search(r_scaled, unit_dir.iter().map(|&x| x * inv), None, k, rerank_candidates, nprobe)
        }
    }

    pub fn search_lorentz(&self, _q0: f32, qs: &[f32], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        self.search_with_stats(qs, k, rerank_candidates, 0).0
    }

    pub fn search_lorentz_f64(&self, qs: &[f64], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        if qs.iter().any(|x| !x.is_finite()) {
            return Vec::new();
        }
        let norm = dot(qs, qs).sqrt();
        let rho = norm * self.scale();
        if norm == 0.0 || rho == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), None, k, rerank_candidates, 0).0
        } else {
            let inv = 1.0 / norm;
            self.search(rho.asinh(), qs.iter().map(|&x| x * inv), None, k, rerank_candidates, 0).0
        }
    }

    pub fn search_poincare(&self, u: &[f32], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        assert_eq!(u.len(), self.cfg.dim, "poincare dimension mismatch");
        if u.iter().any(|x| !x.is_finite()) {
            return Vec::new();
        }
        let (r_scaled, inv) = self.poincare_polar(u);
        if inv == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), None, k, rerank_candidates, 0).0
        } else {
            self.search(r_scaled, u.iter().map(|&x| f64::from(x) * inv), None, k, rerank_candidates, 0).0
        }
    }

    pub fn search_tangent(
        &self,
        v: &[f32],
        radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        self.search_tangent_in_band(v, radius, None, k, rerank_candidates)
    }

    pub(crate) fn search_tangent_in_band(
        &self,
        v: &[f32],
        radius: Option<f32>,
        band: Option<(f32, f32)>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        assert_eq!(v.len(), self.cfg.dim, "tangent dimension mismatch");
        if v.iter().any(|x| !x.is_finite()) || radius.is_some_and(|r| !r.is_finite()) {
            return Vec::new();
        }
        let (r_scaled, inv) = tangent_polar(v, radius, self.scale());
        if inv == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), band, k, rerank_candidates, 0).0
        } else {
            self.search(r_scaled, v.iter().map(|&x| f64::from(x) * inv), band, k, rerank_candidates, 0).0
        }
    }

    pub fn search_by_abstraction(
        &self,
        _q0: f32,
        qs: &[f32],
        min_radius: f32,
        max_radius: f32,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        if qs.iter().any(|x| !x.is_finite()) {
            return Vec::new();
        }
        let norm = qs.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let rho = norm * self.scale();
        let band = Some((min_radius, max_radius));
        if norm == 0.0 || rho == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), band, k, rerank_candidates, 0).0
        } else {
            let inv = 1.0 / norm;
            self.search(rho.asinh(), qs.iter().map(|&x| f64::from(x) * inv), band, k, rerank_candidates, 0).0
        }
    }

    pub fn search_with_stats(
        &self,
        qs: &[f32],
        k: usize,
        rerank_candidates: usize,
        nprobe: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        if qs.iter().any(|x| !x.is_finite()) {
            return (Vec::new(), ConeSearchStats { total_vectors: self.len(), ..Default::default() });
        }
        let norm = qs.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let rho = norm * self.scale();
        if norm == 0.0 || rho == 0.0 {
            self.search(0.0, std::iter::repeat_n(0.0, self.cfg.dim), None, k, rerank_candidates, nprobe)
        } else {
            let inv = 1.0 / norm;
            self.search(rho.asinh(), qs.iter().map(|&x| f64::from(x) * inv), None, k, rerank_candidates, nprobe)
        }
    }

    fn search(
        &self,
        rq: f64,
        qu_iter: impl Iterator<Item = f64>,
        band: Option<(f32, f32)>,
        k: usize,
        rerank: usize,
        nprobe: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        let band = band.map(|limits| Band::new(limits, self.scale()));
        let (k, rerank) = (k.min(self.len()), rerank.min(self.len()));
        let mut stats = ConeSearchStats { total_vectors: self.len(), ..Default::default() };
        if k == 0 || !rq.is_finite() {
            return (Vec::new(), stats);
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.prepare_unit(qu_iter, &mut scratch.query_u);
            if scratch.query_u.iter().any(|x| !x.is_finite()) {
                return (Vec::new(), stats);
            }
            let sq = rq.sinh();
            scratch.top.clear();
            for ((u, &rx), &id) in self
                .pending_u
                .chunks_exact(self.d_pad)
                .zip(&self.pending_r)
                .zip(&self.pending_ids)
            {
                let rf = rx as f32;
                if band.is_none_or(|band| band.has(rf)) {
                    let h = hav_unit(rq, sq, &scratch.query_u, rx, rx.sinh(), u);
                    keep(&mut scratch.top, k, (h, id, rf));
                }
            }
            stats.vectors_scanned = self.pending_ids.len();
            self.order_cones(rq, sq, band, k, scratch);
            self.scan_cones(rq, sq, band, k, rerank, nprobe, scratch, &mut stats);
            stats.cones_pruned = self.num_cones() - stats.cones_checked;

            let (c, scale) = (self.cfg.curvature, self.scale() as f32);
            let hits = scratch.top.iter().map(|&(hav, id, radius)| {
                let h = hav.max(0.0);
                HyperbolicHit {
                    id,
                    distance: (hav_to_dist(h) as f32) / scale,
                    score: ((1.0 + 2.0 * h) as f32) / c,
                    radius: radius / scale,
                }
            });
            (hits.collect(), stats)
        })
    }

    fn order_cones(&self, rq: f64, sq: f64, band: Option<Band>, k: usize, scratch: &mut Scratch) {
        let Scratch { query_u, query_u_f32, rough, order, .. } = scratch;
        query_u_f32.resize(self.d_pad, 0.0);
        narrow_unit(query_u, query_u_f32);
        let mut surely = f64::INFINITY;
        rough.clear();
        for (i, cone) in self.cones.iter().enumerate() {
            if cone.ids.is_empty() || band.is_some_and(|band| band.has_none_of(cone.span)) {
                continue;
            }
            let (d_lo, d_hi) = self.centers.roughly_bounds(i, rq, sq, query_u_f32);
            let rad_lo = if rq < f64::from(cone.span[0]) {
                f64::from(cone.span[0]) - rq
            } else if rq > f64::from(cone.span[1]) {
                rq - f64::from(cone.span[1])
            } else {
                0.0
            };
            let lb_rough = (d_lo - cone.reach).max(rad_lo);
            rough.push((lb_rough, d_hi, i as u32));
            if cone.ids.len() >= k && band.is_none_or(|band| band.has_all_of(cone.span)) {
                surely = surely.min(d_hi + cone.reach);
            }
        }
        surely += BOUND_SLACK;
        order.clear();
        for &(lb_rough, _, i) in rough.iter() {
            if lb_rough > surely {
                continue;
            }
            let cone = &self.cones[i as usize];
            let dc = self.centers.exact_dist(i as usize, rq, sq, query_u);
            let rad_lo = if rq < f64::from(cone.span[0]) {
                f64::from(cone.span[0]) - rq
            } else if rq > f64::from(cone.span[1]) {
                rq - f64::from(cone.span[1])
            } else {
                0.0
            };
            let bound = (dc - cone.reach).max(rad_lo);
            order.push((bound, dc, i));
        }
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn local_hav(
        &self,
        cone: &Cone,
        at: usize,
        rq: f32,
        q_ratio: f32,
        w_q: &[f32],
        rerank_buf: &mut [f32],
    ) -> f64 {
        let x = &cone.exact[at * self.d_pad..][..self.d_pad];
        f16_to_f32_slice(x, rerank_buf);
        let diff_sq = sq_diff_scaled_f32(rerank_buf, cone.largest[at], w_q);
        let dr = (0.5 * (rq - cone.radii[at])).sinh();
        let x_quarter = cone.factors[at / LANES].x_quarter_ratio[at % LANES];
        f64::from(dr * dr + q_ratio * x_quarter * diff_sq)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_cones(
        &self,
        rq: f64,
        sq: f64,
        band: Option<Band>,
        k: usize,
        rerank: usize,
        nprobe: usize,
        scratch: &mut Scratch,
        stats: &mut ConeSearchStats,
    ) {
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        let Scratch { query_u, order, local, rerank_buf, luts, scores, found, inside, pool, top, .. } = scratch;
        let (pool_len, block, words) = (rerank.max(k), d / 8 * bits * LANES, d.div_ceil(64));
        local.resize(d, 0.0);
        rerank_buf.resize(d, 0.0);
        pool.clear();
        let rq_f32 = rq as f32;
        let mut min = f32::NEG_INFINITY;

        for (i, &(bound, _, c)) in order.iter().enumerate() {
            let full = top.len() == k && bound > hav_to_dist(top[k - 1].0) + BOUND_SLACK;
            if full || (nprobe > 0 && i == nprobe) {
                break;
            }
            let cone = &self.cones[c as usize];
            stats.cones_checked += 1;

            let (r_c, s_c, c_hat) = (self.centers.radii[c as usize], self.centers.scales[c as usize], self.centers.unit(c as usize));
            sub_scaled_f32(query_u, c_hat, s_c, local);
            let w_q_sq = local.iter().map(|&x| x * x).sum::<f32>();
            let q_ratio = (sq / s_c) as f32;

            let part = band.filter(|band| !band.has_all_of(cone.span));
            if let Some(band) = part {
                inside.resize(cone.radii.len(), 0);
                let mut count = 0;
                for (at, &radius) in (0..).zip(&cone.radii) {
                    inside[count] = at;
                    count += usize::from(band.has(radius));
                }
                inside.truncate(count);
                if self.cfg.store_exact && inside.len() <= cone.ids.len() / NARROW_BAND {
                    stats.vectors_scanned += inside.len();
                    for &at in inside.iter() {
                        let at = at as usize;
                        let h = self.local_hav(cone, at, rq_f32, q_ratio, local, rerank_buf);
                        keep(top, k, (h, cone.ids[at], cone.radii[at]));
                    }
                    continue;
                }
            }

            stats.vectors_scanned += cone.ids.len();
            let (offset, scale) = match bits {
                1 => tabulate::<4>(local, luts),
                2 => tabulate::<2>(local, luts),
                _ => tabulate::<1>(local, luts),
            };
            let (offset_q, scale_q) = (offset * q_ratio, scale * q_ratio);

            let dq = rq - r_c;
            let use_fast_dr = dq.abs() <= FAST_DR_LIMIT && cone.max_dr <= FAST_DR_LIMIT;
            let (sq_dq, cq_dq) = ((0.5 * dq).sinh() as f32, (0.5 * dq).cosh() as f32);

            let mut sums = [0u16; LANES];
            scores.resize(cone.factors.len() * LANES, 0.0);
            let blocks = cone.codes.chunks_exact(block).zip(&cone.factors);
            for ((codes, bf), (b, out_scores)) in blocks.zip(scores.as_chunks_mut().0.iter_mut().enumerate()) {
                let next = cone.codes.get((b + 1) * block..(b + 2) * block).unwrap_or(codes);
                fastscan_4bit_small_lut_32(codes, next, luts, &mut sums);
                let mut plus = [0.0f32; LANES];
                if use_fast_dr {
                    for l in 0..LANES {
                        let dr_s = sq_dq * bf.cosh_dx[l] - cq_dq * bf.sinh_dx[l];
                        plus[l] = -(dr_s * dr_s) - q_ratio * bf.x_quarter_ratio[l] * (w_q_sq + bf.w_sq[l]);
                    }
                } else {
                    let base = b * LANES;
                    for l in 0..LANES {
                        let rx = cone.radii.get(base + l).copied().unwrap_or(rq_f32);
                        let dr_s = (0.5 * (rq_f32 - rx)).sinh();
                        plus[l] = -(dr_s * dr_s) - q_ratio * bf.x_quarter_ratio[l] * (w_q_sq + bf.w_sq[l]);
                    }
                }
                fastscan_scores_32(&sums, [offset_q, scale_q], [&bf.prod, &plus], min, out_scores);
            }
            scores.truncate(cone.ids.len());
            if let Some(band) = part {
                for (score, &radius) in scores.iter_mut().zip(&cone.radii) {
                    if !band.has(radius) {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }

            for candidate in pool.iter_mut() {
                candidate.1 = ELSEWHERE;
            }
            found.clear();
            if pool.len() < pool_len {
                find_at_least(scores, guess_least(scores, pool_len), None, found);
                if found.len() < pool_len {
                    found.clear();
                    found.extend(0..scores.len() as u32);
                }
            } else {
                find_at_least(scores, min, None, found);
            }
            if part.is_some() {
                found.retain(|&at| scores[at as usize] > f32::NEG_INFINITY);
            }
            pool.extend(found.iter().map(|&at| (scores[at as usize], at)));
            if pool.len() >= pool_len {
                min = pool.select_nth_unstable_by(pool_len - 1, |a, b| b.0.total_cmp(&a.0)).1.0;
                pool.truncate(pool_len);
            }

            for (idx_p, &(score, at)) in pool.iter().enumerate() {
                if at == ELSEWHERE {
                    continue;
                }
                let at = at as usize;
                if self.cfg.store_exact
                    && let Some(&(_, soon)) = pool.get(idx_p + 2)
                    && soon != ELSEWHERE
                {
                    for line in cone.exact[soon as usize * d..][..d].chunks(32) {
                        prefetch_read(line.as_ptr());
                    }
                }
                let hav = if rerank == 0 {
                    f64::from((-score).max(0.0))
                } else if self.cfg.store_exact {
                    self.local_hav(cone, at, rq_f32, q_ratio, local, rerank_buf)
                } else {
                    let bf = &cone.factors[at / LANES];
                    let lane = at % LANES;
                    let dr = (0.5 * (rq_f32 - cone.radii[at])).sinh();
                    let rad_sq = dr * dr;
                    let x_quarter = bf.x_quarter_ratio[lane];
                    let w_x_sq = bf.w_sq[lane];
                    let plus = -rad_sq - q_ratio * x_quarter * (w_q_sq + w_x_sq);
                    let denom = q_ratio * bf.prod[lane];
                    let code_dot = if denom > 0.0 { (score - plus) / denom } else { 0.0 };
                    let signs_dot = qjl_asymmetric_dot(&cone.signs[at * words..][..words], local);
                    let [code_times, signs_times] = cone.fine[at];
                    let dot_hat = code_dot * code_times + signs_dot * signs_times;
                    let diff_sq = (w_q_sq + w_x_sq - 2.0 * dot_hat).max(0.0);
                    f64::from(rad_sq + q_ratio * x_quarter * diff_sq)
                };
                keep(top, k, (hav, cone.ids[at], cone.radii[at]));
            }
        }
    }
}

fn keep(top: &mut Vec<(f64, u64, f32)>, k: usize, hit: (f64, u64, f32)) {
    let before = |a: &(f64, u64, f32)| a.0.total_cmp(&hit.0).then(a.1.cmp(&hit.1)).is_lt();
    if top.len() == k {
        if before(&top[k - 1]) {
            return;
        }
        top.pop();
    }
    let at = top.partition_point(before);
    top.insert(at, hit);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::hyperbolic::{lorentz_distance, lorentz_to_poincare};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn unit(&mut self, dim: usize) -> Vec<f64> {
            let v: Vec<f64> = (0..dim).map(|_| (0..12).map(|_| self.next()).sum::<f64>() - 6.0).collect();
            let inv = 1.0 / dot(&v, &v).sqrt().max(1e-15);
            v.iter().map(|x| x * inv).collect()
        }
        fn at(&mut self, dim: usize, scaled_radius: f64, c: f64) -> Vec<f64> {
            let u = self.unit(dim);
            let times = scaled_radius.sinh() / c.sqrt();
            u.iter().map(|x| x * times).collect()
        }
        fn clouds(&mut self, dim: usize, clouds: usize, n: usize, scaled_radius: f64, c: f64) -> Vec<Vec<f64>> {
            let centers: Vec<_> = (0..clouds).map(|_| self.at(dim, scaled_radius, c)).collect();
            (0..n)
                .map(|i| {
                    let r = 0.8 + 0.4 * self.next();
                    lorentz_boost_from_origin(&centers[i % clouds], &self.at(dim, r, c), c).1
                })
                .collect()
        }
        fn polar_clouds(&mut self, dim: usize, clouds: usize, n: usize, radius: f64) -> Vec<(f64, Vec<f64>)> {
            let centers: Vec<_> = (0..clouds).map(|_| self.unit(dim)).collect();
            (0..n)
                .map(|i| {
                    let r_loc = 0.8 + 0.4 * self.next();
                    let u_loc = self.unit(dim);
                    polar_boost_from_origin(radius, &centers[i % clouds], r_loc, &u_loc)
                })
                .collect()
        }
    }

    fn index(cfg: MobiusConfig, points: &[Vec<f64>]) -> MobiusConeIndex {
        let mut index = MobiusConeIndex::new(cfg);
        for (id, x) in points.iter().enumerate() {
            index.insert_lorentz_f64(id as u64, x);
        }
        index.build();
        index
    }

    fn truth<'a>(points: impl Iterator<Item = (u64, &'a Vec<f64>)>, q: &[f64], c: f64) -> Vec<(u64, f64)> {
        let mut all: Vec<_> = points.map(|(id, x)| (id, lorentz_distance_f64(q, x, c))).collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        all
    }

    fn enumerate(points: &[Vec<f64>]) -> impl Iterator<Item = (u64, &Vec<f64>)> {
        points.iter().enumerate().map(|(id, x)| (id as u64, x))
    }

    fn recall(index: &MobiusConeIndex, points: &[Vec<f64>], queries: &[Vec<f64>], k: usize, rerank: usize) -> f64 {
        let mut found = 0;
        for q in queries {
            let truth = truth(enumerate(points), q, f64::from(index.cfg.curvature));
            let hits = index.search_lorentz_f64(q, k, rerank);
            assert_eq!(hits.len(), k);
            found += hits.iter().filter(|hit| truth[..k].iter().any(|t| t.0 == hit.id)).count();
        }
        found as f64 / (queries.len() * k) as f64
    }

    #[test]
    fn boosts_keep_products_and_distances_and_have_an_inverse() {
        let mut rng = Rng(0xB005_7E57);
        for c in [0.3, 1.0, 2.5] {
            for dim in [3, 24, 129] {
                for radius in [0.0, 0.5, 3.0, 6.0, 10.0, 12.0] {
                    let center = rng.at(dim, radius, c);
                    let mut near: Vec<_> = (0..3)
                        .map(|_| lorentz_boost_from_origin(&center, &rng.at(dim, 1.5, c), c).1)
                        .collect();
                    near.push(rng.at(dim, 2.0, c));
                    let error = 1e-13 * (2.0 * radius).exp() + 1e-9;
                    let (origin_0, origin) = lorentz_boost_to_origin(&center, &center, c);
                    assert!((origin_0 - 1.0 / c.sqrt()).abs() < error);
                    assert!(origin.iter().all(|x| x.abs() < error), "{radius}: {origin:?}");
                    for x in &near {
                        let (x0, moved) = lorentz_boost_to_origin(&center, x, c);
                        assert!((x0 * x0 - dot(&moved, &moved) - 1.0 / c).abs() < 1e-9 * x0 * x0);
                        let (_, back) = lorentz_boost_from_origin(&center, &moved, c);
                        let size = dot(x, x).sqrt() + 1.0;
                        for (x, back) in x.iter().zip(&back) {
                            assert!((x - back).abs() < error * size, "c {c}, radius {radius}: {x} {back}");
                        }
                        let from_center = (x0 * c.sqrt()).max(1.0).acosh() / c.sqrt();
                        assert!((from_center - lorentz_distance_f64(&center, x, c)).abs() < 1e-4);
                        for y in &near {
                            let (y0, moved_y) = lorentz_boost_to_origin(&center, y, c);
                            let [before, after] = [(x, y), (&moved, &moved_y)].map(|(x, y)| {
                                let [x0, y0] = [x, y].map(|v| (1.0 / c + dot(v, v)).sqrt());
                                dot(x, y) - x0 * y0
                            });
                            let far = x0 * y0;
                            assert!((before - after).abs() < error * far, "c {c}, radius {radius}: {before} {after}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_boost_is_the_gyrotranslation_of_the_poincare_ball() {
        let mut rng = Rng(0x0061_7E57);
        for c in [0.5, 1.0, 3.0] {
            let to_ball = |x: &[f64]| -> Vec<f64> {
                let x0 = (1.0 / c + dot(x, x)).sqrt();
                x.iter().map(|x| x / (1.0 + c.sqrt() * x0)).collect()
            };
            for _ in 0..20 {
                let (center, x) = (rng.at(8, 2.0, c), rng.at(8, 1.5, c));
                let a: Vec<f64> = to_ball(&center).iter().map(|x| -x).collect();
                let b = to_ball(&x);
                let (ab, aa, bb) = (dot(&a, &b), dot(&a, &a), dot(&b, &b));
                let below = 1.0 + 2.0 * c * ab + c * c * aa * bb;
                let moved = to_ball(&lorentz_boost_to_origin(&center, &x, c).1);
                for i in 0..8 {
                    let sum = ((1.0 + 2.0 * c * ab + c * bb) * a[i] + (1.0 - c * aa) * b[i]) / below;
                    assert!((sum - moved[i]).abs() < 1e-12, "{sum} {}", moved[i]);
                }
            }
        }
    }

    #[test]
    fn f32_cone_screen_bound_never_falsely_prunes() {
        let mut rng = Rng(0xE440_7E57);
        for dim in [8, 96, 768] {
            let mut centers = Centers::new(dim);
            let pts: Vec<(f64, Vec<f64>)> = [0.0, 0.1, 2.0, 7.0, 12.0, 22.0, 28.0]
                .iter()
                .map(|&r| (r, rng.unit(dim)))
                .collect();
            for (r, u) in &pts {
                centers.push(*r, u);
            }
            for (rq, uq) in &pts {
                let mut q_f32 = vec![0.0f32; dim];
                narrow_unit(uq, &mut q_f32);
                let sq = rq.sinh();
                for i in 0..centers.len() {
                    let exact = centers.exact_dist(i, *rq, sq, uq);
                    let (lo, hi) = centers.roughly_bounds(i, *rq, sq, &q_f32);
                    assert!(
                        lo <= exact + 1e-9 && exact <= hi + 1e-9,
                        "dim={dim} rq={rq} rc={}: lo={lo} exact={exact} hi={hi}",
                        centers.radii[i]
                    );
                }
            }
        }
    }

    #[test]
    fn haversine_precision_beats_naive_lorentz_across_radii() {
        let (dim, n, k) = (64, 1_600, 10);
        let mut rng = Rng(0x1111_2222);
        let mut pts = rng.polar_clouds(dim, 8, n + 40, 12.0);
        let qs = pts.split_off(n);
        let mut hv32_hits = 0usize;
        let mut lor32_hits = 0usize;
        for (rq, uq) in &qs {
            let mut truth: Vec<(f64, usize)> = pts
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| (haversine_distance_f64(*rq, uq, *rx, ux, 1.0), i))
                .collect();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top_truth: Vec<usize> = truth[..k].iter().map(|x| x.1).collect();

            let uq32: Vec<f32> = uq.iter().map(|&v| v as f32).collect();
            let mut hv32: Vec<(f32, usize)> = pts
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| {
                    let ux32: Vec<f32> = ux.iter().map(|&v| v as f32).collect();
                    (haversine_distance_f32(*rq as f32, &uq32, *rx as f32, &ux32, 1.0), i)
                })
                .collect();
            hv32.sort_by(|a, b| a.0.total_cmp(&b.0));
            hv32_hits += hv32[..k].iter().filter(|x| top_truth.contains(&x.1)).count();

            let q0_32 = rq.cosh() as f32;
            let qs_32: Vec<f32> = uq.iter().map(|&v| (v * rq.sinh()) as f32).collect();
            let mut lor32: Vec<(f32, usize)> = pts
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| {
                    let x0_32 = rx.cosh() as f32;
                    let xs_32: Vec<f32> = ux.iter().map(|&v| (v * rx.sinh()) as f32).collect();
                    (lorentz_distance(q0_32, &qs_32, x0_32, &xs_32, 1.0), i)
                })
                .collect();
            lor32.sort_by(|a, b| a.0.total_cmp(&b.0));
            lor32_hits += lor32[..k].iter().filter(|x| top_truth.contains(&x.1)).count();
        }
        let hv32_recall = hv32_hits as f64 / (qs.len() * k) as f64;
        let lor32_recall = lor32_hits as f64 / (qs.len() * k) as f64;
        assert!(hv32_recall >= 0.99, "f32 Haversine recall@10 at r=12: {hv32_recall}");
        assert!(lor32_recall < 0.15, "naive f32 Lorentz unexpectedly survived at r=12: {lor32_recall}");

        let mut pts22 = rng.polar_clouds(dim, 8, 800 + 20, 22.0);
        let qs22 = pts22.split_off(800);
        let mut naive_f64_hits = 0usize;
        for (rq, uq) in &qs22 {
            let mut truth: Vec<(f64, usize)> = pts22
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| (haversine_distance_f64(*rq, uq, *rx, ux, 1.0), i))
                .collect();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top_truth: Vec<usize> = truth[..k].iter().map(|x| x.1).collect();

            let q0 = rq.cosh();
            let qx: Vec<f64> = uq.iter().map(|&v| v * rq.sinh()).collect();
            let mut naive64: Vec<(f64, usize)> = pts22
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| {
                    let x0 = rx.cosh();
                    let xx: Vec<f64> = ux.iter().map(|&v| v * rx.sinh()).collect();
                    (q0 * x0 - dot(&qx, &xx), i)
                })
                .collect();
            naive64.sort_by(|a, b| a.0.total_cmp(&b.0));
            naive_f64_hits += naive64[..k].iter().filter(|x| top_truth.contains(&x.1)).count();
        }
        let naive64_recall = naive_f64_hits as f64 / (qs22.len() * k) as f64;
        assert!(naive64_recall < 0.15, "naive f64 Lorentz at r=22 should collapse: {naive64_recall}");
    }

    #[test]
    fn deep_neighbours_are_found_where_f32_is_blind() {
        let (dim, n, k) = (64, 4_000, 10);
        for radius in [2.0, 10.0, 12.0] {
            let mut rng = Rng(0xDEE9_7E57);
            let mut points = rng.clouds(dim, 8, n + 40, radius, 1.0);
            let queries = points.split_off(n);
            let index_f16 = index(MobiusConfig::new(dim), &points);
            assert_eq!(index_f16.num_cones(), 8);
            let good = recall(&index_f16, &points, &queries, k, 64);
            assert!(good >= 0.98, "radius {radius}: {good}");

            let codes = MobiusConfig::new(dim).with_store_exact(false);
            let two = recall(&index(codes, &points), &points, &queries, k, 64);
            let four = recall(&index(codes.with_stage1_bits(4), &points), &points, &queries, k, 64);
            assert!(two >= 0.75 && four >= 0.85 && four > two, "radius {radius}: {two} {four}");
        }
    }

    #[test]
    fn polar_adaptive_cones_survive_r22_beyond_f64_lorentz_wall() {
        let (dim, n, k) = (64, 3_200, 10);
        let mut rng = Rng(0x2200_7E57);
        let mut pts = rng.polar_clouds(dim, 8, n + 40, 22.0);
        let qs = pts.split_off(n);

        let mut idx_f16 = MobiusConeIndex::new(MobiusConfig::new(dim));
        let mut idx_2bit = MobiusConeIndex::new(MobiusConfig::new(dim).with_store_exact(false));
        let mut idx_4bit = MobiusConeIndex::new(MobiusConfig::new(dim).with_stage1_bits(4).with_store_exact(false));
        for (id, (r, u)) in pts.iter().enumerate() {
            idx_f16.insert_polar(id as u64, *r, u);
            idx_2bit.insert_polar(id as u64, *r, u);
            idx_4bit.insert_polar(id as u64, *r, u);
        }
        idx_f16.build();
        idx_2bit.build();
        idx_4bit.build();
        assert_eq!(idx_f16.num_cones(), 8, "r=22 must discover exact 8 cones");

        let mut hits_f16 = 0usize;
        let mut hits_2 = 0usize;
        let mut hits_4 = 0usize;
        for (rq, uq) in &qs {
            let mut truth: Vec<(f64, u64)> = pts
                .iter()
                .enumerate()
                .map(|(i, (rx, ux))| (haversine_distance_f64(*rq, uq, *rx, ux, 1.0), i as u64))
                .collect();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top: Vec<u64> = truth[..k].iter().map(|x| x.1).collect();

            let (res_f16, st) = idx_f16.search_polar_with_stats(*rq, uq, k, 64, 0);
            assert_eq!(st.cones_checked, 1, "r=22 cone pruning should scan only 1 cone");
            hits_f16 += res_f16.iter().filter(|h| top.contains(&h.id)).count();
            hits_2 += idx_2bit.search_polar(*rq, uq, k, 64).iter().filter(|h| top.contains(&h.id)).count();
            hits_4 += idx_4bit.search_polar(*rq, uq, k, 64).iter().filter(|h| top.contains(&h.id)).count();
        }
        let rec_f16 = hits_f16 as f64 / (qs.len() * k) as f64;
        let rec_2 = hits_2 as f64 / (qs.len() * k) as f64;
        let rec_4 = hits_4 as f64 / (qs.len() * k) as f64;
        assert!(rec_f16 >= 0.99, "r=22 f16 recall too low: {rec_f16}");
        assert!(rec_2 >= 0.75 && rec_4 >= 0.85 && rec_4 > rec_2, "r=22 quant recall: 2b={rec_2}, 4b={rec_4}");
    }

    #[test]
    fn hierarchical_sala_tree_splits_into_subtrees_and_achieves_high_recall() {
        let (dim, target_n, k) = (64, 3_000, 10);
        let mut rng = Rng(0x5A1A_78EE);
        let edge_len = 1.65;
        let mut nodes: Vec<(f64, Vec<f64>, usize)> = Vec::with_capacity(target_n);
        nodes.push((0.0, rng.unit(dim), 0));
        let mut frontier = Vec::new();
        for _ in 0..16 {
            let idx = nodes.len();
            nodes.push((edge_len, rng.unit(dim), 1));
            frontier.push(idx);
        }
        let mut head = 0;
        while nodes.len() < target_n && head < frontier.len() {
            let p = frontier[head];
            head += 1;
            let (pr, pu, depth) = (nodes[p].0, nodes[p].1.clone(), nodes[p].2);
            if depth >= 7 {
                continue;
            }
            let n_ch = 2 + (rng.next() * 4.0) as usize;
            for _ in 0..n_ch {
                if nodes.len() >= target_n {
                    break;
                }
                let mut dir = rng.unit(dim);
                let d_c = dot(&dir, &pu);
                if d_c < 0.25 {
                    for i in 0..dim {
                        dir[i] += (0.55 - d_c) * pu[i];
                    }
                    let inv = 1.0 / dot(&dir, &dir).sqrt().max(1e-15);
                    for x in &mut dir {
                        *x *= inv;
                    }
                }
                let step = edge_len * (0.85 + 0.3 * rng.next());
                let (cr, cu) = polar_boost_from_origin(pr, &pu, step, &dir);
                let idx = nodes.len();
                nodes.push((cr, cu, depth + 1));
                frontier.push(idx);
            }
        }

        let mut idx = MobiusConeIndex::new(MobiusConfig::new(dim));
        for (id, (r, u, _)) in nodes.iter().enumerate() {
            idx.insert_polar(id as u64, *r, u);
        }
        idx.build();
        assert!(
            idx.num_cones() >= 4 && idx.num_cones() <= 64,
            "hierarchical tree must split cleanly into subtree cones, got {}",
            idx.num_cones()
        );

        let mut found = 0usize;
        let nq = 40;
        for _ in 0..nq {
            let pick = (rng.next() * nodes.len() as f64) as usize % nodes.len();
            let (qr, qu) = polar_boost_from_origin(nodes[pick].0, &nodes[pick].1, 0.2 + 0.5 * rng.next(), &rng.unit(dim));
            let mut truth: Vec<(f64, u64)> = nodes
                .iter()
                .enumerate()
                .map(|(i, (rx, ux, _))| (haversine_distance_f64(qr, &qu, *rx, ux, 1.0), i as u64))
                .collect();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top: Vec<u64> = truth[..k].iter().map(|x| x.1).collect();
            let hits = idx.search_polar(qr, &qu, k, 64);
            found += hits.iter().filter(|h| top.contains(&h.id)).count();
        }
        let rec = found as f64 / (nq * k) as f64;
        assert!(rec >= 0.95, "Sala/Sarkar tree recall@10 too low: {rec} (cones={})", idx.num_cones());
    }

    #[test]
    fn skipped_cones_have_nothing_closer() {
        let dim = 16;
        let mut skipped = 0;
        for (seed, radius) in [(1, 0.5), (2, 1.0), (3, 2.0), (4, 5.0), (5, 11.0)] {
            let mut rng = Rng(0x5C1F_7E57 + seed);
            let points = rng.clouds(dim, 12, 1_200, radius, 1.0);
            let index = index(MobiusConfig::new(dim).with_num_cones(20), &points);
            let mut queries = rng.clouds(dim, 5, 10, radius, 1.0);
            queries.extend(points[..20].iter().cloned());
            queries.extend((0..10).map(|i| rng.at(dim, 0.2 * f64::from(i) * radius, 1.0)));
            for q in &queries {
                for k in [1, 10, 300] {
                    let hits = index.search_lorentz_f64(q, k, points.len());
                    let truth = truth(enumerate(&points), q, 1.0);
                    assert_eq!(hits.len(), k);
                    for (hit, truth) in hits.iter().zip(&truth) {
                        let distance = f64::from(hit.distance);
                        assert!((distance - truth.1).abs() < 0.03, "radius {radius}, k {k}: {hit:?} {truth:?}");
                    }
                }
                let qs: Vec<f32> = q.iter().map(|&x| x as f32).collect();
                let (_, stats) = index.search_with_stats(&qs, 10, 64, 0);
                assert_eq!(stats.cones_checked + stats.cones_pruned, index.num_cones());
                skipped += stats.cones_pruned;
                let (_, stats) = index.search_with_stats(&qs, 10, 64, 1);
                assert_eq!(stats.cones_checked, 1);
            }
        }
        assert!(skipped > 0);
    }

    #[test]
    fn one_shapeless_cloud_is_one_cone_and_a_few_strays_get_their_own() {
        let mut rng = Rng(0x0DD5_7E57);
        let mut points = rng.clouds(64, 1, 2_000, 6.0, 1.0);
        assert_eq!(index(MobiusConfig::new(64), &points).num_cones(), 1);
        points.push(rng.at(64, 9.0, 1.0));
        let index = index(MobiusConfig::new(64), &points);
        assert_eq!(index.num_cones(), 2);
        assert_eq!(index.search_lorentz_f64(&points[2_000], 1, 64)[0].id, 2_000);
    }

    #[test]
    fn moves_deletes_and_rebuilds_leave_what_there_should_be() {
        let (dim, radius, c) = (24, 10.0, 1.7);
        let mut rng = Rng(0xDE1E_7E57);
        for exact in [true, false] {
            let cfg = MobiusConfig::new(dim).with_curvature(c as f32).with_store_exact(exact);
            let c = f64::from(cfg.curvature);
            let mut index = MobiusConeIndex::new(cfg);
            let mut live = std::collections::BTreeMap::new();
            let points = rng.clouds(dim, 6, 3_000, radius, c);
            for (step, x) in points.iter().enumerate() {
                let id = (step as u64 * 7919) % 800;
                if step % 4 == 3 {
                    assert_eq!(index.delete(id), live.remove(&id).is_some());
                    assert!(!index.delete(id));
                } else {
                    index.insert_lorentz_f64(id, x);
                    live.insert(id, x.clone());
                }
                if step == 1_800 {
                    for id in index.cones[0].ids.clone() {
                        assert!(index.delete(id));
                        live.remove(&id);
                    }
                }
                if step == 700 || step == 1_500 || step == 1_800 {
                    index.build();
                    assert_eq!(index.pending_len(), 0);
                }
                if step == 2_200 {
                    assert_eq!(index.rebuild(), exact);
                }
                assert_eq!(index.len(), live.len());
                if step % 250 != 0 {
                    continue;
                }
                let all = index.search_lorentz_f64(x, 10_000, 10_000);
                assert_eq!(all.len(), live.len());
                assert!(all.windows(2).all(|two| two[0].distance <= two[1].distance));
                for hit in &all {
                    let x_hit = &live[&hit.id];
                    let radius = (dot(x_hit, x_hit).sqrt() * c.sqrt()).asinh() / c.sqrt();
                    assert!((f64::from(hit.radius) - radius).abs() < 1e-3);
                    let distance = lorentz_distance_f64(x, x_hit, c);
                    if exact {
                        assert!((f64::from(hit.distance) - distance).abs() < 0.05, "{hit:?} {distance}");
                    }
                }
            }
            for id in 0..800 {
                assert_eq!(index.delete(id), live.remove(&id).is_some());
            }
            assert!(index.is_empty() && index.num_cones() == 0);
            index.build();
            assert!(index.cones.is_empty() && index.centers.len() == 0);
            assert!(index.search_lorentz_f64(&points[0], 10, 64).is_empty());
            index.insert_lorentz_f64(5, &points[0]);
            index.rebuild();
            assert_eq!(index.search_lorentz_f64(&points[0], 10, 64)[0].id, 5);
        }
    }

    #[test]
    fn a_band_has_the_closest_points_with_such_a_radius() {
        let mut rng = Rng(0xBA4D_7E57);
        for (exact, c) in [(true, 1.0), (true, 2.3), (false, 1.0)] {
            let dim = 32;
            let cfg = MobiusConfig::new(dim).with_curvature(c as f32).with_store_exact(exact);
            let c = f64::from(cfg.curvature);
            let mut points = Vec::new();
            for radius in [1.0, 4.0, 10.0] {
                points.extend(rng.clouds(dim, 4, 600, radius, c));
            }
            let mut index = index(cfg, &points);
            for x in rng.clouds(dim, 1, 40, 7.0, c) {
                index.insert_lorentz_f64(points.len() as u64, &x);
                points.push(x);
            }
            assert!(index.pending_len() > 0);
            let radius_of = |x: &[f64]| ((dot(x, x).sqrt() * c.sqrt()).asinh() as f32) / c.sqrt() as f32;
            let to = |scaled: f64| (scaled / c.sqrt()) as f32;
            let (mut found, mut all) = (0, 0);
            for (min, max) in
                [(0.0, 1.0), (0.0, 2.0), (3.9, 3.95), (3.5, 10.0), (6.0, 8.0), (9.99, 10.01), (0.0, 99.0), (12.0, 99.0)]
            {
                let (min, max) = (to(min), to(max));
                let inside = || enumerate(&points).filter(|(_, x)| (min..=max).contains(&radius_of(x)));
                for q in points.iter().step_by(173) {
                    let truth = truth(inside(), q, c);
                    let q0 = (1.0 / c + dot(q, q)).sqrt() as f32;
                    let q: Vec<f32> = q.iter().map(|&x| x as f32).collect();
                    let hits = index.search_by_abstraction(q0, &q, min, max, 10, 64);
                    assert_eq!(hits.len(), truth.len().min(10), "{min}..{max}");
                    assert!(hits.iter().all(|hit| (min..=max).contains(&hit.radius)));
                    found += hits.iter().filter(|hit| truth[..hits.len()].iter().any(|t| t.0 == hit.id)).count();
                    all += hits.len();
                    let hits = index.search_by_abstraction(q0, &q, min, max, usize::MAX, usize::MAX);
                    let ids: std::collections::BTreeSet<_> = hits.iter().map(|hit| hit.id).collect();
                    assert_eq!((hits.len(), ids), (truth.len(), inside().map(|x| x.0).collect()));
                }
            }
            let least = if exact { 0.98 } else { 0.8 };
            assert!(found as f64 >= least * all as f64, "{found} of {all}");
            let q = vec![0.1; dim];
            assert!(index.search_by_abstraction(0.0, &q, 5.0, 4.0, 10, 64).is_empty());
            assert_eq!(index.search_by_abstraction(0.0, &q, f32::NAN, f32::NAN, 10, 64).len(), 10);
        }
    }

    #[test]
    fn far_points_wait_and_get_cones_of_their_own() {
        let mut rng = Rng(0x3A17_7E57);
        let points = rng.clouds(32, 4, 1_000, 8.0, 1.0);
        let mut index = index(MobiusConfig::new(32), &points);
        let cones = index.num_cones();
        index.insert_lorentz_f64(3, &points[7]);
        assert_eq!(index.pending_len(), 0);
        let strays = rng.clouds(32, 1, 20, 8.0, 1.0);
        for (i, x) in strays.iter().enumerate() {
            index.insert_lorentz_f64(10_000 + i as u64, x);
        }
        assert_eq!(index.pending_len(), 20);
        for _ in 0..2 {
            for (i, x) in strays.iter().enumerate() {
                let hit = index.search_lorentz_f64(x, 1, 64)[0];
                assert_eq!(hit.id, 10_000 + i as u64);
                assert!(hit.distance < 0.05, "{hit:?}");
            }
            index.build();
            assert_eq!((index.pending_len(), index.num_cones()), (0, cones + 1));
        }
    }

    #[test]
    fn all_ways_in_lead_to_the_same_point() {
        let (dim, c) = (12, 0.6f32);
        let mut rng = Rng(0x3A45_7E57);
        let mut index = MobiusConeIndex::new(MobiusConfig::new(dim).with_curvature(c));
        for radius in [0.0, 0.7, 4.0] {
            let x = rng.at(dim, radius, f64::from(c));
            let narrow: Vec<f32> = x.iter().map(|&x| x as f32).collect();
            let x0 = (1.0 / f64::from(c) + dot(&x, &x)).sqrt() as f32;
            let ball = lorentz_to_poincare(x0, &narrow, c);
            let norm = dot(&x, &x).sqrt();
            let unit_dir: Vec<f64> = if norm > 0.0 { x.iter().map(|v| v / norm).collect() } else { vec![0.0; dim] };
            index.insert_lorentz_f64(1, &x);
            index.insert_lorentz(2, x0, &narrow);
            index.insert_poincare(3, &ball);
            index.insert_tangent(4, &narrow, Some(radius as f32 / c.sqrt()));
            index.insert_polar(5, radius / f64::from(c).sqrt(), &unit_dir);
            for hits in [
                index.search_lorentz(x0, &narrow, 10, 64),
                index.search_lorentz_f64(&x, 10, 64),
                index.search_poincare(&ball, 10, 64),
                index.search_polar(radius / f64::from(c).sqrt(), &unit_dir, 10, 64),
            ] {
                assert_eq!(hits.len(), 5);
                for hit in hits {
                    assert!(hit.distance < 2e-3, "{hit:?}");
                    assert!((hit.radius - radius as f32 / c.sqrt()).abs() < 1e-3, "{hit:?}");
                }
            }
            index.build();
        }
        for v in [[1.0f32; 12], [50.0; 12]] {
            index.insert_poincare(6, &v);
            index.insert_tangent(7, &v, Some(1e6));
            assert!(index.search_poincare(&v, 10, 64).iter().all(|hit| hit.distance.is_finite()));
        }
    }

    #[test]
    fn nothing_and_next_to_nothing_can_be_searched() {
        for bits in [1, 2, 4] {
            for exact in [true, false] {
                let mut index = MobiusConeIndex::new(MobiusConfig::new(3).with_stage1_bits(bits).with_store_exact(exact));
                index.build();
                index.rebuild();
                assert!(index.search_lorentz(1.0, &[0.0; 3], 5, 64).is_empty());
                assert!(!index.delete(1));
                index.insert_lorentz(1, 1.0, &[f32::NAN, 0.0, 0.0]);
                assert!(index.is_empty());
                for id in 0..700 {
                    index.insert_lorentz(id, 1.0, &[0.0; 3]);
                }
                index.build();
                assert_eq!(index.num_cones(), 1);
                assert!(index.search_lorentz(1.0, &[0.0; 3], 0, 64).is_empty());
                assert!(index.search_lorentz(1.0, &[f32::NAN; 3], 5, 64).is_empty());
                for rerank in [0, 4, 64] {
                    let hits = index.search_lorentz(1.0, &[0.0; 3], 5, rerank);
                    assert_eq!(hits.len(), 5);
                    assert!(hits.iter().all(|hit| hit.distance < 1e-3), "{hits:?}");
                }
                assert_eq!(index.search_lorentz(1.0, &[0.0; 3], 9_999, 0).len(), 700);
                assert!(index.memory_bytes() > 0);
            }
        }
    }
}

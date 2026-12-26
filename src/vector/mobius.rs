//! Hyperbolic search in local frames: every cone of similar points is moved to the origin.
//!
//! A point at hyperbolic radius `r` has Lorentz coordinates of about `sinh(r)`, and the product
//! `q_0 x_0 - <q_s, x_s>` of two neighbours is a small difference of two numbers of about
//! `cosh(r)^2`. So the error of a code that keeps some percent of the coordinates, and that of
//! `f32` itself from a radius of about 6, is much larger than the distances between neighbours.
//!
//! [`MobiusConeIndex`] applies the Lorentz boost that takes a cone's centroid to the origin (in the
//! Poincaré ball: the Möbius gyrotranslation `x -> (-c) ⊕ x`) to its points before it quantizes
//! them, and to the query before it compares the two. A boost is an isometry, so distances stay
//! what they are, but the coordinates now have the size of the cone and not that of `sinh(r)`.
//!
//! - **Only the boosts need `f64`.** What they leave fits codes of a few bits and `f32` queries.
//! - **One rotation per query.** Rotations of space are isometries as well and commute with boosts
//!   (`P B(c) x = B(P c) P x`), so everything is rotated once, and boosted after that.
//! - **Whole cones are skipped** if the triangle inequality says that they have nothing closer:
//!   `d(q, x) >= d(q, c) - radius`. An `f32` pass over all centroids, with a bound on its own
//!   rounding error, leaves few that need an `f64` product.
//! - **As many cones as the data has clusters.** Pieces of one shapeless cloud in many dimensions
//!   all reach as far as the whole, so to split it only adds work.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::simd::pocket::prefetch_read;
use crate::simd::select::{find_at_least, guess_least};
use crate::simd::vector::{
    dot_f16_f32, dot_f32, f16_to_f32_slice, f32_to_f16_slice, fastscan_4bit_small_lut_32, fastscan_scores_32,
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
/// It stops adding cones once the points are at most this much farther from their closest seed, both
/// on average and at most, than they would be with all of the cones allowed.
const GOOD_ENOUGH: f64 = 1.25;
const REFINEMENTS: usize = 4;
/// Points so many times farther from a centroid than others are, on average, get other cones. The
/// sample can miss them, and a single one would make the whole cone as wide.
const STRAY: f64 = 3.0;
/// In a cone with at most one in so many of its points in the band of radii that a search is for,
/// those are compared by their local coordinates without a look at the codes.
const NARROW_BAND: usize = 14;
/// Points in the tangent space are at most so far from the origin, times `1 / sqrt(c)`: beyond that
/// `f64` ends to be enough.
pub(crate) const MAX_TANGENT_RADIUS: f64 = 16.0;
/// Room for rounding in the comparison of a cone's bound with the `k`-th distance.
const BOUND_SLACK: f64 = 1.0 + 1e-3;

// ---------------------------------------------------------------------------
// f64 kernels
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
                // SAFETY: AVX2 is there.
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
    /// The square of the distance between `times * v` and `q`, as if space were flat.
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
    /// `x + times * c`, as `f32`.
    fn add_scaled_f32(x: &[f64], times: f64, c: &[f64], out: &mut [f32]) {
        for ((x, c), out) in x.iter().zip(c).zip(out) {
            *out = (x + times * c) as f32;
        }
    }
}

with_avx2! {
    fn narrow(x: &[f64], times: f64, out: &mut [f32]) {
        for (x, out) in x.iter().zip(out) {
            *out = (x * times) as f32;
        }
    }
}

with_avx2! {
    /// Like [`RandomHadamardRotation::rotate_in_place`] with these signs, but in `f64`: an error of
    /// one `f32` step moves a point at radius 12 by about a hundredth.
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
// Boosts
// ---------------------------------------------------------------------------

/// The time coordinate that puts `xs` on the hyperboloid of curvature `-1`.
#[inline]
fn time(xs: &[f64]) -> f64 {
    (1.0 + dot(xs, xs)).sqrt()
}

fn check(a: &[f64], b: &[f64], curvature: f64) {
    assert_eq!(a.len(), b.len(), "lorentz spatial dimension mismatch");
    assert!(curvature.is_finite() && curvature > 0.0, "curvature must be finite and strictly positive");
}

/// What to add of the center to a point to boost it, for the curvature `-1` and with `sign = -1`
/// the inverse. The boost is `x_s + c_s (<c_s, x_s> / (1 + c_0) - x_0)`.
#[inline]
fn boost_factor(c0: f64, product: f64, x0: f64, sign: f64) -> f64 {
    product / (1.0 + c0) - sign * x0
}

fn boost(center: &[f64], xs: &[f64], curvature: f64, sign: f64) -> (f64, Vec<f64>) {
    check(center, xs, curvature);
    // Lengths in units of `1 / sqrt(curvature)` turn this into the case of curvature -1.
    let c0 = (1.0 + curvature * dot(center, center)).sqrt();
    let x0 = (1.0 + curvature * dot(xs, xs)).sqrt();
    let times = boost_factor(c0, curvature * dot(center, xs), x0, sign);
    let out: Vec<f64> = xs.iter().zip(center).map(|(x, c)| x + times * c).collect();
    ((1.0 / curvature + dot(&out, &out)).sqrt(), out)
}

/// The Lorentz boost that takes the point `center` to the origin, applied to the point `xs`.
///
/// Both are the spatial coordinates of points on `H_c^d`, whose time coordinates follow from them
/// (`x_0 = sqrt(1/c + ||x_s||^2)`). The result is `(x_0, x_s)`. It is an isometry, and in the
/// Poincaré ball it is the Möbius gyrotranslation `(-u_center) ⊕ u`.
///
/// The error grows with `exp(2 r)`, where `r` is the radius of the points times `sqrt(c)`: about
/// `1e-5` for a radius of 12.
pub fn lorentz_boost_to_origin(center: &[f64], xs: &[f64], curvature: f64) -> (f64, Vec<f64>) {
    boost(center, xs, curvature, 1.0)
}

/// The inverse of [`lorentz_boost_to_origin`]: takes the origin to `center`.
pub fn lorentz_boost_from_origin(center: &[f64], xs: &[f64], curvature: f64) -> (f64, Vec<f64>) {
    boost(center, xs, curvature, -1.0)
}

/// The distance of two points on `H_c^d`, given by their spatial coordinates.
///
/// For points far from the origin, where [`lorentz_distance`](super::hyperbolic::lorentz_distance)
/// has lost all digits.
pub fn lorentz_distance_f64(xs: &[f64], ys: &[f64], curvature: f64) -> f64 {
    check(xs, ys, curvature);
    let [x0, y0] = [xs, ys].map(|v| (1.0 + curvature * dot(v, v)).sqrt());
    (x0 * y0 - curvature * dot(xs, ys)).max(1.0).acosh() / curvature.sqrt()
}

/// `cosh(a + b)` from the hyperbolic cosines of the two and `sinh(b)`.
#[inline]
fn cosh_of_sum(a: f64, b: f64, sinh_b: f64) -> f64 {
    a * b + (a * a - 1.0).max(0.0).sqrt() * sinh_b
}

/// `cosh(max(0, a - b))`, likewise.
#[inline]
fn cosh_of_gap(a: f64, b: f64, sinh_b: f64) -> f64 {
    if a <= b { 1.0 } else { (a * b - (a * a - 1.0).sqrt() * sinh_b).max(1.0) }
}

// ---------------------------------------------------------------------------
// Centers
// ---------------------------------------------------------------------------

/// Centroids of cones, for the curvature `-1`.
#[derive(Clone, Debug, Default)]
struct Centers {
    dim: usize,
    times: Vec<f64>,
    /// All of the spatial coordinates in a row.
    coords: Vec<f64>,
    /// The same divided by the time coordinate, so none is longer than 1.
    klein: Vec<f32>,
}

impl Centers {
    fn new(dim: usize) -> Self {
        Self { dim, ..Self::default() }
    }

    fn len(&self) -> usize {
        self.times.len()
    }

    fn get(&self, i: usize) -> &[f64] {
        &self.coords[i * self.dim..][..self.dim]
    }

    fn push(&mut self, xs: &[f64]) {
        let x0 = time(xs);
        self.times.push(x0);
        self.coords.extend_from_slice(xs);
        self.klein.extend(xs.iter().map(|x| (x / x0) as f32));
    }

    /// The last one gets the place of the one that is removed.
    fn swap_remove(&mut self, i: usize) {
        let last = self.len() - 1;
        self.times.swap_remove(i);
        self.coords.copy_within(last * self.dim.., i * self.dim);
        self.klein.copy_within(last * self.dim.., i * self.dim);
        self.truncate(last);
    }

    fn truncate(&mut self, len: usize) {
        self.times.truncate(len);
        self.coords.truncate(len * self.dim);
        self.klein.truncate(len * self.dim);
    }

    /// The largest error, as a part of `c_0 q_0`, of a product in `f32` or `f64`: that of a sum of
    /// `dim` products in eight lanes or more, with some room for rounded inputs.
    fn error(&self, epsilon: f64) -> f64 {
        (self.dim as f64 / 8.0 + 8.0) * epsilon
    }

    /// `cosh d(q, center)` in `f32`, and by how much it can be wrong.
    #[inline]
    fn roughly(&self, i: usize, q0: f64, q_klein: &[f32]) -> (f64, f64) {
        let size = self.times[i] * q0;
        let product = dot_f32(&self.klein[i * self.dim..][..self.dim], q_klein);
        (size * (1.0 - f64::from(product)), size * self.error(f64::from(f32::EPSILON)))
    }

    /// The closest center and the hyperbolic cosine of its distance.
    fn closest(&self, x0: f64, xs: &[f64], klein: &mut Vec<f32>, rough: &mut Vec<(f64, f64)>) -> (usize, f64) {
        klein.resize(self.dim, 0.0);
        narrow(xs, 1.0 / x0, klein);
        rough.clear();
        rough.extend((0..self.len()).map(|i| self.roughly(i, x0, klein)));
        let surely = rough.iter().map(|(cosh, error)| cosh + error).fold(f64::INFINITY, f64::min);
        let mut closest = (0, f64::INFINITY);
        for (i, (cosh, error)) in rough.iter().enumerate() {
            if cosh - error <= surely {
                let cosh = self.times[i] * x0 - dot(self.get(i), xs);
                if cosh < closest.1 {
                    closest = (i, cosh);
                }
            }
        }
        closest
    }
}

// ---------------------------------------------------------------------------
// Cones
// ---------------------------------------------------------------------------

/// The points around a centroid, in coordinates that have it at the origin.
#[derive(Clone, Debug)]
struct Cone {
    /// Hyperbolic cosine and sine of the largest distance of a point from the centroid.
    reach: [f64; 2],
    ids: Vec<u64>,
    /// Distance from the origin of the whole space, times `sqrt(c)`.
    radii: Vec<f32>,
    /// None of those is less or more than this. Some that were may be gone.
    span: [f32; 2],
    /// 32 points together, transposed like those of a `TurboQuantIndex`.
    codes: Vec<u8>,
    /// For each of the 32: what turns the product with a code into the one with the point, and the
    /// point's local time coordinate.
    factors: Vec<[[f32; LANES]; 2]>,
    /// Signs of what the codes leave, ..
    signs: Vec<u64>,
    /// .. and what to multiply the products with code and signs by.
    fine: Vec<[f32; 2]>,
    /// Or local coordinates divided by their largest, and that.
    exact: Vec<u16>,
    largest: Vec<f32>,
}

impl Cone {
    fn new() -> Self {
        Self {
            reach: [1.0, 0.0],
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
    /// `sqrt(c)`
    scale: f32,
}

impl Band {
    /// A limit that is NaN is none.
    fn new((min, max): (f32, f32), scale: f64) -> Self {
        let min = if min.is_nan() { f32::NEG_INFINITY } else { min };
        let max = if max.is_nan() { f32::INFINITY } else { max };
        Self { min, max, scale: scale as f32 }
    }

    /// Whether it has a radius times `sqrt(c)`. The hits say the same radius, so none contradicts
    /// the limits.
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

/// What to multiply a tangent vector at the origin by to get the spatial coordinates of the point
/// that it leads to, for the curvature -1. `scale` is `sqrt(c)`.
pub(crate) fn tangent_factor(v: &[f32], radius: Option<f32>, scale: f64) -> f64 {
    let norm = v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let radius = radius.map_or(norm, |r| f64::from(r.max(0.0))) * scale;
    if norm > 0.0 { radius.min(MAX_TANGENT_RADIUS).sinh() / norm } else { 0.0 }
}

/// Where a point is.
#[derive(Clone, Copy, Debug)]
enum Place {
    Cone(u32, u32),
    Pending(u32),
}

/// Configuration for [`MobiusConeIndex`].
#[derive(Clone, Copy, Debug)]
pub struct MobiusConfig {
    /// Spatial dimension `d` of `H_c^d`.
    pub dim: usize,
    /// Positive curvature parameter `c` (sectional curvature is `-c`).
    pub curvature: f32,
    /// Bits per coordinate of the codes that are scanned: 1, 2 or 4.
    pub stage1_bits: u8,
    /// Keep local coordinates in `f16` to compare the best candidates by. Without them they are
    /// compared by one more bit per coordinate.
    pub store_exact: bool,
    /// How many cones `build` makes, if there are as many points. `None` for as many as the data
    /// has clusters. Fewer than that put clusters that are far apart into one frame, where neighbours
    /// are as hard to tell apart as without one.
    pub num_cones: Option<usize>,
    /// Deterministic PRNG seed for the rotation.
    pub seed: u64,
}

impl MobiusConfig {
    /// Curvature 1, 2-bit codes and local coordinates in `f16`.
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

/// What a search needs to work with, kept for the next one.
#[derive(Debug, Default)]
struct Scratch {
    query: Vec<f64>,
    klein: Vec<f32>,
    /// `cosh d(q, c)`, its largest error, and the cone.
    rough: Vec<(f64, f64, u32)>,
    /// The bound of a cone, `cosh d(q, c)`, the product of the two, and the cone.
    order: Vec<(f64, f64, f64, u32)>,
    local: Vec<f32>,
    luts: Vec<[u8; 16]>,
    /// What the codes of the current cone say.
    scores: Vec<f32>,
    found: Vec<u32>,
    /// The points of the current cone that are in the band.
    inside: Vec<u32>,
    /// The best of those, of all cones so far, and where in the current cone they are from.
    pool: Vec<(f32, u32)>,
    /// The best so far, best first: `cosh d(q, x)`, id and radius.
    top: Vec<(f32, u64, f32)>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// Not in the current cone.
const ELSEWHERE: u32 = u32::MAX;

/// Hyperbolic (`H_c^d`) index of cones that are quantized in their own local frames. See the
/// [module](self) for how and why.
///
/// Points wait in `f64` and are compared exactly until [`build`](Self::build) sorts them into
/// cones. After that a point that a cone reaches goes there directly, and any other one waits for
/// the next `build`, which makes new cones for those. Only [`rebuild`](Self::rebuild) changes
/// existing cones.
///
/// Until then a point takes 8 bytes per coordinate, and `build` needs both forms for a moment.
#[derive(Clone, Debug)]
pub struct MobiusConeIndex {
    cfg: MobiusConfig,
    d_pad: usize,
    signs: Vec<f64>,
    centers: Centers,
    /// One for every center.
    cones: Vec<Cone>,
    pending_ids: Vec<u64>,
    /// Rotated, for the curvature -1.
    pending: Vec<f64>,
    places: HashMap<u64, Place>,
}

impl MobiusConeIndex {
    pub fn new(cfg: MobiusConfig) -> Self {
        // The fields are public.
        let cfg = cfg.with_curvature(cfg.curvature).with_stage1_bits(cfg.stage1_bits);
        let rotation = RandomHadamardRotation::with_min_padding(cfg.dim, cfg.seed, 8);
        Self {
            cfg,
            d_pad: rotation.padded_dim(),
            signs: rotation.scaled_signs(),
            centers: Centers::new(rotation.padded_dim()),
            cones: Vec::new(),
            pending_ids: Vec::new(),
            pending: Vec::new(),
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

    /// Cones that have points.
    pub fn num_cones(&self) -> usize {
        self.cones.iter().filter(|cone| !cone.ids.is_empty()).count()
    }

    /// Points that are in no cone, which every search compares one by one.
    #[inline]
    pub fn pending_len(&self) -> usize {
        self.pending_ids.len()
    }

    /// Total heap bytes of points, cones and centroids, without the `HashMap`.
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
            + self.centers.len() * (8 + self.d_pad * (8 + 4))
            + self.pending_ids.len() * 8
            + self.pending.len() * 8
    }

    fn scale(&self) -> f64 {
        f64::from(self.cfg.curvature).sqrt()
    }

    /// Inserts or updates a point on the hyperboloid. Its time coordinate follows from `xs` and is
    /// worked out again in `f64`: at a radius of 12 the one in `f32` can be a whole step off, which
    /// is more than the distances between neighbours.
    pub fn insert_lorentz(&mut self, id: u64, _x0: f32, xs: &[f32]) {
        assert_eq!(xs.len(), self.cfg.dim, "hyperbolic spatial dimension mismatch");
        let scale = self.scale();
        self.insert(id, xs.iter().map(|&x| f64::from(x) * scale));
    }

    /// The same with spatial coordinates in `f64`.
    pub fn insert_lorentz_f64(&mut self, id: u64, xs: &[f64]) {
        assert_eq!(xs.len(), self.cfg.dim, "hyperbolic spatial dimension mismatch");
        let scale = self.scale();
        self.insert(id, xs.iter().map(|x| x * scale));
    }

    /// Inserts or updates a point `u` given in the Poincaré ball `B_c^d`. In `f32` those cannot
    /// tell points apart that are much farther out than a radius of 12.
    pub fn insert_poincare(&mut self, id: u64, u: &[f32]) {
        assert_eq!(u.len(), self.cfg.dim, "poincare dimension mismatch");
        let times = self.poincare_factor(u);
        self.insert(id, u.iter().map(|&u| f64::from(u) * times));
    }

    /// Inserts or updates a Euclidean tangent vector at the origin via the exponential map, with
    /// its length as the hyperbolic radius or, if there is one, `abstraction_radius`. Only
    /// radii beyond 16 (times `1 / sqrt(c)`) are cut off, where `f64` ends to be enough.
    pub fn insert_tangent(&mut self, id: u64, v: &[f32], abstraction_radius: Option<f32>) {
        assert_eq!(v.len(), self.cfg.dim, "tangent dimension mismatch");
        let times = tangent_factor(v, abstraction_radius, self.scale());
        self.insert(id, v.iter().map(|&v| f64::from(v) * times));
    }

    /// What makes a point in the ball one on the hyperboloid of curvature -1.
    fn poincare_factor(&self, u: &[f32]) -> f64 {
        let scale = self.scale();
        let square = u.iter().map(|&u| f64::from(u).powi(2)).sum::<f64>() * scale * scale;
        // Not on the boundary or outside of it.
        let most = 1.0 - 1e-7;
        let inside = if square > most { (most / square).sqrt() } else { 1.0 };
        2.0 * scale * inside / (1.0 - square.min(most))
    }

    /// Rotates a point.
    fn prepare(&self, xs: impl Iterator<Item = f64>, out: &mut Vec<f64>) {
        out.clear();
        out.extend(xs);
        out.resize(self.d_pad, 0.0);
        rotate(out, &self.signs);
    }

    /// A point that is not finite is never found.
    fn insert(&mut self, id: u64, xs: impl Iterator<Item = f64>) {
        self.delete(id);
        let mut x = Vec::with_capacity(self.d_pad);
        self.prepare(xs, &mut x);
        let x0 = time(&x);
        if !x0.is_finite() {
            return;
        }
        if !self.cones.is_empty() {
            let (cone, cosh) = self.centers.closest(x0, &x, &mut Vec::new(), &mut Vec::new());
            if cosh <= self.cones[cone].reach[0] {
                self.add(cone, id, &x);
                return;
            }
        }
        self.wait(id, &x);
    }

    fn wait(&mut self, id: u64, x: &[f64]) {
        self.places.insert(id, Place::Pending(self.pending_ids.len() as u32));
        self.pending_ids.push(id);
        self.pending.extend_from_slice(x);
    }

    /// Adds a point to a cone, in the frame of the cone.
    fn add(&mut self, c: usize, id: u64, x: &[f64]) {
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        let (center, c0, x0) = (self.centers.get(c), self.centers.times[c], time(x));
        let times = boost_factor(c0, dot(center, x), x0, 1.0);
        let mut local = vec![0.0f32; d];
        add_scaled_f32(x, times, center, &mut local);

        let cone = &mut self.cones[c];
        let square: f64 = local.iter().map(|&x| f64::from(x).powi(2)).sum();
        let (norm, x0_local) = (square.sqrt(), (1.0 + square).sqrt());
        if x0_local > cone.reach[0] {
            // Room for rounding.
            let sinh = norm * (1.0 + 1e-6) + 1e-6;
            cone.reach = [(1.0 + sinh * sinh).sqrt(), sinh];
        }

        let at = cone.ids.len();
        let (block, lane) = (at / LANES, at % LANES);
        if lane == 0 {
            cone.codes.resize((block + 1) * d / 8 * bits * LANES, 0);
            cone.factors.push([[0.0; LANES]; 2]);
        }
        let mut unit = vec![0.0f32; d];
        if norm > 1e-12 {
            for (unit, x) in unit.iter_mut().zip(&local) {
                *unit = x / norm as f32;
            }
        }
        let mut code = vec![0u8; d / 8 * bits];
        let kept = match bits {
            1 => encode::<1>(&unit, &mut code),
            2 => encode::<2>(&unit, &mut code),
            _ => encode::<4>(&unit, &mut code),
        };
        write_lane(&mut cone.codes[block * d / 8 * bits * LANES..], lane, &code);
        let [products, times] = &mut cone.factors[block];
        products[lane] = if kept > 0.0 { norm as f32 / kept } else { 0.0 };
        times[lane] = x0_local as f32;

        if self.cfg.store_exact {
            let largest = local.iter().fold(0.0f32, |most, x| most.max(x.abs())).max(1e-20);
            for x in &mut local {
                *x /= largest;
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
            // The combination of code and signs that is closest to the point, made longer so that
            // products with it are right on average.
            let (mut code_code, mut code_signs, mut x_signs) = (0.0f64, 0.0f64, 0.0f64);
            for (x, left) in unit.iter().zip(&left) {
                let (code, sign) = (f64::from(x - left), if *left >= 0.0 { 1.0 } else { -1.0 });
                code_code += code * code;
                code_signs += code * sign;
                x_signs += f64::from(*x) * sign;
            }
            let (signs_signs, kept) = (d as f64, f64::from(kept));
            let determinant = code_code * signs_signs - code_signs * code_signs;
            let mut fine = [products[lane], 0.0];
            if determinant > 1e-9 {
                let a = (kept * signs_signs - x_signs * code_signs) / determinant;
                let b = (x_signs * code_code - kept * code_signs) / determinant;
                let kept = a * kept + b * x_signs;
                if kept > 1e-9 {
                    fine = [a, b].map(|times| (times * norm / kept) as f32);
                }
            }
            cone.fine.push(fine);
        }
        cone.ids.push(id);
        let radius = x0.acosh() as f32;
        cone.radii.push(radius);
        cone.span = [cone.span[0].min(radius), cone.span[1].max(radius)];
        self.places.insert(id, Place::Cone(c as u32, at as u32));
    }

    /// Whether the point was there. Takes the same time however many there are.
    pub fn delete(&mut self, id: u64) -> bool {
        let Some(place) = self.places.remove(&id) else {
            return false;
        };
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        // The last point gets the place of the one that is removed.
        match place {
            Place::Pending(at) => {
                let at = at as usize;
                self.pending_ids.swap_remove(at);
                let last = self.pending_ids.len();
                self.pending.copy_within(last * d.., at * d);
                self.pending.truncate(last * d);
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
                for i in 0..2 {
                    cone.factors[at / LANES][i][at % LANES] = cone.factors[last / LANES][i][last % LANES];
                }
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

    /// Sorts the points that wait into new cones around the clusters among them, the clusters among
    /// the points of those, and so on. Cones that lost all of their points go.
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
        let points = std::mem::take(&mut self.pending);
        let point = |i: u32| &points[i as usize * self.d_pad..][..self.d_pad];
        let (mut klein, mut rough) = (Vec::new(), Vec::new());
        let mut cones: Vec<(Vec<f64>, Vec<u32>)> = Vec::new();
        let mut groups = vec![(0..ids.len() as u32).collect::<Vec<_>>()];
        while let Some(group) = groups.pop() {
            if group.is_empty() {
                continue;
            }
            let centers = self.find_centers(&group.iter().map(|&i| point(i)).collect::<Vec<_>>());
            if centers.len() == 1 {
                let far: Vec<f64> = group
                    .iter()
                    .map(|&i| (centers.times[0] * time(point(i)) - dot(centers.get(0), point(i))).max(1.0).acosh())
                    .collect();
                let most = STRAY * far.iter().sum::<f64>() / far.len() as f64 + 1e-6;
                let may_split = self.cfg.num_cones.is_none();
                let (strays, group): (Vec<_>, Vec<_>) =
                    group.into_iter().zip(far).partition(|&(_, far)| may_split && far > most);
                cones.push((centers.get(0).to_vec(), group.into_iter().map(|(i, _)| i).collect()));
                groups.push(strays.into_iter().map(|(i, _)| i).collect());
                continue;
            }
            let mut parts = vec![Vec::new(); centers.len()];
            let whole = group.len();
            for i in group {
                let x = point(i);
                parts[centers.closest(time(x), x, &mut klein, &mut rough).0].push(i);
            }
            for (c, part) in parts.into_iter().enumerate() {
                if part.len() == whole || (self.cfg.num_cones.is_some() && !part.is_empty()) {
                    cones.push((centers.get(c).to_vec(), part));
                } else {
                    groups.push(part);
                }
            }
        }
        for (center, members) in cones {
            let cone = self.cones.len();
            self.centers.push(&center);
            self.cones.push(Cone::new());
            for i in members {
                self.add(cone, ids[i as usize], &points[i as usize * self.d_pad..][..self.d_pad]);
            }
            self.cones[cone].shrink_to_fit();
        }
    }

    /// Makes all cones anew, from local coordinates in `f16`, so points move by as much as `f16`
    /// rounds. Without those it does the same as [`build`](Self::build), and returns `false`.
    pub fn rebuild(&mut self) -> bool {
        if self.cfg.store_exact {
            let centers = std::mem::replace(&mut self.centers, Centers::new(self.d_pad));
            for (c, cone) in std::mem::take(&mut self.cones).into_iter().enumerate() {
                let mut local = vec![0.0f32; self.d_pad];
                for ((&id, x), &largest) in
                    cone.ids.iter().zip(cone.exact.chunks_exact(self.d_pad)).zip(&cone.largest)
                {
                    f16_to_f32_slice(x, &mut local);
                    let local: Vec<f64> = local.iter().map(|&x| f64::from(x * largest)).collect();
                    let (_, x) = lorentz_boost_from_origin(centers.get(c), &local, 1.0);
                    self.wait(id, &x);
                }
            }
        }
        self.build();
        self.cfg.store_exact
    }

    /// Centroids of the clusters among some points: only one if they are a single cluster.
    fn find_centers(&self, points: &[&[f64]]) -> Centers {
        let (d, n) = (self.d_pad, points.len());
        let most = self.cfg.num_cones.unwrap_or((n / POINTS_PER_CONE).clamp(FEWEST_CONES, MOST_CONES)).min(n);
        // Evenly spread over the order of insertion.
        let sample = n.min((most * SAMPLE_PER_CONE).max(LEAST_SAMPLE));
        let sample: Vec<&[f64]> = (0..sample).map(|i| points[i * n / sample]).collect();
        let times: Vec<f64> = sample.iter().map(|x| time(x)).collect();

        // Each next seed is the point farthest from all others (Gonzalez).
        let mut centers = Centers::new(d);
        let mut nearest = vec![f64::INFINITY; sample.len()];
        let mut distances = vec![0.0; sample.len()];
        // How far points are from their closest seed: on average, and at most.
        let mut spreads: Vec<[f64; 2]> = Vec::new();
        let mut next = 0;
        while centers.len() < most {
            centers.push(sample[next]);
            let (c, c0) = (sample[next], times[next]);
            next = 0;
            for (i, x) in sample.iter().enumerate() {
                let cosh = c0 * times[i] - dot(c, x);
                if cosh < nearest[i] {
                    nearest[i] = cosh;
                    distances[i] = cosh.max(1.0).acosh();
                }
                if nearest[i] > nearest[next] {
                    next = i;
                }
            }
            spreads.push([distances.iter().sum::<f64>() / sample.len() as f64, distances[next]]);
        }
        if self.cfg.num_cones.is_none() {
            let enough = spreads.last().unwrap().map(|spread| spread * GOOD_ENOUGH + 1e-9);
            let good = |spread: &[f64; 2]| spread[0] <= enough[0] && spread[1] <= enough[1];
            centers.truncate(1 + spreads.iter().position(good).unwrap());
        }

        // Move them to the centroids of what is closest to them (Lloyd). In hyperbolic space that is
        // the sum of the points, scaled back to the hyperboloid.
        let (mut klein, mut rough) = (Vec::new(), Vec::new());
        let mut before = Vec::new();
        for _ in 0..REFINEMENTS {
            let closest: Vec<usize> = (sample.iter().zip(&times))
                .map(|(x, &x0)| centers.closest(x0, x, &mut klein, &mut rough).0)
                .collect();
            if closest == before {
                break;
            }
            let mut sums = vec![0.0f64; centers.len() * d];
            for (&c, x) in closest.iter().zip(&sample) {
                for (sum, x) in sums[c * d..][..d].iter_mut().zip(*x) {
                    *sum += x;
                }
            }
            let mut sums_0 = vec![0.0f64; centers.len()];
            for (&c, x0) in closest.iter().zip(&times) {
                sums_0[c] += x0;
            }
            let old = std::mem::replace(&mut centers, Centers::new(d));
            for (c, sum) in sums.chunks_exact_mut(d).enumerate() {
                let square = sums_0[c] * sums_0[c] - dot(sum, sum);
                if square > 0.0 {
                    let times = 1.0 / square.sqrt();
                    for x in sum.iter_mut() {
                        *x *= times;
                    }
                    centers.push(sum);
                } else {
                    centers.push(old.get(c));
                }
            }
            before = closest;
        }
        centers
    }

    /// The `k` closest points to the query `(q_0, q_s)`, closest first. `q_0` follows from `q_s`,
    /// see [`insert_lorentz`](Self::insert_lorentz).
    ///
    /// The best `rerank_candidates` by the codes (at least `k`) are compared by their local
    /// coordinates or, without those, by one more bit per coordinate. That is a number of points and
    /// not a multiple of `k`: `4` with `k = 10` only sorts the ten that the codes chose. 64 is a
    /// good start for `k = 10`. With 0 the codes alone decide.
    pub fn search_lorentz(&self, _q0: f32, qs: &[f32], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        self.search_with_stats(qs, k, rerank_candidates, 0).0
    }

    /// The same with spatial coordinates in `f64`.
    pub fn search_lorentz_f64(&self, qs: &[f64], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        let scale = self.scale();
        self.search(qs.iter().map(|x| x * scale), None, k, rerank_candidates, 0).0
    }

    /// The same for a query in the Poincaré ball.
    pub fn search_poincare(&self, u: &[f32], k: usize, rerank_candidates: usize) -> Vec<HyperbolicHit> {
        assert_eq!(u.len(), self.cfg.dim, "poincare dimension mismatch");
        let times = self.poincare_factor(u);
        self.search(u.iter().map(|&u| f64::from(u) * times), None, k, rerank_candidates, 0).0
    }

    /// The same for a tangent vector at the origin, which means the same point here as in
    /// [`insert_tangent`](Self::insert_tangent).
    pub fn search_tangent(
        &self,
        v: &[f32],
        radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        self.search_tangent_in_band(v, radius, None, k, rerank_candidates)
    }

    /// The same, but only for points whose radius is within the limits, if there are any.
    pub(crate) fn search_tangent_in_band(
        &self,
        v: &[f32],
        radius: Option<f32>,
        band: Option<(f32, f32)>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        assert_eq!(v.len(), self.cfg.dim, "tangent dimension mismatch");
        let times = tangent_factor(v, radius, self.scale());
        self.search(v.iter().map(|&v| f64::from(v) * times), band, k, rerank_candidates, 0).0
    }

    /// Like [`search_lorentz`](Self::search_lorentz), but only for points whose hyperbolic radius
    /// is within `[min_radius, max_radius]`. Cones that have none of those are skipped too.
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
        let scale = self.scale();
        let band = Some((min_radius, max_radius));
        self.search(qs.iter().map(|&x| f64::from(x) * scale), band, k, rerank_candidates, 0).0
    }

    /// Like [`search_lorentz`](Self::search_lorentz), but looks into at most `nprobe` cones if that
    /// is not 0, and tells how much it looked at. A limit helps where cones overlap, but the ones it
    /// leaves out can have something closer. Without one, only cones that cannot are left out, going
    /// by the distances of the best points so far. Those are estimates if there are only codes.
    pub fn search_with_stats(
        &self,
        qs: &[f32],
        k: usize,
        rerank_candidates: usize,
        nprobe: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        assert_eq!(qs.len(), self.cfg.dim, "query spatial dimension mismatch");
        let scale = self.scale();
        self.search(qs.iter().map(|&x| f64::from(x) * scale), None, k, rerank_candidates, nprobe)
    }

    fn search(
        &self,
        qs: impl Iterator<Item = f64>,
        band: Option<(f32, f32)>,
        k: usize,
        rerank: usize,
        nprobe: usize,
    ) -> (Vec<HyperbolicHit>, ConeSearchStats) {
        let band = band.map(|limits| Band::new(limits, self.scale()));
        let (k, rerank) = (k.min(self.len()), rerank.min(self.len()));
        let mut stats = ConeSearchStats { total_vectors: self.len(), ..Default::default() };
        if k == 0 {
            return (Vec::new(), stats);
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.prepare(qs, &mut scratch.query);
            let q0 = time(&scratch.query);
            if !q0.is_finite() {
                return (Vec::new(), stats);
            }
            scratch.top.clear();
            for (x, &id) in self.pending.chunks_exact(self.d_pad).zip(&self.pending_ids) {
                let x0 = time(x);
                let radius = x0.acosh() as f32;
                if band.is_none_or(|band| band.has(radius)) {
                    let cosh = (q0 * x0 - dot(&scratch.query, x)) as f32;
                    keep(&mut scratch.top, k, (cosh, id, radius));
                }
            }
            stats.vectors_scanned = self.pending_ids.len();
            self.order_cones(q0, band, k, scratch);
            self.scan_cones(q0, band, k, rerank, nprobe, scratch, &mut stats);
            stats.cones_pruned = self.num_cones() - stats.cones_checked;

            let (c, scale) = (self.cfg.curvature, self.scale() as f32);
            let hits = scratch.top.iter().map(|&(cosh, id, radius)| HyperbolicHit {
                id,
                distance: cosh.max(1.0).acosh() / scale,
                score: cosh / c,
                radius: radius / scale,
            });
            (hits.collect(), stats)
        })
    }

    /// Finds the cones that could have one of the `k` closest points, and sorts them by the least
    /// distance that a point in them can have.
    fn order_cones(&self, q0: f64, band: Option<Band>, k: usize, scratch: &mut Scratch) {
        let Scratch { query, klein, rough, order, .. } = scratch;
        klein.resize(self.d_pad, 0.0);
        narrow(query, 1.0 / q0, klein);
        // No point of a cone is farther than its centroid and its reach together, so if it has `k`
        // points, neither are the closest `k` of all.
        let mut surely = f64::INFINITY;
        rough.clear();
        for (i, cone) in self.cones.iter().enumerate() {
            if cone.ids.is_empty() || band.is_some_and(|band| band.has_none_of(cone.span)) {
                continue;
            }
            let (cosh, error) = self.centers.roughly(i, q0, klein);
            rough.push((cosh, error, i as u32));
            if cone.ids.len() >= k && band.is_none_or(|band| band.has_all_of(cone.span)) {
                surely = surely.min(cosh_of_sum((cosh + error).max(1.0), cone.reach[0], cone.reach[1]));
            }
        }
        surely *= BOUND_SLACK;
        order.clear();
        for &(cosh, error, i) in rough.iter() {
            let [reach, reach_sinh] = self.cones[i as usize].reach;
            if cosh_of_gap(cosh - error, reach, reach_sinh) > surely {
                continue;
            }
            let (c0, center) = (self.centers.times[i as usize], self.centers.get(i as usize));
            let product = dot(center, query);
            let cosh = c0 * q0 - product;
            let bound = cosh_of_gap(cosh - c0 * q0 * self.centers.error(f64::EPSILON), reach, reach_sinh);
            order.push((bound, cosh, product, i));
        }
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    }

    /// `cosh` of the distance to a point, by its local coordinates in `f16`.
    #[inline(always)]
    fn local_cosh(&self, cone: &Cone, at: usize, q0: f32, local: &[f32]) -> f32 {
        let x = &cone.exact[at * self.d_pad..][..self.d_pad];
        q0 * cone.factors[at / LANES][1][at % LANES] - dot_f16_f32(x, local) * cone.largest[at]
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_cones(
        &self,
        q0: f64,
        band: Option<Band>,
        k: usize,
        rerank: usize,
        nprobe: usize,
        scratch: &mut Scratch,
        stats: &mut ConeSearchStats,
    ) {
        let (d, bits) = (self.d_pad, self.cfg.stage1_bits as usize);
        let Scratch { query, order, local, luts, scores, found, inside, pool, top, .. } = scratch;
        let (pool_len, block, words) = (rerank.max(k), d / 8 * bits * LANES, d.div_ceil(64));
        local.resize(d, 0.0);
        pool.clear();
        // Codes with this score or less are not among the best.
        let mut min = f32::NEG_INFINITY;
        for (i, &(bound, _, product, c)) in order.iter().enumerate() {
            let full = top.len() == k && bound > f64::from(top[k - 1].0.max(1.0)) * BOUND_SLACK;
            if full || (nprobe > 0 && i == nprobe) {
                break;
            }
            let cone = &self.cones[c as usize];
            stats.cones_checked += 1;
            stats.vectors_scanned += cone.ids.len();

            // The query in the frame of the cone.
            let times = boost_factor(self.centers.times[c as usize], product, q0, 1.0);
            add_scaled_f32(query, times, self.centers.get(c as usize), local);
            let q0 = (1.0 + dot_f32(local, local)).sqrt();

            // Not all of the cone is in the band.
            let part = band.filter(|band| !band.has_all_of(cone.span));
            if let Some(band) = part {
                // Without a branch, because nobody could guess which are.
                inside.resize(cone.radii.len(), 0);
                let mut count = 0;
                for (at, &radius) in (0..).zip(&cone.radii) {
                    inside[count] = at;
                    count += usize::from(band.has(radius));
                }
                inside.truncate(count);
                if self.cfg.store_exact && inside.len() <= cone.ids.len() / NARROW_BAND {
                    for &at in inside.iter() {
                        let at = at as usize;
                        let cosh = self.local_cosh(cone, at, q0, local);
                        keep(top, k, (cosh, cone.ids[at], cone.radii[at]));
                    }
                    continue;
                }
            }
            let (offset, scale) = match bits {
                1 => tabulate::<4>(local, luts),
                2 => tabulate::<2>(local, luts),
                _ => tabulate::<1>(local, luts),
            };

            // A score is `-cosh d(q, x)`.
            let mut sums = [0; LANES];
            scores.resize(cone.factors.len() * LANES, 0.0);
            let blocks = cone.codes.chunks_exact(block).zip(&cone.factors);
            for ((codes, [products, x0]), (b, scores)) in blocks.zip(scores.as_chunks_mut().0.iter_mut().enumerate()) {
                let next = cone.codes.get((b + 1) * block..(b + 2) * block).unwrap_or(codes);
                fastscan_4bit_small_lut_32(codes, next, luts, &mut sums);
                let mut plus = [0.0; LANES];
                for (plus, x0) in plus.iter_mut().zip(x0) {
                    *plus = -q0 * x0;
                }
                fastscan_scores_32(&sums, [offset, scale], [products, &plus], min, scores);
            }
            scores.truncate(cone.ids.len());
            if let Some(band) = part {
                for (score, &radius) in scores.iter_mut().zip(&cone.radii) {
                    if !band.has(radius) {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }

            // The best of these and of what is there from other cones.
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

            for (i, &(score, at)) in pool.iter().enumerate() {
                if at == ELSEWHERE {
                    continue;
                }
                let at = at as usize;
                if self.cfg.store_exact && let Some(&(_, soon)) = pool.get(i + 2) && soon != ELSEWHERE {
                    for line in cone.exact[soon as usize * d..][..d].chunks(32) {
                        prefetch_read(line.as_ptr());
                    }
                }
                let [products, x0] = [0, 1].map(|i| cone.factors[at / LANES][i][at % LANES]);
                let cosh = if rerank == 0 {
                    -score
                } else if self.cfg.store_exact {
                    self.local_cosh(cone, at, q0, local)
                } else {
                    let code = if products > 0.0 { (score + q0 * x0) / products } else { 0.0 };
                    let signs = qjl_asymmetric_dot(&cone.signs[at * words..][..words], local);
                    let [code_times, signs_times] = cone.fine[at];
                    q0 * x0 - code * code_times - signs * signs_times
                };
                keep(top, k, (cosh, cone.ids[at], cone.radii[at]));
            }
        }
    }
}

/// Puts a hit in its place among the best `k`, if it is one of those.
fn keep(top: &mut Vec<(f32, u64, f32)>, k: usize, hit: (f32, u64, f32)) {
    let before = |a: &(f32, u64, f32)| a.0.total_cmp(&hit.0).then(a.1.cmp(&hit.1)).is_lt();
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
        /// A point in a random direction, with `sqrt(c)` times its radius.
        fn at(&mut self, dim: usize, scaled_radius: f64, c: f64) -> Vec<f64> {
            let v: Vec<f64> = (0..dim).map(|_| (0..12).map(|_| self.next()).sum::<f64>() - 6.0).collect();
            let times = scaled_radius.sinh() / (dot(&v, &v) * c).sqrt();
            v.iter().map(|x| x * times).collect()
        }
        /// Points at a distance of about 1 around `clouds` centers at this radius, in turn.
        fn clouds(&mut self, dim: usize, clouds: usize, n: usize, scaled_radius: f64, c: f64) -> Vec<Vec<f64>> {
            let centers: Vec<_> = (0..clouds).map(|_| self.at(dim, scaled_radius, c)).collect();
            (0..n)
                .map(|i| {
                    let r = 0.8 + 0.4 * self.next();
                    lorentz_boost_from_origin(&centers[i % clouds], &self.at(dim, r, c), c).1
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

    /// Ids and distances, closest first.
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
                    // The error is in proportion to the products of the coordinates.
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
                        // How far a point moves is the distance from the center.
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
    fn rough_products_are_as_close_as_they_claim() {
        let mut rng = Rng(0xE440_7E57);
        for dim in [8, 96, 768] {
            let mut centers = Centers::new(dim);
            let points: Vec<_> = [0.1, 2.0, 7.0, 12.0].iter().map(|&r| rng.at(dim, r, 1.0)).collect();
            for x in &points {
                centers.push(x);
            }
            for q in &points {
                let mut klein = vec![0.0; dim];
                narrow(q, 1.0 / time(q), &mut klein);
                for i in 0..centers.len() {
                    let exact = centers.times[i] * time(q) - dot(centers.get(i), q);
                    let (cosh, error) = centers.roughly(i, time(q), &klein);
                    assert!((cosh - exact).abs() <= error, "{cosh} {exact} {error}");
                }
            }
        }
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

            let narrow = |x: &Vec<f64>| (time(x) as f32, x.iter().map(|&x| x as f32).collect::<Vec<_>>());
            let points_f32: Vec<_> = points.iter().map(narrow).collect();
            let mut found = 0;
            for q in &queries {
                let ((q0, qs), truth) = (narrow(q), truth(enumerate(&points), q, 1.0));
                let mut all: Vec<_> = (0..n)
                    .map(|i| (lorentz_distance(q0, &qs, points_f32[i].0, &points_f32[i].1, 1.0), i as u64))
                    .collect();
                all.sort_by(|a, b| a.partial_cmp(b).unwrap());
                found += all[..k].iter().filter(|a| truth[..k].iter().any(|t| t.0 == a.1)).count();
            }
            let blind = found as f64 / (queries.len() * k) as f64;
            assert!(if radius < 5.0 { blind > 0.98 } else { blind < 0.3 }, "radius {radius}: {blind}");
        }
    }

    #[test]
    fn skipped_cones_have_nothing_closer() {
        let dim = 16;
        let mut skipped = 0;
        for (seed, radius) in [(1, 0.5), (2, 1.0), (3, 2.0), (4, 5.0), (5, 11.0)] {
            let mut rng = Rng(0x5C1F_7E57 + seed);
            let points = rng.clouds(dim, 12, 1_200, radius, 1.0);
            let index = index(MobiusConfig::new(dim).with_num_cones(20), &points);
            // From the clouds, from between them, and from far away.
            let mut queries = rng.clouds(dim, 5, 10, radius, 1.0);
            queries.extend(points[..20].iter().cloned());
            queries.extend((0..10).map(|i| rng.at(dim, 0.2 * f64::from(i) * radius, 1.0)));
            for q in &queries {
                for k in [1, 10, 300] {
                    // All points of the cones it looks into are compared.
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
                    // All of one cone, so that `build` has to fill its place.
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
                    let radius = (1.0 + c * dot(x_hit, x_hit)).sqrt().acosh() / c.sqrt();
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
            // Some clouds within a single band, others across the limits, and a few points that wait.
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
            let radius_of = |x: &[f64]| ((1.0 + c * dot(x, x)).sqrt().acosh() as f32) / c.sqrt() as f32;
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
                    // More than there are: every one of them, once.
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
        // As close to its center as another point, so its cone has room for it.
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
            index.insert_lorentz_f64(1, &x);
            index.insert_lorentz(2, x0, &narrow);
            index.insert_poincare(3, &ball);
            index.insert_tangent(4, &narrow, Some(radius as f32 / c.sqrt()));
            for hits in [
                index.search_lorentz(x0, &narrow, 10, 64),
                index.search_lorentz_f64(&x, 10, 64),
                index.search_poincare(&ball, 10, 64),
            ] {
                assert_eq!(hits.len(), 4);
                for hit in hits {
                    assert!(hit.distance < 2e-3, "{hit:?}");
                    assert!((hit.radius - radius as f32 / c.sqrt()).abs() < 1e-3, "{hit:?}");
                }
            }
            index.build();
        }
        // On the boundary, outside of the ball, and much too far.
        for v in [[1.0f32; 12], [50.0; 12]] {
            index.insert_poincare(5, &v);
            index.insert_tangent(6, &v, Some(1e6));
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
                // Many of the same, at the origin.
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

//! Phase V3 Frontier Math Benchmark (--release).
//!
//! Rigorously benchmarks all 5 frontier modules in release mode:
//! 1. Lorentz-Hyperbolic (`vector::hyperbolic`): HyperbolicIndex (TurboQuant + QJL + top-50 rerank)
//!    and HyperbolicConeIndex exact branch-and-bound vs brute-force Lorentz vs Euclidean cone B&B
//!    on a 4-level hierarchical tree (N = 4,681, d = 64).
//! 2. Orthogonal Subspace Deflation (`retrieval::deflation`): 200-trial multi-fact coverage
//!    (Standard Top-5 Cosine vs `deflate_select` Top-5) + 64-candidate rerank latency +
//!    `negate_concepts` latency (d = 768, 1 and 4 forbidden concepts).
//! 3. Modern Hopfield Energy Retrieval (`retrieval::hopfield`): 50 topics x 20 memories (N = 1,000,
//!    d = 128), noisy queries (noise = 2.5 and 3.5), Standard Cosine P@5 vs 1-step `hopfield_rerank`
//!    P@5, OOD Abstention AUROC, and top-32 rerank latency.
//! 4. Shadow Clone CoW Forking & Semilattice Merge (`algebra::cow_branch`): N = 10,000 base store,
//!    O(1) `fork()` (ns), `get()` (ns), `put()` (ns), `merge_clone()` for 100 delta mutations (µs)
//!    with LtHash conservation, and `diff_clones_iblt()` (µs) + exact recovery for Δ = 20 diverged keys.
//! 5. Cellular Sheaf Cohomology (`retrieval::sheaf`): V = 200 nodes, E = 400 edges, d = 16 stalks
//!    with injected frustrated contradiction cycles (`H^1 != 0`): `sheaf_energy` (µs), 20-step
//!    `diffuse` (µs), and `detect_contradictions` (µs) + exact frustrated cycle detection.

use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::algebra::{CowMemoryStore, diff_clones_iblt};
use kiban_omega::retrieval::{
    CellularSheaf, DeflationConfig, HopfieldConfig, deflate_select, hopfield_converge,
    hopfield_rerank, negate_concepts,
};
use kiban_omega::simd::vector::dot_f32;
use kiban_omega::vector::{
    HyperbolicConeIndex, HyperbolicConfig, HyperbolicIndex, TurboQuantConfig, TurboQuantIndex,
    lorentz_distance, lorentz_inner, poincare_to_lorentz,
};

// ---------------------------------------------------------------------------
// Deterministic PRNG & Stats Helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
    }

    /// Standard normal via Box-Muller transform.
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_normal()).collect();
        normalize_in_place(&mut v);
        v
    }
}

#[inline]
fn normalize_in_place(v: &mut [f32]) {
    let n = dot_f32(v, v).sqrt().max(1e-12);
    let inv = 1.0 / n;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn euclidean_dist(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum.sqrt()
}

fn percentiles_ns(mut samples: Vec<u64>) -> (f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    let p50 = samples[n * 50 / 100] as f64;
    let p99 = samples[(n * 99 / 100).min(n - 1)] as f64;
    (p50, p99)
}

fn percentiles_us(samples: Vec<u64>) -> (f64, f64) {
    let (p50, p99) = percentiles_ns(samples);
    (p50 / 1000.0, p99 / 1000.0)
}

fn compute_auroc(pos: &[f32], neg: &[f32]) -> f64 {
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= f32::EPSILON {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

// ---------------------------------------------------------------------------
// Fair Euclidean Cone Branch-and-Bound Baseline (same algorithm as HyperbolicConeIndex)
// ---------------------------------------------------------------------------

struct EuclideanCone {
    centroid: Vec<f32>,
    max_radius: f32,
    members: Vec<usize>,
}

struct EuclideanConeIndex {
    dim: usize,
    vecs: Vec<Vec<f32>>,
    cones: Vec<EuclideanCone>,
}

impl EuclideanConeIndex {
    fn build(vecs: Vec<Vec<f32>>, num_cones: usize) -> Self {
        let n = vecs.len();
        let dim = vecs[0].len();
        let k = num_cones.min(n);

        // 1. Deterministic farthest-first traversal
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
        centroids.push(vecs[0].clone());
        let mut min_dist = vec![f32::INFINITY; n];
        for _ in 1..k {
            let last = centroids.last().unwrap();
            let mut farthest_idx = 0usize;
            let mut farthest_d = -1.0f32;
            for i in 0..n {
                let d = euclidean_dist(&vecs[i], last);
                if d < min_dist[i] {
                    min_dist[i] = d;
                }
                if min_dist[i] > farthest_d {
                    farthest_d = min_dist[i];
                    farthest_idx = i;
                }
            }
            centroids.push(vecs[farthest_idx].clone());
        }

        // 2. 8-iteration Lloyd refinement (identical to HyperbolicConeIndex)
        let mut assignments = vec![0usize; n];
        for _ in 0..8 {
            let mut changed = false;
            for i in 0..n {
                let mut best_c = 0usize;
                let mut best_d = f32::INFINITY;
                for (ci, c) in centroids.iter().enumerate() {
                    let d = euclidean_dist(&vecs[i], c);
                    if d < best_d {
                        best_d = d;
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
            let mut sums = vec![vec![0.0f64; dim]; k];
            let mut counts = vec![0usize; k];
            for i in 0..n {
                let ci = assignments[i];
                counts[ci] += 1;
                for d in 0..dim {
                    sums[ci][d] += vecs[i][d] as f64;
                }
            }
            for ci in 0..k {
                if counts[ci] == 0 {
                    continue;
                }
                let inv = 1.0 / (counts[ci] as f64);
                centroids[ci] = sums[ci].iter().map(|&v| (v * inv) as f32).collect();
            }
        }

        // 3. Final assignment & exact bounding radius
        let mut members_by_cone: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (i, vec) in vecs.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let d = euclidean_dist(vec, c);
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            members_by_cone[best_c].push(i);
        }

        let mut cones = Vec::with_capacity(k);
        for (ci, members) in members_by_cone.into_iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let c = centroids[ci].clone();
            let mut max_r = 0.0f32;
            for &idx in &members {
                let d = euclidean_dist(&c, &vecs[idx]);
                if d > max_r {
                    max_r = d;
                }
            }
            cones.push(EuclideanCone {
                centroid: c,
                max_radius: max_r + 1e-5,
                members,
            });
        }

        Self { dim, vecs, cones }
    }

    fn search(&self, q: &[f32], k: usize) -> (Vec<(u64, f32)>, usize) {
        debug_assert_eq!(q.len(), self.dim);
        let mut cone_order: Vec<(usize, f32)> = self
            .cones
            .iter()
            .enumerate()
            .map(|(ci, cone)| {
                let d = euclidean_dist(q, &cone.centroid);
                (ci, (d - cone.max_radius).max(0.0))
            })
            .collect();
        cone_order.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut top: Vec<(u64, f32)> = Vec::with_capacity(k + 1);
        let mut tau = f32::INFINITY;
        let mut scanned = 0usize;

        for &(ci, lb) in &cone_order {
            if top.len() == k && lb > tau {
                break;
            }
            for &idx in &self.cones[ci].members {
                scanned += 1;
                let d = euclidean_dist(q, &self.vecs[idx]);
                if top.len() < k || d < tau {
                    top.push((idx as u64, d));
                    top.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    if top.len() > k {
                        top.pop();
                    }
                    if top.len() == k {
                        tau = top[k - 1].1;
                    }
                }
            }
        }
        (top, scanned)
    }

    fn search_brute(&self, q: &[f32], k: usize) -> Vec<(u64, f32)> {
        let mut all: Vec<(u64, f32)> = self
            .vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u64, euclidean_dist(q, v)))
            .collect();
        if all.len() > k {
            all.select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            all.truncate(k);
        }
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        all
    }
}

/// Exact Möbius addition `x ⊕ y` in the unit Poincaré ball `B_1^d` (`c = 1.0`).
/// Satisfies `d_P(x, x ⊕ y) = d_P(0, y) = 2 * atanh(||y||)` identically.
fn mobius_add(x: &[f32], y: &[f32]) -> Vec<f32> {
    let x2 = dot_f32(x, x);
    let y2 = dot_f32(y, y);
    let xy = dot_f32(x, y);
    let denom = (1.0 + 2.0 * xy + x2 * y2).max(1e-7);
    let c_x = (1.0 + 2.0 * xy + y2) / denom;
    let c_y = (1.0 - x2) / denom;
    x.iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| c_x * xi + c_y * yi)
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Lorentz-Hyperbolic Benchmark
// ---------------------------------------------------------------------------

fn bench_hyperbolic() {
    println!("\n=== V3.1: Lorentz-Hyperbolic Vector Index & Cone Pruning (N = 4,681, d = 64) ===");
    let dim = 64usize;
    let curvature = 1.0f32;
    let branching = 8usize;
    let levels = 4usize; // 1 + 8 + 64 + 512 + 4096 = 4,681 nodes
    let step_len = 1.0f32; // Exact parent-child geodesic edge length in both H^64 and R^64
    let poincare_step = (0.5 * step_len).tanh();
    let mut rng = Rng::new(0x4859_5045_5242_0001);

    // Build the exact same 4-level tree with constant edge length `step_len = 1.0`
    // in Lorentz H^64 (via Möbius geodesic steps) and in Euclidean R^64.
    let mut poincare_pts: Vec<Vec<f32>> = Vec::with_capacity(4_681);
    let mut euc_pts: Vec<Vec<f32>> = Vec::with_capacity(4_681);
    let mut parent_dirs: Vec<Vec<f32>> = Vec::with_capacity(4_681);

    poincare_pts.push(vec![0.0f32; dim]);
    euc_pts.push(vec![0.0f32; dim]);
    parent_dirs.push(vec![0.0f32; dim]);

    let mut level_start = 0usize;
    let mut level_end = 1usize;
    for depth in 1..=levels {
        let next_start = poincare_pts.len();
        for parent in level_start..level_end {
            for _ in 0..branching {
                let rand_dir = rng.unit_vec(dim);
                let mut u = if depth == 1 {
                    rand_dir
                } else {
                    let mut d_vec = vec![0.0f32; dim];
                    for i in 0..dim {
                        d_vec[i] = 0.55 * parent_dirs[parent][i] + rand_dir[i];
                    }
                    normalize_in_place(&mut d_vec);
                    d_vec
                };
                normalize_in_place(&mut u);

                let y_hyp: Vec<f32> = u.iter().map(|&x| x * poincare_step).collect();
                let child_p = mobius_add(&poincare_pts[parent], &y_hyp);
                let child_e: Vec<f32> = euc_pts[parent]
                    .iter()
                    .zip(u.iter())
                    .map(|(&p, &ui)| p + step_len * ui)
                    .collect();

                poincare_pts.push(child_p);
                euc_pts.push(child_e);
                parent_dirs.push(u);
            }
        }
        level_start = next_start;
        level_end = poincare_pts.len();
    }
    let n = poincare_pts.len();
    assert_eq!(n, 4_681);

    // Map Poincaré ball tree to Lorentz H^64 via exact stereographic isometry.
    let lorentz_pts: Vec<(f32, Vec<f32>)> = poincare_pts
        .iter()
        .map(|u| poincare_to_lorentz(u, curvature))
        .collect();

    // Build HyperbolicIndex (TurboQuant 2-bit + 1-bit QJL + exact rerank storage).
    let mut hyp_idx = HyperbolicIndex::new(
        HyperbolicConfig::new(dim)
            .with_curvature(curvature)
            .with_stage1_bits(2)
            .with_qjl(true)
            .with_store_exact(true),
    );
    for (id, (x0, xs)) in lorentz_pts.iter().enumerate() {
        hyp_idx.insert_lorentz(id as u64, *x0, xs);
    }

    // Memory calculation: quantized spatial payload (TurboQuant 2-bit + 1-bit QJL) + f32 x_0.
    let tq_probe = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true));
    let hyp_quant_bytes = tq_probe.quantized_bytes_per_vector() + 4.0; // +4B for exact x_0
    let f32_d64_bytes = (dim * 4) as f64;
    let f32_d768_bytes = (768 * 4) as f64;

    // Build HyperbolicConeIndex (64 cones) and EuclideanConeIndex (64 cones).
    let num_cones = 64usize;
    let mut hyp_cone = HyperbolicConeIndex::new(dim, curvature, num_cones);
    for (id, (x0, xs)) in lorentz_pts.iter().enumerate() {
        hyp_cone.insert_lorentz(id as u64, *x0, xs);
    }
    hyp_cone.build();

    let euc_cone = EuclideanConeIndex::build(euc_pts.clone(), num_cones);

    // Generate 200 queries near random leaf nodes (depth 4, geodesic perturbation = 0.25).
    let num_queries = 200usize;
    let leaf_start = 1 + 8 + 64 + 512;
    let q_step = 0.25f32;
    let q_poincare_step = (0.5 * q_step).tanh();
    let mut q_euc: Vec<Vec<f32>> = Vec::with_capacity(num_queries);
    let mut q_lorentz: Vec<(f32, Vec<f32>)> = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let leaf = leaf_start + ((rng.next_u64() as usize) % (n - leaf_start));
        let u = rng.unit_vec(dim);
        let y_hyp: Vec<f32> = u.iter().map(|&x| x * q_poincare_step).collect();
        let qp = mobius_add(&poincare_pts[leaf], &y_hyp);
        q_lorentz.push(poincare_to_lorentz(&qp, curvature));
        let qe: Vec<f32> = euc_pts[leaf]
            .iter()
            .zip(u.iter())
            .map(|(&p, &ui)| p + q_step * ui)
            .collect();
        q_euc.push(qe);
    }

    // Fair brute-force Lorentz scan helper using O(N) select_nth_unstable (not full sort).
    let brute_lorentz = |q0: f32, qs: &[f32], k: usize| -> Vec<u64> {
        let mut scored: Vec<(u64, f32)> = lorentz_pts
            .iter()
            .enumerate()
            .map(|(i, (x0, xs))| (i as u64, -lorentz_inner(q0, qs, *x0, xs)))
            .collect();
        if scored.len() > k {
            scored.select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        scored.into_iter().map(|(id, _)| id).collect()
    };

    let k = 10usize;
    let mut brute_lat = Vec::with_capacity(num_queries);
    let mut tq_lat = Vec::with_capacity(num_queries);
    let mut cone_lat = Vec::with_capacity(num_queries);
    let mut euc_brute_lat = Vec::with_capacity(num_queries);
    let mut euc_cone_lat = Vec::with_capacity(num_queries);

    let mut tq_recall_sum = 0.0f64;
    let mut cone_recall_sum = 0.0f64;
    let mut cone_scanned_sum = 0usize;
    let mut euc_recall_sum = 0.0f64;
    let mut euc_scanned_sum = 0usize;
    let mut sink = 0u64;

    for qi in 0..num_queries {
        let (q0, ref qs) = q_lorentz[qi];
        let qe = &q_euc[qi];

        // 1. Brute-force Lorentz
        let t0 = Instant::now();
        let exact_ids = brute_lorentz(q0, qs, k);
        brute_lat.push(t0.elapsed().as_nanos() as u64);
        let exact_set: HashSet<u64> = exact_ids.iter().copied().collect();

        // 2. HyperbolicIndex (TurboQuant + QJL + top-50 exact rerank)
        let t0 = Instant::now();
        let tq_hits = hyp_idx.search_lorentz(q0, qs, k, 50);
        tq_lat.push(t0.elapsed().as_nanos() as u64);
        let tq_matches = tq_hits.iter().filter(|h| exact_set.contains(&h.id)).count();
        tq_recall_sum += (tq_matches as f64) / (k as f64);

        // 3. HyperbolicConeIndex exact branch-and-bound
        let t0 = Instant::now();
        let (cone_hits, cone_stats) = hyp_cone.search_lorentz(q0, qs, k);
        cone_lat.push(t0.elapsed().as_nanos() as u64);
        let cone_matches = cone_hits
            .iter()
            .filter(|h| exact_set.contains(&h.id))
            .count();
        cone_recall_sum += (cone_matches as f64) / (k as f64);
        cone_scanned_sum += cone_stats.vectors_scanned;

        // 4. Euclidean brute-force
        let t0 = Instant::now();
        let euc_exact = euc_cone.search_brute(qe, k);
        euc_brute_lat.push(t0.elapsed().as_nanos() as u64);
        let euc_set: HashSet<u64> = euc_exact.iter().map(|&(id, _)| id).collect();

        // 5. Euclidean cone branch-and-bound
        let t0 = Instant::now();
        let (euc_hits, euc_scanned) = euc_cone.search(qe, k);
        euc_cone_lat.push(t0.elapsed().as_nanos() as u64);
        let euc_matches = euc_hits
            .iter()
            .filter(|&&(id, _)| euc_set.contains(&id))
            .count();
        euc_recall_sum += (euc_matches as f64) / (k as f64);
        euc_scanned_sum += euc_scanned;

        sink = sink
            .wrapping_add(tq_hits.first().map_or(0, |h| h.id))
            .wrapping_add(cone_hits.first().map_or(0, |h| h.id))
            .wrapping_add(euc_hits.first().map_or(0, |h| h.0));
    }
    black_box(sink);

    // Verify exact geodesic parent-child distance == step_len (1.0)
    let d_check = lorentz_distance(
        lorentz_pts[0].0,
        &lorentz_pts[0].1,
        lorentz_pts[1].0,
        &lorentz_pts[1].1,
        curvature,
    );
    assert!((d_check - step_len).abs() < 1e-4);

    let (b50, b99) = percentiles_us(brute_lat);
    let (t50, t99) = percentiles_us(tq_lat);
    let (c50, c99) = percentiles_us(cone_lat);
    let (eb50, eb99) = percentiles_us(euc_brute_lat);
    let (ec50, ec99) = percentiles_us(euc_cone_lat);

    let cone_pct = (cone_scanned_sum as f64) / ((num_queries * n) as f64) * 100.0;
    let euc_pct = (euc_scanned_sum as f64) / ((num_queries * n) as f64) * 100.0;

    println!(
        "  Memory/vec: HyperbolicIndex(d=64, 2b+QJL+x0) = {:.1} B  (vs f32 d=64: {:.0} B [{:.2}x] | vs f32 d=768: {:.0} B [{:.1}x])",
        hyp_quant_bytes,
        f32_d64_bytes,
        f32_d64_bytes / hyp_quant_bytes,
        f32_d768_bytes,
        f32_d768_bytes / hyp_quant_bytes
    );
    println!(
        "  Brute-Force Lorentz (H^64):          Recall@10=100.0% | scanned=100.0% | p50={b50:6.1}us  p99={b99:6.1}us"
    );
    println!(
        "  HyperbolicIndex (TQ+QJL, rerank=50): Recall@10={:5.1}% | scanned=100.0% | p50={t50:6.1}us  p99={t99:6.1}us",
        tq_recall_sum / (num_queries as f64) * 100.0
    );
    println!(
        "  HyperbolicConeIndex (64 cones B&B):  Recall@10={:5.1}% | scanned={:5.1}% | p50={c50:6.1}us  p99={c99:6.1}us  (speedup={:.2}x vs brute)",
        cone_recall_sum / (num_queries as f64) * 100.0,
        cone_pct,
        b50 / c50
    );
    println!(
        "  Euclidean Brute-Force (R^64):        Recall@10=100.0% | scanned=100.0% | p50={eb50:6.1}us  p99={eb99:6.1}us"
    );
    println!(
        "  Euclidean Cone B&B (64 cones R^64):  Recall@10={:5.1}% | scanned={:5.1}% | p50={ec50:6.1}us  p99={ec99:6.1}us  (speedup={:.2}x vs euc-brute)",
        euc_recall_sum / (num_queries as f64) * 100.0,
        euc_pct,
        eb50 / ec50
    );
}

// ---------------------------------------------------------------------------
// 2. Orthogonal Subspace Deflation Benchmark
// ---------------------------------------------------------------------------

fn bench_deflation() {
    println!("\n=== V3.2: Orthogonal Subspace Deflation & Semantic Negation ===");
    let trials = 200usize;
    let dim = 128usize;
    let pool_size = 64usize;
    let k = 5usize;
    let mut rng = Rng::new(0xDEFA_1A71_0002);

    let mut std_cov_sum = 0.0f64;
    let mut def_cov_sum = 0.0f64;
    let mut std_all3 = 0usize;
    let mut def_all3 = 0usize;
    let mut def_lat = Vec::with_capacity(trials);
    let mut sink = 0u64;

    let copy_counts = [10usize, 5, 1];
    let weights = [0.60f32, 0.50, 0.45];
    let cfg = DeflationConfig::default();

    for _ in 0..trials {
        // 3 mutually orthonormal ground-truth facts via Gram-Schmidt.
        let mut facts: Vec<Vec<f32>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut v = rng.unit_vec(dim);
            for prev in &facts {
                let c = dot_f32(&v, prev);
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= c * pi;
                }
            }
            normalize_in_place(&mut v);
            facts.push(v);
        }

        // Multi-fact query
        let mut q = vec![0.0f32; dim];
        for (f, &w) in facts.iter().zip(weights.iter()) {
            for (qi, &fi) in q.iter_mut().zip(f.iter()) {
                *qi += w * fi;
            }
        }
        normalize_in_place(&mut q);

        // Corpus: 10 copies of fact 0, 5 copies of fact 1, 1 copy of fact 2, + 500 distractors.
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(516);
        let mut labels: Vec<Option<usize>> = Vec::with_capacity(516);
        for (fi, &cnt) in copy_counts.iter().enumerate() {
            for _ in 0..cnt {
                let mut v: Vec<f32> = facts[fi]
                    .iter()
                    .map(|&x| x + 0.03 * rng.next_normal())
                    .collect();
                normalize_in_place(&mut v);
                vecs.push(v);
                labels.push(Some(fi));
            }
        }
        for _ in 0..500 {
            vecs.push(rng.unit_vec(dim));
            labels.push(None);
        }

        // First-stage cosine top-64 candidate pool
        let mut scored: Vec<(usize, f32)> = vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i, dot_f32(&q, v)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Standard Top-5 Cosine coverage
        let std_facts: HashSet<usize> = scored[..k]
            .iter()
            .filter_map(|&(i, _)| labels[i])
            .collect();
        std_cov_sum += (std_facts.len() as f64) / 3.0;
        if std_facts.len() == 3 {
            std_all3 += 1;
        }

        // Build 64-candidate rerank pool for deflate_select
        let pool: Vec<(u64, &[f32], f32)> = scored[..pool_size]
            .iter()
            .map(|&(i, s)| (i as u64, vecs[i].as_slice(), s))
            .collect();

        let t0 = Instant::now();
        let hits = deflate_select(&q, &pool, k, cfg);
        def_lat.push(t0.elapsed().as_nanos() as u64);

        let def_facts: HashSet<usize> = hits
            .iter()
            .filter_map(|h| labels[h.id as usize])
            .collect();
        def_cov_sum += (def_facts.len() as f64) / 3.0;
        if def_facts.len() == 3 {
            def_all3 += 1;
        }
        sink = sink.wrapping_add(hits.first().map_or(0, |h| h.id));
    }
    black_box(sink);

    let (d50, d99) = percentiles_us(def_lat);
    let std_cov = std_cov_sum / (trials as f64) * 100.0;
    let def_cov = def_cov_sum / (trials as f64) * 100.0;
    println!(
        "  Multi-Fact Top-5 Coverage (200 trials, d=128, 10/5/1 dups + 500 distractors):"
    );
    println!(
        "    Standard Cosine Top-5:  Coverage = {std_cov:5.1}%  (3/3 facts: {:5.1}%)",
        (std_all3 as f64) / (trials as f64) * 100.0
    );
    println!(
        "    deflate_select Top-5:   Coverage = {def_cov:5.1}%  (3/3 facts: {:5.1}%)  [delta = {:+.1} pp]",
        (def_all3 as f64) / (trials as f64) * 100.0,
        def_cov - std_cov
    );
    println!(
        "    deflate_select latency (64-cand pool, d=128, k=5): p50={d50:6.1}us  p99={d99:6.1}us"
    );

    // negate_concepts latency (d = 768, 1 and 4 forbidden concepts)
    let dim768 = 768usize;
    let q768 = rng.unit_vec(dim768);
    let f_vecs: Vec<Vec<f32>> = (0..4).map(|_| rng.unit_vec(dim768)).collect();
    let f1: [&[f32]; 1] = [f_vecs[0].as_slice()];
    let f4: [&[f32]; 4] = [
        f_vecs[0].as_slice(),
        f_vecs[1].as_slice(),
        f_vecs[2].as_slice(),
        f_vecs[3].as_slice(),
    ];

    let iters = 5_000usize;
    let mut neg1_lat = Vec::with_capacity(iters);
    let mut neg4_lat = Vec::with_capacity(iters);
    let mut f_sink = 0.0f32;

    // Warmup
    for _ in 0..200 {
        f_sink += negate_concepts(black_box(&q768), black_box(&f1))[0];
        f_sink += negate_concepts(black_box(&q768), black_box(&f4))[0];
    }

    for _ in 0..iters {
        let t0 = Instant::now();
        let v = negate_concepts(black_box(&q768), black_box(&f1));
        neg1_lat.push(t0.elapsed().as_nanos() as u64);
        f_sink += v[0];

        let t0 = Instant::now();
        let v = negate_concepts(black_box(&q768), black_box(&f4));
        neg4_lat.push(t0.elapsed().as_nanos() as u64);
        f_sink += v[0];
    }
    black_box(f_sink);

    let (n1_50, n1_99) = percentiles_ns(neg1_lat);
    let (n4_50, n4_99) = percentiles_ns(neg4_lat);
    println!(
        "  negate_concepts (d=768, 1 forbidden): p50={n1_50:6.0}ns  p99={n1_99:6.0}ns"
    );
    println!(
        "  negate_concepts (d=768, 4 forbidden): p50={n4_50:6.0}ns  p99={n4_99:6.0}ns"
    );
}

// ---------------------------------------------------------------------------
// 3. Modern Hopfield Energy Retrieval Benchmark
// ---------------------------------------------------------------------------

fn bench_hopfield() {
    println!("\n=== V3.3: Modern Hopfield Energy Retrieval (50 topics x 20 = 1,000, d = 128) ===");
    let dim = 128usize;
    let num_topics = 50usize;
    let mems_per_topic = 20usize;
    let mut rng = Rng::new(0x409F_1E1D_0003);

    let centroids: Vec<Vec<f32>> = (0..num_topics).map(|_| rng.unit_vec(dim)).collect();
    let mut corpus: Vec<Vec<f32>> = Vec::with_capacity(num_topics * mems_per_topic);
    let mut topics: Vec<usize> = Vec::with_capacity(num_topics * mems_per_topic);

    for (t, c) in centroids.iter().enumerate() {
        for _ in 0..mems_per_topic {
            let n_vec = rng.unit_vec(dim);
            let mut m: Vec<f32> = c
                .iter()
                .zip(n_vec.iter())
                .map(|(&a, &b)| a + 0.55 * b)
                .collect();
            normalize_in_place(&mut m);
            corpus.push(m);
            topics.push(t);
        }
    }

    let cfg = HopfieldConfig {
        beta: 12.0,
        steps: 1,
        ..HopfieldConfig::default()
    };

    let queries_per_topic = 6usize;
    let total_queries = num_topics * queries_per_topic;
    let pool_k = 32usize;
    let mut rerank_lat = Vec::with_capacity(total_queries * 2);
    let mut sink = 0u64;

    for &noise in &[2.5f32, 3.5f32] {
        let mut raw_p5_sum = 0.0f64;
        let mut hop_p5_sum = 0.0f64;

        for (t, c) in centroids.iter().enumerate() {
            for _ in 0..queries_per_topic {
                let n_vec = rng.unit_vec(dim);
                let mut q: Vec<f32> = c
                    .iter()
                    .zip(n_vec.iter())
                    .map(|(&a, &b)| a + noise * b)
                    .collect();
                normalize_in_place(&mut q);

                // Stage 1: exact cosine top-32 candidate pool
                let mut scored: Vec<(usize, f32)> = corpus
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i, dot_f32(&q, v)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                let raw_hits = scored[..5]
                    .iter()
                    .filter(|&&(i, _)| topics[i] == t)
                    .count();
                raw_p5_sum += (raw_hits as f64) / 5.0;

                // Stage 2: 1-step Hopfield attractor rerank on top-32 candidates
                let cands: Vec<(u64, &[f32])> = scored[..pool_k]
                    .iter()
                    .map(|&(i, _)| (i as u64, corpus[i].as_slice()))
                    .collect();

                let t0 = Instant::now();
                let outcome = hopfield_rerank(&q, &cands, &cfg);
                rerank_lat.push(t0.elapsed().as_nanos() as u64);

                let hop_hits = outcome.hits[..5]
                    .iter()
                    .filter(|h| topics[h.id as usize] == t)
                    .count();
                hop_p5_sum += (hop_hits as f64) / 5.0;
                sink = sink.wrapping_add(outcome.hits[0].id);
            }
        }

        let raw_p5 = raw_p5_sum / (total_queries as f64) * 100.0;
        let hop_p5 = hop_p5_sum / (total_queries as f64) * 100.0;
        println!(
            "  noise={noise:.1}: Standard Cosine P@5 = {raw_p5:5.1}% | 1-step Hopfield P@5 = {hop_p5:5.1}%  (delta = {:+.1} pp)",
            hop_p5 - raw_p5
        );
    }

    // OOD Abstention AUROC (200 ID queries vs 200 OOD random queries on full corpus)
    let all_patterns: Vec<&[f32]> = corpus.iter().map(Vec::as_slice).collect();
    let mut id_scores = Vec::with_capacity(200);
    let mut ood_scores = Vec::with_capacity(200);
    for i in 0..200usize {
        let c = &centroids[i % num_topics];
        let n_vec = rng.unit_vec(dim);
        let mut q_id: Vec<f32> = c
            .iter()
            .zip(n_vec.iter())
            .map(|(&a, &b)| a + 1.5 * b)
            .collect();
        normalize_in_place(&mut q_id);
        let res_id = hopfield_converge(&q_id, &all_patterns, &cfg);
        id_scores.push(-res_id.normalized_initial_energy);

        let q_ood = rng.unit_vec(dim);
        let res_ood = hopfield_converge(&q_ood, &all_patterns, &cfg);
        ood_scores.push(-res_ood.normalized_initial_energy);
    }
    let auroc = compute_auroc(&id_scores, &ood_scores);
    black_box(sink);

    let (h50, h99) = percentiles_us(rerank_lat);
    println!("  OOD Abstention AUROC (200 ID vs 200 OOD):   {auroc:.4}");
    println!("  hopfield_rerank latency (top-32, d=128):    p50={h50:6.1}us  p99={h99:6.1}us");
}

// ---------------------------------------------------------------------------
// 4. Shadow Clone CoW Forking & Semilattice Merge Benchmark
// ---------------------------------------------------------------------------

fn bench_cow_branch() {
    println!("\n=== V3.4: Shadow Clone CoW Forking & Semilattice Merge (N = 10,000 keys) ===");
    let n_keys = 10_000usize;
    let mut base = CowMemoryStore::new();
    let keys: Vec<Vec<u8>> = (0..n_keys)
        .map(|i| format!("mem:agent:key:{i:06}").into_bytes())
        .collect();
    let val_template = vec![0xABu8; 32];
    for (i, k) in keys.iter().enumerate() {
        let mut v = val_template.clone();
        v[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        base.put(k.clone(), v, 1);
    }
    assert_eq!(base.live_len(), n_keys);
    assert!(base.verify_lthash());

    // 1. O(1) fork() latency (ns)
    let fork_iters = 10_000usize;
    let mut fork_lat = Vec::with_capacity(fork_iters);
    let mut sink = 0usize;
    for i in 0..fork_iters {
        let t0 = Instant::now();
        let clone = base.fork((i + 1) as u64);
        fork_lat.push(t0.elapsed().as_nanos() as u64);
        sink = sink.wrapping_add(clone.delta_len());
        clone.discard();
    }
    let (fk50, fk99) = percentiles_ns(fork_lat);

    // 2. ShadowClone get() latency (ns) on 10,000-key base
    let mut clone = base.fork(42);
    for i in 0..100usize {
        clone.put(keys[i * 100].clone(), vec![0xCDu8; 32], 10);
    }
    let get_iters = 10_000usize;
    let mut get_lat = Vec::with_capacity(get_iters);
    for i in 0..get_iters {
        let k = &keys[(i * 7919) % n_keys];
        let t0 = Instant::now();
        let v = clone.get(black_box(k));
        get_lat.push(t0.elapsed().as_nanos() as u64);
        sink = sink.wrapping_add(v.map_or(0, |s| s.len()));
    }
    let (g50, g99) = percentiles_ns(get_lat);
    clone.discard();

    // 3. ShadowClone put() latency (ns)
    let put_iters = 2_000usize;
    let mut put_clone = base.fork(99);
    let mut put_lat = Vec::with_capacity(put_iters);
    for (i, key) in keys.iter().enumerate().take(put_iters) {
        let k = key.clone();
        let v = vec![0xEFu8; 32];
        let t0 = Instant::now();
        put_clone.put(k, v, 20 + i as u64);
        put_lat.push(t0.elapsed().as_nanos() as u64);
    }
    let (p50, p99) = percentiles_ns(put_lat);
    put_clone.discard();

    // 4. merge_clone() latency (µs) for 100 delta mutations + LtHash conservation
    let merge_trials = 100usize;
    let mut merge_lat = Vec::with_capacity(merge_trials);
    let mut lthash_ok = 0usize;
    for trial in 0..merge_trials {
        let mut c = base.fork((1000 + trial) as u64);
        let stamp = 100 + trial as u64;
        for m in 0..100usize {
            let idx = (trial * 97 + m * 31) % n_keys;
            let mut v = vec![0x55u8; 32];
            v[0..8].copy_from_slice(&((trial * 100 + m) as u64).to_le_bytes());
            c.put(keys[idx].clone(), v, stamp);
        }
        let t0 = Instant::now();
        let receipt = base.merge_clone(c);
        merge_lat.push(t0.elapsed().as_nanos() as u64);
        if receipt.keys_applied == 100 && base.verify_lthash() {
            lthash_ok += 1;
        }
        sink = sink.wrapping_add(receipt.keys_applied);
    }
    let (m50, m99) = percentiles_us(merge_lat);

    // 5. diff_clones_iblt() latency (µs) + exact recovery for Δ = 20 diverged keys
    let diff_trials = 100usize;
    let mut diff_lat = Vec::with_capacity(diff_trials);
    let mut exact_recoveries = 0usize;
    let mut symbols_sum = 0usize;
    for trial in 0..diff_trials {
        let mut a = base.fork(10_001);
        let mut b = base.fork(10_002);
        let stamp = 500 + trial as u64;

        // 8 keys modified only in A, 8 only in B, 4 conflicting in both => Δ = 20 diverged keys.
        for j in 0..8usize {
            let ka = keys[(trial * 23 + j) % n_keys].clone();
            a.put(ka, vec![0xA1u8; 32], stamp);
            let kb = keys[(trial * 23 + 8 + j) % n_keys].clone();
            b.put(kb, vec![0xB2u8; 32], stamp);
        }
        for j in 0..4usize {
            let kc = keys[(trial * 23 + 16 + j) % n_keys].clone();
            a.put(kc.clone(), vec![0xC1u8; 32], stamp);
            b.put(kc, vec![0xC2u8; 32], stamp + 1);
        }

        let t0 = Instant::now();
        let diff = diff_clones_iblt(&a, &b).expect("IBLT diff should succeed");
        diff_lat.push(t0.elapsed().as_nanos() as u64);

        if diff.only_in_a.len() == 8
            && diff.only_in_b.len() == 8
            && diff.conflicting_keys.len() == 4
            && diff.total_diff_count() == 20
        {
            exact_recoveries += 1;
        }
        symbols_sum += diff.symbols_used;
        sink = sink.wrapping_add(diff.symbols_used);
    }
    black_box(sink);

    let (df50, df99) = percentiles_us(diff_lat);
    println!("  fork() [O(1) Arc clone]:                p50={fk50:6.0}ns  p99={fk99:6.0}ns");
    println!("  ShadowClone::get() (10k base + delta):  p50={g50:6.0}ns  p99={g99:6.0}ns");
    println!("  ShadowClone::put() (delta + LtHash):    p50={p50:6.0}ns  p99={p99:6.0}ns");
    println!(
        "  merge_clone() (100 delta mutations):    p50={m50:6.1}us  p99={m99:6.1}us  (LtHash conservation: {lthash_ok}/{merge_trials})"
    );
    println!(
        "  diff_clones_iblt() (Δ=20 / 10k store):  p50={df50:6.1}us  p99={df99:6.1}us  (exact recovery: {exact_recoveries}/{diff_trials}, avg symbols={:.1})",
        (symbols_sum as f64) / (diff_trials as f64)
    );
}

// ---------------------------------------------------------------------------
// 5. Cellular Sheaf Cohomology Benchmark
// ---------------------------------------------------------------------------

fn bench_sheaf() {
    println!("\n=== V3.5: Cellular Sheaf Cohomology & Contradiction Detection (V = 200, E = 400, d = 16) ===");
    let num_nodes = 200usize;
    let target_edges = 400usize;
    let stalk_dim = 16usize;
    let injected_contradictions = 5usize;
    let mut rng = Rng::new(0x54EA_F000_0005);

    let base_stalk = rng.unit_vec(stalk_dim);
    let mut initial_stalks = Vec::with_capacity(num_nodes);
    for _ in 0..num_nodes {
        let mut s: Vec<f32> = base_stalk
            .iter()
            .map(|&x| x + 0.05 * rng.next_normal())
            .collect();
        normalize_in_place(&mut s);
        initial_stalks.push(s);
    }

    let mut sheaf = CellularSheaf::from_stalks(initial_stalks);

    // 199 spanning-tree agreement edges (guaranteeing connected graph).
    for v in 1..num_nodes {
        let parent = (rng.next_u64() as usize) % v;
        sheaf.add_agreement_edge(parent, v, 1.0);
    }

    // 196 consistent agreement chord edges + 5 contradiction chord edges (H^1 != 0).
    let mut existing = HashSet::new();
    for e in sheaf.edges() {
        existing.insert((e.u.min(e.v), e.u.max(e.v)));
    }

    let mut chords_added = 0usize;
    let total_chords = target_edges - (num_nodes - 1);
    while chords_added < total_chords {
        let u = (rng.next_u64() as usize) % num_nodes;
        let v = (rng.next_u64() as usize) % num_nodes;
        if u == v {
            continue;
        }
        let key = (u.min(v), u.max(v));
        if !existing.insert(key) {
            continue;
        }
        if chords_added < injected_contradictions {
            sheaf.add_contradiction_edge(u, v, 1.0);
        } else {
            sheaf.add_agreement_edge(u, v, 1.0);
        }
        chords_added += 1;
    }
    assert_eq!(sheaf.num_nodes(), num_nodes);
    assert_eq!(sheaf.num_edges(), target_edges);

    // 1. sheaf_energy() latency (µs)
    let energy_iters = 1_000usize;
    let mut energy_lat = Vec::with_capacity(energy_iters);
    let mut e_sink = 0.0f32;
    for _ in 0..energy_iters {
        let t0 = Instant::now();
        let e = sheaf.sheaf_energy();
        energy_lat.push(t0.elapsed().as_nanos() as u64);
        e_sink += e;
    }
    let init_energy = sheaf.sheaf_energy();
    let (en50, en99) = percentiles_us(energy_lat);

    // 2. 20-step diffuse() latency (µs)
    let diff_iters = 200usize;
    let mut diff_lat = Vec::with_capacity(diff_iters);
    let mut final_energy = 0.0f32;
    for _ in 0..diff_iters {
        let mut s_copy = sheaf.clone();
        let t0 = Instant::now();
        final_energy = s_copy.diffuse(20, 0.05);
        diff_lat.push(t0.elapsed().as_nanos() as u64);
        e_sink += final_energy;
    }
    let (df50, df99) = percentiles_us(diff_lat);

    // 3. detect_contradictions() latency (µs) + exact frustrated cycle detection
    let det_iters = 100usize;
    let mut det_lat = Vec::with_capacity(det_iters);
    let mut report = sheaf.detect_contradictions();
    for _ in 0..det_iters {
        let t0 = Instant::now();
        report = sheaf.detect_contradictions();
        det_lat.push(t0.elapsed().as_nanos() as u64);
        e_sink += report.total_energy;
    }
    black_box(e_sink);
    let (dt50, dt99) = percentiles_us(det_lat);

    println!(
        "  sheaf_energy() (V=200, E=400, d=16):    p50={en50:6.1}us  p99={en99:6.1}us  (E_0={init_energy:.2})"
    );
    println!(
        "  diffuse(20 steps, eta=0.05):            p50={df50:6.1}us  p99={df99:6.1}us  (E_20={final_energy:.2})"
    );
    println!(
        "  detect_contradictions():                p50={dt50:6.1}us  p99={dt99:6.1}us"
    );
    println!(
        "  H^1 obstruction detected: {} | frustrated fundamental cycles: {} (from {} injected contradiction edges) | top edge disagreement: {:.2}",
        report.has_h1_obstruction,
        report.frustrated_cycles.len(),
        injected_contradictions,
        report
            .top_conflicting_edges
            .first()
            .map_or(0.0, |e| e.disagreement)
    );
}

fn main() {
    println!("Kiban-Omega Phase V3 Frontier Math Benchmark (--release)");
    bench_hyperbolic();
    bench_deflation();
    bench_hopfield();
    bench_cow_branch();
    bench_sheaf();
}

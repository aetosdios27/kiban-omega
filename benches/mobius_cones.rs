//! Controlled 5-factor ablation benchmark for hyperbolic nearest-neighbor search in `kiban-omega`:
//! recall@10 against exact `f64` Polar Haversine ground truth, single-core latency, and bytes/vector.
//!
//! Controls each factor independently:
//! 1. Coordinate representation & intermediate precision (naive `f32` Lorentz vs pure `f32` Polar Haversine vs `f64`)
//! 2. Spatial & radial pruning without quantization (`HyperbolicConeIndex` using `f32` Haversine)
//! 3. Global 2-bit quantization (Lorentz vs Polar Haversine)
//! 4. Cone partitioning without local frames (oracle cone, unboosted 2-bit)
//! 5. Local-frame adaptive residual quantization & rerank sweep (`MobiusConeIndex`: 2-bit, 4-bit, QJL, local `f16`)
//!
//! ```sh
//! cargo bench --bench mobius_cones                          # all shapes, 8,000 x 128
//! cargo bench --bench mobius_cones -- far 128 8000 2 12 22  # shape, dim, count, radii
//! cargo bench --bench mobius_cones -- tree 128 8000         # Sala/Sarkar hierarchical tree
//! ```
//!
//! Shapes:
//! - `far`: clouds of 500 points around centers in random directions at the given radius.
//! - `sorted`: the same, one cloud after the other.
//! - `wide`: the same, always 16 clouds.
//! - `overlap`: groups of 8 overlapping clouds; queries halfway between pairs.
//! - `flat`: no clouds, random directions with radii in `[0, r]`.
//! - `tree`: combinatorial hierarchical tree (Sala et al. ICML 2018 / Sarkar construction).

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::simd::vector::dot_f32;
use kiban_omega::vector::{
    HyperbolicConeIndex, HyperbolicConfig, HyperbolicIndex, MobiusConeIndex, MobiusConfig,
    TurboQuantConfig, TurboQuantIndex, haversine_distance_f32, haversine_distance_f64,
    polar_boost_from_origin,
};

const K: usize = 10;
const QUERIES: usize = 200;
const CLOUD: f64 = 1.0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = (1.0 - self.next()).max(1e-15);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
    fn unit(&mut self, dim: usize) -> Vec<f64> {
        let v: Vec<f64> = (0..dim).map(|_| self.normal()).collect();
        let inv = 1.0 / v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
        v.iter().map(|x| x * inv).collect()
    }
}

struct Data {
    dim: usize,
    clouds: usize,
    /// Exact polar points `(r, u_hat)` in `f64` (cancellation-free up to r = 30+).
    polar: Vec<(f64, Vec<f64>)>,
    /// Narrowed polar `(r, u_hat)` in `f32`.
    polar_f32: Vec<(f32, Vec<f32>)>,
    /// Narrowed global Lorentz `(x0, xs)` in `f32` (for legacy baselines).
    lorentz_f32: Vec<(f32, Vec<f32>)>,
    of: Vec<usize>,
    q_polar: Vec<(f64, Vec<f64>)>,
    q_polar_f32: Vec<(f32, Vec<f32>)>,
    q_lorentz_f32: Vec<(f32, Vec<f32>)>,
    query_of: Vec<usize>,
    truth: Vec<Vec<u64>>,
}

type F32PairVec = Vec<(f32, Vec<f32>)>;

fn to_f32_forms(pts: &[(f64, Vec<f64>)]) -> (F32PairVec, F32PairVec) {
    let polar_f32 = pts
        .iter()
        .map(|(r, u)| (*r as f32, u.iter().map(|&v| v as f32).collect()))
        .collect();
    let lorentz_f32 = pts
        .iter()
        .map(|(r, u)| {
            let s = r.sinh();
            (r.cosh() as f32, u.iter().map(|&v| (v * s) as f32).collect())
        })
        .collect();
    (polar_f32, lorentz_f32)
}

fn top(distances: impl Iterator<Item = f64>) -> Vec<u64> {
    let mut best: Vec<(f64, u64)> = Vec::with_capacity(K + 1);
    for (i, d) in distances.enumerate() {
        if best.len() < K || d < best[K - 1].0 {
            best.insert(best.partition_point(|b| b.0 <= d), (d, i as u64));
            best.truncate(K);
        }
    }
    best.into_iter().map(|b| b.1).collect()
}

/// Intentionally naive `f32` Lorentz subtraction (`q0 * x0 - dot_f32`) kept only as a precision
/// control demonstrating `O(exp(2r))` cancellation vs pure `f32` Polar Haversine.
fn naive_lorentz_f32(points: &[(f32, Vec<f32>)], q0: f32, q: &[f32]) -> Vec<u64> {
    top(points.iter().map(|(x0, x)| f64::from(q0 * x0 - dot_f32(q, x))))
}

fn exact_haversine_f32(points: &[(f32, Vec<f32>)], rq: f32, uq: &[f32]) -> Vec<u64> {
    top(points.iter().map(|(rx, ux)| f64::from(haversine_distance_f32(rq, uq, *rx, ux, 1.0))))
}

fn exact_haversine_f64(points: &[(f64, Vec<f64>)], rq: f64, uq: &[f64]) -> Vec<u64> {
    top(points.iter().map(|(rx, ux)| haversine_distance_f64(rq, uq, *rx, ux, 1.0)))
}

fn make_tree(dim: usize, n: usize) -> Data {
    let mut rng = Rng(0x5A1A_2018_u64 ^ (n as u64) << 16 ^ dim as u64);
    let edge_len = 1.65;
    let top_branches = 16usize;
    let mut nodes: Vec<(f64, Vec<f64>, usize, usize)> = Vec::with_capacity(n);
    nodes.push((0.0, rng.unit(dim), 0, 0));
    let mut frontier = Vec::new();
    for b in 0..top_branches {
        let idx = nodes.len();
        nodes.push((edge_len, rng.unit(dim), b, 1));
        frontier.push(idx);
    }
    let mut head = 0;
    while nodes.len() < n && head < frontier.len() {
        let p = frontier[head];
        head += 1;
        let (pr, pu, top_id, depth) = (nodes[p].0, nodes[p].1.clone(), nodes[p].2, nodes[p].3);
        if depth >= 8 {
            continue;
        }
        let n_ch = 2 + (rng.next() * 4.0) as usize;
        for _ in 0..n_ch {
            if nodes.len() >= n {
                break;
            }
            let mut dir = rng.unit(dim);
            let d_c: f64 = dir.iter().zip(&pu).map(|(a, b)| a * b).sum();
            if d_c < 0.25 {
                for i in 0..dim {
                    dir[i] += (0.55 - d_c) * pu[i];
                }
                let inv = 1.0 / dir.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
                for x in &mut dir {
                    *x *= inv;
                }
            }
            let step = edge_len * (0.85 + 0.3 * rng.next());
            let (cr, cu) = polar_boost_from_origin(pr, &pu, step, &dir);
            let idx = nodes.len();
            nodes.push((cr, cu, top_id, depth + 1));
            frontier.push(idx);
        }
    }
    let polar: Vec<(f64, Vec<f64>)> = nodes.iter().map(|(r, u, _, _)| (*r, u.clone())).collect();
    let of: Vec<usize> = nodes.iter().map(|(_, _, g, _)| *g).collect();
    let (mut q_polar, mut query_of) = (Vec::with_capacity(QUERIES), Vec::with_capacity(QUERIES));
    for _ in 0..QUERIES {
        let pick = (rng.next() * nodes.len() as f64) as usize % nodes.len();
        let (br, ref bu, g, _) = nodes[pick];
        q_polar.push(polar_boost_from_origin(br, bu, 0.2 + 0.6 * rng.next(), &rng.unit(dim)));
        query_of.push(g);
    }
    let (polar_f32, lorentz_f32) = to_f32_forms(&polar);
    let (q_polar_f32, q_lorentz_f32) = to_f32_forms(&q_polar);
    let truth = q_polar.iter().map(|(rq, uq)| exact_haversine_f64(&polar, *rq, uq)).collect();
    Data { dim, clouds: top_branches, polar, polar_f32, lorentz_f32, of, q_polar, q_polar_f32, q_lorentz_f32, query_of, truth }
}

fn make(shape: &str, dim: usize, n: usize, radius: f64) -> Data {
    if shape == "tree" {
        return make_tree(dim, n);
    }
    let mut rng = Rng(0x5EED_0001_u64 ^ (n as u64) << 20 ^ dim as u64);
    let clouds = match shape {
        "wide" => 16,
        "flat" => 1,
        _ => (n / 500).max(1),
    };
    let mut centers: Vec<(f64, Vec<f64>)> = Vec::new();
    while centers.len() < clouds {
        let c_dir = rng.unit(dim);
        for _ in 0..if shape == "overlap" { 8 } else { 1 } {
            if shape == "overlap" {
                centers.push(polar_boost_from_origin(radius, &c_dir, CLOUD, &rng.unit(dim)));
            } else {
                centers.push((radius, c_dir.clone()));
            }
        }
    }
    centers.truncate(clouds);
    let point = |rng: &mut Rng, center: &(f64, Vec<f64>)| -> (f64, Vec<f64>) {
        if shape == "flat" {
            return (radius * rng.next(), rng.unit(dim));
        }
        let r_loc = (CLOUD * (1.0 + 0.1 * rng.normal())).max(0.05);
        polar_boost_from_origin(center.0, &center.1, r_loc, &rng.unit(dim))
    };
    let (mut polar, mut of) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let c = if shape == "sorted" { i * clouds / n } else { (rng.next() * clouds as f64) as usize % clouds };
        polar.push(point(&mut rng, &centers[c]));
        of.push(c);
    }
    let (mut q_polar, mut query_of) = (Vec::with_capacity(QUERIES), Vec::with_capacity(QUERIES));
    for _ in 0..QUERIES {
        let c = (rng.next() * clouds as f64) as usize % clouds;
        let q = if shape == "overlap" {
            let other_idx = if c % 8 == 7 || c + 1 == clouds { c - 1 } else { c + 1 };
            let mut mid_u: Vec<f64> = centers[c].1.iter().zip(&centers[other_idx].1).map(|(a, b)| a + b).collect();
            let inv = 1.0 / mid_u.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
            for x in &mut mid_u {
                *x *= inv;
            }
            let mid_r = 0.5 * (centers[c].0 + centers[other_idx].0);
            polar_boost_from_origin(mid_r, &mid_u, 0.5 * CLOUD, &rng.unit(dim))
        } else {
            point(&mut rng, &centers[c])
        };
        q_polar.push(q);
        query_of.push(c);
    }
    let (polar_f32, lorentz_f32) = to_f32_forms(&polar);
    let (q_polar_f32, q_lorentz_f32) = to_f32_forms(&q_polar);
    let truth = q_polar.iter().map(|(rq, uq)| exact_haversine_f64(&polar, *rq, uq)).collect();
    Data { dim, clouds, polar, polar_f32, lorentz_f32, of, q_polar, q_polar_f32, q_lorentz_f32, query_of, truth }
}

fn measure(name: &str, data: &Data, bytes: f64, against: f64, mut search: impl FnMut(usize) -> Vec<u64>) -> f64 {
    let mut found = 0;
    let mut times = Vec::new();
    let all = Instant::now();
    for round in 0..4 {
        if round > 0 && all.elapsed().as_secs_f64() > 1.0 {
            break;
        }
        for (q, truth) in data.truth.iter().enumerate() {
            let start = Instant::now();
            let ids = black_box(search(q));
            let time = start.elapsed().as_secs_f64() * 1e6;
            if round == 0 {
                found += ids.iter().filter(|id| truth.contains(id)).count();
            }
            times.push(time);
        }
    }
    times.sort_by(f64::total_cmp);
    let (p50, p99) = (times[times.len() / 2], times[times.len() * 99 / 100]);
    let recall = 100.0 * found as f64 / (QUERIES * K) as f64;
    let speedup = if against > 0.0 { format!("{:.1}x", against / p50) } else { "1.0x".into() };
    println!("| {name} | {recall:.1}% | {p50:.1} | {p99:.1} | {speedup} | {bytes:.0} |");
    p50
}

fn run(shape: &str, dim: usize, n: usize, radius: f64) {
    let data = make(shape, dim, n, radius);
    let r_min = data.polar.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let r_max = data.polar.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    println!("\n### {shape}, r in [{r_min:.2}, {r_max:.2}], {n} x {dim}, {} groups\n", data.clouds);
    println!("| index (controlled factor) | recall@10 | p50 us | p99 us | vs f32 Haversine | bytes/vector |");
    println!("|---|---:|---:|---:|---:|---:|");
    let ids = |hits: Vec<kiban_omega::vector::HyperbolicHit>| hits.iter().map(|h| h.id).collect();
    let exact_f32_bytes = (dim * 4 + 4) as f64;

    // 1. Precision & Representation Controls (brute force, zero quantization, zero pruning)
    let base = measure("[Exact] Haversine f32 brute force", &data, exact_f32_bytes, 0.0, |i| {
        exact_haversine_f32(&data.polar_f32, data.q_polar_f32[i].0, &data.q_polar_f32[i].1)
    });
    measure("[Exact] Haversine f64 brute force", &data, (dim * 8 + 8) as f64, base, |i| {
        exact_haversine_f64(&data.polar, data.q_polar[i].0, &data.q_polar[i].1)
    });
    measure("[Control] naive Lorentz f32 (q0*x0 - dot_f32)", &data, exact_f32_bytes, base, |i| {
        naive_lorentz_f32(&data.lorentz_f32, data.q_lorentz_f32[i].0, &data.q_lorentz_f32[i].1)
    });

    // 2. Spatial & Radial Pruning Control (exact f32 Haversine, zero quantization)
    if shape != "flat" {
        let mut cone_idx = HyperbolicConeIndex::new(dim, 1.0, data.clouds);
        for (id, (x0, xs)) in data.lorentz_f32.iter().enumerate() {
            cone_idx.insert_lorentz(id as u64, *x0, xs);
        }
        cone_idx.build();
        measure("[Prune] HyperbolicConeIndex (f32 Haversine + radial)", &data, exact_f32_bytes + 24.0, base, |i| {
            ids(cone_idx.search_lorentz(data.q_lorentz_f32[i].0, &data.q_lorentz_f32[i].1, K).0)
        });
    }

    // 3. Global Quantization Controls (Lorentz vs Polar Haversine, zero pruning)
    let codes = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true)).quantized_bytes_per_vector();
    let mut hyp_global = HyperbolicIndex::new(HyperbolicConfig::new(dim).with_store_exact(false));
    for (id, (x0, xs)) in data.lorentz_f32.iter().enumerate() {
        hyp_global.insert_lorentz(id as u64, *x0, xs);
    }
    measure("[Quant] Global Lorentz 2-bit + QJL (rerank=0)", &data, codes + 16.0, base, |i| {
        ids(hyp_global.search_lorentz(data.q_lorentz_f32[i].0, &data.q_lorentz_f32[i].1, K, 0))
    });
    drop(hyp_global);

    let mut tq_u = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true));
    for (id, (_, u)) in data.polar_f32.iter().enumerate() {
        tq_u.upsert(id as u64, u);
    }
    measure("[Quant] Global Polar Haversine 2-bit (rerank=0)", &data, codes + 16.0, base, |i| {
        let (rq, ref uq) = data.q_polar_f32[i];
        let sq = rq.sinh();
        let pq = tq_u.prepare_query(uq);
        let dots = tq_u.score_all_stage1_prepared(&pq);
        top(dots.iter().enumerate().map(|(j, &d)| {
            let rx = data.polar_f32[j].0;
            let dr = (0.5 * (rq - rx)).sinh();
            f64::from(dr * dr + 0.5 * sq * rx.sinh() * (1.0 - d).max(0.0))
        }))
    });
    drop(tq_u);

    // 4. Oracle Cone Partitioning without Local Frames (isolates local-frame need for 2-bit)
    if shape != "flat" {
        let mut indexes: Vec<_> = (0..data.clouds)
            .map(|_| HyperbolicIndex::new(HyperbolicConfig::new(dim).with_store_exact(false)))
            .collect();
        for (id, ((x0, xs), &c)) in data.lorentz_f32.iter().zip(&data.of).enumerate() {
            indexes[c].insert_lorentz(id as u64, *x0, xs);
        }
        measure("[Quant] Oracle cone, unboosted 2-bit + QJL (rerank=0)", &data, codes + 16.0, base, |i| {
            ids(indexes[data.query_of[i]].search_lorentz(data.q_lorentz_f32[i].0, &data.q_lorentz_f32[i].1, K, 0))
        });
    }

    // 5. Adaptive Local Residual Cones (MobiusConeIndex: Polar Haversine + FastScan + rerank sweep)
    let build_mobius = |bits: u8, exact: bool| {
        let mut index = MobiusConeIndex::new(MobiusConfig::new(dim).with_stage1_bits(bits).with_store_exact(exact));
        for (id, (r, u)) in data.polar.iter().enumerate() {
            index.insert_polar(id as u64, *r, u);
        }
        let start = Instant::now();
        index.build();
        let built = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for (id, (r, u)) in data.polar.iter().enumerate().take(1_000) {
            index.insert_polar(id as u64, *r, u);
        }
        (index, built, start.elapsed().as_secs_f64() * 1e3)
    };
    for (name, bits, exact, rerank) in [
        ("**Haversine Cones, 2-bit (no rerank)**", 2, false, vec![0]),
        ("**Haversine Cones, 2-bit + QJL**", 2, false, vec![64]),
        ("**Haversine Cones, 4-bit (no rerank)**", 4, false, vec![0]),
        ("**Haversine Cones, 2-bit + local f16**", 2, true, vec![16, 32, 64, 128]),
    ] {
        let (index, built, insert) = build_mobius(bits, exact);
        let bytes = index.memory_bytes() as f64 / n as f64;
        for &rerank in &rerank {
            measure(&format!("{name}, rerank={rerank}"), &data, bytes, base, |i| {
                ids(index.search_polar(data.q_polar[i].0, &data.q_polar[i].1, K, rerank))
            });
        }
        if exact {
            let (mut checked, mut scanned) = (0, 0);
            for (rq, uq) in data.q_polar.iter().take(QUERIES) {
                let (_, stats) = index.search_polar_with_stats(*rq, uq, K, 64, 0);
                checked += stats.cones_checked;
                scanned += stats.vectors_scanned;
            }
            println!(
                "\n{} cones, built in {built:.2} s. A query looks into {:.1} of them and at {:.1}% of the points. \
                 To replace a point takes {insert:.1} us.",
                index.num_cones(),
                checked as f64 / QUERIES as f64,
                100.0 * scanned as f64 / (QUERIES * n) as f64,
            );
        }
    }
    assert_eq!(data.dim, dim);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let number = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    let shapes = match args.first().map(String::as_str) {
        None | Some("all") => vec!["far", "sorted", "wide", "overlap", "flat", "tree"],
        Some(shape) => vec![shape],
    };
    let (dim, n) = (number(1, 128), number(2, 8_000));
    for shape in shapes {
        let radii: Vec<f64> = match args.get(3..) {
            Some(radii) if !radii.is_empty() => radii.iter().map(|r| r.parse().expect("a radius")).collect(),
            _ if shape == "tree" => vec![0.0],
            _ if shape == "flat" => vec![1.0, 2.0, 12.0],
            _ => vec![2.0, 6.0, 12.0, 22.0],
        };
        for radius in radii {
            run(shape, dim, n, radius);
        }
    }
}

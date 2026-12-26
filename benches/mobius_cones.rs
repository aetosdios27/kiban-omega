//! `MobiusConeIndex` against everything else here that can search hyperbolic space: recall@10
//! against an `f64` ground truth, time per query on one core, and bytes per vector.
//!
//! ```sh
//! cargo bench --bench mobius_cones                       # all shapes, 8,000 x 128
//! cargo bench --bench mobius_cones -- far 768 100000 2 12 # shape, dimension, count, radii
//! ```
//!
//! Shapes, in random order unless it says otherwise. The queries are new points of the same kind.
//! - `far`: clouds of 500 points around centers in random directions at the given radius. The data
//!   that cones are made for.
//! - `sorted`: the same, one cloud after the other.
//! - `wide`: the same, but always 16 clouds, so they grow with the count.
//! - `overlap`: groups of 8 clouds whose centers are as close together as a cloud is wide. The
//!   queries are halfway between two of them.
//! - `flat`: no clouds at all, random directions with radii from 0 to the given one.

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::simd::vector::dot_f32;
use kiban_omega::vector::{
    HyperbolicConeIndex, HyperbolicConfig, HyperbolicIndex, MobiusConeIndex, MobiusConfig,
    lorentz_boost_from_origin, lorentz_boost_to_origin,
};

const K: usize = 10;
const QUERIES: usize = 200;
/// How far the points of a cloud are from its center: 1, give or take.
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
        (-2.0 * (1.0 - self.next()).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
    /// A point in a random direction at this radius.
    fn at(&mut self, dim: usize, radius: f64) -> Vec<f64> {
        let v: Vec<f64> = (0..dim).map(|_| self.normal()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm * radius.sinh()).collect()
    }
}

struct Data {
    dim: usize,
    clouds: usize,
    /// As a caller would have them.
    points: Vec<(f32, Vec<f32>)>,
    /// The cloud of each.
    of: Vec<usize>,
    queries: Vec<(f32, Vec<f32>)>,
    query_of: Vec<usize>,
    truth: Vec<Vec<u64>>,
}

fn f32s(x: &[f64]) -> (f32, Vec<f32>) {
    let x0 = (1.0 + x.iter().map(|x| x * x).sum::<f64>()).sqrt();
    (x0 as f32, x.iter().map(|&x| x as f32).collect())
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let mut sums = [0.0f64; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += f64::from(a[i]) * f64::from(b[i]);
        }
    }
    sums.iter().sum()
}

/// The spatial `f32` coordinates are the points, and all of the rest is in `f64`.
fn exact_f64(points: &[(f32, Vec<f32>)], times: &[f64], q: &[f32]) -> Vec<u64> {
    let q0 = (1.0 + dot_f64(q, q)).sqrt();
    top(points.iter().zip(times).map(|((_, x), x0)| q0 * x0 - dot_f64(q, x)))
}

fn exact_f32(points: &[(f32, Vec<f32>)], q0: f32, q: &[f32]) -> Vec<u64> {
    top(points.iter().map(|(x0, x)| f64::from(q0 * x0 - dot_f32(q, x))))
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

fn make(shape: &str, dim: usize, n: usize, radius: f64) -> Data {
    let mut rng = Rng(0x5EED_0001_u64 ^ (n as u64) << 20 ^ dim as u64);
    let clouds = match shape {
        "wide" => 16,
        "flat" => 1,
        _ => n / 500,
    };
    let mut centers: Vec<Vec<f64>> = Vec::new();
    while centers.len() < clouds {
        let center = rng.at(dim, radius);
        for _ in 0..if shape == "overlap" { 8 } else { 1 } {
            let near = rng.at(dim, if shape == "overlap" { CLOUD } else { 0.0 });
            centers.push(lorentz_boost_from_origin(&center, &near, 1.0).1);
        }
    }
    centers.truncate(clouds);
    let point = |rng: &mut Rng, center: &[f64]| {
        if shape == "flat" {
            let r = radius * rng.next();
            return rng.at(dim, r);
        }
        let r = CLOUD * (1.0 + 0.1 * rng.normal());
        lorentz_boost_from_origin(center, &rng.at(dim, r), 1.0).1
    };
    let (mut points, mut of) = (Vec::new(), Vec::new());
    for i in 0..n {
        let c = if shape == "sorted" { i * clouds / n } else { (rng.next() * clouds as f64) as usize };
        points.push(f32s(&point(&mut rng, &centers[c])));
        of.push(c);
    }
    let (mut queries, mut query_of) = (Vec::new(), Vec::new());
    for _ in 0..QUERIES {
        let c = (rng.next() * clouds as f64) as usize;
        let mut q = point(&mut rng, &centers[c]);
        if shape == "overlap" {
            // Halfway to the next cloud of the group.
            let other = &centers[if c % 8 == 7 || c + 1 == clouds { c - 1 } else { c + 1 }];
            let (_, there) = lorentz_boost_to_origin(&centers[c], other, 1.0);
            let half: Vec<f64> = {
                // The midpoint of the origin and `there`: their sum, back on the hyperboloid.
                let x0 = 1.0 + (1.0 + there.iter().map(|x| x * x).sum::<f64>()).sqrt();
                let norm = (x0 * x0 - there.iter().map(|x| x * x).sum::<f64>()).sqrt();
                there.iter().map(|x| x / norm).collect()
            };
            let local = lorentz_boost_from_origin(&half, &rng.at(dim, 0.5 * CLOUD), 1.0).1;
            q = lorentz_boost_from_origin(&centers[c], &local, 1.0).1;
        }
        queries.push(f32s(&q));
        query_of.push(c);
    }
    let times: Vec<f64> = points.iter().map(|(_, x)| (1.0 + dot_f64(x, x)).sqrt()).collect();
    let truth = queries.iter().map(|(_, q)| exact_f64(&points, &times, q)).collect();
    Data { dim, clouds, points, of, queries, query_of, truth }
}

/// Prints a line and returns the median time.
fn measure(name: &str, data: &Data, bytes: f64, against: f64, mut search: impl FnMut(usize) -> Vec<u64>) -> f64 {
    let mut found = 0;
    let mut times = Vec::new();
    let all = Instant::now();
    for round in 0..4 {
        // The slow ones differ less from one time to the next.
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
    let speedup = if against > 0.0 { format!("{:.1}x", against / p50) } else { "1x".into() };
    println!("| {name} | {recall:.1}% | {p50:.1} | {p99:.1} | {speedup} | {bytes:.0} |");
    p50
}

fn run(shape: &str, dim: usize, n: usize, radius: f64) {
    let data = make(shape, dim, n, radius);
    println!("\n### {shape}, r = {radius}, {n} x {dim}, {} clouds\n", data.clouds);
    println!("| index | recall@10 | p50 us | p99 us | against global 2-bit | bytes/vector |");
    println!("|---|---:|---:|---:|---:|---:|");
    let ids = |hits: Vec<kiban_omega::vector::HyperbolicHit>| hits.iter().map(|h| h.id).collect();
    let q = |i: usize| (data.queries[i].0, data.queries[i].1.as_slice());

    let global = |exact: bool| {
        let mut index = HyperbolicIndex::new(HyperbolicConfig::new(dim).with_store_exact(exact));
        for (id, (x0, x)) in data.points.iter().enumerate() {
            index.insert_lorentz(id as u64, *x0, x);
        }
        index
    };
    // Codes, signs and scales as in `quantized_bytes_per_vector`, time, radius and id.
    let codes = kiban_omega::vector::TurboQuantIndex::new(kiban_omega::vector::TurboQuantConfig::new(dim, 2, true))
        .quantized_bytes_per_vector();
    let index = global(false);
    let base = measure("global 2-bit + QJL", &data, codes + 16.0, 0.0, |i| {
        ids(index.search_lorentz(q(i).0, q(i).1, K, 0))
    });
    drop(index);
    let index = global(true);
    let exact = (dim * 4) as f64;
    measure("global 2-bit, 64 reranked in f32", &data, codes + 16.0 + exact, base, |i| {
        ids(index.search_lorentz(q(i).0, q(i).1, K, 64))
    });
    drop(index);
    measure("brute force f32", &data, exact + 4.0, base, |i| exact_f32(&data.points, q(i).0, q(i).1));
    let times: Vec<f64> = data.points.iter().map(|(_, x)| (1.0 + dot_f64(x, x)).sqrt()).collect();
    measure("brute force f64", &data, exact + 8.0, base, |i| exact_f64(&data.points, &times, q(i).1));
    if shape != "flat" {
        let mut index = HyperbolicConeIndex::new(dim, 1.0, data.clouds);
        for (id, (x0, x)) in data.points.iter().enumerate() {
            index.insert_lorentz(id as u64, *x0, x);
        }
        index.build();
        measure("HyperbolicConeIndex, f32", &data, exact + 24.0, base, |i| {
            ids(index.search_lorentz(q(i).0, q(i).1, K).0)
        });
    }
    if shape != "flat" {
        // The same cones, given for free, but no boosts: what the frames are worth on their own.
        let mut indexes: Vec<_> = (0..data.clouds)
            .map(|_| HyperbolicIndex::new(HyperbolicConfig::new(dim).with_store_exact(false)))
            .collect();
        for (id, ((x0, x), &c)) in data.points.iter().zip(&data.of).enumerate() {
            indexes[c].insert_lorentz(id as u64, *x0, x);
        }
        measure("only the query's cloud, not boosted, 2-bit + QJL", &data, codes + 16.0, base, |i| {
            ids(indexes[data.query_of[i]].search_lorentz(q(i).0, q(i).1, K, 0))
        });
    }

    let mobius = |bits: u8, exact: bool| {
        let mut index = MobiusConeIndex::new(MobiusConfig::new(dim).with_stage1_bits(bits).with_store_exact(exact));
        for (id, (x0, x)) in data.points.iter().enumerate() {
            index.insert_lorentz(id as u64, *x0, x);
        }
        let start = Instant::now();
        index.build();
        let built = start.elapsed().as_secs_f64();
        // Again, now that there are cones to go to.
        let start = Instant::now();
        for (id, (x0, x)) in data.points.iter().enumerate().take(1_000) {
            index.insert_lorentz(id as u64, *x0, x);
        }
        (index, built, start.elapsed().as_secs_f64() * 1e3)
    };
    for (name, bits, exact, rerank) in [
        ("**Möbius cones, 2-bit + 1**", 2, false, vec![64]),
        ("**Möbius cones, 4-bit + 1**", 4, false, vec![64]),
        ("**Möbius cones, 2-bit + local f16**", 2, true, vec![32, 64, 128]),
    ] {
        let (index, built, insert) = mobius(bits, exact);
        let bytes = index.memory_bytes() as f64 / n as f64;
        for &rerank in &rerank {
            measure(&format!("{name}, {rerank} reranked"), &data, bytes, base, |i| {
                ids(index.search_lorentz(q(i).0, q(i).1, K, rerank))
            });
        }
        if exact {
            let (mut checked, mut scanned) = (0, 0);
            for i in 0..QUERIES {
                let (_, stats) = index.search_with_stats(q(i).1, K, 64, 0);
                checked += stats.cones_checked;
                scanned += stats.vectors_scanned;
            }
            println!(
                "\n{} cones, built in {built:.1} s. A query looks into {:.1} of them and at {:.1}% of the points. \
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
        None | Some("all") => vec!["far", "sorted", "wide", "overlap", "flat"],
        Some(shape) => vec![shape],
    };
    let (dim, n) = (number(1, 128), number(2, 8_000));
    for shape in shapes {
        let radii: Vec<f64> = match args.get(3..) {
            Some(radii) if !radii.is_empty() => radii.iter().map(|r| r.parse().expect("a radius")).collect(),
            _ if shape == "flat" => vec![1.0, 2.0, 12.0],
            _ => vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        };
        for radius in radii {
            run(shape, dim, n, radius);
        }
    }
}

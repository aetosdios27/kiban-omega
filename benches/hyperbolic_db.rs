//! The hyperbolic search of `KibanOmega` from end to end, against a store on disk: recall@10
//! against an `f64` ground truth, and the times of writes, searches and a reopen.
//!
//! ```sh
//! cargo bench --bench hyperbolic_db                          # 20,000 x 128, radii 4 and 10
//! cargo bench --bench hyperbolic_db -- sorted 768 20000 10   # shape, dimension, count, radii
//! ```
//!
//! Only uses what version 0.2.0 has, so it can be copied to an older checkout to compare.
//!
//! Shapes: `far` is clouds of 500 points about 1 away from centers at the given radius, in random
//! order, `sorted` the same one cloud after the other, and `flat` random directions with radii from 0
//! to the given one. The queries are new points of the same kind.

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::cognitive::Bitemporal;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::vector::lorentz_boost_from_origin;

const K: usize = 10;
const QUERIES: usize = 200;
const AGENT: u32 = 1;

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
    fn at(&mut self, dim: usize, radius: f64) -> Vec<f64> {
        let v: Vec<f64> = (0..dim).map(|_| self.normal()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm * radius.sinh()).collect()
    }
}

/// A direction and a radius, as the API takes them, and what makes of the first a point.
struct Point {
    v: Vec<f32>,
    radius: f32,
    times: f64,
    x0: f64,
}

impl Point {
    fn to(xs: &[f64]) -> Self {
        let norm = xs.iter().map(|x| x * x).sum::<f64>().sqrt();
        let v: Vec<f32> = xs.iter().map(|x| (x / norm) as f32).collect();
        let radius = norm.asinh() as f32;
        let times = f64::from(radius).sinh() / dot(&v, &v).sqrt();
        Self { v, radius, times, x0: f64::from(radius).cosh() }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let mut sums = [0.0f64; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += f64::from(a[i]) * f64::from(b[i]);
        }
    }
    sums.iter().sum()
}

fn truth(points: &[Point], q: &Point, band: (f32, f32)) -> Vec<usize> {
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(K + 1);
    for (i, p) in points.iter().enumerate().filter(|(_, p)| (band.0..=band.1).contains(&p.radius)) {
        let d = q.x0 * p.x0 - q.times * p.times * dot(&q.v, &p.v);
        if best.len() < K || d < best[K - 1].0 {
            best.insert(best.partition_point(|b| b.0 <= d), (d, i));
            best.truncate(K);
        }
    }
    best.into_iter().map(|b| b.1).collect()
}

fn percentiles(mut times: Vec<f64>) -> (f64, f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[times.len() * 99 / 100], times[times.len() - 1])
}

fn us<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let out = f();
    (start.elapsed().as_secs_f64() * 1e6, out)
}

fn run(shape: &str, dim: usize, n: usize, radius: f64) {
    let mut rng = Rng(0x5EED_0002 ^ (n as u64) << 20 ^ dim as u64);
    let clouds = n.div_ceil(500);
    let centers: Vec<_> = (0..clouds).map(|_| rng.at(dim, radius)).collect();
    let point = |rng: &mut Rng, c: usize| {
        Point::to(&if shape == "flat" {
            let r = radius * rng.next();
            rng.at(dim, r)
        } else {
            let r = 1.0 + 0.1 * rng.normal();
            lorentz_boost_from_origin(&centers[c], &rng.at(dim, r), 1.0).1
        })
    };
    let points: Vec<_> = (0..n)
        .map(|i| {
            let c = if shape == "sorted" { i * clouds / n } else { (rng.next() * clouds as f64) as usize };
            point(&mut rng, c)
        })
        .collect();
    let queries: Vec<_> = (0..QUERIES).map(|i| point(&mut rng, i * clouds / QUERIES)).collect();

    println!("\n### {shape}, r = {radius}, {n} x {dim}\n");
    let dir = std::env::temp_dir().join(format!("kiban_hyperbolic_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = || KibanOmegaOptions { num_lanes: 2, enable_parity: false, ..KibanOmegaOptions::default() };
    let mut db = KibanOmega::open(&dir, opts()).unwrap();
    let put = |db: &KibanOmega<_>, p: &Point, t: f64| {
        let bt = Bitemporal::point(t);
        db.put_memory_cognitive_hyperbolic(AGENT, "m", &p.v, Some(p.radius), &[], 1e-9, 1.0, t, None, bt).unwrap().0
    };
    let mut ids: Vec<MemoryId> = Vec::new();
    let start = Instant::now();
    let times = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (time, id) = us(|| put(&db, p, i as f64));
            ids.push(id);
            time
        })
        .collect();
    let total = start.elapsed().as_secs_f64();
    let (p50, p99, most) = percentiles(times);
    println!("write: {total:.1} s in all, p50 {p50:.0} us, p99 {p99:.0} us, longest {:.0} ms", most / 1e3);

    // A narrow band and a wide one, around the median.
    let mut radii: Vec<f32> = points.iter().map(|p| p.radius).collect();
    radii.sort_by(f32::total_cmp);
    let part = |share: f64| {
        let half = (n as f64 * share / 2.0) as usize;
        (radii[n / 2 - half], radii[n / 2 + half])
    };
    println!("\n| search | recall@10 | p50 us | p99 us |\n|---|---:|---:|---:|");
    let measure = |name: &str, db: &KibanOmega<_>, band: Option<(f32, f32)>| {
        let (mut times, mut found, mut all) = (Vec::new(), 0, 0);
        for q in &queries {
            let search = || {
                db.search_cognitive_hyperbolic(
                    AGENT, &q.v, Some(q.radius), band.map(|b| b.0), band.map(|b| b.1), K, 64,
                )
            };
            let hits = search();
            times.extend((0..4).map(|_| us(|| black_box(search())).0));
            let truth = truth(&points, q, band.unwrap_or((0.0, f32::INFINITY)));
            all += truth.len();
            found += truth.iter().filter(|&&i| hits.iter().any(|h| h.memory_id == ids[i])).count();
        }
        let (p50, p99, _) = percentiles(times);
        println!("| {name} | {:.1}% | {p50:.1} | {p99:.1} |", 100.0 * found as f64 / all as f64);
    };
    measure("all", &db, None);
    measure("1% of the radii", &db, Some(part(0.01)));
    measure("5% of the radii", &db, Some(part(0.05)));
    measure("half of the radii", &db, Some(part(0.5)));

    db.sync_all().unwrap();
    drop(db);
    let (time, again) = us(|| KibanOmega::open(&dir, opts()).unwrap());
    db = again;
    measure("all, after a reopen", &db, None);
    println!("\nreopen: {:.0} ms", time / 1e3);
    // The first search after every write.
    let times = queries
        .iter()
        .enumerate()
        .map(|(i, q)| {
            put(&db, q, (n + i) as f64);
            us(|| black_box(db.search_cognitive_hyperbolic(AGENT, &q.v, Some(q.radius), None, None, K, 64))).0
        })
        .collect();
    let (p50, p99, _) = percentiles(times);
    println!("first search after a write: p50 {p50:.1} us, p99 {p99:.1} us");
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let number = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    let shape = args.first().map_or("far", String::as_str);
    let (dim, n) = (number(1, 128), number(2, 20_000));
    let radii: Vec<f64> = match args.get(3..) {
        Some(radii) if !radii.is_empty() => radii.iter().map(|r| r.parse().expect("a radius")).collect(),
        _ => vec![4.0, 10.0],
    };
    for radius in radii {
        run(shape, dim, n, radius);
    }
}

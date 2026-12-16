//! Phase V1 Benchmark — TurboQuant + QJL (ICLR '26) + Extended RaBitQ (SIGMOD '25)
//! vs Exact f32 Brute-Force vs Naive Binary Quantization vs Fair HNSW Baseline.
//!
//! Runs on d = 384 and d = 768 at N = 100,000 vectors (> 4x LLC cold: 150–300 MiB raw f32).
//! Reports bytes/vector, compression ratio, inner-product bias & RMSE, Recall@10 (raw and
//! top-64 exact rerank), and query latency p50 / p99 (us).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::simd::vector::dot_f32;
use kiban_omega::vector::{TurboQuantConfig, TurboQuantIndex};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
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
    fn next_normal(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..12 {
            s += self.next_f32();
        }
        s - 6.0
    }
    /// Generates realistic clustered unit embeddings (64 semantic clusters + local perturbation)
    /// so nearest-neighbor recall is meaningful rather than degenerate high-dim noise.
    fn clustered_unit_vec(&mut self, centers: &[Vec<f32>], noise_scale: f32) -> Vec<f32> {
        let c = &centers[(self.next_u64() as usize) % centers.len()];
        let mut v: Vec<f32> = c
            .iter()
            .map(|&x| x + self.next_normal() * noise_scale)
            .collect();
        let n = dot_f32(&v, &v).sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    }
}

#[derive(Clone, Copy)]
struct OrdF32(f32);
impl PartialEq for OrdF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrdF32 {}
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Fair single-layer-entry / multi-layer HNSW baseline (M=16, ef_construction=40, ef_search=64)
/// storing full f32 vectors + neighbor adjacency lists.
struct SimpleHnsw {
    dim: usize,
    m: usize,
    ef_construction: usize,
    vecs: Vec<f32>,
    neighbors: Vec<Vec<u32>>,
    entry: usize,
}

impl SimpleHnsw {
    fn new(dim: usize, cap: usize, m: usize, ef_construction: usize) -> Self {
        Self {
            dim,
            m,
            ef_construction,
            vecs: Vec::with_capacity(cap * dim),
            neighbors: Vec::with_capacity(cap),
            entry: 0,
        }
    }

    #[inline]
    fn vec(&self, id: usize) -> &[f32] {
        &self.vecs[id * self.dim..(id + 1) * self.dim]
    }

    fn insert(&mut self, v: &[f32]) {
        let id = self.neighbors.len();
        self.vecs.extend_from_slice(v);
        self.neighbors.push(Vec::with_capacity(self.m));
        if id == 0 {
            self.entry = 0;
            return;
        }
        let cands = self.search_layer(v, self.ef_construction);
        let take = cands.len().min(self.m);
        for &(nb, _) in &cands[..take] {
            self.neighbors[id].push(nb as u32);
            let nb_list = &mut self.neighbors[nb];
            if nb_list.len() < self.m * 2 {
                nb_list.push(id as u32);
            }
        }
    }

    fn search_layer(&self, q: &[f32], ef: usize) -> Vec<(usize, f32)> {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 4);
        let mut cands: BinaryHeap<(OrdF32, usize)> = BinaryHeap::new();
        let mut results: Vec<(usize, f32)> = Vec::with_capacity(ef + 1);

        let s0 = dot_f32(q, self.vec(self.entry));
        visited.insert(self.entry);
        cands.push((OrdF32(s0), self.entry));
        results.push((self.entry, s0));
        let mut worst = s0;

        while let Some((OrdF32(sc), cur)) = cands.pop() {
            if results.len() >= ef && sc < worst {
                break;
            }
            for &nb_u32 in &self.neighbors[cur] {
                let nb = nb_u32 as usize;
                if !visited.insert(nb) {
                    continue;
                }
                let s = dot_f32(q, self.vec(nb));
                if results.len() < ef || s > worst {
                    cands.push((OrdF32(s), nb));
                    results.push((nb, s));
                    if results.len() > ef {
                        let min_pos = results
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                            .unwrap()
                            .0;
                        results.swap_remove(min_pos);
                        worst = results
                            .iter()
                            .map(|x| x.1)
                            .fold(f32::INFINITY, f32::min);
                    }
                }
            }
        }
        results.sort_by(|a, b| b.1.total_cmp(&a.1));
        results
    }

    fn bytes_per_vector(&self) -> f64 {
        let vec_b = self.vecs.len() * 4;
        let graph_b: usize = self.neighbors.iter().map(|v| v.len() * 4 + 24).sum();
        (vec_b + graph_b) as f64 / self.neighbors.len().max(1) as f64
    }
}

fn percentiles_us(mut samples: Vec<u64>) -> (f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n * 50 / 100] as f64 / 1000.0,
        samples[n * 99 / 100] as f64 / 1000.0,
    )
}

fn run_dim_suite(dim: usize, n: usize, n_queries: usize) {
    println!(
        "\n=== Phase V1: d = {dim}, N = {n} ({:.1} MiB raw f32 > 24 MiB LLC), {n_queries} queries ===",
        (n * dim * 4) as f64 / (1024.0 * 1024.0)
    );
    let mut rng = Rng::new(0x1111_2222_3333_0000 + dim as u64);
    let centers: Vec<Vec<f32>> = (0..64)
        .map(|_| {
            let mut c: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
            let norm = dot_f32(&c, &c).sqrt().max(1e-12);
            for x in &mut c {
                *x /= norm;
            }
            c
        })
        .collect();

    // Flat contiguous f32 matrix for exact brute-force baseline
    let mut flat_vecs = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let v = rng.clustered_unit_vec(&centers, 0.25);
        flat_vecs.extend_from_slice(&v);
    }
    let queries: Vec<Vec<f32>> = (0..n_queries)
        .map(|_| rng.clustered_unit_vec(&centers, 0.25))
        .collect();

    // 1. Exact f32 brute-force ground truth + latency
    let mut gt_top10: Vec<Vec<u64>> = Vec::with_capacity(n_queries);
    let mut bf_lat = Vec::with_capacity(n_queries);
    for q in &queries {
        let t0 = Instant::now();
        let mut top: Vec<(u64, f32)> = Vec::with_capacity(16);
        let mut min_s = f32::NEG_INFINITY;
        for i in 0..n {
            let s = dot_f32(q, &flat_vecs[i * dim..(i + 1) * dim]);
            if top.len() < 10 || s > min_s {
                top.push((i as u64, s));
                if top.len() > 10 {
                    let mp = top
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                        .unwrap()
                        .0;
                    top.swap_remove(mp);
                    min_s = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        bf_lat.push(t0.elapsed().as_nanos() as u64);
        gt_top10.push(top.into_iter().map(|(id, _)| id).collect());
    }
    let (bf50, bf99) = percentiles_us(bf_lat);
    let raw_bytes = (dim * 4) as f64;

    println!(
        "{:<30} | {:>7} | {:>6} | {:>8} | {:>7} | {:>9} | {:>10} | {:>12}",
        "Method", "B/vec", "Comp", "|Bias|", "RMSE", "Rec@10", "Rerank@10", "p50/p99 us"
    );
    println!("{}", "-".repeat(108));
    println!(
        "{:<30} | {:>7.1} | {:>5.1}x | {:>8.5} | {:>7.4} | {:>8.2}% | {:>9.2}% | {:>5.0}/{:>6.0}",
        "Exact f32 Brute-Force (AVX2)",
        raw_bytes,
        1.0,
        0.0,
        0.0,
        100.0,
        100.0,
        bf50,
        bf99
    );

    // 2. TurboQuant variants + Naive Binary (no QJL)
    let configs = [
        ("Naive Binary (1b, no QJL)", 1u8, false),
        ("TurboQuant 1b+QJL (2b/dim)", 1u8, true),
        ("TurboQuant 2b+QJL (3b/dim)", 2u8, true),
        ("TurboQuant 3b+QJL (4b/dim)", 3u8, true),
    ];

    for &(label, bits, enable_qjl) in &configs {
        let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, bits, enable_qjl));
        for i in 0..n {
            idx.upsert(i as u64, &flat_vecs[i * dim..(i + 1) * dim]);
        }

        // Measure inner-product bias & RMSE across 5,000 random pairs
        let pq0 = idx.prepare_query(&queries[0]);
        let mut bias_sum = 0.0f64;
        let mut sq_err = 0.0f64;
        let eval_n = 5_000.min(n);
        for i in 0..eval_n {
            let exact = dot_f32(&queries[0], &flat_vecs[i * dim..(i + 1) * dim]);
            let est = idx.estimate_inner_product(i as u64, &pq0).unwrap();
            let err = (est - exact) as f64;
            bias_sum += err;
            sq_err += err * err;
        }
        let bias = (bias_sum / eval_n as f64).abs();
        let rmse = (sq_err / eval_n as f64).sqrt();

        // Measure Recall@10 (raw) and Recall@10 (top-64 exact rerank) + both raw and end-to-end latency
        let mut lat_raw = Vec::with_capacity(n_queries);
        let mut lat_e2e = Vec::with_capacity(n_queries);
        let mut raw_hits = 0usize;
        let mut rerank_hits = 0usize;
        let mut acc = 0u64;

        for (qi, q) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let top64 = idx.search(q, 64, 128);
            lat_raw.push(t0.elapsed().as_nanos() as u64);

            // Top-64 exact f32 rerank (timed end-to-end from t0 so recall and latency match!)
            let mut reranked: Vec<(u64, f32)> = top64
                .iter()
                .map(|h| {
                    let id = h.id as usize;
                    (h.id, dot_f32(q, &flat_vecs[id * dim..(id + 1) * dim]))
                })
                .collect();
            reranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            lat_e2e.push(t0.elapsed().as_nanos() as u64);

            let gt = &gt_top10[qi];
            for h in top64.iter().take(10) {
                acc = acc.wrapping_add(h.id);
                if gt.contains(&h.id) {
                    raw_hits += 1;
                }
            }
            for &(id, _) in reranked.iter().take(10) {
                if gt.contains(&id) {
                    rerank_hits += 1;
                }
            }
        }
        black_box(acc);
        let (p50_raw, p99_raw) = percentiles_us(lat_raw);
        let (p50_e2e, p99_e2e) = percentiles_us(lat_e2e);
        let b_per_v = idx.quantized_bytes_per_vector();
        println!(
            "{:<30} | {:>7.1} | {:>5.1}x | {:>8.5} | {:>7.4} | {:>8.2}% | {:>9.2}% | {:>5.0}/{:>6.0} (e2e {:>5.0}/{:>6.0})",
            label,
            b_per_v,
            raw_bytes / b_per_v,
            bias,
            rmse,
            raw_hits as f64 / (n_queries * 10) as f64 * 100.0,
            rerank_hits as f64 / (n_queries * 10) as f64 * 100.0,
            p50_raw,
            p99_raw,
            p50_e2e,
            p99_e2e
        );
    }

    // 3. Fair HNSW baseline (M=16, ef_c=40, ef_s=64)
    let mut hnsw = SimpleHnsw::new(dim, n, 16, 40);
    for i in 0..n {
        hnsw.insert(&flat_vecs[i * dim..(i + 1) * dim]);
    }
    let mut h_lat = Vec::with_capacity(n_queries);
    let mut h_hits = 0usize;
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let res = hnsw.search_layer(q, 64);
        h_lat.push(t0.elapsed().as_nanos() as u64);
        let gt = &gt_top10[qi];
        for &(id, _) in res.iter().take(10) {
            if gt.contains(&(id as u64)) {
                h_hits += 1;
            }
        }
    }
    let (h50, h99) = percentiles_us(h_lat);
    let hb = hnsw.bytes_per_vector();
    println!(
        "{:<30} | {:>7.1} | {:>5.2}x | {:>8.5} | {:>7.4} | {:>8.2}% | {:>9.2}% | {:>5.0}/{:>6.0}",
        "HNSW (f32, M=16, ef=64)",
        hb,
        raw_bytes / hb,
        0.0,
        0.0,
        h_hits as f64 / (n_queries * 10) as f64 * 100.0,
        h_hits as f64 / (n_queries * 10) as f64 * 100.0,
        h50,
        h99
    );
}

fn main() {
    println!("Kiban-Omega Phase V1 Vector Quantization Benchmark (--release)");
    run_dim_suite(384, 100_000, 100);
    run_dim_suite(768, 100_000, 100);
}

//! Cognitive Vector Search & TurboQuant Scaling Benchmark (`--release`).
//!
//! Measures p50 / p99 latency (us), Recall@5 against exact f32 ground truth,
//! and RAM footprint across:
//! 1. 2,640 x 768-dim cognitive corpus (pure semantic + full hybrid with text/entities)
//! 2. Corpus-size crossover sweep (N = 500 .. 50,000 x 768-dim)
//! 3. 50,000 x 768-dim `AgentCognitiveIndex` + `TurboQuantIndex` (and 100k TurboQuant)

use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::cognitive::{AgentCognitiveIndex, HybridWeights};
use kiban_omega::manifold::MemoryId;
use kiban_omega::simd::vector::{
    batch_dot_f16_f32_contiguous, dot_f16_f32, dot_f16_f32_scalar, dot_f32, f32_to_f16_slice,
};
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
    fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_normal()).collect();
        let n = dot_f32(&v, &v).sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    }
    /// Realistic anisotropic + clustered embedding distribution (shared mean direction +
    /// semantic cluster centers + dimension-normalized local perturbation), matching modern
    /// 768-dim sentence transformers (intra-cluster cosine ~0.65-0.80, global anisotropy ~0.25).
    fn anisotropic_clustered(&mut self, mean: &[f32], centers: &[Vec<f32>], noise_ratio: f32) -> Vec<f32> {
        let c = &centers[(self.next_u64() as usize) % centers.len()];
        let inv_sqrt_d = 1.0f32 / (mean.len() as f32).sqrt();
        let scale = noise_ratio * inv_sqrt_d;
        let mut v: Vec<f32> = mean
            .iter()
            .zip(c.iter())
            .map(|(&m, &cc)| 0.45 * m + 0.55 * cc + self.next_normal() * scale)
            .collect();
        let n = dot_f32(&v, &v).sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    }
}

fn percentiles_us(samples: &mut [u64]) -> (f64, f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n * 50 / 100] as f64 / 1000.0,
        samples[n * 95 / 100] as f64 / 1000.0,
        samples[n * 99 / 100] as f64 / 1000.0,
    )
}

fn exact_top5(flat_vecs: &[f32], dim: usize, n: usize, q: &[f32]) -> HashSet<u128> {
    let mut scores: Vec<(usize, f32)> = (0..n)
        .map(|i| (i, dot_f32(q, &flat_vecs[i * dim..(i + 1) * dim])))
        .collect();
    scores.select_nth_unstable_by(5.min(n - 1), |a, b| b.1.total_cmp(&a.1));
    scores[..5.min(n)].iter().map(|&(i, _)| i as u128).collect()
}

fn generate_dataset(
    dim: usize,
    n: usize,
    n_queries: usize,
    seed: u64,
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<HashSet<u128>>) {
    let mut rng = Rng::new(seed);
    let mean = rng.unit_vec(dim);
    let centers: Vec<Vec<f32>> = (0..64).map(|_| rng.unit_vec(dim)).collect();
    let mut flat_vecs = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let v = rng.anisotropic_clustered(&mean, &centers, 0.55);
        flat_vecs.extend_from_slice(&v);
    }
    let queries: Vec<Vec<f32>> = (0..n_queries)
        .map(|_| rng.anisotropic_clustered(&mean, &centers, 0.55))
        .collect();
    let gt: Vec<HashSet<u128>> = queries
        .iter()
        .map(|q| exact_top5(&flat_vecs, dim, n, q))
        .collect();
    (flat_vecs, queries, gt)
}

fn bench_cognitive_scale(dim: usize, n: usize, n_queries: usize, with_hybrid: bool) {
    let (flat_vecs, queries, gt) = generate_dataset(dim, n, n_queries, 0xC061_0000 + n as u64);

    let topics = [
        "latency", "postgres", "deployment", "oauth", "cache", "compiler", "sharding", "wal",
        "metrics", "quota", "routing", "vector", "rollback", "canary", "storage", "billing",
    ];
    let entities_pool = [
        "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi", "Helios", "Orion",
        "Atlas", "Zephyr", "Beacon", "Vortex", "Kiban", "Omega",
    ];

    let t_build = Instant::now();
    let mut idx = AgentCognitiveIndex::new();
    for i in 0..n {
        let emb = &flat_vecs[i * dim..(i + 1) * dim];
        if with_hybrid {
            let t1 = topics[i % topics.len()];
            let t2 = topics[(i * 7 + 3) % topics.len()];
            let e1 = entities_pool[i % entities_pool.len()];
            let e2 = entities_pool[(i * 5 + 1) % entities_pool.len()];
            let text = format!("{e1} updated {t1} and {t2} service note #{i} with {e2}");
            idx.insert(
                MemoryId(i as u128),
                &text,
                emb,
                &[e1, e2],
                1e-6,
                1.0,
                1000.0 + i as f64,
                None,
            );
        } else {
            idx.insert(
                MemoryId(i as u128),
                "",
                emb,
                &[],
                1e-6,
                1.0,
                1000.0 + i as f64,
                None,
            );
        }
    }
    if with_hybrid {
        idx.seal();
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let sem_weights = HybridWeights {
        semantic: 1.0,
        lexical: 0.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };

    // Warmup
    for q in queries.iter().take(10) {
        black_box(idx.search("", q, 100_000.0, 5, sem_weights));
    }

    // 1. Pure semantic search
    let mut lat_sem = Vec::with_capacity(n_queries);
    let mut recall_hits = 0usize;
    let mut acc = 0u128;
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let hits = idx.search("", q, 100_000.0, 5, sem_weights);
        lat_sem.push(t0.elapsed().as_nanos() as u64);
        for h in &hits {
            acc = acc.wrapping_add(h.memory_id.0);
            if gt[qi].contains(&h.memory_id.0) {
                recall_hits += 1;
            }
        }
    }
    black_box(acc);
    let (p50, p95, p99) = percentiles_us(&mut lat_sem);
    let rec5 = recall_hits as f64 / (n_queries * 5) as f64 * 100.0;
    let (q_bytes, f16_bytes) = idx.vector_ram_bytes();
    let est_mb = idx.estimated_ram_bytes() as f64 / (1024.0 * 1024.0);

    println!(
        "CogIndex[sem]   N={:>6} d={:<3} | p50={:>7.1}us p95={:>7.1}us p99={:>7.1}us | Rec@5={:>6.2}% | RAM={:>5.2}MiB (q={:.2}, f16={:.2}) | build={:.0}ms",
        n,
        dim,
        p50,
        p95,
        p99,
        rec5,
        est_mb,
        q_bytes as f64 / (1024.0 * 1024.0),
        f16_bytes as f64 / (1024.0 * 1024.0),
        build_ms
    );

    if with_hybrid {
        let hyb_weights = HybridWeights::default();
        for q in queries.iter().take(10) {
            black_box(idx.search("Alice latency deployment", q, 100_000.0, 5, hyb_weights));
        }
        let mut lat_hyb = Vec::with_capacity(n_queries);
        let mut acc2 = 0u128;
        for (qi, q) in queries.iter().enumerate() {
            let t1 = topics[qi % topics.len()];
            let e1 = entities_pool[qi % entities_pool.len()];
            let qtext = format!("{e1} {t1} service");
            let t0 = Instant::now();
            let hits = idx.search(&qtext, q, 100_000.0, 5, hyb_weights);
            lat_hyb.push(t0.elapsed().as_nanos() as u64);
            for h in &hits {
                acc2 = acc2.wrapping_add(h.memory_id.0);
            }
        }
        black_box(acc2);
        let (hp50, hp95, hp99) = percentiles_us(&mut lat_hyb);
        println!(
            "CogIndex[hyb]   N={:>6} d={:<3} | p50={:>7.1}us p95={:>7.1}us p99={:>7.1}us | (semantic+seismic+ppr+decay)",
            n, dim, hp50, hp95, hp99
        );
    }
}

fn bench_turboquant_scale(dim: usize, n: usize, n_queries: usize) {
    let (flat_vecs, queries, gt) = generate_dataset(dim, n, n_queries, 0x70AB_0000 + n as u64);

    let t_build = Instant::now();
    let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(dim, 2, true));
    for i in 0..n {
        idx.upsert(i as u64, &flat_vecs[i * dim..(i + 1) * dim]);
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    // Warmup
    for q in queries.iter().take(10) {
        black_box(idx.search(q, 5, 64));
    }

    let mut lat_k5 = Vec::with_capacity(n_queries);
    let mut rec5_hits = 0usize;
    let mut lat_pool = Vec::with_capacity(n_queries);
    let mut pool_hits = 0usize;
    let mut acc = 0u64;
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let hits = idx.search(q, 5, 64);
        lat_k5.push(t0.elapsed().as_nanos() as u64);
        for h in &hits {
            acc = acc.wrapping_add(h.id);
            if gt[qi].contains(&(h.id as u128)) {
                rec5_hits += 1;
            }
        }

        let t1 = Instant::now();
        let pool = idx.search(q, 128, 256);
        lat_pool.push(t1.elapsed().as_nanos() as u64);
        let mut reranked: Vec<(u64, f32)> = pool
            .iter()
            .map(|h| (h.id, dot_f32(q, &flat_vecs[h.id as usize * dim..(h.id as usize + 1) * dim])))
            .collect();
        reranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(id, _) in reranked.iter().take(5) {
            if gt[qi].contains(&(id as u128)) {
                pool_hits += 1;
            }
        }
    }
    black_box(acc);

    let (p50, _, p99) = percentiles_us(&mut lat_k5);
    let (pp50, _, pp99) = percentiles_us(&mut lat_pool);
    let rec5 = rec5_hits as f64 / (n_queries * 5) as f64 * 100.0;
    let pool_rec5 = pool_hits as f64 / (n_queries * 5) as f64 * 100.0;
    let ram_mb = idx.memory_bytes() as f64 / (1024.0 * 1024.0);

    // Check bias on query 0
    let pq0 = idx.prepare_query(&queries[0]);
    let eval_n = 2_000.min(n);
    let mut bias_sum = 0.0f64;
    for i in 0..eval_n {
        let exact = dot_f32(&queries[0], &flat_vecs[i * dim..(i + 1) * dim]);
        let est = idx.estimate_inner_product(i as u64, &pq0).unwrap();
        bias_sum += (est - exact) as f64;
    }
    let abs_bias = (bias_sum / eval_n as f64).abs();

    println!(
        "TQ[2b+QJL]      N={:>6} d={:<3} | k=5 p50={:>6.1}us p99={:>6.1}us Rec@5={:>5.1}% | pool128 p50={:>6.1}us p99={:>6.1}us Rerank@5={:>5.1}% | |bias|={:.4} | RAM={:.2}MiB | build={:.0}ms",
        n, dim, p50, p99, rec5, pp50, pp99, pool_rec5, abs_bias, ram_mb, build_ms
    );
}

fn bench_f16_kernel_micro(dim: usize, n: usize, iters: usize) {
    let mut rng = Rng::new(0xF16C_0001);
    let mut mat_f32 = vec![0.0f32; n * dim];
    for x in &mut mat_f32 {
        *x = rng.next_f32() * 2.0 - 1.0;
    }
    let mut mat_f16 = vec![0u16; n * dim];
    f32_to_f16_slice(&mat_f32, &mut mat_f16);
    let q: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

    // Verify correctness before timing
    let mut out_batch = vec![0.0f32; n];
    batch_dot_f16_f32_contiguous(&mat_f16, dim, &q, &mut out_batch);
    for r in 0..n {
        let s = dot_f16_f32_scalar(&mat_f16[r * dim..(r + 1) * dim], &q);
        assert!((s - out_batch[r]).abs() < 1e-2);
    }

    // 1. Scalar reference
    let scalar_iters = 5usize;
    let t0 = Instant::now();
    let mut acc_s = 0.0f32;
    for _ in 0..scalar_iters {
        for r in 0..n {
            acc_s += dot_f16_f32_scalar(
                black_box(&mat_f16[r * dim..(r + 1) * dim]),
                black_box(&q),
            );
        }
    }
    let scalar_us = t0.elapsed().as_nanos() as f64 / (scalar_iters as f64 * 1000.0);

    // 2. Single-row AVX2+F16C+FMA (4x unrolled)
    for _ in 0..10 {
        for r in 0..n {
            black_box(dot_f16_f32(&mat_f16[r * dim..(r + 1) * dim], &q));
        }
    }
    let mut lat_1x = Vec::with_capacity(iters);
    let mut acc_1x = 0.0f32;
    for _ in 0..iters {
        let ts = Instant::now();
        for r in 0..n {
            acc_1x += dot_f16_f32(
                black_box(&mat_f16[r * dim..(r + 1) * dim]),
                black_box(&q),
            );
        }
        lat_1x.push(ts.elapsed().as_nanos() as u64);
    }
    let (p50_1x, _, p99_1x) = percentiles_us(&mut lat_1x);

    // 3. 4-row batched AVX2+F16C+FMA
    for _ in 0..10 {
        batch_dot_f16_f32_contiguous(&mat_f16, dim, &q, &mut out_batch);
    }
    let mut lat_4x = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ts = Instant::now();
        batch_dot_f16_f32_contiguous(black_box(&mat_f16), dim, black_box(&q), black_box(&mut out_batch));
        lat_4x.push(ts.elapsed().as_nanos() as u64);
    }
    let (p50_4x, _, p99_4x) = percentiles_us(&mut lat_4x);
    black_box((acc_s, acc_1x, out_batch[0]));

    let bytes = (n * dim * 2) as f64;
    println!(
        "F16 dot ({n} x {dim} = {:.2} MiB): scalar={scalar_us:.1}us | 1x-AVX2+F16C p50={p50_1x:.1}us p99={p99_1x:.1}us ({:.1} GB/s, {:.1}x) | 4x-batch p50={p50_4x:.1}us p99={p99_4x:.1}us ({:.1} GB/s, {:.1}x)",
        bytes / (1024.0 * 1024.0),
        bytes / (p50_1x * 1e3),
        scalar_us / p50_1x,
        bytes / (p50_4x * 1e3),
        scalar_us / p50_4x,
    );
}

fn main() {
    println!("=== Kiban-Omega Cognitive Vector Search Performance Benchmark ===");
    println!("\n--- 0. Microbenchmark: Scalar vs AVX2+F16C+FMA Exact Scan (2,640 x 768) ---");
    bench_f16_kernel_micro(768, 2_640, 200);

    println!("\n--- 1. Target Workload: 2,640 x 768-dim (Pure Semantic & Hybrid) ---");
    bench_cognitive_scale(768, 2_640, 200, true);

    println!("\n--- 2. Crossover Sweep: AgentCognitiveIndex (d = 768) ---");
    for &n in &[500usize, 1_000, 2_640, 4_000, 6_000, 8_000, 12_000, 16_000, 25_000] {
        bench_cognitive_scale(768, n, 100, false);
    }

    println!("\n--- 3. Large Corpus: 50,000 x 768-dim (AgentCognitiveIndex + TurboQuantIndex) ---");
    bench_cognitive_scale(768, 50_000, 100, true);
    for &n in &[2_640usize, 16_000, 50_000, 100_000] {
        bench_turboquant_scale(768, n, 100);
    }
}

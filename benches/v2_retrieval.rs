//! Phase V2 Benchmark — Seismic (SIGIR '24) + HippoRAG-2 PPR (ICML '25) + MUVERA (NeurIPS '24).
//!
//! Measures:
//! 1. Seismic sparse BM25 latency (us) & block skip-rate (%) at N = 100,000 records.
//! 2. HippoRAG-2 sparse PPR latency (us) on 50,000 nodes / 200,000 edges (10 iterations).
//! 3. MUVERA FDE vs mean-pooling Pearson correlation with exact MaxSim.

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::retrieval::{HippoRagGraph, MuveraConfig, MuveraEncoder, SeismicIndex, exact_maxsim};
use kiban_omega::simd::vector::dot_f32;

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
    fn next_normal(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..12 {
            s += (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        }
        s - 6.0
    }
}

fn percentiles_us(mut s: Vec<u64>) -> (f64, f64) {
    s.sort_unstable();
    let n = s.len();
    (s[n * 50 / 100] as f64 / 1000.0, s[n * 99 / 100] as f64 / 1000.0)
}

fn bench_seismic_100k() {
    println!("\n=== V2.1: Seismic Block-Summary Sparse Index (N = 100,000 docs, B5 Elias-Fano) ===");
    let topics = [
        "storage engine wal parity recovery frame lsn",
        "rust allocator cache prefetch latency p99",
        "tropical geometry decay ranking convex hull",
        "rateless iblt reconciliation xor peeling",
        "vector quantization hadamard rotation qjl",
        "agent session planning tool output summary",
        "kubernetes cluster deployment helm chart",
        "postgres index vacuum checkpoint throughput",
    ];
    let mut idx = SeismicIndex::new();
    let mut rng = Rng(0x5E15_11C0_1234);
    for i in 0..100_000u64 {
        let t1 = topics[(rng.next_u64() as usize) % topics.len()];
        let rare = if i % 400 == 0 {
            format!(" raretoken_{}", i % 40)
        } else {
            String::new()
        };
        let doc = format!("doc_{i} {t1}{rare}");
        idx.insert(i, &doc);
    }
    let t_seal = Instant::now();
    idx.seal();
    println!("  Sealed 100k docs (Elias-Fano + block summaries) in {:.1} ms", t_seal.elapsed().as_secs_f64() * 1000.0);

    let queries = [
        "storage engine wal parity raretoken_0",
        "tropical geometry convex hull raretoken_4",
        "vector quantization hadamard qjl",
        "rust allocator cache prefetch",
        "rateless iblt xor peeling",
    ];

    let mut exact_lat = Vec::new();
    let mut fast_lat = Vec::new();
    let mut skip_sum = 0.0f64;
    let mut acc = 0u64;

    for i in 0..100usize {
        let q = queries[i % queries.len()];
        let t0 = Instant::now();
        let ex = idx.search_exact_bm25(q, 10);
        exact_lat.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let (fs, stats) = idx.search(q, 10, false);
        fast_lat.push(t0.elapsed().as_nanos() as u64);
        skip_sum += stats.skip_rate();
        acc = acc.wrapping_add(ex.len() as u64 + fs.len() as u64);
    }
    black_box(acc);
    let (e50, e99) = percentiles_us(exact_lat);
    let (f50, f99) = percentiles_us(fast_lat);
    println!(
        "  Full BM25 scan:      p50={e50:7.1}us  p99={e99:7.1}us"
    );
    println!(
        "  Seismic block-skip:  p50={f50:7.1}us  p99={f99:7.1}us  (avg block skip-rate={:.1}%, speedup={:.2}x)",
        skip_sum / 100.0 * 100.0,
        e50 / f50
    );
}

fn bench_hipporag_ppr_50k() {
    println!("\n=== V2.2: HippoRAG-2 Sparse PPR (50,000 nodes / ~200,000 edges, 10 iterations) ===");
    let mut g = HippoRagGraph::new();
    let mut rng = Rng(0x4199_0000_5678);
    // 40,000 memories + 10,000 entities = 50,000 nodes; 5 entities/memory = 200,000 edges
    let entities: Vec<String> = (0..10_000).map(|i| format!("ent_{i}")).collect();
    for m in 0..40_000u64 {
        let e0 = &entities[(m as usize) % 10_000];
        let e1 = &entities[((m as usize) + 1) % 10_000];
        let e2 = &entities[(rng.next_u64() as usize) % 10_000];
        let e3 = &entities[(rng.next_u64() as usize) % 10_000];
        let e4 = &entities[(rng.next_u64() as usize) % 10_000];
        g.upsert_memory(m, "", &[e0, e1, e2, e3, e4]);
    }
    println!(
        "  Graph: {} memories, {} entities ({} total nodes), {} edges",
        g.num_memories(),
        g.num_entities(),
        g.num_memories() + g.num_entities(),
        g.num_edges()
    );

    let mut lat = Vec::with_capacity(200);
    let mut acc = 0u64;
    for i in 0..200usize {
        let seed_e = vec![entities[(i * 37) % 10_000].clone()];
        let t0 = Instant::now();
        let hits = g.personalized_pagerank(&seed_e, &[(i as u64, 1.0)], 10, 10, 0.25);
        lat.push(t0.elapsed().as_nanos() as u64);
        acc = acc.wrapping_add(hits.first().map(|h| h.memory_id).unwrap_or(0));
    }
    black_box(acc);
    let (p50, p99) = percentiles_us(lat);
    println!("  10-iter Sparse PPR: p50={p50:7.1}us  p99={p99:7.1}us");
}

fn bench_muvera_fde() {
    println!("\n=== V2.3: MUVERA Fixed-Dimensional Encoding (NeurIPS '24) vs Mean Pooling ===");
    let dim = 128usize;
    let mut rng = Rng(0x1100_9876_5432);
    let unit = |rng: &mut Rng| -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let n = dot_f32(&v, &v).sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    };
    let topics: Vec<Vec<f32>> = (0..16).map(|_| unit(&mut rng)).collect();
    let enc = MuveraEncoder::new(MuveraConfig::new(dim, 8, 3, 16));

    let q_vecs = vec![topics[0].clone(), topics[1].clone()];
    let q_refs: Vec<&[f32]> = q_vecs.iter().map(|v| v.as_slice()).collect();
    let q_fde = enc.encode_query(&q_refs);
    let mut q_mean = vec![0.0f32; dim];
    for v in &q_vecs {
        for i in 0..dim {
            q_mean[i] += v[i] * 0.5;
        }
    }

    let mut ms_v = Vec::new();
    let mut fde_v = Vec::new();
    let mut mean_v = Vec::new();
    for doc_i in 0..200usize {
        let mut sents = Vec::with_capacity(12);
        if doc_i % 3 == 0 {
            sents.push(topics[0].clone());
        }
        if doc_i % 5 == 0 {
            sents.push(topics[1].clone());
        }
        while sents.len() < 12 {
            sents.push(topics[2 + ((rng.next_u64() as usize) % 14)].clone());
        }
        let d_refs: Vec<&[f32]> = sents.iter().map(|v| v.as_slice()).collect();
        ms_v.push(exact_maxsim(&q_refs, &d_refs));
        let d_fde = enc.encode_doc(&d_refs);
        fde_v.push(dot_f32(&q_fde, &d_fde));
        let mut d_mean = vec![0.0f32; dim];
        for v in &sents {
            for i in 0..dim {
                d_mean[i] += v[i] / (sents.len() as f32);
            }
        }
        mean_v.push(dot_f32(&q_mean, &d_mean));
    }

    let pearson = |xs: &[f32], ys: &[f32]| -> f32 {
        let n = xs.len() as f32;
        let mx = xs.iter().sum::<f32>() / n;
        let my = ys.iter().sum::<f32>() / n;
        let (mut c, mut vx, mut vy) = (0.0f32, 0.0f32, 0.0f32);
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            c += (x - mx) * (y - my);
            vx += (x - mx) * (x - mx);
            vy += (y - my) * (y - my);
        }
        c / (vx * vy).sqrt().max(1e-12)
    };
    println!(
        "  FDE output dim={} | Pearson(MaxSim, MUVERA FDE) = {:.4} | Pearson(MaxSim, MeanPool) = {:.4}",
        enc.output_dim(),
        pearson(&ms_v, &fde_v),
        pearson(&ms_v, &mean_v)
    );
}

fn main() {
    println!("Kiban-Omega Phase V2 Retrieval Benchmark (--release)");
    bench_seismic_100k();
    bench_hipporag_ppr_50k();
    bench_muvera_fde();
}

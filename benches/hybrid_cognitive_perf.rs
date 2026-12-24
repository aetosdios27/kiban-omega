//! Reproducible benchmark for non-vector Agent Memory hot paths:
//! - Seismic BM25 (exact=true, exact=false, search_exact_bm25) at N=2,640 and N=38,600
//! - HippoRAG-2 PPR + extract_entities at N=2,640 and N=38,600
//! - Full 4-signal hybrid AgentCognitiveIndex::search (and non-vector breakdown) at 2,640x768 & 38,600x128
//! - AgentCognitiveIndex::insert_bitemporal throughput
//! - KibanOmega::put_memory_cognitive throughput & reopen (WAL replay + checkpoint reopen) at 10,000 docs

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kiban_omega::cognitive::{AgentCognitiveIndex, Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::{HippoRagGraph, SeismicIndex, extract_entities};
use kiban_omega::sim::SimBackend;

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
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn percentiles_us(mut s: Vec<u64>) -> (f64, f64, f64) {
    s.sort_unstable();
    let n = s.len();
    let avg = s.iter().sum::<u64>() as f64 / n as f64 / 1000.0;
    (
        s[n * 50 / 100] as f64 / 1000.0,
        s[n * 99 / 100] as f64 / 1000.0,
        avg,
    )
}

const FIRST_NAMES: &[&str] = &[
    "Alice", "Bob", "Carol", "David", "Elena", "Frank", "Grace", "Hiroshi", "Irene", "Julian",
    "Kira", "Liam", "Maya", "Noah", "Olivia", "Priya", "Quinn", "Rafael", "Sofia", "Tariq", "Uma",
    "Viktor", "Wendy", "Xavier", "Yuki", "Zara", "Marcus", "Nadia", "Oscar", "Petra", "Soren",
    "Tessa",
];

const LAST_NAMES: &[&str] = &[
    "Chen",
    "Vance",
    "Rostova",
    "Tanaka",
    "Patel",
    "Kowalski",
    "Morales",
    "Lindqvist",
    "Okafor",
    "Bauer",
    "Nakamura",
    "Silva",
    "Haddad",
    "Novak",
    "Mercer",
    "Alvarez",
];

const PROJECTS: &[&str] = &[
    "Project Nebula",
    "Hyperion Labs",
    "Meridian Cluster",
    "Zurich Datacenter",
    "Apollo Gateway",
    "Kronos Ledger",
    "Helios Engine",
    "Boreal Fabric",
    "Atlas Pipeline",
    "Vanguard Mesh",
    "Solstice Runtime",
    "Orion Vault",
    "Vertex Scheduler",
    "Cascade Router",
    "Stratos Cache",
    "Prism Compiler",
    "Aegis Proxy",
    "Cobalt Broker",
    "zenith_store",
    "kiban_omega",
];

const IDENTIFIERS: &[&str] = &[
    "wal_segment_flush",
    "fact_key_resolver",
    "seismic_block_max",
    "hipporag_ppr_walk",
    "turboquant_qjl_dot",
    "bitemporal_version",
    "elias_fano_select",
    "compaction_planner",
    "sieve_cache_evict",
    "light_cone_token",
    "decay_convex_hull",
    "anchor_verify_gate",
    "session_burst_rrf",
    "kernel_feedback_lsn",
    "hyperbolic_lorentz",
    "ordered_shard_lock",
];

const VERBS_AND_CLAUSES: &[&str] = &[
    "deployed updated benchmarks reducing p99 latency during checkpoint recovery",
    "investigated force-push regression affecting storage compaction throughput",
    "reviewed architectural trade-offs for memory indexing and vector quantization",
    "migrated production workloads with zero downtime and verified parity frames",
    "profiled query execution bottlenecks across lexical retrieval and graph traversal",
    "documented incident postmortem regarding cache invalidation and timeout retries",
    "implemented bitemporal supersession rules for historical knowledge queries",
    "tuned adaptive prefetching thresholds for sequential extent replay on NVMe",
    "validated differential equivalence between approximate pruning and exact scoring",
    "scheduled maintenance window for schema migration and rolling cluster restart",
];

struct Corpus {
    docs: Vec<String>,
    queries: Vec<String>,
}

fn generate_herb_corpus(n_docs: usize, n_queries: usize, seed: u64) -> Corpus {
    let mut rng = Rng(seed);
    let mut docs = Vec::with_capacity(n_docs);
    for i in 0..n_docs {
        let f1 = FIRST_NAMES[rng.next_usize(FIRST_NAMES.len())];
        let l1 = LAST_NAMES[rng.next_usize(LAST_NAMES.len())];
        let f2 = FIRST_NAMES[rng.next_usize(FIRST_NAMES.len())];
        let l2 = LAST_NAMES[rng.next_usize(LAST_NAMES.len())];
        // Zipf-like project selection + doc-specific rare project clusters
        let proj = if rng.next_usize(5) == 0 {
            format!("Module_{}", i % (n_docs / 40).max(8))
        } else {
            PROJECTS[rng.next_usize(PROJECTS.len())].to_string()
        };
        let ident = IDENTIFIERS[rng.next_usize(IDENTIFIERS.len())];
        let clause1 = VERBS_AND_CLAUSES[rng.next_usize(VERBS_AND_CLAUSES.len())];
        let clause2 = VERBS_AND_CLAUSES[rng.next_usize(VERBS_AND_CLAUSES.len())];
        let rare = if i % 64 == 0 {
            format!(" ticket_ref_{}", i / 64)
        } else {
            String::new()
        };
        docs.push(format!(
            "{f1} {l1} and {f2} {l2} at {proj} worked on {ident}: {clause1}; also {clause2} (session_{}){rare}.",
            i / 12
        ));
    }

    let mut queries = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let f = FIRST_NAMES[rng.next_usize(FIRST_NAMES.len())];
        let l = LAST_NAMES[rng.next_usize(LAST_NAMES.len())];
        let proj = PROJECTS[rng.next_usize(PROJECTS.len())];
        let ident = IDENTIFIERS[rng.next_usize(IDENTIFIERS.len())];
        let extra = match q % 4 {
            0 => "benchmarking checkpoint recovery latency",
            1 => "force-push compaction throughput regression",
            2 => "bitemporal supersession knowledge queries",
            _ => "cache invalidation prefetching NVMe replay",
        };
        queries.push(format!("{f} {l} {proj} {ident} {extra}"));
    }

    Corpus { docs, queries }
}

fn gen_unit_vec(rng: &mut Rng, dim: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn bench_seismic(label: &str, corpus: &Corpus) {
    println!(
        "\n=== Seismic BM25 [{label}, N = {} docs] ===",
        corpus.docs.len()
    );
    let mut idx = SeismicIndex::new();
    let t_ins = Instant::now();
    for (i, d) in corpus.docs.iter().enumerate() {
        idx.insert(i as u64, d);
    }
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
    let t_seal = Instant::now();
    idx.seal();
    let seal_ms = t_seal.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  insert: {ins_ms:7.2} ms ({:.0} docs/s) | seal: {seal_ms:6.2} ms",
        corpus.docs.len() as f64 / (ins_ms / 1000.0)
    );

    // Warmup
    for q in corpus.queries.iter().take(10) {
        black_box(idx.search(q, 60, true));
    }

    let n_iter = 200usize;
    let mut lat_exact_bm25 = Vec::with_capacity(n_iter);
    let mut lat_exact_k10 = Vec::with_capacity(n_iter);
    let mut lat_exact_k60 = Vec::with_capacity(n_iter);
    let mut lat_fast_k10 = Vec::with_capacity(n_iter);
    let mut skip_exact_sum = 0.0f64;
    let mut skip_fast_sum = 0.0f64;
    let mut checksum = 0u64;

    for i in 0..n_iter {
        let q = &corpus.queries[i % corpus.queries.len()];

        let t0 = Instant::now();
        let h0 = idx.search_exact_bm25(q, 10);
        lat_exact_bm25.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let (h1, s1) = idx.search(q, 10, true);
        lat_exact_k10.push(t0.elapsed().as_nanos() as u64);
        skip_exact_sum += s1.skip_rate();

        let t0 = Instant::now();
        let (h2, _) = idx.search(q, 60, true);
        lat_exact_k60.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let (h3, s3) = idx.search(q, 10, false);
        lat_fast_k10.push(t0.elapsed().as_nanos() as u64);
        skip_fast_sum += s3.skip_rate();

        checksum = checksum
            .wrapping_add(h0.first().map(|h| h.id).unwrap_or(0))
            .wrapping_add(h1.first().map(|h| h.id).unwrap_or(0))
            .wrapping_add(h2.len() as u64)
            .wrapping_add(h3.len() as u64);
    }
    black_box(checksum);

    let (p50, p99, avg) = percentiles_us(lat_exact_bm25);
    println!("  search_exact_bm25(k=10):  p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_exact_k10);
    println!(
        "  search(k=10, exact=true): p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us  (skip={:.1}%)",
        skip_exact_sum / n_iter as f64 * 100.0
    );
    let (p50, p99, avg) = percentiles_us(lat_exact_k60);
    println!("  search(k=60, exact=true): p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_fast_k10);
    println!(
        "  search(k=10, exact=false):p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us  (skip={:.1}%)",
        skip_fast_sum / n_iter as f64 * 100.0
    );
}

fn bench_ppr(label: &str, corpus: &Corpus) {
    println!(
        "\n=== HippoRAG-2 PPR [{label}, N = {} docs] ===",
        corpus.docs.len()
    );
    let mut g = HippoRagGraph::new();
    let t_ins = Instant::now();
    for (i, d) in corpus.docs.iter().enumerate() {
        g.upsert_memory(i as u64, d, &[]);
    }
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  upsert: {ins_ms:7.2} ms ({:.0} docs/s) | entities={} edges={}",
        corpus.docs.len() as f64 / (ins_ms / 1000.0),
        g.num_entities(),
        g.num_edges()
    );

    let n_iter = 200usize;
    let mut lat_extract = Vec::with_capacity(n_iter);
    let mut lat_ppr_ent = Vec::with_capacity(n_iter);
    let mut lat_ppr_hybrid = Vec::with_capacity(n_iter);
    let mut checksum = 0u64;

    let query_ents: Vec<Vec<String>> = corpus.queries.iter().map(|q| extract_entities(q)).collect();

    // Warmup
    for ents in query_ents.iter().take(10) {
        black_box(g.personalized_pagerank_with_visibility(
            ents,
            &[(0, 0.15), (1, 0.12)],
            60,
            10,
            0.20,
            |_| true,
        ));
    }

    for i in 0..n_iter {
        let q = &corpus.queries[i % corpus.queries.len()];
        let t0 = Instant::now();
        let ents = extract_entities(q);
        lat_extract.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let h1 = g.personalized_pagerank_with_visibility(&ents, &[], 60, 10, 0.20, |_| true);
        lat_ppr_ent.push(t0.elapsed().as_nanos() as u64);

        let base = (i * 13) % corpus.docs.len();
        let seed_mems = [
            (base as u64, 0.15f32),
            (((base + 1) % corpus.docs.len()) as u64, 0.12),
            (((base + 2) % corpus.docs.len()) as u64, 0.10),
            (((base + 7) % corpus.docs.len()) as u64, 0.15),
            (((base + 11) % corpus.docs.len()) as u64, 0.12),
            (((base + 19) % corpus.docs.len()) as u64, 0.10),
        ];
        let t0 = Instant::now();
        let h2 = g.personalized_pagerank_with_visibility(&ents, &seed_mems, 60, 10, 0.20, |_| true);
        lat_ppr_hybrid.push(t0.elapsed().as_nanos() as u64);

        checksum = checksum
            .wrapping_add(ents.len() as u64)
            .wrapping_add(h1.first().map(|h| h.memory_id).unwrap_or(0))
            .wrapping_add(h2.first().map(|h| h.memory_id).unwrap_or(0));
    }
    black_box(checksum);

    let (p50, p99, avg) = percentiles_us(lat_extract);
    println!("  extract_entities(query):  p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_ppr_ent);
    println!("  PPR (entity-only, k=60):  p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_ppr_hybrid);
    println!("  PPR (ent+6mems,   k=60):  p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
}

fn bench_cognitive_hybrid(label: &str, corpus: &Corpus, dim: usize) {
    println!(
        "\n=== AgentCognitiveIndex [{label}, N = {} docs, dim = {dim}] ===",
        corpus.docs.len()
    );
    let mut rng = Rng(0xC060_BEEF ^ (dim as u64));
    let embs: Vec<Vec<f32>> = (0..corpus.docs.len())
        .map(|_| gen_unit_vec(&mut rng, dim))
        .collect();
    let q_embs: Vec<Vec<f32>> = (0..corpus.queries.len())
        .map(|_| gen_unit_vec(&mut rng, dim))
        .collect();

    let mut idx = AgentCognitiveIndex::new();
    let t_ins = Instant::now();
    for (i, (d, emb)) in corpus.docs.iter().zip(&embs).enumerate() {
        let fk = if i % 20 == 0 {
            Some(format!("fk_{}", (i / 20) % 50))
        } else {
            None
        };
        let t0 = i as f64 * 10.0;
        idx.insert_bitemporal(
            MemoryId(i as u128 + 1),
            d,
            emb,
            &[],
            1e-6,
            1.0,
            t0,
            fk.as_deref(),
            Bitemporal::point(t0),
        );
    }
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
    let t_seal = Instant::now();
    idx.seal();
    let seal_ms = t_seal.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  insert_bitemporal: {ins_ms:7.2} ms ({:.0} docs/s) | seal: {seal_ms:6.2} ms",
        corpus.docs.len() as f64 / (ins_ms / 1000.0)
    );

    let now_t = corpus.docs.len() as f64 * 10.0 + 1000.0;
    let w_full = HybridWeights::default();

    // Warmup
    for i in 0..10 {
        black_box(idx.search(
            &corpus.queries[i % corpus.queries.len()],
            &q_embs[i % q_embs.len()],
            now_t,
            10,
            w_full,
        ));
    }

    let n_iter = 200usize;
    let mut lat_full = Vec::with_capacity(n_iter);
    let mut lat_nonvec = Vec::with_capacity(n_iter);
    let mut lat_semonly = Vec::with_capacity(n_iter);
    let mut checksum = 0u64;

    for i in 0..n_iter {
        let q = &corpus.queries[i % corpus.queries.len()];
        let qe = &q_embs[i % q_embs.len()];

        let t0 = Instant::now();
        let h_full = idx.search(q, qe, now_t, 10, w_full);
        lat_full.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let h_nv = idx.search(q, &[], now_t, 10, w_full);
        lat_nonvec.push(t0.elapsed().as_nanos() as u64);

        let t0 = Instant::now();
        let h_so = idx.search("", qe, now_t, 10, w_full);
        lat_semonly.push(t0.elapsed().as_nanos() as u64);

        checksum = checksum
            .wrapping_add(h_full.first().map(|h| h.memory_id.0 as u64).unwrap_or(0))
            .wrapping_add(h_nv.first().map(|h| h.memory_id.0 as u64).unwrap_or(0))
            .wrapping_add(h_so.first().map(|h| h.memory_id.0 as u64).unwrap_or(0));
    }
    black_box(checksum);

    let (p50, p99, avg) = percentiles_us(lat_full);
    println!("  full 4-signal hybrid(k=10):  p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_nonvec);
    println!("  non-vec (Seismic+PPR+RRF):   p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
    let (p50, p99, avg) = percentiles_us(lat_semonly);
    println!("  sem-only (TurboQuant+f16):   p50={p50:7.2}us  p99={p99:7.2}us  avg={avg:7.2}us");
}

fn bench_db_ingest_and_reopen(n_docs: usize, dim: usize) {
    println!("\n=== KibanOmega Ingest & Reopen [N = {n_docs} docs, dim = {dim}] ===");
    let corpus = generate_herb_corpus(n_docs, 10, 0xD800_1234);
    let mut rng = Rng(0xD800_5678);
    let embs: Vec<Vec<f32>> = (0..n_docs).map(|_| gen_unit_vec(&mut rng, dim)).collect();

    // 1. SimBackend WAL ingest + WAL replay reopen (pure CPU, no disk jitter)
    {
        let backend = Arc::new(SimBackend::new(4));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: false,
            enable_dedup: false,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
        let t_ins = Instant::now();
        for (i, (doc, emb)) in corpus.docs.iter().zip(&embs).enumerate() {
            db.put_memory_cognitive(1, doc, emb, &[], 1e-6, 1.0, i as f64, None)
                .unwrap();
        }
        let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
        db.sync_all().unwrap();
        drop(db);

        let t_reopen = Instant::now();
        let db2 = KibanOmega::open_with_backend(Arc::clone(&backend), opts).unwrap();
        let reopen_ms = t_reopen.elapsed().as_secs_f64() * 1000.0;
        let hits = db2.search_cognitive(
            1,
            &corpus.queries[0],
            &embs[0],
            n_docs as f64,
            5,
            HybridWeights::default(),
        );
        black_box(hits);
        println!(
            "  SimBackend put_memory_cognitive: {ins_ms:7.2} ms ({:.0} docs/s) | WAL replay reopen: {reopen_ms:7.2} ms",
            n_docs as f64 / (ins_ms / 1000.0)
        );
    }

    // 2. Real-directory checkpoint reopen
    {
        let dir = PathBuf::from(format!("target/bench_cog_reopen_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: false,
            enable_dedup: false,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open(&dir, opts.clone()).unwrap();
        for (i, (doc, emb)) in corpus.docs.iter().zip(&embs).enumerate() {
            db.put_memory_cognitive(1, doc, emb, &[], 1e-6, 1.0, i as f64, None)
                .unwrap();
        }
        db.sync_all().unwrap();
        let t_ckpt = Instant::now();
        let _ = db.flush_checkpoint().unwrap();
        let ckpt_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;
        drop(db);

        let t_reopen = Instant::now();
        let db2 = KibanOmega::open(&dir, opts).unwrap();
        let reopen_ms = t_reopen.elapsed().as_secs_f64() * 1000.0;
        let hits = db2.search_cognitive(
            1,
            &corpus.queries[0],
            &embs[0],
            n_docs as f64,
            5,
            HybridWeights::default(),
        );
        black_box(hits);
        drop(db2);
        let _ = fs::remove_dir_all(&dir);
        println!(
            "  Real-FS checkpoint flush: {ckpt_ms:7.2} ms | checkpoint reopen: {reopen_ms:7.2} ms"
        );
    }
}

fn main() {
    println!("Kiban-Omega Non-Vector Cognitive Performance Benchmark (--release)");
    let corpus_2640 = generate_herb_corpus(2_640, 100, 0x2640_ABCD);
    let corpus_38600 = generate_herb_corpus(38_600, 100, 0x3860_EF01);

    bench_seismic("HERB-2.6k", &corpus_2640);
    bench_seismic("HERB-38.6k", &corpus_38600);

    bench_ppr("HERB-2.6k", &corpus_2640);
    bench_ppr("HERB-38.6k", &corpus_38600);

    bench_cognitive_hybrid("HERB-2.6k", &corpus_2640, 768);
    bench_cognitive_hybrid("HERB-38.6k", &corpus_38600, 128);

    bench_db_ingest_and_reopen(10_000, 128);
}

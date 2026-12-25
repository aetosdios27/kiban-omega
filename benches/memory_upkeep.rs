//! What an agent's memory costs to keep, next to what it costs to search:
//! - the first session search and the first abstention search after a write with context
//! - `set_embeddings` on many memories, and reopening after a power cut in the middle of it
//! - deleting one of the ten most important memories, and `put_new`, which keeps their list
//! - hyperbolic search in a band of radii: time and recall@10, points inserted in both orders
//!
//! Uses only the public API, so that the same file runs on an older version.
//! `cargo bench --bench memory_upkeep [-- context|embed|delete|put|band ...]`; the files go to
//! `KIBAN_BENCH_DIR`, or the temporary directory. On a tmpfs a sync costs nothing.

use std::collections::HashMap;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kiban_omega::cognitive::HybridWeights;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::{ConstraintSchema, PredicateRule, TypedCoverageConfig};
use kiban_omega::sim::SimBackend;
use kiban_omega::vector::{HyperbolicConfig, HyperbolicIndex};
use kiban_omega::wal::StorageBackend;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
    fn vector(&mut self, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| self.unit() * 2.0 - 1.0).collect()
    }
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let base = std::env::var_os("KIBAN_BENCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = base.join(format!("kiban_upkeep_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn us<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let out = black_box(f());
    (start.elapsed().as_secs_f64() * 1e6, out)
}

fn report(what: &str, mut us: Vec<f64>) {
    us.sort_by(f64::total_cmp);
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    let (mid, max) = (us[us.len() / 2], us[us.len() - 1]);
    println!("{what:<58} p50 {mid:>11.2} us  mean {mean:>11.2}  max {max:>11.2}  n {}", us.len());
}

const WORDS: [&str; 16] = [
    "storage", "compaction", "rollout", "billing", "latency", "deploy", "invoice", "schema",
    "replica", "budget", "incident", "migration", "review", "customer", "quota", "index",
];

fn text(i: usize, rng: &mut Rng) -> String {
    let mut w = || WORDS[rng.next() as usize % WORDS.len()];
    format!("note {i} on the {} and {} of the {} team, then {} and {}", w(), w(), w(), w(), w())
}

fn context(n: usize) {
    const DIM: usize = 128;
    let dir = Dir::new("context");
    let db = KibanOmega::open(&dir.0, KibanOmegaOptions::default()).unwrap();
    let mut rng = Rng(7);
    let mut schema = ConstraintSchema::with_default_stopwords();
    schema.predicates.push(PredicateRule::new(
        "reverted",
        vec!["reverted".into()],
        vec![vec!["reverted".into()]],
    ));
    db.set_cognitive_constraint_schema(1, schema);
    let mut i = 0;
    let mut put = |rng: &mut Rng| {
        let (t, e, channel) = (text(i, rng), rng.vector(DIM), format!("#c{}", i / 20 % 50));
        let when = i as f64 * 60.0;
        i += 1;
        us(|| {
            db.put_memory_cognitive_with_context(
                1, &t, &e, &[], 1e-9, 1.0, when, None, &channel, "slack", false,
                HashMap::new(), vec!["alice".into()],
            )
            .unwrap()
        })
        .0
    };
    for _ in 0..n {
        put(&mut rng);
    }
    let (w, cov) = (HybridWeights::default(), TypedCoverageConfig::default());
    let session = |e: &[f32]| {
        let (t, hits) =
            us(|| db.search_cognitive_sessions(1, "billing rollout", e, 1e9, 10, w, &cov, true, 1800.0));
        assert!(!hits.is_empty());
        t
    };
    let abstain = |e: &[f32]| {
        let q = "was the billing rollout reverted?";
        let (t, out) = us(|| db.search_cognitive_with_abstention(1, q, e, 1e9, 10, w, 0.0));
        assert!(out.verification.is_some(), "nothing was verified");
        t
    };
    let q = rng.vector(DIM);
    session(&q);
    abstain(&q);
    let (mut puts, mut first, mut again) = (Vec::new(), [Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
    for _ in 0..30 {
        let q = rng.vector(DIM);
        puts.push(put(&mut rng));
        first[0].push(session(&q));
        again[0].push(session(&q));
        puts.push(put(&mut rng));
        first[1].push(abstain(&q));
        again[1].push(abstain(&q));
    }
    report(&format!("put with context, {n} memories"), puts);
    for (kind, (first, again)) in ["session", "abstention"].iter().zip(first.into_iter().zip(again)) {
        report(&format!("{kind} search right after a put"), first);
        report(&format!("{kind} search again"), again);
    }
}

fn remember<B: StorageBackend>(db: &KibanOmega<B>, n: usize, dim: usize, mixed: bool) -> Vec<MemoryId> {
    let mut rng = Rng(11);
    (0..n)
        .map(|i| {
            let (t, e) = (text(i, &mut rng), rng.vector(dim));
            let importance = if mixed { 1.0 + 1e6 * f64::from(rng.unit()) } else { 1.0 };
            db.put_memory_cognitive(1, &t, &e, &[], 1e-9, importance, i as f64, None).unwrap().0
        })
        .collect()
}

fn embed(n: usize) {
    const DIM: usize = 128;
    let mut rng = Rng(13);
    let new: Vec<_> = (0..n).map(|_| rng.vector(DIM)).collect();
    let set = |ids: &[MemoryId]| -> Vec<(MemoryId, &[f32])> {
        ids.iter().zip(&new).map(|(id, e)| (*id, &e[..])).collect()
    };

    let dir = Dir::new("embed");
    let db = KibanOmega::open(&dir.0, KibanOmegaOptions::default()).unwrap();
    let ids = remember(&db, n, DIM, false);
    db.sync_all().unwrap();
    let (t, changed) = us(|| db.set_embeddings(1, &set(&ids)).unwrap());
    assert_eq!(changed, n);
    report(&format!("set_embeddings, all of {n}"), vec![t]);
    let one = (0..20).map(|i| us(|| db.set_embeddings(1, &set(&ids[i..=i])).unwrap()).0).collect();
    report(&format!("set_embeddings, one of {n}"), one);

    // The new records are durable by then, and few of the deletes of the old ones are.
    let backend = Arc::new(SimBackend::new(4));
    let opts = KibanOmegaOptions { num_lanes: 4, ..Default::default() };
    let db = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
    let ids = remember(&db, n, DIM, false);
    db.sync_all().unwrap();
    assert_eq!(db.set_embeddings(1, &set(&ids)).unwrap(), n);
    let crashed = Arc::new(backend.crash_and_reboot(1));
    drop(db);
    let (t, db) = us(|| KibanOmega::open_with_backend(crashed, opts).unwrap());
    assert_eq!(db.embedding_dims().len(), n);
    report(&format!("reopen after a power cut in that, {n}"), vec![t]);
}

/// With `mixed`, importance has nothing to do with age. Else the newest memories are the most
/// important ones, and deletes also empty the list of recent memories, which keeps 18.
fn delete(n: usize, mixed: bool) {
    let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(16)), KibanOmegaOptions::default()).unwrap();
    remember(&db, n, 0, mixed);
    let all = (0..115)
        .map(|i| {
            let top = db.top_important(1, 10);
            let id = db.memory_id_at(top[i % 10].locator).unwrap();
            let (t, tok) = us(|| db.delete_memory(1, id).unwrap());
            assert!(tok.is_some());
            t
        })
        .collect();
    let which = if mixed { "" } else { ", also the newest" };
    report(&format!("delete one of the top 10 of {n}{which}"), all);
}

fn put(n: usize) {
    for (agents, order) in [(1, "rising"), (1, "random"), (1000, "rising")] {
        let opts = KibanOmegaOptions::default();
        let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(16)), opts).unwrap();
        let mut rng = Rng(17);
        let start = Instant::now();
        for i in 0..n {
            let when = if order == "rising" { i as u64 } else { rng.next() % 1_000_000 };
            db.put_new(i as u32 % agents, 1.0, when as f64, b"a memory of forty bytes, more or less...").unwrap();
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / n as f64;
        println!("put_new, {agents} agents, importance {order:<34} {ns:>8.1} ns each  n {n}");
    }
}

/// Points in 40 groups, with radii from 0.5 to 4.5.
fn band(n: usize, dim: usize) {
    let mut rng = Rng(19);
    let centers: Vec<_> = (0..40).map(|_| rng.vector(dim)).collect();
    let mut points: Vec<(u64, Vec<f32>, f32)> = (0..n as u64)
        .map(|id| {
            let c = &centers[rng.next() as usize % centers.len()];
            let v = rng.vector(dim).iter().zip(c).map(|(x, c)| c + 0.7 * x).collect();
            (id, v, 0.5 + 4.0 * rng.unit())
        })
        .collect();
    for order in ["mixed", "by radius"] {
        if order == "by radius" {
            points.sort_by(|a, b| a.2.total_cmp(&b.2));
        }
        let mut idx = HyperbolicIndex::new(HyperbolicConfig::new(dim));
        let (t, ()) = us(|| points.iter().for_each(|(id, v, r)| idx.insert_tangent(*id, v, Some(*r))));
        println!("band: {n} x {dim}, inserted {order}: {:.2} us per insert", t / n as f64);
        // Asks for so many that every candidate is compared exactly, whatever the index does.
        for part in [0.001, 0.01, 0.05, 0.07, 0.09, 0.2, 0.5] {
            let (mut times, mut right, mut wanted) = (Vec::new(), 0, 0);
            for _ in 0..60 {
                let (_, v, r) = &points[rng.next() as usize % n];
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                let q: Vec<f32> = v.iter().zip(rng.vector(dim)).map(|(x, e)| (x + 0.3 * e) * r / norm).collect();
                let (q0, qs) = kiban_omega::vector::hyperbolic::exp_map_origin(&q, 1.0);
                let low = (r - 2.0 * part).clamp(0.5, 4.5 - 4.0 * part);
                let high = low + 4.0 * part;
                let truth = idx.search_by_abstraction(q0, &qs, low, high, n);
                let (t, hits) = us(|| idx.search_by_abstraction(q0, &qs, low, high, 10));
                times.push(t);
                wanted += truth.len().min(10);
                right += hits.iter().filter(|h| truth.iter().take(10).any(|t| t.id == h.id)).count();
            }
            let recall = right as f64 / wanted as f64;
            report(&format!("  {:>4.1}% of the radii, recall@10 {recall:.3}", part * 100.0), times);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
    let on = |name: &str| args.is_empty() || args.iter().any(|a| a == name);
    if on("context") {
        context(10_000);
    }
    if on("embed") {
        embed(2_000);
    }
    if on("delete") {
        delete(10_000, true);
        delete(10_000, false);
    }
    if on("put") {
        put(400_000);
    }
    if on("band") {
        band(40_000, 128);
        band(40_000, 768);
    }
}

//! External Benchmark Suite — Concurrency & Cold Scale:
//! - W6: 8-Thread Concurrent Multi-Agent Mixed Workload (20% W / 30% ID / 25% Recent / 25% Decay)
//! - W7: True Cold > 4× LLC Scale (N = 500,000 records × 5,000 agents, ~160 MiB raw payload)
//!   with isolated per-engine subprocess Peak RSS (`VmHWM`) and 100% payload verification.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use heed::byteorder::BigEndian;
use heed::types::{Bytes, U64};
use heed::{Database, EnvFlags, EnvOpenOptions};
use kiban::db::{Kiban, KibanOptions, SharedKiban, WriteBatch};
use kiban_omega::algebra::JoinSemilattice;
use kiban_omega::compress::LangCodec;
use kiban_omega::crystal::DecayNamespace;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::CausalTokenVec;
use rusqlite::{Connection, params};

const W6_THREADS: usize = 8;
const W6_AGENTS_PER_THREAD: usize = 100;
const W6_SEED_PER_AGENT: usize = 12;
const W6_OPS_PER_THREAD: usize = 1_000;

const W7_RECORDS: usize = 500_000;
const W7_AGENTS: usize = 5_000;
const W7_QUERIES: usize = 50_000;

fn collect_corpus_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && (name == "target" || name == ".git")
        {
            continue;
        }
        if p.is_dir() {
            collect_corpus_files(&p, out);
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str())
            && (ext == "md" || ext == "rs")
        {
            out.push(p);
        }
    }
}

fn chunk_files(files: &[PathBuf]) -> Vec<Vec<u8>> {
    let mut records = Vec::new();
    for path in files {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor + 128 <= bytes.len() {
            let take = (bytes.len() - cursor).min(320);
            records.push(bytes[cursor..cursor + take].to_vec());
            cursor += take;
        }
    }
    records
}

fn load_corpus() -> (Vec<Vec<u8>>, LangCodec) {
    let mut files = Vec::new();
    collect_corpus_files(Path::new("."), &mut files);
    collect_corpus_files(Path::new("../kiban"), &mut files);
    files.sort();
    let (train_f, eval_f): (Vec<_>, Vec<_>) = files
        .into_iter()
        .enumerate()
        .partition(|(i, _)| i % 2 == 0);
    let train_recs = chunk_files(&train_f.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
    let eval_recs = chunk_files(&eval_f.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
    let lang = LangCodec::train(train_recs.iter().map(Vec::as_slice));
    (eval_recs, lang)
}

fn percentiles_us(samples: &mut [u64]) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n / 2] as f64 / 1e3,
        samples[(n * 99) / 100] as f64 / 1e3,
        samples[(n * 999) / 1000] as f64 / 1e3,
    )
}

fn dir_size_mb(dir: &Path) -> f64 {
    let bytes: u64 = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    bytes as f64 / 1e6
}

fn peak_rss_mb() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

#[inline]
fn kiban_id_key(id: u64) -> [u8; 10] {
    let mut k = [0u8; 10];
    k[0] = b'i';
    k[1] = b':';
    k[2..10].copy_from_slice(&id.to_be_bytes());
    k
}

#[inline]
fn kiban_rec_key(agent: u32, seq: u64) -> [u8; 14] {
    let mut k = [0u8; 14];
    k[0] = b'r';
    k[1] = b':';
    k[2..6].copy_from_slice(&agent.to_be_bytes());
    k[6..14].copy_from_slice(&(!seq).to_be_bytes());
    k
}

#[inline]
fn kiban_rank_key(agent: u32, rank: u64, seq: u64) -> [u8; 22] {
    let mut k = [0u8; 22];
    k[0] = b'd';
    k[1] = b':';
    k[2..6].copy_from_slice(&agent.to_be_bytes());
    k[6..14].copy_from_slice(&(!rank).to_be_bytes());
    k[14..22].copy_from_slice(&seq.to_be_bytes());
    k
}

#[inline]
fn lmdb_rec_key(agent: u32, seq: u64) -> [u8; 12] {
    let mut k = [0u8; 12];
    k[0..4].copy_from_slice(&agent.to_be_bytes());
    k[4..12].copy_from_slice(&(!seq).to_be_bytes());
    k
}

#[inline]
fn lmdb_rank_key(agent: u32, rank: u64, seq: u64) -> [u8; 20] {
    let mut k = [0u8; 20];
    k[0..4].copy_from_slice(&agent.to_be_bytes());
    k[4..12].copy_from_slice(&(!rank).to_be_bytes());
    k[12..20].copy_from_slice(&seq.to_be_bytes());
    k
}

struct W6Result {
    name: &'static str,
    agg_kops: f64,
    w_p50: f64,
    w_p99: f64,
    w_p999: f64,
    r_p50: f64,
    r_p99: f64,
    r_p999: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--w7-engine" {
        let (eval_recs, lang) = load_corpus();
        run_w7_worker(&args[2], &eval_recs, lang);
        return;
    }

    let (eval_recs, lang) = load_corpus();
    let base_dir = PathBuf::from(format!("target/concurrency_scale_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    println!(
        "=== W6: 8-Thread Concurrent Multi-Agent Showdown ({} threads × {} mixed ops, 20% W / 30% ID / 25% Rec / 25% Dec, Real NVMe) ===",
        W6_THREADS, W6_OPS_PER_THREAD
    );
    let w6_results = [
        run_w6_kiban_omega(&base_dir, &eval_recs, lang.clone()),
        run_w6_kiban_v2(&base_dir, &eval_recs),
        run_w6_sqlite(&base_dir, &eval_recs, false),
        run_w6_sqlite(&base_dir, &eval_recs, true),
        run_w6_lmdb(&base_dir, &eval_recs, false),
        run_w6_lmdb(&base_dir, &eval_recs, true),
    ];

    println!(
        "\n{:<34} | {:>10} | {:>23} | {:>23}",
        "Engine", "Agg kops/s", "Write p50/p99/p999 us", "Read p50/p99/p999 us"
    );
    println!("{}", "-".repeat(100));
    for r in &w6_results {
        println!(
            "{:<34} | {:10.1} | {:7.1}/{:7.1}/{:7.1} | {:7.2}/{:7.2}/{:7.2}",
            r.name, r.agg_kops, r.w_p50, r.w_p99, r.w_p999, r.r_p50, r.r_p99, r.r_p999
        );
    }

    let _ = fs::remove_dir_all(&base_dir);

    println!(
        "\n=== W7: True Cold > 4× LLC Scale Showdown (N = {W7_RECORDS}, {W7_AGENTS} agents, ~159 MiB raw > 24 MiB LLC, isolated Peak RSS) ==="
    );
    println!(
        "\n{:<32} | {:>19} | {:>19} | {:>19} | {:>8} | {:>17}",
        "Engine",
        "W7-ID p50/99/999",
        "W7-Rec p50/99/999",
        "W7-Dec p50/99/999",
        "RSS MB",
        "Disk MB (Cold)"
    );
    println!("{}", "-".repeat(128));

    let exe = std::env::current_exe().unwrap();
    for engine in ["omega", "kiban_v2", "sqlite", "lmdb"] {
        let out = Command::new(&exe)
            .arg("--w7-engine")
            .arg(engine)
            .output()
            .expect("spawn w7 worker");
        assert!(
            out.status.success(),
            "w7 worker {engine} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        print!("{}", String::from_utf8_lossy(&out.stdout));
    }
}

// ============================================================================
// W6 — 8-Thread Concurrent Multi-Agent Showdown
// ============================================================================

fn run_w6_kiban_omega(base_dir: &Path, eval_recs: &[Vec<u8>], lang: LangCodec) -> W6Result {
    let dir = base_dir.join("w6_omega");
    let opts = KibanOmegaOptions {
        num_lanes: W6_THREADS,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(2),
        arena_capacity: 4 * 1024 * 1024,
        decay_half_life_secs: 86_400.0 * 7.0,
        pk_slice_bytes: 256 * 1024,
        enable_dedup: true,
        lang_codec: Some(lang),
        compression_policy: CompressionPolicy::HotRawColdRans,
        ..KibanOmegaOptions::default()
    };
    let db = Arc::new(KibanOmega::open(&dir, opts).unwrap());
    let recs = Arc::new(eval_recs.to_vec());

    // Seed 800 agents × 12 memories across 8 shards
    let mut per_thread_ids: Vec<Vec<(MemoryId, usize)>> = (0..W6_THREADS).map(|_| Vec::new()).collect();
    for (tid, slot) in per_thread_ids.iter_mut().enumerate() {
        for a in 0..W6_AGENTS_PER_THREAD {
            let agent = (tid + a * W6_THREADS) as u32;
            for s in 0..W6_SEED_PER_AGENT {
                let ridx = (agent as usize * 31 + s) % recs.len();
                let (id, _) = db
                    .put_new(agent, 1.0 + (s as f64), 1000.0 + (s as f64) * 10.0, &recs[ridx])
                    .unwrap();
                slot.push((id, ridx));
            }
        }
    }
    db.sync_all().unwrap();

    let barrier = Arc::new(Barrier::new(W6_THREADS));
    let mut handles = Vec::new();
    let t_start = Instant::now();
    for (tid, mut my_ids) in per_thread_ids.into_iter().enumerate() {
        let db_c = Arc::clone(&db);
        let recs_c = Arc::clone(&recs);
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut w_lat = Vec::with_capacity(W6_OPS_PER_THREAD / 4);
            let mut r_lat = Vec::with_capacity(W6_OPS_PER_THREAD);
            let mut causal = CausalTokenVec::bottom();
            bar.wait();
            let t0 = Instant::now();
            for op in 0..W6_OPS_PER_THREAD {
                let agent = (tid + (op % W6_AGENTS_PER_THREAD) * W6_THREADS) as u32;
                let bucket = op % 20;
                if bucket < 4 {
                    // 20% writes (Light-Cone durable)
                    let ridx = (tid * 1009 + op) % recs_c.len();
                    let t = Instant::now();
                    let (id, tok) = db_c
                        .put_new(agent, 1.0 + (op % 50) as f64, 5000.0 + op as f64, &recs_c[ridx])
                        .unwrap();
                    w_lat.push(t.elapsed().as_nanos() as u64);
                    causal.record_token(tok);
                    my_ids.push((id, ridx));
                } else if bucket < 10 {
                    // 30% get_id
                    let (id, ridx) = my_ids[(op * 7919) % my_ids.len()];
                    let t = Instant::now();
                    let got = db_c.get_id(id).unwrap().unwrap();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(got, recs_c[ridx]);
                } else if bucket < 15 {
                    // 25% recent_for_agent(10)
                    let t = Instant::now();
                    let res = db_c.recent_for_agent(agent, 10);
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(res.len(), 10);
                } else {
                    // 25% top_important(10)
                    let t = Instant::now();
                    let res = db_c.top_important(agent, 10);
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(res.len(), 10);
                }
            }
            let _ = db_c.output_gate(&causal, || ());
            (t0.elapsed(), w_lat, r_lat)
        }));
    }

    let mut all_w = Vec::new();
    let mut all_r = Vec::new();
    let mut max_dur = Duration::ZERO;
    for h in handles {
        let (d, w, r) = h.join().unwrap();
        if d > max_dur {
            max_dur = d;
        }
        all_w.extend(w);
        all_r.extend(r);
    }
    let _ = t_start;
    let total_ops = (W6_THREADS * W6_OPS_PER_THREAD) as f64;
    let (w50, w99, w999) = percentiles_us(&mut all_w);
    let (r50, r99, r999) = percentiles_us(&mut all_r);
    W6Result {
        name: "KibanOmega (LC, 8-shard HotRaw)",
        agg_kops: (total_ops / max_dur.as_secs_f64()) / 1e3,
        w_p50: w50,
        w_p99: w99,
        w_p999: w999,
        r_p50: r50,
        r_p99: r99,
        r_p999: r999,
    }
}

fn run_w6_kiban_v2(base_dir: &Path, eval_recs: &[Vec<u8>]) -> W6Result {
    let dir = base_dir.join("w6_kiban_v2");
    let opts = KibanOptions::agent_memory(6);
    let db = SharedKiban::open_with_options(&dir, opts).unwrap();
    let recs = Arc::new(eval_recs.to_vec());
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);

    let mut per_thread_ids: Vec<Vec<(u64, usize)>> = (0..W6_THREADS).map(|_| Vec::new()).collect();
    let mut seq = 1u64;
    let mut batch = WriteBatch::new();
    for (tid, slot) in per_thread_ids.iter_mut().enumerate() {
        for a in 0..W6_AGENTS_PER_THREAD {
            let agent = (tid + a * W6_THREADS) as u32;
            for s in 0..W6_SEED_PER_AGENT {
                let ridx = (agent as usize * 31 + s) % recs.len();
                let rk = ns.rank_key(1.0 + s as f64, 1000.0 + s as f64 * 10.0).0;
                batch.put(kiban_id_key(seq), recs[ridx].as_slice());
                batch.put(kiban_rec_key(agent, seq), seq.to_le_bytes());
                batch.put(kiban_rank_key(agent, rk, seq), seq.to_le_bytes());
                slot.push((seq, ridx));
                seq += 1;
            }
        }
    }
    db.write_durable(batch).unwrap();

    let barrier = Arc::new(Barrier::new(W6_THREADS));
    let mut handles = Vec::new();
    for (tid, mut my_ids) in per_thread_ids.into_iter().enumerate() {
        let db_c = db.clone();
        let recs_c = Arc::clone(&recs);
        let bar = Arc::clone(&barrier);
        let mut local_seq = 100_000u64 + (tid as u64) * 10_000;
        handles.push(thread::spawn(move || {
            let mut w_lat = Vec::with_capacity(W6_OPS_PER_THREAD / 4);
            let mut r_lat = Vec::with_capacity(W6_OPS_PER_THREAD);
            bar.wait();
            let t0 = Instant::now();
            for op in 0..W6_OPS_PER_THREAD {
                let agent = (tid + (op % W6_AGENTS_PER_THREAD) * W6_THREADS) as u32;
                let bucket = op % 20;
                if bucket < 4 {
                    let ridx = (tid * 1009 + op) % recs_c.len();
                    let rk = ns.rank_key(1.0 + (op % 50) as f64, 5000.0 + op as f64).0;
                    let id = local_seq;
                    local_seq += 1;
                    let mut b = WriteBatch::new();
                    b.put(kiban_id_key(id), recs_c[ridx].as_slice());
                    b.put(kiban_rec_key(agent, id), id.to_le_bytes());
                    b.put(kiban_rank_key(agent, rk, id), id.to_le_bytes());
                    let t = Instant::now();
                    db_c.write_durable(b).unwrap();
                    w_lat.push(t.elapsed().as_nanos() as u64);
                    my_ids.push((id, ridx));
                } else if bucket < 10 {
                    let (id, ridx) = my_ids[(op * 7919) % my_ids.len()];
                    let t = Instant::now();
                    let got = db_c.get(kiban_id_key(id)).unwrap().unwrap();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(got, recs_c[ridx]);
                } else if bucket < 15 {
                    let start = kiban_rec_key(agent, u64::MAX);
                    let end = kiban_rec_key(agent, 0);
                    let t = Instant::now();
                    let snap = db_c.snapshot().unwrap();
                    let cnt = snap.range(start.as_slice(), end.as_slice()).take(10).count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                } else {
                    let start = kiban_rank_key(agent, u64::MAX, 0);
                    let end = kiban_rank_key(agent, 0, u64::MAX);
                    let t = Instant::now();
                    let snap = db_c.snapshot().unwrap();
                    let cnt = snap.range(start.as_slice(), end.as_slice()).take(10).count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                }
            }
            (t0.elapsed(), w_lat, r_lat)
        }));
    }

    let mut all_w = Vec::new();
    let mut all_r = Vec::new();
    let mut max_dur = Duration::ZERO;
    for h in handles {
        let (d, w, r) = h.join().unwrap();
        if d > max_dur {
            max_dur = d;
        }
        all_w.extend(w);
        all_r.extend(r);
    }
    let total_ops = (W6_THREADS * W6_OPS_PER_THREAD) as f64;
    let (w50, w99, w999) = percentiles_us(&mut all_w);
    let (r50, r99, r999) = percentiles_us(&mut all_r);
    W6Result {
        name: "Kiban v2 (SharedKiban, durable)",
        agg_kops: (total_ops / max_dur.as_secs_f64()) / 1e3,
        w_p50: w50,
        w_p99: w99,
        w_p999: w999,
        r_p50: r50,
        r_p99: r99,
        r_p999: r999,
    }
}

fn run_w6_sqlite(base_dir: &Path, eval_recs: &[Vec<u8>], full_sync: bool) -> W6Result {
    let dir = base_dir.join(if full_sync { "w6_sqlite_full" } else { "w6_sqlite_norm" });
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("bench.db");
    let sync_pragma = if full_sync { "FULL" } else { "NORMAL" };

    let setup_conn = move |p: &Path| -> Connection {
        let c = Connection::open(p).unwrap();
        c.execute_batch(&format!(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous={sync_pragma}; PRAGMA busy_timeout=10000; PRAGMA mmap_size=268435456;"
        ))
        .unwrap();
        c
    };

    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut per_thread_ids: Vec<Vec<(i64, usize)>> = (0..W6_THREADS).map(|_| Vec::new()).collect();
    {
        let mut conn = setup_conn(&db_path);
        conn.execute_batch(
            "CREATE TABLE mem (id INTEGER PRIMARY KEY, agent INTEGER NOT NULL, ts REAL NOT NULL, rank INTEGER NOT NULL, val BLOB NOT NULL);
             CREATE INDEX idx_recent ON mem(agent, ts DESC);
             CREATE INDEX idx_rank ON mem(agent, rank DESC);",
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let mut stmt = tx
            .prepare("INSERT INTO mem (id, agent, ts, rank, val) VALUES (?1, ?2, ?3, ?4, ?5)")
            .unwrap();
        let mut id = 1i64;
        for (tid, slot) in per_thread_ids.iter_mut().enumerate() {
            for a in 0..W6_AGENTS_PER_THREAD {
                let agent = (tid + a * W6_THREADS) as i64;
                for s in 0..W6_SEED_PER_AGENT {
                    let ridx = (agent as usize * 31 + s) % eval_recs.len();
                    let rk = ns.rank_key(1.0 + s as f64, 1000.0 + s as f64 * 10.0).0 as i64;
                    stmt.execute(params![id, agent, 1000.0 + s as f64 * 10.0, rk, eval_recs[ridx].as_slice()])
                        .unwrap();
                    slot.push((id, ridx));
                    id += 1;
                }
            }
        }
        drop(stmt);
        tx.commit().unwrap();
    }

    let recs = Arc::new(eval_recs.to_vec());
    let barrier = Arc::new(Barrier::new(W6_THREADS));
    let mut handles = Vec::new();
    for (tid, mut my_ids) in per_thread_ids.into_iter().enumerate() {
        let p = db_path.clone();
        let recs_c = Arc::clone(&recs);
        let bar = Arc::clone(&barrier);
        let mut local_id = 100_000i64 + (tid as i64) * 10_000;
        handles.push(thread::spawn(move || {
            let conn = setup_conn(&p);
            let mut ins = conn
                .prepare("INSERT INTO mem (id, agent, ts, rank, val) VALUES (?1, ?2, ?3, ?4, ?5)")
                .unwrap();
            let mut get_id = conn.prepare("SELECT val FROM mem WHERE id = ?1").unwrap();
            let mut get_rec = conn
                .prepare("SELECT id FROM mem WHERE agent = ?1 ORDER BY ts DESC LIMIT 10")
                .unwrap();
            let mut get_dec = conn
                .prepare("SELECT id FROM mem WHERE agent = ?1 ORDER BY rank DESC LIMIT 10")
                .unwrap();

            let mut w_lat = Vec::with_capacity(W6_OPS_PER_THREAD / 4);
            let mut r_lat = Vec::with_capacity(W6_OPS_PER_THREAD);
            bar.wait();
            let t0 = Instant::now();
            for op in 0..W6_OPS_PER_THREAD {
                let agent = (tid + (op % W6_AGENTS_PER_THREAD) * W6_THREADS) as i64;
                let bucket = op % 20;
                if bucket < 4 {
                    let ridx = (tid * 1009 + op) % recs_c.len();
                    let rk = ns.rank_key(1.0 + (op % 50) as f64, 5000.0 + op as f64).0 as i64;
                    let id = local_id;
                    local_id += 1;
                    let t = Instant::now();
                    ins.execute(params![id, agent, 5000.0 + op as f64, rk, recs_c[ridx].as_slice()])
                        .unwrap();
                    w_lat.push(t.elapsed().as_nanos() as u64);
                    my_ids.push((id, ridx));
                } else if bucket < 10 {
                    let (id, ridx) = my_ids[(op * 7919) % my_ids.len()];
                    let t = Instant::now();
                    let got: Vec<u8> = get_id.query_row(params![id], |row| row.get(0)).unwrap();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(got, recs_c[ridx]);
                } else if bucket < 15 {
                    let t = Instant::now();
                    let cnt = get_rec.query_map(params![agent], |row| row.get::<_, i64>(0)).unwrap().count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                } else {
                    let t = Instant::now();
                    let cnt = get_dec.query_map(params![agent], |row| row.get::<_, i64>(0)).unwrap().count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                }
            }
            (t0.elapsed(), w_lat, r_lat)
        }));
    }

    let mut all_w = Vec::new();
    let mut all_r = Vec::new();
    let mut max_dur = Duration::ZERO;
    for h in handles {
        let (d, w, r) = h.join().unwrap();
        if d > max_dur {
            max_dur = d;
        }
        all_w.extend(w);
        all_r.extend(r);
    }
    let total_ops = (W6_THREADS * W6_OPS_PER_THREAD) as f64;
    let (w50, w99, w999) = percentiles_us(&mut all_w);
    let (r50, r99, r999) = percentiles_us(&mut all_r);
    W6Result {
        name: if full_sync {
            "SQLite WAL (8-conn, sync=FULL)"
        } else {
            "SQLite WAL (8-conn, sync=NORMAL)"
        },
        agg_kops: (total_ops / max_dur.as_secs_f64()) / 1e3,
        w_p50: w50,
        w_p99: w99,
        w_p999: w999,
        r_p50: r50,
        r_p99: r99,
        r_p999: r999,
    }
}

fn run_w6_lmdb(base_dir: &Path, eval_recs: &[Vec<u8>], durable_sync: bool) -> W6Result {
    let dir = base_dir.join(if durable_sync { "w6_lmdb_sync" } else { "w6_lmdb_nosync" });
    fs::create_dir_all(&dir).unwrap();
    let mut builder = EnvOpenOptions::new();
    builder.map_size(1024 * 1024 * 1024).max_dbs(4);
    if !durable_sync {
        unsafe {
            builder.flags(EnvFlags::NO_SYNC | EnvFlags::NO_META_SYNC);
        }
    }
    let env = unsafe { builder.open(&dir).unwrap() };
    let mut wtxn = env.write_txn().unwrap();
    let db_id: Database<U64<BigEndian>, Bytes> =
        env.create_database(&mut wtxn, Some("by_id")).unwrap();
    let db_rec: Database<Bytes, U64<BigEndian>> =
        env.create_database(&mut wtxn, Some("by_rec")).unwrap();
    let db_rank: Database<Bytes, U64<BigEndian>> =
        env.create_database(&mut wtxn, Some("by_rank")).unwrap();

    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut per_thread_ids: Vec<Vec<(u64, usize)>> = (0..W6_THREADS).map(|_| Vec::new()).collect();
    let mut seq = 1u64;
    for (tid, slot) in per_thread_ids.iter_mut().enumerate() {
        for a in 0..W6_AGENTS_PER_THREAD {
            let agent = (tid + a * W6_THREADS) as u32;
            for s in 0..W6_SEED_PER_AGENT {
                let ridx = (agent as usize * 31 + s) % eval_recs.len();
                let rk = ns.rank_key(1.0 + s as f64, 1000.0 + s as f64 * 10.0).0;
                db_id.put(&mut wtxn, &seq, eval_recs[ridx].as_slice()).unwrap();
                db_rec.put(&mut wtxn, &lmdb_rec_key(agent, seq), &seq).unwrap();
                db_rank.put(&mut wtxn, &lmdb_rank_key(agent, rk, seq), &seq).unwrap();
                slot.push((seq, ridx));
                seq += 1;
            }
        }
    }
    wtxn.commit().unwrap();

    let recs = Arc::new(eval_recs.to_vec());
    let barrier = Arc::new(Barrier::new(W6_THREADS));
    let mut handles = Vec::new();
    for (tid, mut my_ids) in per_thread_ids.into_iter().enumerate() {
        let env_c = env.clone();
        let recs_c = Arc::clone(&recs);
        let bar = Arc::clone(&barrier);
        let mut local_seq = 100_000u64 + (tid as u64) * 10_000;
        handles.push(thread::spawn(move || {
            let mut w_lat = Vec::with_capacity(W6_OPS_PER_THREAD / 4);
            let mut r_lat = Vec::with_capacity(W6_OPS_PER_THREAD);
            bar.wait();
            let t0 = Instant::now();
            for op in 0..W6_OPS_PER_THREAD {
                let agent = (tid + (op % W6_AGENTS_PER_THREAD) * W6_THREADS) as u32;
                let bucket = op % 20;
                if bucket < 4 {
                    let ridx = (tid * 1009 + op) % recs_c.len();
                    let rk = ns.rank_key(1.0 + (op % 50) as f64, 5000.0 + op as f64).0;
                    let id = local_seq;
                    local_seq += 1;
                    let t = Instant::now();
                    let mut wt = env_c.write_txn().unwrap();
                    db_id.put(&mut wt, &id, recs_c[ridx].as_slice()).unwrap();
                    db_rec.put(&mut wt, &lmdb_rec_key(agent, id), &id).unwrap();
                    db_rank.put(&mut wt, &lmdb_rank_key(agent, rk, id), &id).unwrap();
                    wt.commit().unwrap();
                    w_lat.push(t.elapsed().as_nanos() as u64);
                    my_ids.push((id, ridx));
                } else if bucket < 10 {
                    let (id, ridx) = my_ids[(op * 7919) % my_ids.len()];
                    let t = Instant::now();
                    let rt = env_c.read_txn().unwrap();
                    let got = db_id.get(&rt, &id).unwrap().unwrap().to_vec();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(got, recs_c[ridx]);
                } else if bucket < 15 {
                    let prefix = agent.to_be_bytes();
                    let t = Instant::now();
                    let rt = env_c.read_txn().unwrap();
                    let cnt = db_rec.prefix_iter(&rt, &prefix).unwrap().take(10).count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                } else {
                    let prefix = agent.to_be_bytes();
                    let t = Instant::now();
                    let rt = env_c.read_txn().unwrap();
                    let cnt = db_rank.prefix_iter(&rt, &prefix).unwrap().take(10).count();
                    r_lat.push(t.elapsed().as_nanos() as u64);
                    assert_eq!(cnt, 10);
                }
            }
            (t0.elapsed(), w_lat, r_lat)
        }));
    }

    let mut all_w = Vec::new();
    let mut all_r = Vec::new();
    let mut max_dur = Duration::ZERO;
    for h in handles {
        let (d, w, r) = h.join().unwrap();
        if d > max_dur {
            max_dur = d;
        }
        all_w.extend(w);
        all_r.extend(r);
    }
    let total_ops = (W6_THREADS * W6_OPS_PER_THREAD) as f64;
    let (w50, w99, w999) = percentiles_us(&mut all_w);
    let (r50, r99, r999) = percentiles_us(&mut all_r);
    W6Result {
        name: if durable_sync {
            "LMDB / heed (8-thread, SYNC)"
        } else {
            "LMDB / heed (8-thread, NO_SYNC)"
        },
        agg_kops: (total_ops / max_dur.as_secs_f64()) / 1e3,
        w_p50: w50,
        w_p99: w99,
        w_p999: w999,
        r_p50: r50,
        r_p99: r99,
        r_p999: r999,
    }
}

// ============================================================================
// W7 — True Cold > 4× LLC Scale (500,000 records × 5,000 agents, isolated RSS)
// ============================================================================

fn run_w7_worker(engine: &str, eval_recs: &[Vec<u8>], lang: LangCodec) {
    let dir = PathBuf::from(format!(
        "target/w7_{}_{}",
        engine,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);

    match engine {
        "omega" => {
            let opts = KibanOmegaOptions {
                num_lanes: 8,
                enable_parity: true,
                bg_flush_interval: Duration::from_millis(5),
                arena_capacity: 8 * 1024 * 1024,
                decay_half_life_secs: 86_400.0 * 7.0,
                pk_slice_bytes: 256 * 1024,
                enable_dedup: true,
                lang_codec: Some(lang),
                compression_policy: CompressionPolicy::HotRawColdRans,
                ..KibanOmegaOptions::default()
            };
            let db = KibanOmega::open(&dir, opts).unwrap();
            let mut ids = Vec::with_capacity(W7_RECORDS);
            for i in 0..W7_RECORDS {
                let agent = (i % W7_AGENTS) as u32;
                let rec = &eval_recs[i % eval_recs.len()];
                let (id, _) = db
                    .put_new(agent, 1.0 + (i * 37 % 100) as f64, (i as f64) * 10.0, rec)
                    .unwrap();
                ids.push(id);
            }
            db.sync_all().unwrap();

            let mut s_id = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let idx = (q * 104_729) % W7_RECORDS;
                let t = Instant::now();
                let got = db.get_id(ids[idx]).unwrap().unwrap();
                s_id.push(t.elapsed().as_nanos() as u64);
                assert_eq!(got, eval_recs[idx % eval_recs.len()]);
            }
            let mut s_rec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let t = Instant::now();
                let res = db.recent_for_agent(agent, 10);
                s_rec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(res.len(), 10);
            }
            let mut s_dec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let t = Instant::now();
                let res = db.top_important(agent, 10);
                s_dec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(res.len(), 10);
            }
            let hot_disk = dir_size_mb(&dir);
            let rss = peak_rss_mb();
            let rep = db.compact();
            assert!(rep.cold_compressed_records > 0 && rep.lthash_verified);
            let cold_disk = dir_size_mb(&dir);
            let (i50, i99, i999) = percentiles_us(&mut s_id);
            let (r50, r99, r999) = percentiles_us(&mut s_rec);
            let (d50, d99, d999) = percentiles_us(&mut s_dec);
            println!(
                "{:<32} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:8.1} | {:6.1} ({:6.1})",
                "KibanOmega (HotRawColdRans)",
                i50, i99, i999, r50, r99, r999, d50, d99, d999, rss, hot_disk, cold_disk
            );
        }
        "kiban_v2" => {
            let opts = KibanOptions::agent_memory(6);
            let mut db = Kiban::open_with_options(&dir, opts).unwrap();
            let mut batch = WriteBatch::new();
            for i in 0..W7_RECORDS {
                let id = (i + 1) as u64;
                let agent = (i % W7_AGENTS) as u32;
                let rec = &eval_recs[i % eval_recs.len()];
                let rk = ns.rank_key(1.0 + (i * 37 % 100) as f64, (i as f64) * 10.0).0;
                batch.put(kiban_id_key(id), rec.as_slice());
                batch.put(kiban_rec_key(agent, id), id.to_le_bytes());
                batch.put(kiban_rank_key(agent, rk, id), id.to_le_bytes());
                if batch.len() >= 3_000 {
                    db.write(batch).unwrap();
                    batch = WriteBatch::new();
                }
            }
            if !batch.is_empty() {
                db.write(batch).unwrap();
            }
            db.sync().unwrap();

            let mut s_id = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let idx = (q * 104_729) % W7_RECORDS;
                let id = (idx + 1) as u64;
                let t = Instant::now();
                let got = db.get(kiban_id_key(id)).unwrap().unwrap();
                s_id.push(t.elapsed().as_nanos() as u64);
                assert_eq!(got, eval_recs[idx % eval_recs.len()]);
            }
            let mut s_rec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let start = kiban_rec_key(agent, u64::MAX);
                let end = kiban_rec_key(agent, 0);
                let t = Instant::now();
                let cnt = db.range(start.as_slice(), end.as_slice()).take(10).count();
                s_rec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let mut s_dec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let start = kiban_rank_key(agent, u64::MAX, 0);
                let end = kiban_rank_key(agent, 0, u64::MAX);
                let t = Instant::now();
                let cnt = db.range(start.as_slice(), end.as_slice()).take(10).count();
                s_dec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let disk = dir_size_mb(&dir);
            let rss = peak_rss_mb();
            let (i50, i99, i999) = percentiles_us(&mut s_id);
            let (r50, r99, r999) = percentiles_us(&mut s_rec);
            let (d50, d99, d999) = percentiles_us(&mut s_dec);
            println!(
                "{:<32} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:8.1} | {:17.1}",
                "Kiban v2 (agent_memory)",
                i50, i99, i999, r50, r99, r999, d50, d99, d999, rss, disk
            );
        }
        "sqlite" => {
            let db_path = dir.join("bench.db");
            let mut conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA mmap_size=536870912;
                 CREATE TABLE mem (id INTEGER PRIMARY KEY, agent INTEGER NOT NULL, ts REAL NOT NULL, rank INTEGER NOT NULL, val BLOB NOT NULL);
                 CREATE INDEX idx_recent ON mem(agent, ts DESC);
                 CREATE INDEX idx_rank ON mem(agent, rank DESC);",
            )
            .unwrap();
            {
                let tx = conn.transaction().unwrap();
                let mut stmt = tx
                    .prepare("INSERT INTO mem (id, agent, ts, rank, val) VALUES (?1, ?2, ?3, ?4, ?5)")
                    .unwrap();
                for i in 0..W7_RECORDS {
                    let id = (i + 1) as i64;
                    let agent = (i % W7_AGENTS) as i64;
                    let rec = &eval_recs[i % eval_recs.len()];
                    let rk = ns.rank_key(1.0 + (i * 37 % 100) as f64, (i as f64) * 10.0).0 as i64;
                    stmt.execute(params![id, agent, (i as f64) * 10.0, rk, rec.as_slice()])
                        .unwrap();
                }
                drop(stmt);
                tx.commit().unwrap();
            }

            let mut get_id = conn.prepare("SELECT val FROM mem WHERE id = ?1").unwrap();
            let mut s_id = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let idx = (q * 104_729) % W7_RECORDS;
                let id = (idx + 1) as i64;
                let t = Instant::now();
                let got: Vec<u8> = get_id.query_row(params![id], |r| r.get(0)).unwrap();
                s_id.push(t.elapsed().as_nanos() as u64);
                assert_eq!(got, eval_recs[idx % eval_recs.len()]);
            }
            let mut get_rec = conn
                .prepare("SELECT id FROM mem WHERE agent = ?1 ORDER BY ts DESC LIMIT 10")
                .unwrap();
            let mut s_rec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as i64;
                let t = Instant::now();
                let cnt = get_rec.query_map(params![agent], |r| r.get::<_, i64>(0)).unwrap().count();
                s_rec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let mut get_dec = conn
                .prepare("SELECT id FROM mem WHERE agent = ?1 ORDER BY rank DESC LIMIT 10")
                .unwrap();
            let mut s_dec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as i64;
                let t = Instant::now();
                let cnt = get_dec.query_map(params![agent], |r| r.get::<_, i64>(0)).unwrap().count();
                s_dec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let disk = dir_size_mb(&dir);
            let rss = peak_rss_mb();
            let (i50, i99, i999) = percentiles_us(&mut s_id);
            let (r50, r99, r999) = percentiles_us(&mut s_rec);
            let (d50, d99, d999) = percentiles_us(&mut s_dec);
            println!(
                "{:<32} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:8.1} | {:17.1}",
                "SQLite WAL (mmap=512MB)",
                i50, i99, i999, r50, r99, r999, d50, d99, d999, rss, disk
            );
        }
        "lmdb" => {
            let mut builder = EnvOpenOptions::new();
            builder.map_size(2 * 1024 * 1024 * 1024).max_dbs(4);
            let env = unsafe { builder.open(&dir).unwrap() };
            let mut wtxn = env.write_txn().unwrap();
            let db_id: Database<U64<BigEndian>, Bytes> =
                env.create_database(&mut wtxn, Some("by_id")).unwrap();
            let db_rec: Database<Bytes, U64<BigEndian>> =
                env.create_database(&mut wtxn, Some("by_rec")).unwrap();
            let db_rank: Database<Bytes, U64<BigEndian>> =
                env.create_database(&mut wtxn, Some("by_rank")).unwrap();
            for i in 0..W7_RECORDS {
                let id = (i + 1) as u64;
                let agent = (i % W7_AGENTS) as u32;
                let rec = &eval_recs[i % eval_recs.len()];
                let rk = ns.rank_key(1.0 + (i * 37 % 100) as f64, (i as f64) * 10.0).0;
                db_id.put(&mut wtxn, &id, rec.as_slice()).unwrap();
                db_rec.put(&mut wtxn, &lmdb_rec_key(agent, id), &id).unwrap();
                db_rank.put(&mut wtxn, &lmdb_rank_key(agent, rk, id), &id).unwrap();
            }
            wtxn.commit().unwrap();

            let rtxn = env.read_txn().unwrap();
            let mut s_id = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let idx = (q * 104_729) % W7_RECORDS;
                let id = (idx + 1) as u64;
                let t = Instant::now();
                let got = db_id.get(&rtxn, &id).unwrap().unwrap().to_vec();
                s_id.push(t.elapsed().as_nanos() as u64);
                assert_eq!(got, eval_recs[idx % eval_recs.len()]);
            }
            let mut s_rec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let prefix = agent.to_be_bytes();
                let t = Instant::now();
                let cnt = db_rec.prefix_iter(&rtxn, &prefix).unwrap().take(10).count();
                s_rec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let mut s_dec = Vec::with_capacity(W7_QUERIES);
            for q in 0..W7_QUERIES {
                let agent = ((q * 7919) % W7_AGENTS) as u32;
                let prefix = agent.to_be_bytes();
                let t = Instant::now();
                let cnt = db_rank.prefix_iter(&rtxn, &prefix).unwrap().take(10).count();
                s_dec.push(t.elapsed().as_nanos() as u64);
                assert_eq!(cnt, 10);
            }
            let disk = dir_size_mb(&dir);
            let rss = peak_rss_mb();
            let (i50, i99, i999) = percentiles_us(&mut s_id);
            let (r50, r99, r999) = percentiles_us(&mut s_rec);
            let (d50, d99, d999) = percentiles_us(&mut s_dec);
            println!(
                "{:<32} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:5.2}/{:5.2}/{:6.2} | {:8.1} | {:17.1}",
                "LMDB / heed (2 GiB map)",
                i50, i99, i999, r50, r99, r999, d50, d99, d999, rss, disk
            );
        }
        other => panic!("unknown engine: {other}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

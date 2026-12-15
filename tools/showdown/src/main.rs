//! External Head-to-Head Showdown (`tools/showdown/`):
//! Races Unified `KibanOmega` (Light-Cone + Classic Sync) against fairly tuned:
//! - Kiban v2 (`KibanOptions::agent_memory`)
//! - SQLite (bundled, WAL + mmap_size=256MB + composite indexes, NORMAL & FULL sync)
//! - LMDB (`heed`, 1 GiB map, NO_SYNC & durable sync)
//!
//! Real NVMe + btrfs, real held-out natural-language corpus (N = 50,000 across 500 agents),
//! 100% payload verification, and full-population reopen verification.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use heed::types::{Bytes, U64};
use heed::{Database, EnvFlags, EnvOpenOptions};
use kiban::db::{Kiban, KibanOptions};
use kiban_omega::algebra::JoinSemilattice;
use kiban_omega::compress::LangCodec;
use kiban_omega::crystal::DecayNamespace;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::CausalTokenVec;
use rusqlite::{Connection, params};

const NUM_AGENTS: usize = 500;
const TOTAL_RECORDS: usize = 50_000;
const QUERIES: usize = 50_000;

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

fn percentiles_us(samples: &mut [u64]) -> (f64, f64, f64) {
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

struct ShowdownResult {
    name: &'static str,
    w1_ingest_kops: f64,
    w1_sync_p50_us: f64,
    w2_id_p50_us: f64,
    w2_id_p99_us: f64,
    w3_recent_p50_us: f64,
    w3_recent_p99_us: f64,
    w4_decay_p50_us: f64,
    w4_decay_p99_us: f64,
    disk_mb: f64,
    post_compact_disk_mb: Option<f64>,
    reopen_verified: usize,
}

fn main() {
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

    let base_dir = PathBuf::from(format!("target/showdown_nvme_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    println!(
        "=== External Head-to-Head Showdown (N = {TOTAL_RECORDS}, {NUM_AGENTS} agents, {QUERIES} queries/workload, Real NVMe + btrfs) ==="
    );
    println!("  Corpus: {} held-out real workspace chunks (avg {:.1} B)", eval_recs.len(), eval_recs.iter().map(Vec::len).sum::<usize>() as f64 / eval_recs.len() as f64);
    println!("  Note: system librocksdb not preinstalled on host; racing KibanOmega vs Kiban v2 vs SQLite (NORMAL & FULL) vs LMDB (NO_SYNC & SYNC).\n");

    let mut results = Vec::new();
    for r in [
        run_kiban_omega(&base_dir, &eval_recs, lang.clone(), CompressionPolicy::HotRawColdRans, false),
        run_kiban_omega(&base_dir, &eval_recs, lang.clone(), CompressionPolicy::InlineRans, false),
        run_kiban_omega(&base_dir, &eval_recs, lang, CompressionPolicy::HotRawColdRans, true),
        run_kiban_v2(&base_dir, &eval_recs),
        run_sqlite(&base_dir, &eval_recs, false),
        run_sqlite(&base_dir, &eval_recs, true),
        run_lmdb(&base_dir, &eval_recs, false),
        run_lmdb(&base_dir, &eval_recs, true),
    ] {
        results.push(r);
    }

    println!(
        "{:<34} | {:>10} | {:>10} | {:>13} | {:>13} | {:>13} | {:>15} | {:>8}",
        "Engine", "W1 kops/s", "W1 p50 us", "W2 ID p50/99", "W3 Rec p50/99", "W4 Dec p50/99", "Disk MB (Cold)", "Reopen"
    );
    println!("{}", "-".repeat(135));
    for r in &results {
        let disk_str = match r.post_compact_disk_mb {
            Some(c) => format!("{:5.2} ({:5.2})", r.disk_mb, c),
            None => format!("{:15.2}", r.disk_mb),
        };
        println!(
            "{:<34} | {:10.1} | {:10.1} | {:5.2}/{:6.2} | {:5.2}/{:6.2} | {:5.2}/{:6.2} | {:>15} | {:>8}",
            r.name,
            r.w1_ingest_kops,
            r.w1_sync_p50_us,
            r.w2_id_p50_us,
            r.w2_id_p99_us,
            r.w3_recent_p50_us,
            r.w3_recent_p99_us,
            r.w4_decay_p50_us,
            r.w4_decay_p99_us,
            disk_str,
            r.reopen_verified
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}

fn run_kiban_omega(
    base_dir: &Path,
    eval_recs: &[Vec<u8>],
    lang: LangCodec,
    policy: CompressionPolicy,
    classic_sync: bool,
) -> ShowdownResult {
    let tag = match (policy, classic_sync) {
        (CompressionPolicy::HotRawColdRans, false) => "omega_lc_hotraw",
        (CompressionPolicy::InlineRans, false) => "omega_lc_inline",
        (CompressionPolicy::HotRawColdRans, true) => "omega_sync_hotraw",
        (CompressionPolicy::InlineRans, true) => "omega_sync_inline",
    };
    let dir = base_dir.join(tag);
    let opts = KibanOmegaOptions {
        num_lanes: 4,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(2),
        arena_capacity: 8 * 1024 * 1024,
        decay_half_life_secs: 86_400.0 * 7.0,
        pk_slice_bytes: 256 * 1024,
        enable_dedup: true,
        lang_codec: Some(lang),
        compression_policy: policy,
        ..KibanOmegaOptions::default()
    };
    let db = KibanOmega::open(&dir, opts.clone()).unwrap();

    // W1: Insert 50,000 records
    let mut ids: Vec<MemoryId> = Vec::with_capacity(TOTAL_RECORDS);
    let mut w1_samples = Vec::with_capacity(200);
    let t_w1 = Instant::now();
    let mut causal = CausalTokenVec::bottom();
    for i in 0..TOTAL_RECORDS {
        let agent = (i % NUM_AGENTS) as u32;
        let rec = &eval_recs[i % eval_recs.len()];
        let s0 = 1.0 + ((i * 37 % 100) as f64);
        let ts = (i as f64) * 10.0;

        let t = Instant::now();
        let (id, tok) = db.put_new(agent, s0, ts, rec).unwrap();
        causal.record_token(tok);
        // Classic sync samples 100 real fdatasync commits; Light-Cone samples 200 put_new writes.
        if classic_sync && i < 100 {
            db.wal().flush_and_sync_lane(tok.lane_id).unwrap();
        }
        let sample_limit = if classic_sync { 100 } else { 200 };
        if i < sample_limit {
            w1_samples.push(t.elapsed().as_nanos() as u64);
        }
        ids.push(id);
    }
    db.sync_all().unwrap();
    let (_, _) = db.output_gate(&causal, || ());
    let w1_s = t_w1.elapsed().as_secs_f64();
    let (w1_p50, _, _) = percentiles_us(&mut w1_samples);

    // W2: 50,000 random recall by MemoryId (100% payload verified!)
    let mut w2_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let idx = (q * 7919) % TOTAL_RECORDS;
        let t = Instant::now();
        let got = db.get_id(ids[idx]).unwrap().unwrap();
        w2_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(got, eval_recs[idx % eval_recs.len()]);
    }
    let (w2_50, w2_99, _) = percentiles_us(&mut w2_samples);

    // W3: 50,000 newest-10 for agent
    let mut w3_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let t = Instant::now();
        let res = db.recent_for_agent(agent, 10);
        w3_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(res.len(), 10);
    }
    let (w3_50, w3_99, _) = percentiles_us(&mut w3_samples);

    // W4: 50,000 decaying top-10 importance
    let mut w4_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let t = Instant::now();
        let res = db.top_important(agent, 10);
        w4_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(res.len(), 10);
    }
    let (w4_50, w4_99, _) = percentiles_us(&mut w4_samples);

    let disk_mb = dir_size_mb(&dir);
    let mut post_compact_disk_mb = None;
    let mut extra_hot: Vec<(MemoryId, Vec<u8>)> = Vec::new();
    if policy == CompressionPolicy::HotRawColdRans {
        let rep = db.compact();
        assert!(rep.cold_compressed_records > 0 && rep.lthash_verified && rep.crc_combine_verified);
        post_compact_disk_mb = Some(dir_size_mb(&dir));
        // Append 100 post-compact hot-raw writes to verify mixed cold-rANS + hot-raw reopen!
        for j in 0..100usize {
            let rec = &eval_recs[j % eval_recs.len()];
            let (id, _) = db
                .put_new((j % NUM_AGENTS) as u32, 50.0, 999_999.0 + j as f64, rec)
                .unwrap();
            extra_hot.push((id, rec.clone()));
        }
        db.sync_all().unwrap();
    }
    drop(db);

    // Reopen full-population verification (including mixed cold-rANS + hot-raw after compact())!
    let db2 = KibanOmega::open(&dir, opts).unwrap();
    let mut verified = 0usize;
    for (idx, &id) in ids.iter().enumerate() {
        let got = db2.get_id(id).unwrap().unwrap();
        assert_eq!(got, eval_recs[idx % eval_recs.len()]);
        verified += 1;
    }
    for (id, expected) in &extra_hot {
        let got = db2.get_id(*id).unwrap().unwrap();
        assert_eq!(&got, expected);
    }

    ShowdownResult {
        name: match (policy, classic_sync) {
            (CompressionPolicy::HotRawColdRans, false) => "KibanOmega (LC, HotRawColdRans)",
            (CompressionPolicy::InlineRans, false) => "KibanOmega (LC, InlineRans)",
            (CompressionPolicy::HotRawColdRans, true) => "KibanOmega (Sync, HotRawColdRans)",
            (CompressionPolicy::InlineRans, true) => "KibanOmega (Sync, InlineRans)",
        },
        w1_ingest_kops: (TOTAL_RECORDS as f64 / w1_s) / 1e3,
        w1_sync_p50_us: w1_p50,
        w2_id_p50_us: w2_50,
        w2_id_p99_us: w2_99,
        w3_recent_p50_us: w3_50,
        w3_recent_p99_us: w3_99,
        w4_decay_p50_us: w4_50,
        w4_decay_p99_us: w4_99,
        disk_mb,
        post_compact_disk_mb,
        reopen_verified: verified,
    }
}

fn run_kiban_v2(base_dir: &Path, eval_recs: &[Vec<u8>]) -> ShowdownResult {
    let dir = base_dir.join("kiban_v2");
    // Prefix length 7: `r:<u32_be>:` or `d:<u32_be>:`
    let opts = KibanOptions::agent_memory(7);
    let mut db = Kiban::open_with_options(&dir, opts.clone()).unwrap();
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);

    let mut w1_samples = Vec::with_capacity(100);
    let t_w1 = Instant::now();
    for i in 0..TOTAL_RECORDS {
        let agent = (i % NUM_AGENTS) as u32;
        let rec = &eval_recs[i % eval_recs.len()];
        let s0 = 1.0 + ((i * 37 % 100) as f64);
        let ts = (i as f64) * 10.0;
        let rk = ns.rank_key(s0, ts).0;

        // Primary key by ID: `k:<u64_be>`
        let mut pk = [0u8; 10];
        pk[0..2].copy_from_slice(b"k:");
        pk[2..10].copy_from_slice(&(i as u64).to_be_bytes());

        // Reverse-timestamp recency index: `r:<agent_be>:<(!i)_be>` (7-byte prefix)
        let mut rec_k = [0u8; 15];
        rec_k[0..2].copy_from_slice(b"r:");
        rec_k[2..6].copy_from_slice(&agent.to_be_bytes());
        rec_k[6] = b':';
        rec_k[7..15].copy_from_slice(&(!(i as u64)).to_be_bytes());

        // Reverse-RankKey decay index: `d:<agent_be>:<(!rk)_be><i_be>`
        let mut dec_k = [0u8; 23];
        dec_k[0..2].copy_from_slice(b"d:");
        dec_k[2..6].copy_from_slice(&agent.to_be_bytes());
        dec_k[6] = b':';
        dec_k[7..15].copy_from_slice(&(!rk).to_be_bytes());
        dec_k[15..23].copy_from_slice(&(i as u64).to_be_bytes());

        let t = Instant::now();
        db.put(pk, rec).unwrap();
        db.put(rec_k, (i as u64).to_le_bytes()).unwrap();
        db.put(dec_k, (i as u64).to_le_bytes()).unwrap();
        if i < 100 {
            db.sync().unwrap();
            w1_samples.push(t.elapsed().as_nanos() as u64);
        }
    }
    db.sync().unwrap();
    let w1_s = t_w1.elapsed().as_secs_f64();
    let (w1_p50, _, _) = percentiles_us(&mut w1_samples);

    // W2: 50,000 point lookups by ID
    let mut w2_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let idx = (q * 7919) % TOTAL_RECORDS;
        let mut pk = [0u8; 10];
        pk[0..2].copy_from_slice(b"k:");
        pk[2..10].copy_from_slice(&(idx as u64).to_be_bytes());
        let t = Instant::now();
        let got = db.get(pk).unwrap().unwrap();
        w2_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(got, eval_recs[idx % eval_recs.len()]);
    }
    let (w2_50, w2_99, _) = percentiles_us(&mut w2_samples);

    // W3: 50,000 newest-10 for agent
    let mut w3_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let mut pfx = [0u8; 7];
        pfx[0..2].copy_from_slice(b"r:");
        pfx[2..6].copy_from_slice(&agent.to_be_bytes());
        pfx[6] = b':';
        let t = Instant::now();
        let res: Vec<u64> = db
            .prefix_values(&pfx, 10, |v| {
                Ok::<u64, kiban::db::DbError>(u64::from_le_bytes(v.try_into().unwrap()))
            })
            .unwrap();
        w3_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(res.len(), 10);
    }
    let (w3_50, w3_99, _) = percentiles_us(&mut w3_samples);

    // W4: 50,000 decaying top-10 (using fair indexed RankKey)
    let mut w4_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let mut pfx = [0u8; 7];
        pfx[0..2].copy_from_slice(b"d:");
        pfx[2..6].copy_from_slice(&agent.to_be_bytes());
        pfx[6] = b':';
        let t = Instant::now();
        let res: Vec<u64> = db
            .prefix_values(&pfx, 10, |v| {
                Ok::<u64, kiban::db::DbError>(u64::from_le_bytes(v.try_into().unwrap()))
            })
            .unwrap();
        w4_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(res.len(), 10);
    }
    let (w4_50, w4_99, _) = percentiles_us(&mut w4_samples);

    let disk_mb = dir_size_mb(&dir);
    drop(db);

    let db2 = Kiban::open_with_options(&dir, opts).unwrap();
    let mut verified = 0usize;
    for idx in 0..TOTAL_RECORDS {
        let mut pk = [0u8; 10];
        pk[0..2].copy_from_slice(b"k:");
        pk[2..10].copy_from_slice(&(idx as u64).to_be_bytes());
        let got = db2.get(pk).unwrap().unwrap();
        assert_eq!(got, eval_recs[idx % eval_recs.len()]);
        verified += 1;
    }

    ShowdownResult {
        name: "Kiban v2 (agent_memory)",
        w1_ingest_kops: (TOTAL_RECORDS as f64 / w1_s) / 1e3,
        w1_sync_p50_us: w1_p50,
        w2_id_p50_us: w2_50,
        w2_id_p99_us: w2_99,
        w3_recent_p50_us: w3_50,
        w3_recent_p99_us: w3_99,
        w4_decay_p50_us: w4_50,
        w4_decay_p99_us: w4_99,
        disk_mb,
        post_compact_disk_mb: None,
        reopen_verified: verified,
    }
}

fn run_sqlite(base_dir: &Path, eval_recs: &[Vec<u8>], sync_full: bool) -> ShowdownResult {
    let dir = base_dir.join(if sync_full { "sqlite_full" } else { "sqlite_normal" });
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("mem.db");

    let open_conn = || {
        let conn = Connection::open(&db_path).unwrap();
        let sync_pragma = if sync_full { "FULL" } else { "NORMAL" };
        conn.execute_batch(&format!(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = {sync_pragma};
             PRAGMA mmap_size = 268435456;
             PRAGMA cache_size = -65536;
             PRAGMA temp_store = MEMORY;"
        ))
        .unwrap();
        conn
    };

    let mut conn = open_conn();
    conn.execute_batch(
        "CREATE TABLE mem (
            id INTEGER PRIMARY KEY,
            agent INTEGER NOT NULL,
            ts INTEGER NOT NULL,
            rank INTEGER NOT NULL,
            val BLOB NOT NULL
         );
         CREATE INDEX idx_recent ON mem(agent, ts DESC);
         CREATE INDEX idx_decay  ON mem(agent, rank DESC);",
    )
    .unwrap();

    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut w1_samples = Vec::with_capacity(200);
    let t_w1 = Instant::now();

    // First 100 individual autocommit transactions (measuring per-tx durable latency),
    // then batched transactions of 1,000 for bulk ingest speed.
    for i in 0..100usize {
        let agent = (i % NUM_AGENTS) as i64;
        let rec = &eval_recs[i % eval_recs.len()];
        let s0 = 1.0 + ((i * 37 % 100) as f64);
        let rk = (ns.rank_key(s0, (i as f64) * 10.0).0 >> 1) as i64;
        let t = Instant::now();
        conn.execute(
            "INSERT INTO mem(id, agent, ts, rank, val) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![i as i64, agent, i as i64, rk, rec.as_slice()],
        )
        .unwrap();
        w1_samples.push(t.elapsed().as_nanos() as u64);
    }

    for chunk_start in (100..TOTAL_RECORDS).step_by(1_000) {
        let tx = conn.transaction().unwrap();
        {
            let mut stmt = tx
                .prepare_cached("INSERT INTO mem(id, agent, ts, rank, val) VALUES (?1, ?2, ?3, ?4, ?5)")
                .unwrap();
            for i in chunk_start..(chunk_start + 1_000).min(TOTAL_RECORDS) {
                let agent = (i % NUM_AGENTS) as i64;
                let rec = &eval_recs[i % eval_recs.len()];
                let s0 = 1.0 + ((i * 37 % 100) as f64);
                let rk = (ns.rank_key(s0, (i as f64) * 10.0).0 >> 1) as i64;
                stmt.execute(params![i as i64, agent, i as i64, rk, rec.as_slice()])
                    .unwrap();
            }
        }
        tx.commit().unwrap();
    }
    let w1_s = t_w1.elapsed().as_secs_f64();
    let (w1_p50, _, _) = percentiles_us(&mut w1_samples);

    // W2: 50,000 recall by ID
    let mut w2_samples = Vec::with_capacity(QUERIES);
    {
        let mut stmt = conn.prepare_cached("SELECT val FROM mem WHERE id = ?1").unwrap();
        for q in 0..QUERIES {
            let idx = (q * 7919) % TOTAL_RECORDS;
            let t = Instant::now();
            let got: Vec<u8> = stmt.query_row(params![idx as i64], |r| r.get(0)).unwrap();
            w2_samples.push(t.elapsed().as_nanos() as u64);
            assert_eq!(got, eval_recs[idx % eval_recs.len()]);
        }
    }
    let (w2_50, w2_99, _) = percentiles_us(&mut w2_samples);

    // W3: 50,000 newest-10 for agent
    let mut w3_samples = Vec::with_capacity(QUERIES);
    {
        let mut stmt = conn
            .prepare_cached("SELECT id FROM mem WHERE agent = ?1 ORDER BY ts DESC LIMIT 10")
            .unwrap();
        for q in 0..QUERIES {
            let agent = (q % NUM_AGENTS) as i64;
            let t = Instant::now();
            let rows: Vec<i64> = stmt
                .query_map(params![agent], |r| r.get(0))
                .unwrap()
                .map(|x| x.unwrap())
                .collect();
            w3_samples.push(t.elapsed().as_nanos() as u64);
            assert_eq!(rows.len(), 10);
        }
    }
    let (w3_50, w3_99, _) = percentiles_us(&mut w3_samples);

    // W4: 50,000 decaying top-10 (using fair composite RankKey index)
    let mut w4_samples = Vec::with_capacity(QUERIES);
    {
        let mut stmt = conn
            .prepare_cached("SELECT id FROM mem WHERE agent = ?1 ORDER BY rank DESC LIMIT 10")
            .unwrap();
        for q in 0..QUERIES {
            let agent = (q % NUM_AGENTS) as i64;
            let t = Instant::now();
            let rows: Vec<i64> = stmt
                .query_map(params![agent], |r| r.get(0))
                .unwrap()
                .map(|x| x.unwrap())
                .collect();
            w4_samples.push(t.elapsed().as_nanos() as u64);
            assert_eq!(rows.len(), 10);
        }
    }
    let (w4_50, w4_99, _) = percentiles_us(&mut w4_samples);

    let disk_mb = dir_size_mb(&dir);
    drop(conn);

    let conn2 = open_conn();
    let mut stmt = conn2.prepare("SELECT val FROM mem WHERE id = ?1").unwrap();
    let mut verified = 0usize;
    for idx in 0..TOTAL_RECORDS {
        let got: Vec<u8> = stmt.query_row(params![idx as i64], |r| r.get(0)).unwrap();
        assert_eq!(got, eval_recs[idx % eval_recs.len()]);
        verified += 1;
    }

    ShowdownResult {
        name: if sync_full {
            "SQLite WAL (sync=FULL)"
        } else {
            "SQLite WAL (sync=NORMAL)"
        },
        w1_ingest_kops: (TOTAL_RECORDS as f64 / w1_s) / 1e3,
        w1_sync_p50_us: w1_p50,
        w2_id_p50_us: w2_50,
        w2_id_p99_us: w2_99,
        w3_recent_p50_us: w3_50,
        w3_recent_p99_us: w3_99,
        w4_decay_p50_us: w4_50,
        w4_decay_p99_us: w4_99,
        disk_mb,
        post_compact_disk_mb: None,
        reopen_verified: verified,
    }
}

fn run_lmdb(base_dir: &Path, eval_recs: &[Vec<u8>], durable_sync: bool) -> ShowdownResult {
    let dir = base_dir.join(if durable_sync { "lmdb_sync" } else { "lmdb_nosync" });
    fs::create_dir_all(&dir).unwrap();

    let open_env = || {
        let mut builder = EnvOpenOptions::new();
        builder.map_size(1024 * 1024 * 1024).max_dbs(4);
        if !durable_sync {
            unsafe {
                builder.flags(EnvFlags::NO_SYNC);
            }
        }
        unsafe { builder.open(&dir) }.unwrap()
    };

    let env = open_env();
    let mut wtxn = env.write_txn().unwrap();
    let kv_db: Database<U64<heed::byteorder::BigEndian>, Bytes> =
        env.create_database(&mut wtxn, Some("kv")).unwrap();
    let rec_db: Database<Bytes, U64<heed::byteorder::BigEndian>> =
        env.create_database(&mut wtxn, Some("rec")).unwrap();
    let dec_db: Database<Bytes, U64<heed::byteorder::BigEndian>> =
        env.create_database(&mut wtxn, Some("dec")).unwrap();
    wtxn.commit().unwrap();

    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut w1_samples = Vec::with_capacity(200);
    let t_w1 = Instant::now();

    // First 100 individual transactions (measuring per-tx latency)
    for i in 0..100usize {
        let agent = (i % NUM_AGENTS) as u32;
        let rec = &eval_recs[i % eval_recs.len()];
        let s0 = 1.0 + ((i * 37 % 100) as f64);
        let rk = ns.rank_key(s0, (i as f64) * 10.0).0;

        let mut rk_rec = [0u8; 12];
        rk_rec[0..4].copy_from_slice(&agent.to_be_bytes());
        rk_rec[4..12].copy_from_slice(&(!(i as u64)).to_be_bytes());

        let mut rk_dec = [0u8; 20];
        rk_dec[0..4].copy_from_slice(&agent.to_be_bytes());
        rk_dec[4..12].copy_from_slice(&(!rk).to_be_bytes());
        rk_dec[12..20].copy_from_slice(&(i as u64).to_be_bytes());

        let t = Instant::now();
        let mut tx = env.write_txn().unwrap();
        kv_db.put(&mut tx, &(i as u64), rec).unwrap();
        rec_db.put(&mut tx, &rk_rec, &(i as u64)).unwrap();
        dec_db.put(&mut tx, &rk_dec, &(i as u64)).unwrap();
        tx.commit().unwrap();
        w1_samples.push(t.elapsed().as_nanos() as u64);
    }

    // Bulk batched transactions of 1,000
    for chunk_start in (100..TOTAL_RECORDS).step_by(1_000) {
        let mut tx = env.write_txn().unwrap();
        for i in chunk_start..(chunk_start + 1_000).min(TOTAL_RECORDS) {
            let agent = (i % NUM_AGENTS) as u32;
            let rec = &eval_recs[i % eval_recs.len()];
            let s0 = 1.0 + ((i * 37 % 100) as f64);
            let rk = ns.rank_key(s0, (i as f64) * 10.0).0;

            let mut rk_rec = [0u8; 12];
            rk_rec[0..4].copy_from_slice(&agent.to_be_bytes());
            rk_rec[4..12].copy_from_slice(&(!(i as u64)).to_be_bytes());

            let mut rk_dec = [0u8; 20];
            rk_dec[0..4].copy_from_slice(&agent.to_be_bytes());
            rk_dec[4..12].copy_from_slice(&(!rk).to_be_bytes());
            rk_dec[12..20].copy_from_slice(&(i as u64).to_be_bytes());

            kv_db.put(&mut tx, &(i as u64), rec).unwrap();
            rec_db.put(&mut tx, &rk_rec, &(i as u64)).unwrap();
            dec_db.put(&mut tx, &rk_dec, &(i as u64)).unwrap();
        }
        tx.commit().unwrap();
    }
    env.force_sync().unwrap();
    let w1_s = t_w1.elapsed().as_secs_f64();
    let (w1_p50, _, _) = percentiles_us(&mut w1_samples);

    let rtxn = env.read_txn().unwrap();

    // W2: 50,000 recall by ID
    let mut w2_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let idx = (q * 7919) % TOTAL_RECORDS;
        let t = Instant::now();
        let got = kv_db.get(&rtxn, &(idx as u64)).unwrap().unwrap();
        w2_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(got, eval_recs[idx % eval_recs.len()].as_slice());
    }
    let (w2_50, w2_99, _) = percentiles_us(&mut w2_samples);

    // W3: 50,000 newest-10 for agent
    let mut w3_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let pfx = agent.to_be_bytes();
        let t = Instant::now();
        let mut cnt = 0usize;
        for item in rec_db.prefix_iter(&rtxn, &pfx).unwrap().take(10) {
            let _ = item.unwrap();
            cnt += 1;
        }
        w3_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(cnt, 10);
    }
    let (w3_50, w3_99, _) = percentiles_us(&mut w3_samples);

    // W4: 50,000 decaying top-10 (using fair RankKey prefix index)
    let mut w4_samples = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let agent = (q % NUM_AGENTS) as u32;
        let pfx = agent.to_be_bytes();
        let t = Instant::now();
        let mut cnt = 0usize;
        for item in dec_db.prefix_iter(&rtxn, &pfx).unwrap().take(10) {
            let _ = item.unwrap();
            cnt += 1;
        }
        w4_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(cnt, 10);
    }
    let (w4_50, w4_99, _) = percentiles_us(&mut w4_samples);
    drop(rtxn);

    let disk_mb = dir_size_mb(&dir);
    drop(env);

    // Reopen full-population verification
    let env2 = open_env();
    let rtxn2 = env2.read_txn().unwrap();
    let kv2: Database<U64<heed::byteorder::BigEndian>, Bytes> =
        env2.open_database(&rtxn2, Some("kv")).unwrap().unwrap();
    let mut verified = 0usize;
    for idx in 0..TOTAL_RECORDS {
        let got = kv2.get(&rtxn2, &(idx as u64)).unwrap().unwrap();
        assert_eq!(got, eval_recs[idx % eval_recs.len()].as_slice());
        verified += 1;
    }

    ShowdownResult {
        name: if durable_sync {
            "LMDB / heed (SYNC)"
        } else {
            "LMDB / heed (NO_SYNC)"
        },
        w1_ingest_kops: (TOTAL_RECORDS as f64 / w1_s) / 1e3,
        w1_sync_p50_us: w1_p50,
        w2_id_p50_us: w2_50,
        w2_id_p99_us: w2_99,
        w3_recent_p50_us: w3_50,
        w3_recent_p99_us: w3_99,
        w4_decay_p50_us: w4_50,
        w4_decay_p99_us: w4_99,
        disk_mb,
        post_compact_disk_mb: None,
        reopen_verified: verified,
    }
}

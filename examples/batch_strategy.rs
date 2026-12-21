//! Standalone reproducible read-path and batch-strategy experiment for Kiban-Omega.
//!
//! Compares:
//! 1. End-to-end `KibanOmega` API (`get_key` point loop, `get_batch_pipelined`
//!    production dispatch which switches at `keys.len() > 64`, chunk-64 forcing
//!    the `<= 64` tiled-16 path, and chunk-16 single-tile path) across batch
//!    sizes and locality regimes.
//! 2. Core lock-free read-path primitives over a sorted `u64` run
//!    (`binary_search`, `BTreeMap::get`, `TransportIndex::get`,
//!    `batch_transport_pipelined`, and `batch_galloping_sweep_u64`).
//! 3. Lock-free sharded `TransportIndex` routing (`point`, `tiled16`, and
//!    `grouped`) mirroring `src/db.rs`'s `<= 64` vs `> 64` dispatch without
//!    `Mutex` or `Vec<u8>` clone overhead.
//!
//! Every batch strategy is verified element-by-element against the corresponding
//! point-read oracle on the exact same query sequence before timing, and again
//! via checksum equality across every timed repeat.
//!
//! Usage:
//!   cargo run --release --example batch_strategy
//!   cargo run --release --example batch_strategy -- --prim-n 6000000 --prim-q 65536 --repeats 5
//!   cargo run --release --example batch_strategy -- --csv

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::exec::{batch_galloping_sweep_u64, batch_transport_pipelined};
use kiban_omega::filter::monkey::hash_key_64;
use kiban_omega::sim::SimBackend;
use kiban_omega::transport::TransportIndex;

const DB_BATCH_SIZES: &[usize] = &[1, 4, 8, 16, 32, 64, 65, 128, 256, 512, 1024];
const PRIM_BATCH_SIZES: &[usize] = &[4, 16, 64, 128, 256, 1024];
const ROUTE_BATCH_SIZES: &[usize] = &[16, 32, 64, 65, 128, 256, 512, 1024];
const VALUE_LEN: usize = 64;
const TILE: usize = 16;

#[derive(Clone, Debug)]
struct Config {
    db_n: usize,
    db_q: usize,
    lanes: usize,
    prim_n: usize,
    prim_q: usize,
    repeats: usize,
    seed: u64,
    csv: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            db_n: 16_384,
            db_q: 4_096,
            lanes: 4,
            prim_n: 262_144,
            prim_q: 16_384,
            repeats: 3,
            seed: 0xBA7C_4571_A7E0_0001,
            csv: false,
        }
    }
}

fn parse_args() -> Config {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--db-n" => {
                i += 1;
                cfg.db_n = args[i].parse().expect("invalid --db-n");
            }
            "--db-q" => {
                i += 1;
                cfg.db_q = args[i].parse().expect("invalid --db-q");
            }
            "--lanes" => {
                i += 1;
                cfg.lanes = args[i].parse().expect("invalid --lanes");
                assert!((1..=16).contains(&cfg.lanes), "--lanes must be in 1..=16");
            }
            "--prim-n" => {
                i += 1;
                cfg.prim_n = args[i].parse().expect("invalid --prim-n");
            }
            "--prim-q" => {
                i += 1;
                cfg.prim_q = args[i].parse().expect("invalid --prim-q");
            }
            "--repeats" => {
                i += 1;
                cfg.repeats = args[i].parse().expect("invalid --repeats");
                assert!(cfg.repeats >= 1, "--repeats must be >= 1");
            }
            "--seed" => {
                i += 1;
                cfg.seed = args[i].parse().expect("invalid --seed");
            }
            "--csv" => {
                cfg.csv = true;
            }
            "--help" | "-h" => {
                println!(
                    "batch_strategy options:\n  \
                     --db-n N       keys in KibanOmega dataset (default {})\n  \
                     --db-q Q       queries per KibanOmega timing pass (default {})\n  \
                     --lanes L      WAL lanes, 1..=16; ordered shards = min(4*L, 64) (default {})\n  \
                     --prim-n N     sorted u64 keys in primitive/routing suites (default {})\n  \
                     --prim-q Q     queries per primitive/routing timing pass (default {})\n  \
                     --repeats R    randomized timing repeats (default {})\n  \
                     --seed S       PRNG seed (default {})\n  \
                     --csv          emit CSV rows instead of aligned tables",
                    cfg.db_n, cfg.db_q, cfg.lanes, cfg.prim_n, cfg.prim_q, cfg.repeats, cfg.seed
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    cfg
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn read_loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|_| "unavailable".to_string())
}

fn median_min_max(vals: &mut [f64]) -> (f64, f64, f64) {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let med = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    (med, vals[0], vals[n - 1])
}

fn format_key(idx: usize) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(b"bs:key0:");
    k[8..16].copy_from_slice(&(idx as u64).to_be_bytes());
    k
}

fn format_miss_key(idx: usize) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(b"bs:miss:");
    k[8..16].copy_from_slice(&(idx as u64).to_be_bytes());
    k
}

fn format_value(idx: usize, version: u8) -> [u8; VALUE_LEN] {
    let mut v = [version; VALUE_LEN];
    v[0..8].copy_from_slice(&(idx as u64).to_le_bytes());
    v
}

fn checksum_bytes_opt_at(vals: &[Option<Vec<u8>>], base: usize) -> u64 {
    let mut acc = 0u64;
    for (i, item) in vals.iter().enumerate() {
        let tag = match item {
            None => 0xDEAD_BEEF_0000_0000u64,
            Some(v) => {
                let head = if v.len() >= 8 {
                    u64::from_le_bytes(v[0..8].try_into().unwrap())
                } else {
                    v.len() as u64
                };
                head.wrapping_add((v.len() as u64) << 40)
            }
        };
        acc ^= tag.rotate_left(((base + i) & 63) as u32);
    }
    acc
}

fn checksum_usize_opt(vals: &[Option<usize>]) -> u64 {
    let mut acc = 0u64;
    for (i, item) in vals.iter().enumerate() {
        let tag = item.map_or(0xDEAD_BEEF_0000_0000u64, |v| v as u64);
        acc ^= tag.rotate_left((i & 63) as u32);
    }
    acc
}

fn checksum_u32_opt(vals: &[Option<u32>]) -> u64 {
    let mut acc = 0u64;
    for (i, item) in vals.iter().enumerate() {
        let tag = item.map_or(0xDEAD_BEEF_0000_0000u64, |v| v as u64);
        acc ^= tag.rotate_left((i & 63) as u32);
    }
    acc
}

#[allow(clippy::too_many_arguments)] // One argument per benchmark output column.
fn print_row(
    cfg: &Config,
    suite: &str,
    locality: &str,
    batch_size: usize,
    strategy: &str,
    med_ns: f64,
    min_ns: f64,
    max_ns: f64,
    vs_point: f64,
) {
    if cfg.csv {
        println!(
            "{suite},{locality},{batch_size},{strategy},{med_ns:.1},{min_ns:.1},{max_ns:.1},{vs_point:.3}"
        );
    } else {
        println!(
            "  {suite:<8} {locality:<12} bs={batch_size:>4} {strategy:<18} | {med_ns:>8.1} [{min_ns:>7.1}..{max_ns:>7.1}] ns/op | {vs_point:>5.2}x"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. End-to-end KibanOmega API experiment (verified vs db.get_key)
// ---------------------------------------------------------------------------

fn verify_db_edge_cases(db: &KibanOmega<SimBackend>, existing: &[[u8; 16]], fresh: &[[u8; 16]]) {
    let empty: Vec<&[u8]> = Vec::new();
    assert!(db.get_batch_pipelined(&empty).is_empty());

    let miss0 = format_miss_key(999_999);
    let mut mixed: Vec<&[u8]> = vec![
        existing[0].as_slice(),
        miss0.as_slice(),
        existing[0].as_slice(), // duplicate
        fresh[0].as_slice(),    // uncompacted BTreeMap fallback
        fresh[0].as_slice(),    // duplicate uncompacted
        existing[1].as_slice(), // overwritten after compact
    ];
    for i in 0..80 {
        if i % 7 == 0 {
            mixed.push(fresh[i % fresh.len()].as_slice());
        } else if i % 11 == 0 {
            mixed.push(miss0.as_slice());
        } else {
            mixed.push(existing[i % existing.len()].as_slice());
        }
    }

    for &len in &[1usize, 2, 15, 16, 17, 32, 63, 64, 65, 66, mixed.len()] {
        let slice = &mixed[..len];
        let expected: Vec<Option<Vec<u8>>> = slice.iter().map(|k| db.get_key(k)).collect();
        let got_api = db.get_batch_pipelined(slice);
        let got_c64 = batch_db_chunked(db, slice, 64);
        let got_c16 = batch_db_chunked(db, slice, 16);
        assert_eq!(got_api, expected, "db batch_api mismatch at len={len}");
        assert_eq!(got_c64, expected, "db batch_chunk64 mismatch at len={len}");
        assert_eq!(got_c16, expected, "db batch_chunk16 mismatch at len={len}");
    }
}

fn batch_db_chunked(
    db: &KibanOmega<SimBackend>,
    keys: &[&[u8]],
    chunk_size: usize,
) -> Vec<Option<Vec<u8>>> {
    let mut out = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(chunk_size) {
        out.extend(db.get_batch_pipelined(chunk));
    }
    out
}

fn run_db_experiment(cfg: &Config) {
    let opts = KibanOmegaOptions {
        num_lanes: cfg.lanes,
        arena_capacity: (cfg.db_n * 256).max(4 << 20),
        ..Default::default()
    };
    let num_shards = (cfg.lanes * 4).min(64);
    let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(cfg.lanes)), opts)
        .expect("open SimBackend db");

    let mut existing: Vec<[u8; 16]> = Vec::with_capacity(cfg.db_n);
    for i in 0..cfg.db_n {
        let k = format_key(i);
        let v = format_value(i, 1);
        db.put_key((i % cfg.lanes) as u16, &k, &v).expect("put_key");
        existing.push(k);
    }
    let report = db.compact();
    assert!(report.lthash_verified, "compact lthash failed");

    // Overwrite a small slice post-compact (updates transport value in place).
    let overwritten_count = 64.min(cfg.db_n);
    for (i, k) in existing.iter().take(overwritten_count).enumerate() {
        let v = format_value(i, 2);
        db.put_key((i % cfg.lanes) as u16, k, &v)
            .expect("overwrite put_key");
    }

    // Insert fresh uncompacted keys (absent from TransportIndex -> BTreeMap fallback).
    let fresh_count = cfg.db_n.clamp(128, 4_096);
    let mut fresh: Vec<[u8; 16]> = Vec::with_capacity(fresh_count);
    for i in 0..fresh_count {
        let idx = cfg.db_n + i;
        let k = format_key(idx);
        let v = format_value(idx, 3);
        db.put_key((i % cfg.lanes) as u16, &k, &v)
            .expect("fresh put_key");
        fresh.push(k);
    }

    let misses: Vec<[u8; 16]> = (0..cfg.db_q.max(1_024)).map(format_miss_key).collect();

    verify_db_edge_cases(&db, &existing, &fresh);

    // Collect keys that all hash to shard 0.
    let same_shard_keys: Vec<[u8; 16]> = existing
        .iter()
        .copied()
        .filter(|k| (hash_key_64(k).max(1) as usize).is_multiple_of(num_shards))
        .collect();
    assert!(
        same_shard_keys.len() >= 16,
        "too few keys on shard 0 ({}); raise --db-n",
        same_shard_keys.len()
    );

    let mut rng = Rng::new(cfg.seed);
    let total_q = cfg.db_q;

    let build_locality = |name: &str, rng: &mut Rng| -> Vec<[u8; 16]> {
        match name {
            "uniform_hit" => (0..total_q)
                .map(|_| existing[rng.next_usize(existing.len())])
                .collect(),
            "hot_skew" => {
                let hot_n = (existing.len() / 100).max(8);
                (0..total_q)
                    .map(|_| {
                        if rng.next_usize(100) < 80 {
                            existing[rng.next_usize(hot_n)]
                        } else {
                            existing[rng.next_usize(existing.len())]
                        }
                    })
                    .collect()
            }
            "sorted_seq" => (0..total_q).map(|i| existing[i % existing.len()]).collect(),
            "same_shard" => (0..total_q)
                .map(|_| same_shard_keys[rng.next_usize(same_shard_keys.len())])
                .collect(),
            "mixed_miss" => (0..total_q)
                .map(|i| {
                    if i % 2 == 0 {
                        existing[rng.next_usize(existing.len())]
                    } else {
                        misses[rng.next_usize(misses.len())]
                    }
                })
                .collect(),
            "uncompacted" => (0..total_q)
                .map(|_| fresh[rng.next_usize(fresh.len())])
                .collect(),
            _ => unreachable!(),
        }
    };

    if !cfg.csv {
        println!(
            "\n=== 1. End-to-End KibanOmega Read Path (n={}, fresh={}, q={}, lanes={}, shards={}, repeats={}) ===",
            cfg.db_n, fresh_count, total_q, cfg.lanes, num_shards, cfg.repeats
        );
        println!(
            "  Strategies: point_get_key | batch_api (<=64 tiled-16, >64 grouped) | batch_chunk64 | batch_chunk16"
        );
        println!(
            "  Speedup ratio is point_get_key_ns / strategy_ns (>1.0x faster, <1.0x regression)."
        );
    }

    let localities = [
        "uniform_hit",
        "hot_skew",
        "sorted_seq",
        "same_shard",
        "mixed_miss",
        "uncompacted",
    ];

    for locality in localities {
        let query_buf = build_locality(locality, &mut rng);
        let query_refs: Vec<&[u8]> = query_buf.iter().map(|k| k.as_slice()).collect();

        // Exact oracle check once per locality across the whole query sequence.
        let oracle: Vec<Option<Vec<u8>>> = query_refs.iter().map(|k| db.get_key(k)).collect();

        for &bs in DB_BATCH_SIZES {
            if bs > query_refs.len() {
                continue;
            }
            let effective_ops = (query_refs.len() / bs) * bs;
            let trimmed = &query_refs[..effective_ops];
            let expected_chk = checksum_bytes_opt_at(&oracle[..effective_ops], 0);

            // Verify exact output for every strategy on the first batch.
            let sample = &trimmed[..bs];
            let exp_sample = &oracle[..bs];
            assert_eq!(
                db.get_batch_pipelined(sample),
                exp_sample,
                "mismatch batch_api {locality} bs={bs}"
            );
            assert_eq!(
                batch_db_chunked(&db, sample, 64),
                exp_sample,
                "mismatch batch_chunk64 {locality} bs={bs}"
            );
            assert_eq!(
                batch_db_chunked(&db, sample, 16),
                exp_sample,
                "mismatch batch_chunk16 {locality} bs={bs}"
            );

            // Only run chunked variants when they actually differ from batch_api.
            let run_c64 = bs > 64;
            let run_c16 = bs > 16;
            let mut times = (0..4)
                .map(|_| Vec::with_capacity(cfg.repeats))
                .collect::<Vec<_>>();

            for _rep in 0..cfg.repeats {
                let mut order = [0usize, 1, 2, 3];
                rng.shuffle(&mut order);
                for &v in &order {
                    if (v == 2 && !run_c64) || (v == 3 && !run_c16) {
                        continue;
                    }
                    let t0 = Instant::now();
                    let mut chk = 0u64;
                    match v {
                        0 => {
                            let mut buf = Vec::with_capacity(bs);
                            for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                                buf.clear();
                                for &k in chunk {
                                    buf.push(db.get_key(black_box(k)));
                                }
                                chk ^= checksum_bytes_opt_at(black_box(&buf), ci * bs);
                            }
                        }
                        1 => {
                            for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                                let res = db.get_batch_pipelined(black_box(chunk));
                                chk ^= checksum_bytes_opt_at(black_box(&res), ci * bs);
                            }
                        }
                        2 => {
                            for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                                let res = batch_db_chunked(&db, black_box(chunk), 64);
                                chk ^= checksum_bytes_opt_at(black_box(&res), ci * bs);
                            }
                        }
                        _ => {
                            for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                                let res = batch_db_chunked(&db, black_box(chunk), 16);
                                chk ^= checksum_bytes_opt_at(black_box(&res), ci * bs);
                            }
                        }
                    }
                    let ns_per_op = t0.elapsed().as_nanos() as f64 / effective_ops as f64;
                    assert_eq!(
                        chk, expected_chk,
                        "db checksum mismatch v={v} {locality} bs={bs}"
                    );
                    times[v].push(ns_per_op);
                }
            }

            let (p_med, p_min, p_max) = median_min_max(&mut times[0]);
            print_row(
                cfg,
                "db",
                locality,
                bs,
                "point_get_key",
                p_med,
                p_min,
                p_max,
                1.0,
            );
            let (a_med, a_min, a_max) = median_min_max(&mut times[1]);
            print_row(
                cfg,
                "db",
                locality,
                bs,
                "batch_api",
                a_med,
                a_min,
                a_max,
                p_med / a_med.max(0.01),
            );
            if run_c64 {
                let (c_med, c_min, c_max) = median_min_max(&mut times[2]);
                print_row(
                    cfg,
                    "db",
                    locality,
                    bs,
                    "batch_chunk64",
                    c_med,
                    c_min,
                    c_max,
                    p_med / c_med.max(0.01),
                );
            }
            if run_c16 {
                let (c_med, c_min, c_max) = median_min_max(&mut times[3]);
                print_row(
                    cfg,
                    "db",
                    locality,
                    bs,
                    "batch_chunk16",
                    c_med,
                    c_min,
                    c_max,
                    p_med / c_med.max(0.01),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Lock-free primitive batch experiment (TransportIndex / Sweep / BinSearch / BTree)
// ---------------------------------------------------------------------------

fn run_primitive_experiment(cfg: &Config) {
    let n = cfg.prim_n;
    let total_q = cfg.prim_q;
    let mut rng = Rng::new(cfg.seed ^ 0x51A7_E002);

    let mut run: Vec<u64> = Vec::with_capacity(n);
    let mut acc = 100u64;
    for _ in 0..n {
        // Guaranteed even steps >= 2 so `key + 1` is always a true miss!
        let step = ((rng.next_u64() & 0x7F) + 1) * 2;
        acc = acc.wrapping_add(step);
        run.push(acc);
    }

    let items_be: Vec<([u8; 8], u32)> = run
        .iter()
        .enumerate()
        .map(|(r, &k)| (k.to_be_bytes(), r as u32))
        .collect();
    let transport = TransportIndex::build(&items_be, 1);

    let mut btree: BTreeMap<u64, usize> = BTreeMap::new();
    for (r, &k) in run.iter().enumerate() {
        btree.insert(k, r);
    }

    let approx_bytes = n * 8 + transport.total_memory_bytes();
    if !cfg.csv {
        println!(
            "\n=== 2. Lock-Free Primitives over Sorted u64 Run (n={n}, ~{:.1} MiB keys+transport, q={total_q}, spline={:.3} bpk, max_err={}, repeats={}) ===",
            approx_bytes as f64 / (1024.0 * 1024.0),
            transport.spline_bits_per_key(),
            transport.max_error_pockets(),
            cfg.repeats
        );
        println!(
            "  Speedup ratio is transport_pt_ns / strategy_ns (>1.0x faster, <1.0x regression)."
        );
    }

    let localities = [
        "uniform_hit",
        "hot_skew",
        "clustered",
        "sorted_seq",
        "mixed_miss",
    ];

    for locality in localities {
        let q_u64: Vec<u64> = match locality {
            "uniform_hit" => (0..total_q).map(|_| run[rng.next_usize(n)]).collect(),
            "hot_skew" => (0..total_q)
                .map(|_| {
                    let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                    let r = ((u * u * u) * n as f64) as usize;
                    run[r.min(n - 1)]
                })
                .collect(),
            "clustered" => {
                // Random 64-key tight windows scattered across the run.
                let mut v = Vec::with_capacity(total_q);
                while v.len() < total_q {
                    let base = rng.next_usize(n.saturating_sub(64).max(1));
                    for off in 0..64 {
                        if v.len() == total_q {
                            break;
                        }
                        v.push(run[(base + off) % n]);
                    }
                }
                v
            }
            "sorted_seq" => (0..total_q).map(|i| run[i % n]).collect(),
            "mixed_miss" => (0..total_q)
                .map(|i| {
                    let k = run[rng.next_usize(n)];
                    if i % 2 == 0 { k } else { k + 1 }
                })
                .collect(),
            _ => unreachable!(),
        };
        let q_be: Vec<[u8; 8]> = q_u64.iter().map(|k| k.to_be_bytes()).collect();

        // Point-read oracle via TransportIndex::get.
        let oracle: Vec<Option<usize>> = q_be
            .iter()
            .zip(&q_u64)
            .map(|(kb, &ku)| {
                transport
                    .get(kb.as_slice(), |loc| run[loc as usize] == ku)
                    .map(|l| l as usize)
            })
            .collect();

        // Cross-check oracle against binary_search and BTreeMap on every query.
        for (i, &ku) in q_u64.iter().enumerate() {
            let bs_res = run.binary_search(&ku).ok();
            let bt_res = btree.get(&ku).copied();
            assert_eq!(
                oracle[i], bs_res,
                "transport vs binary_search mismatch at {i}"
            );
            assert_eq!(oracle[i], bt_res, "transport vs btree mismatch at {i}");
        }

        for &bs in PRIM_BATCH_SIZES {
            if bs > total_q {
                continue;
            }
            let effective_ops = (total_q / bs) * bs;
            let q_u_trim = &q_u64[..effective_ops];
            let q_b_trim = &q_be[..effective_ops];

            // Verify batch outputs vs point-read oracle across every chunk.
            let mut verify_sw = vec![None; bs];
            let mut verify_p = vec![None; bs];
            let mut sbuf = Vec::with_capacity(bs);
            let mut scratch = Vec::with_capacity(bs);
            for (ci, (ck, cu)) in q_b_trim
                .chunks_exact(bs)
                .zip(q_u_trim.chunks_exact(bs))
                .enumerate()
            {
                let exp = &oracle[ci * bs..(ci + 1) * bs];
                batch_galloping_sweep_u64(&run, cu, &mut verify_sw, &mut sbuf, &mut scratch);
                assert_eq!(
                    &verify_sw[..],
                    exp,
                    "sort_sweep mismatch {locality} bs={bs}"
                );

                batch_transport_pipelined(&transport, ck, &mut verify_p, |qi, loc| {
                    run[loc as usize] == cu[qi]
                });
                let verify_p_usize: Vec<Option<usize>> =
                    verify_p.iter().map(|x| x.map(|l| l as usize)).collect();
                assert_eq!(
                    &verify_p_usize[..],
                    exp,
                    "transport_pipe16 mismatch {locality} bs={bs}"
                );
            }

            let expected_chk = checksum_usize_opt(&oracle[..effective_ops]);
            let mut times = (0..5)
                .map(|_| Vec::with_capacity(cfg.repeats))
                .collect::<Vec<_>>();
            let mut out_u32 = vec![None; bs];
            let mut out_usize = vec![None; bs];

            for _rep in 0..cfg.repeats {
                let mut order = [0usize, 1, 2, 3, 4];
                rng.shuffle(&mut order);
                for &v in &order {
                    let t0 = Instant::now();
                    let mut chk = 0u64;
                    match v {
                        0 => {
                            for (idx, (kb, &ku)) in q_b_trim.iter().zip(q_u_trim.iter()).enumerate()
                            {
                                let r = transport
                                    .get(black_box(kb.as_slice()), |loc| run[loc as usize] == ku)
                                    .map(|l| l as usize);
                                let tag = r.map_or(0xDEAD_BEEF_0000_0000u64, |x| x as u64);
                                chk ^= tag.rotate_left((idx & 63) as u32);
                            }
                        }
                        1 => {
                            for (ci, (ck, cu)) in q_b_trim
                                .chunks_exact(bs)
                                .zip(q_u_trim.chunks_exact(bs))
                                .enumerate()
                            {
                                batch_transport_pipelined(
                                    &transport,
                                    black_box(ck),
                                    &mut out_u32,
                                    |qi, loc| run[loc as usize] == cu[qi],
                                );
                                let base = ci * bs;
                                for (j, x) in out_u32.iter().enumerate() {
                                    let tag = x.map_or(0xDEAD_BEEF_0000_0000u64, |val| val as u64);
                                    chk ^= tag.rotate_left(((base + j) & 63) as u32);
                                }
                            }
                        }
                        2 => {
                            for (ci, cu) in q_u_trim.chunks_exact(bs).enumerate() {
                                batch_galloping_sweep_u64(
                                    &run,
                                    black_box(cu),
                                    &mut out_usize,
                                    &mut sbuf,
                                    &mut scratch,
                                );
                                let base = ci * bs;
                                for (j, x) in out_usize.iter().enumerate() {
                                    let tag = x.map_or(0xDEAD_BEEF_0000_0000u64, |val| val as u64);
                                    chk ^= tag.rotate_left(((base + j) & 63) as u32);
                                }
                            }
                        }
                        3 => {
                            for (idx, &ku) in q_u_trim.iter().enumerate() {
                                let r = run.binary_search(black_box(&ku)).ok();
                                let tag = r.map_or(0xDEAD_BEEF_0000_0000u64, |x| x as u64);
                                chk ^= tag.rotate_left((idx & 63) as u32);
                            }
                        }
                        _ => {
                            for (idx, &ku) in q_u_trim.iter().enumerate() {
                                let r = btree.get(black_box(&ku)).copied();
                                let tag = r.map_or(0xDEAD_BEEF_0000_0000u64, |x| x as u64);
                                chk ^= tag.rotate_left((idx & 63) as u32);
                            }
                        }
                    }
                    let ns_per_op = t0.elapsed().as_nanos() as f64 / effective_ops as f64;
                    assert_eq!(
                        chk, expected_chk,
                        "checksum mismatch variant={v} {locality} bs={bs}"
                    );
                    times[v].push(ns_per_op);
                }
            }

            let (tp_med, tp_min, tp_max) = median_min_max(&mut times[0]);
            let names = [
                "transport_pt",
                "transport_pipe16",
                "sort_sweep_u64",
                "binary_search",
                "btree_get",
            ];
            for (v, name) in names.iter().enumerate() {
                let (med, mn, mx) = if v == 0 {
                    (tp_med, tp_min, tp_max)
                } else {
                    median_min_max(&mut times[v])
                };
                print_row(
                    cfg,
                    "prim",
                    locality,
                    bs,
                    name,
                    med,
                    mn,
                    mx,
                    tp_med / med.max(0.01),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Lock-free sharded routing simulation (mirrors db.rs <=64 vs >64 dispatch)
// ---------------------------------------------------------------------------

struct ShardRun {
    keys: Vec<[u8; 16]>,
    index: TransportIndex,
}

fn route_point(shards: &[ShardRun], keys: &[&[u8]], out: &mut [Option<u32>]) {
    let mask = shards.len() - 1;
    for (dst, &k) in out.iter_mut().zip(keys) {
        let s = &shards[hash_key_64(k).max(1) as usize & mask];
        *dst = s.index.get(k, |loc| s.keys[loc as usize].as_slice() == k);
    }
}

fn route_tiled16(shards: &[ShardRun], keys: &[&[u8]], out: &mut [Option<u32>]) {
    let mask = shards.len() - 1;
    let mut routes = [0u8; 1024];
    assert!(keys.len() <= routes.len());
    for (r, &k) in routes[..keys.len()].iter_mut().zip(keys) {
        *r = (hash_key_64(k).max(1) as usize & mask) as u8;
    }
    for ((tile, ids), dst_tile) in keys
        .chunks(TILE)
        .zip(routes[..keys.len()].chunks(TILE))
        .zip(out.chunks_mut(TILE))
    {
        let mut probes = [None; TILE];
        for (i, &id) in ids.iter().enumerate() {
            probes[i] = shards[id as usize].index.prefetch_key(tile[i]);
        }
        for (i, &id) in ids.iter().enumerate() {
            let s = &shards[id as usize];
            let k = tile[i];
            dst_tile[i] = probes[i].and_then(|(pred, coord, fp)| {
                s.index
                    .probe_prefetched(pred, coord, fp, |loc| s.keys[loc as usize].as_slice() == k)
            });
        }
    }
}

fn route_grouped(shards: &[ShardRun], keys: &[&[u8]], out: &mut [Option<u32>]) {
    let mask = shards.len() - 1;
    let mut groups = vec![Vec::new(); shards.len()];
    for (i, &k) in keys.iter().enumerate() {
        groups[hash_key_64(k).max(1) as usize & mask].push(i);
    }
    out.fill(None);
    for (s, ids) in shards.iter().zip(&groups) {
        if ids.is_empty() {
            continue;
        }
        let local: Vec<&[u8]> = ids.iter().map(|&i| keys[i]).collect();
        let mut locs = vec![None; local.len()];
        batch_transport_pipelined(&s.index, &local, &mut locs, |qi, loc| {
            s.keys[loc as usize].as_slice() == local[qi]
        });
        for (&i, loc) in ids.iter().zip(locs) {
            out[i] = loc;
        }
    }
}

fn run_routing_experiment(cfg: &Config) {
    let num_shards = (cfg.lanes * 4).min(64).next_power_of_two().min(64);
    let n = cfg.prim_n;
    let total_q = cfg.prim_q;
    let mut rng = Rng::new(cfg.seed ^ 0xA007_0003);

    let mut per_shard: Vec<Vec<[u8; 16]>> = vec![Vec::new(); num_shards];
    let mut all_keys: Vec<[u8; 16]> = Vec::with_capacity(n);
    for i in 0..n {
        let k = format_key(i);
        let sid = hash_key_64(&k).max(1) as usize & (num_shards - 1);
        per_shard[sid].push(k);
        all_keys.push(k);
    }
    let shards: Vec<ShardRun> = per_shard
        .into_iter()
        .map(|mut keys| {
            keys.sort_unstable();
            let items: Vec<(&[u8], u32)> = keys
                .iter()
                .enumerate()
                .map(|(r, k)| (k.as_slice(), r as u32))
                .collect();
            let index = TransportIndex::build(&items, 1);
            ShardRun { keys, index }
        })
        .collect();
    let shard0_keys = &shards[0].keys;
    let misses: Vec<[u8; 16]> = (0..total_q.max(1024)).map(format_miss_key).collect();

    if !cfg.csv {
        println!(
            "\n=== 3. Lock-Free Sharded Routing (n={n}, shards={num_shards}, q={total_q}, repeats={}) ===",
            cfg.repeats
        );
        println!("  Mirrors db.rs <=64 tiled16 vs >64 grouped allocation/scatter without mutexes.");
        println!(
            "  Speedup ratio is route_point_ns / strategy_ns (>1.0x faster, <1.0x regression)."
        );
    }

    for locality in ["uniform_hit", "same_shard", "mixed_miss"] {
        let q_buf: Vec<[u8; 16]> = match locality {
            "uniform_hit" => (0..total_q)
                .map(|_| all_keys[rng.next_usize(all_keys.len())])
                .collect(),
            "same_shard" => (0..total_q)
                .map(|_| shard0_keys[rng.next_usize(shard0_keys.len())])
                .collect(),
            "mixed_miss" => (0..total_q)
                .map(|i| {
                    if i % 2 == 0 {
                        all_keys[rng.next_usize(all_keys.len())]
                    } else {
                        misses[rng.next_usize(misses.len())]
                    }
                })
                .collect(),
            _ => unreachable!(),
        };
        let q_refs: Vec<&[u8]> = q_buf.iter().map(|k| k.as_slice()).collect();

        let mut oracle = vec![None; total_q];
        route_point(&shards, &q_refs, &mut oracle);

        for &bs in ROUTE_BATCH_SIZES {
            if bs > total_q {
                continue;
            }
            let effective_ops = (total_q / bs) * bs;
            let trimmed = &q_refs[..effective_ops];
            let exp_chk = checksum_u32_opt(&oracle[..effective_ops]);

            let mut out = vec![None; bs];
            for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                let exp = &oracle[ci * bs..(ci + 1) * bs];
                route_tiled16(&shards, chunk, &mut out);
                assert_eq!(&out[..], exp, "route_tiled16 mismatch {locality} bs={bs}");
                route_grouped(&shards, chunk, &mut out);
                assert_eq!(&out[..], exp, "route_grouped mismatch {locality} bs={bs}");
            }

            let mut times = (0..3)
                .map(|_| Vec::with_capacity(cfg.repeats))
                .collect::<Vec<_>>();
            for _rep in 0..cfg.repeats {
                let mut order = [0usize, 1, 2];
                rng.shuffle(&mut order);
                for &v in &order {
                    let t0 = Instant::now();
                    let mut chk = 0u64;
                    for (ci, chunk) in trimmed.chunks_exact(bs).enumerate() {
                        match v {
                            0 => route_point(&shards, black_box(chunk), &mut out),
                            1 => route_tiled16(&shards, black_box(chunk), &mut out),
                            _ => route_grouped(&shards, black_box(chunk), &mut out),
                        }
                        let base = ci * bs;
                        for (j, x) in out.iter().enumerate() {
                            let tag = x.map_or(0xDEAD_BEEF_0000_0000u64, |val| val as u64);
                            chk ^= tag.rotate_left(((base + j) & 63) as u32);
                        }
                    }
                    let ns_per_op = t0.elapsed().as_nanos() as f64 / effective_ops as f64;
                    assert_eq!(
                        chk, exp_chk,
                        "route checksum mismatch v={v} {locality} bs={bs}"
                    );
                    times[v].push(ns_per_op);
                }
            }

            let (pt_med, pt_min, pt_max) = median_min_max(&mut times[0]);
            print_row(
                cfg,
                "route",
                locality,
                bs,
                "route_point",
                pt_med,
                pt_min,
                pt_max,
                1.0,
            );
            let (t_med, t_min, t_max) = median_min_max(&mut times[1]);
            print_row(
                cfg,
                "route",
                locality,
                bs,
                "route_tiled16",
                t_med,
                t_min,
                t_max,
                pt_med / t_med.max(0.01),
            );
            let (g_med, g_min, g_max) = median_min_max(&mut times[2]);
            print_row(
                cfg,
                "route",
                locality,
                bs,
                "route_grouped",
                g_med,
                g_min,
                g_max,
                pt_med / g_med.max(0.01),
            );
        }
    }
}

fn main() {
    let cfg = parse_args();
    let load_start = read_loadavg();
    if cfg.csv {
        println!(
            "suite,locality,batch_size,strategy,median_ns_op,min_ns_op,max_ns_op,vs_point_ratio"
        );
    } else {
        println!(
            "batch_strategy experiment (seed={}, loadavg_start=[{}])",
            cfg.seed, load_start
        );
        println!(
            "NOTE: Treat numbers from shared/busy hosts as directional diagnostics only; avoid absolute perf claims under parallel work."
        );
    }

    run_db_experiment(&cfg);
    run_primitive_experiment(&cfg);
    run_routing_experiment(&cfg);

    let load_end = read_loadavg();
    if !cfg.csv {
        println!("\nCompleted all correctness checks and runs (loadavg_end=[{load_end}]).");
    } else {
        eprintln!("loadavg_start=[{load_start}] loadavg_end=[{load_end}]");
    }
}

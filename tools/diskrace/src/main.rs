mod engines;
mod stats;
mod workload;

use engines::{
    CacheType, CompactionKind, FilterKind, KibanConfig, KibanStore, RocksConfig, RocksStore, Store,
};
use stats::{Hist, ProcIo, ProcMem, dir_bytes, drop_dir_caches, json_str};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use workload::{Rng, Zipf, absent_key_bytes, fill_value, key_bytes, key_u64, mix};

struct Args {
    engine: String,
    dir: PathBuf,
    keys: u64,
    value_len: usize,
    memory_mib: usize,
    threads: usize,
    load_threads: usize,
    secs: u64,
    settle: bool,
    rest: u64,
    hot_mib: Option<usize>,
    kiban_ckpt_mib: Option<u64>,
    kiban_lanes: usize,
    kiban_arena_kb: Option<usize>,
    preset: String,
    rocks_overrides: Vec<(String, String)>,
}

fn usage() -> ! {
    eprintln!(
        "usage: diskrace <kiban|rocksdb> <dir> [options]\n\
         \n\
         core options:\n\
           --keys N            number of keys (default 5000000)\n\
           --value B           value size in bytes (default 100)\n\
           --memory MiB        total memory budget in MiB (default 256)\n\
           --threads T         multi-threaded read/mixed threads (default 16)\n\
           --load-threads L    phase 1 loader threads (default 8)\n\
           --secs S            duration per timed phase in seconds (default 5)\n\
           --settle            wait for background compactions before phase 2\n\
           --rest S            then let the drive cool down and tidy up for S seconds (default 0)\n\
         \n\
         kiban options:\n\
           --hot-mib M         hot tier budget in MiB (default memory/4)\n\
           --kiban-ckpt-mib M  journal_checkpoint_bytes in MiB (default 4096)\n\
           --kiban-lanes N     WAL lanes (default 8)\n\
           --kiban-arena-kb K  WAL manifold arena capacity in KiB (default 4096)\n\
         \n\
         rocksdb options:\n\
           --preset NAME       baseline|balanced|buffered|direct|read|universal|write (default balanced)\n\
           --rocks-stats 0|1   enable RocksDB Statistics (default 0)\n\
           --rocks-direct-io 0|1\n\
           --rocks-direct-reads 0|1\n\
           --rocks-direct-flush 0|1\n\
           --rocks-cache-type lru|hyperclock|none\n\
           --rocks-cache-mib M\n\
           --rocks-wb-mib M\n\
           --rocks-wb-num N\n\
           --rocks-wb-merge N\n\
           --rocks-db-wb-mib M\n\
           --rocks-bg-jobs N\n\
           --rocks-subcompactions N\n\
           --rocks-filter none|bloom10|bloom12|ribbon10|ribbon12|hybrid10|hybrid12\n\
           --rocks-cache-index-filter 0|1\n\
           --rocks-pin-l0 0|1\n\
           --rocks-partition-filters 0|1\n\
           --rocks-dynamic-sizes 0|1\n\
           --rocks-base-mib M\n\
           --rocks-file-mib M\n\
           --rocks-pipelined-write 0|1\n\
           --rocks-concurrent-memtable 0|1\n\
           --rocks-unordered-write 0|1\n\
           --rocks-manual-wal-flush 0|1\n\
           --rocks-bytes-per-sync-kb K\n\
           --rocks-wal-bytes-per-sync-kb K\n\
           --rocks-compaction leveled|universal\n\
           --rocks-l0-trigger N\n\
           --rocks-l0-slowdown N\n\
           --rocks-l0-stop N\n\
           --rocks-block-kb K\n\
           --rocks-block-hash 0|1\n\
           --rocks-compaction-readahead-kb K"
    );
    std::process::exit(2);
}

fn parse_bool(v: &str) -> bool {
    match v {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => {
            eprintln!("invalid bool: {v}");
            std::process::exit(2);
        }
    }
}

fn parse_args() -> Args {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.len() < 2 || raw[0] == "-h" || raw[0] == "--help" {
        usage();
    }
    let engine = raw[0].clone();
    if engine != "kiban" && engine != "rocksdb" {
        eprintln!("engine must be 'kiban' or 'rocksdb', got '{engine}'");
        usage();
    }
    let dir = PathBuf::from(&raw[1]);
    let mut a = Args {
        engine,
        dir,
        keys: 5_000_000,
        value_len: 100,
        memory_mib: 256,
        threads: 16,
        load_threads: 8,
        secs: 5,
        settle: false,
        rest: 0,
        hot_mib: None,
        kiban_ckpt_mib: None,
        kiban_lanes: 8,
        kiban_arena_kb: None,
        preset: "balanced".to_string(),
        rocks_overrides: Vec::new(),
    };
    let mut i = 2;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            if *idx >= raw.len() {
                eprintln!("missing value for {flag}");
                std::process::exit(2);
            }
            raw[*idx].clone()
        };
        match flag {
            "--keys" => a.keys = next(&mut i).parse().expect("bad --keys"),
            "--value" => a.value_len = next(&mut i).parse().expect("bad --value"),
            "--memory" => a.memory_mib = next(&mut i).parse().expect("bad --memory"),
            "--threads" => a.threads = next(&mut i).parse().expect("bad --threads"),
            "--load-threads" => a.load_threads = next(&mut i).parse().expect("bad --load-threads"),
            "--secs" => a.secs = next(&mut i).parse().expect("bad --secs"),
            "--settle" => a.settle = true,
            "--rest" => a.rest = next(&mut i).parse().expect("bad --rest"),
            "--hot-mib" => a.hot_mib = Some(next(&mut i).parse().expect("bad --hot-mib")),
            "--kiban-ckpt-mib" => {
                a.kiban_ckpt_mib = Some(next(&mut i).parse().expect("bad --kiban-ckpt-mib"))
            }
            "--kiban-lanes" => a.kiban_lanes = next(&mut i).parse().expect("bad --kiban-lanes"),
            "--kiban-arena-kb" => {
                a.kiban_arena_kb = Some(next(&mut i).parse().expect("bad --kiban-arena-kb"))
            }
            "--preset" => a.preset = next(&mut i),
            f if f.starts_with("--rocks-") => {
                let val = next(&mut i);
                a.rocks_overrides.push((f.to_string(), val));
            }
            other => {
                eprintln!("unknown flag: {other}");
                usage();
            }
        }
        i += 1;
    }
    a
}

fn apply_rocks_overrides(cfg: &mut RocksConfig, overrides: &[(String, String)]) {
    for (k, v) in overrides {
        match k.as_str() {
            "--rocks-direct-io" => {
                let b = parse_bool(v);
                cfg.direct_reads = b;
                cfg.direct_flush = b;
            }
            "--rocks-direct-reads" => cfg.direct_reads = parse_bool(v),
            "--rocks-direct-flush" => cfg.direct_flush = parse_bool(v),
            "--rocks-cache-type" => {
                cfg.cache_type = match v.as_str() {
                    "lru" => CacheType::Lru,
                    "hyperclock" => CacheType::HyperClock,
                    "none" => CacheType::None,
                    _ => panic!("bad --rocks-cache-type: {v}"),
                };
            }
            "--rocks-cache-mib" => cfg.cache_mib = v.parse().expect("bad --rocks-cache-mib"),
            "--rocks-wb-mib" => cfg.wb_mib = v.parse().expect("bad --rocks-wb-mib"),
            "--rocks-wb-num" => cfg.wb_num = v.parse().expect("bad --rocks-wb-num"),
            "--rocks-wb-merge" => cfg.wb_merge = v.parse().expect("bad --rocks-wb-merge"),
            "--rocks-db-wb-mib" => cfg.db_wb_mib = v.parse().expect("bad --rocks-db-wb-mib"),
            "--rocks-bg-jobs" => cfg.bg_jobs = v.parse().expect("bad --rocks-bg-jobs"),
            "--rocks-subcompactions" => {
                cfg.subcompactions = v.parse().expect("bad --rocks-subcompactions")
            }
            "--rocks-filter" => {
                cfg.filter = match v.as_str() {
                    "none" => FilterKind::None,
                    "bloom10" => FilterKind::Bloom10,
                    "bloom12" => FilterKind::Bloom12,
                    "ribbon10" => FilterKind::Ribbon10,
                    "ribbon12" => FilterKind::Ribbon12,
                    "hybrid10" => FilterKind::Hybrid10,
                    "hybrid12" => FilterKind::Hybrid12,
                    _ => panic!("bad --rocks-filter: {v}"),
                };
            }
            "--rocks-cache-index-filter" => cfg.cache_index_and_filter = parse_bool(v),
            "--rocks-pin-l0" => cfg.pin_l0_index_and_filter = parse_bool(v),
            "--rocks-partition-filters" => cfg.partition_filters = parse_bool(v),
            "--rocks-dynamic-sizes" => cfg.dynamic_sizes = parse_bool(v),
            "--rocks-base-mib" => cfg.base_mib = v.parse().expect("bad --rocks-base-mib"),
            "--rocks-file-mib" => cfg.file_mib = v.parse().expect("bad --rocks-file-mib"),
            "--rocks-pipelined-write" => cfg.pipelined_write = parse_bool(v),
            "--rocks-concurrent-memtable" => cfg.concurrent_memtable = parse_bool(v),
            "--rocks-unordered-write" => cfg.unordered_write = parse_bool(v),
            "--rocks-manual-wal-flush" => cfg.manual_wal_flush = parse_bool(v),
            "--rocks-bytes-per-sync-kb" => {
                cfg.bytes_per_sync_kb = v.parse().expect("bad --rocks-bytes-per-sync-kb")
            }
            "--rocks-wal-bytes-per-sync-kb" => {
                cfg.wal_bytes_per_sync_kb = v.parse().expect("bad --rocks-wal-bytes-per-sync-kb")
            }
            "--rocks-compaction" => {
                cfg.compaction = match v.as_str() {
                    "leveled" => CompactionKind::Leveled,
                    "universal" => CompactionKind::Universal,
                    _ => panic!("bad --rocks-compaction: {v}"),
                };
            }
            "--rocks-l0-trigger" => cfg.l0_trigger = v.parse().expect("bad --rocks-l0-trigger"),
            "--rocks-l0-slowdown" => cfg.l0_slowdown = v.parse().expect("bad --rocks-l0-slowdown"),
            "--rocks-l0-stop" => cfg.l0_stop = v.parse().expect("bad --rocks-l0-stop"),
            "--rocks-block-kb" => cfg.block_kb = v.parse().expect("bad --rocks-block-kb"),
            "--rocks-block-hash" => cfg.block_hash_index = parse_bool(v),
            "--rocks-compaction-readahead-kb" => {
                cfg.compaction_readahead_kb =
                    v.parse().expect("bad --rocks-compaction-readahead-kb")
            }
            "--rocks-stats" => cfg.stats = parse_bool(v),
            other => {
                eprintln!("unknown rocksdb flag: {other}");
                std::process::exit(2);
            }
        }
    }
}

struct PhaseReport<'a> {
    engine: &'a str,
    preset: &'a str,
    phase: &'a str,
    threads: usize,
    elapsed_s: f64,
    reads: &'a Hist,
    writes: &'a Hist,
    engine_stall_ms: Option<f64>,
    io: ProcIo,
    mem: ProcMem,
    dir_bytes: u64,
    extra: String,
    reopen_fields: Option<String>,
}

fn emit_json(r: &PhaseReport<'_>) {
    let total_ops = r.reads.count + r.writes.count;
    let ops_per_s = if r.elapsed_s > 0.0 { total_ops as f64 / r.elapsed_s } else { 0.0 };
    let r_ops_s = if r.elapsed_s > 0.0 { r.reads.count as f64 / r.elapsed_s } else { 0.0 };
    let w_ops_s = if r.elapsed_s > 0.0 { r.writes.count as f64 / r.elapsed_s } else { 0.0 };
    let stall_100us_ms = r.writes.stall_100us_ns as f64 / 1e6;
    let stall_1ms_ms = r.writes.stall_1ms_ns as f64 / 1e6;
    let eng_stall = match r.engine_stall_ms {
        Some(v) => format!("{v:.2}"),
        None => "null".to_string(),
    };
    let reopen_part = match &r.reopen_fields {
        Some(s) => format!(",{s}"),
        None => String::new(),
    };
    let line = format!(
        "{{\"engine\":{},\"preset\":{},\"phase\":{},\"threads\":{},\"elapsed_s\":{:.4},\
         \"ops\":{},\"ops_per_s\":{:.1},\
         \"read_ops\":{},\"read_ops_per_s\":{:.1},\"read_us\":{},\
         \"write_ops\":{},\"write_ops_per_s\":{:.1},\"write_us\":{},\
         \"stall_ms\":{:.2},\"stall_1ms_ms\":{:.2},\"engine_stall_ms\":{},\
         \"rss_anon_mb\":{:.2},\"rss_file_mb\":{:.2},\"rss_total_mb\":{:.2},\"rss_peak_mb\":{:.2},\
         \"io_read_bytes\":{},\"io_write_bytes\":{},\"dir_bytes\":{},\"extra\":{}{}}}",
        json_str(r.engine),
        json_str(r.preset),
        json_str(r.phase),
        r.threads,
        r.elapsed_s,
        total_ops,
        ops_per_s,
        r.reads.count,
        r_ops_s,
        r.reads.json(),
        r.writes.count,
        w_ops_s,
        r.writes.json(),
        stall_100us_ms,
        stall_1ms_ms,
        eng_stall,
        r.mem.anon_mb,
        r.mem.file_mb,
        r.mem.total_mb,
        r.mem.peak_mb,
        r.io.read_bytes,
        r.io.write_bytes,
        r.dir_bytes,
        r.extra,
        reopen_part,
    );
    let mut out = io::stdout().lock();
    writeln!(out, "{line}").unwrap();
    out.flush().unwrap();
}

fn run_suite<S: Store, F: Fn() -> S>(args: &Args, preset_label: &str, open_fn: F) {
    let db = open_fn();
    let n = args.keys;
    let vlen = args.value_len;
    let dur = Duration::from_secs(args.secs);
    let empty = Hist::new();

    // ---- Phase 1: Load N keys in random order, load_threads (default 8) ----
    {
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let t0 = Instant::now();
        let merged = Mutex::new(Hist::new());
        let lt = args.load_threads as u64;
        thread::scope(|s| {
            for t in 0..lt {
                let db = &db;
                let merged = &merged;
                s.spawn(move || {
                    let mut h = Hist::new();
                    let mut val = vec![0u8; vlen];
                    let mut i = t;
                    while i < n {
                        let ku = key_u64(i);
                        let kb = ku.to_be_bytes();
                        fill_value(ku, 0, &mut val);
                        let op = Instant::now();
                        db.put(&kb, &val);
                        h.record(op.elapsed().as_nanos() as u64);
                        i += lt;
                    }
                    merged.lock().unwrap().merge(&h);
                });
            }
        });
        db.sync();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let writes = merged.into_inner().unwrap();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: "load",
            threads: args.load_threads,
            elapsed_s,
            reads: &empty,
            writes: &writes,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: None,
        });
    }

    // ---- Optional settle before phase 2 ----
    if args.settle {
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let t0 = Instant::now();
        db.settle();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: "settle",
            threads: 1,
            elapsed_s,
            reads: &empty,
            writes: &empty,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: None,
        });
    }

    thread::sleep(Duration::from_secs(args.rest));

    // ---- Phase 2: Random gets, 1 and T (default 16) threads ----
    for &threads in &[1usize, args.threads] {
        let phase_name = if threads == 1 {
            "get_1t".to_string()
        } else {
            format!("get_{threads}t")
        };
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let stop = AtomicBool::new(false);
        let merged = Mutex::new(Hist::new());
        let phase_ref = phase_name.as_str();
        let t0 = Instant::now();
        thread::scope(|s| {
            for t in 0..threads {
                let db = &db;
                let stop = &stop;
                let merged = &merged;
                s.spawn(move || {
                    let mut h = Hist::new();
                    let mut c = ((t as u64) << 40) | ((threads as u64) << 32);
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..16 {
                            c = c.wrapping_add(1);
                            let id = mix(c) % n;
                            let kb = key_bytes(id);
                            let op = Instant::now();
                            if !db.get_verify(&kb, vlen, true) {
                                eprintln!("MISSING KEY {id} during {phase_ref}");
                                std::process::abort();
                            }
                            h.record(op.elapsed().as_nanos() as u64);
                        }
                    }
                    merged.lock().unwrap().merge(&h);
                });
            }
            thread::sleep(dur);
            stop.store(true, Ordering::Relaxed);
        });
        let elapsed_s = t0.elapsed().as_secs_f64();
        let reads = merged.into_inner().unwrap();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: &phase_name,
            threads,
            elapsed_s,
            reads: &reads,
            writes: &empty,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: None,
        });
    }

    // ---- Phase 3: Gets of absent keys (1 and T threads) ----
    for &threads in &[1usize, args.threads] {
        let phase_name = if threads == 1 {
            "absent_1t".to_string()
        } else {
            format!("absent_{threads}t")
        };
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let stop = AtomicBool::new(false);
        let merged = Mutex::new(Hist::new());
        let t0 = Instant::now();
        thread::scope(|s| {
            for t in 0..threads {
                let db = &db;
                let stop = &stop;
                let merged = &merged;
                s.spawn(move || {
                    let mut h = Hist::new();
                    let mut c = ((t as u64) << 40) | 1;
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..64 {
                            c = c.wrapping_add(1);
                            let kb = absent_key_bytes(c, n);
                            let op = Instant::now();
                            if db.get_verify(&kb, vlen, true) {
                                eprintln!("UNEXPECTED KEY FOUND for absent lookup {c}");
                                std::process::abort();
                            }
                            h.record(op.elapsed().as_nanos() as u64);
                        }
                    }
                    merged.lock().unwrap().merge(&h);
                });
            }
            thread::sleep(dur);
            stop.store(true, Ordering::Relaxed);
        });
        let elapsed_s = t0.elapsed().as_secs_f64();
        let reads = merged.into_inner().unwrap();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: &phase_name,
            threads,
            elapsed_s,
            reads: &reads,
            writes: &empty,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: None,
        });
    }

    // ---- Phase 4: Scans of 100 from random starts ----
    {
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let mut h = Hist::new();
        let mut first_op_us = 0.0f64;
        let t0 = Instant::now();
        let mut c = 1u64;
        while t0.elapsed() < dur || h.count == 0 {
            // Shift right by 1 so start is in the lower half of u64 space -> always >= 100 keys.
            let start = (mix(c.wrapping_mul(31)) >> 1).to_be_bytes();
            let op = Instant::now();
            let got = db.scan_verify(&start, 100, vlen, true);
            let ns = op.elapsed().as_nanos() as u64;
            if h.count == 0 {
                first_op_us = ns as f64 / 1e3;
            }
            if got != 100 {
                eprintln!("SHORT SCAN: got {got} keys (expected 100)");
                std::process::abort();
            }
            h.record(ns);
            c = c.wrapping_add(1);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: "scan_100",
            threads: 1,
            elapsed_s,
            reads: &h,
            writes: &empty,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: Some(format!("\"first_op_us\":{first_op_us:.2}")),
        });
    }

    // ---- Phase 5: 50% gets / 50% overwrites, uniform and zipf 0.99, T threads ----
    let zipf = Zipf::new(n, 0.99);
    let gen_counter = AtomicU64::new(1);
    for &(phase_name, use_zipf) in &[("mixed_uniform", false), ("mixed_zipf", true)] {
        let io0 = ProcIo::read();
        let st0 = db.engine_stall_ms();
        let stop = AtomicBool::new(false);
        let r_merged = Mutex::new(Hist::new());
        let w_merged = Mutex::new(Hist::new());
        let t0 = Instant::now();
        thread::scope(|s| {
            for t in 0..args.threads {
                let db = &db;
                let stop = &stop;
                let r_merged = &r_merged;
                let w_merged = &w_merged;
                let gen_counter = &gen_counter;
                s.spawn(move || {
                    let mut rh = Hist::new();
                    let mut wh = Hist::new();
                    let mut val = vec![0u8; vlen];
                    let seed = ((t as u64) << 40) ^ if use_zipf { 0x5a1f_99 } else { 0x001f_00 };
                    let mut rng = Rng::new(seed);
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..16 {
                            let id = if use_zipf {
                                zipf.sample(&mut rng)
                            } else {
                                rng.next_u64() % n
                            };
                            let ku = key_u64(id);
                            let kb = ku.to_be_bytes();
                            let is_write = (rng.next_u64() & 1) == 1;
                            if is_write {
                                let g = gen_counter.fetch_add(1, Ordering::Relaxed);
                                fill_value(ku, g, &mut val);
                                let op = Instant::now();
                                db.put(&kb, &val);
                                wh.record(op.elapsed().as_nanos() as u64);
                            } else {
                                let op = Instant::now();
                                if !db.get_verify(&kb, vlen, false) {
                                    eprintln!("MISSING KEY {id} during {phase_name}");
                                    std::process::abort();
                                }
                                rh.record(op.elapsed().as_nanos() as u64);
                            }
                        }
                    }
                    r_merged.lock().unwrap().merge(&rh);
                    w_merged.lock().unwrap().merge(&wh);
                });
            }
            thread::sleep(dur);
            stop.store(true, Ordering::Relaxed);
        });
        db.sync();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let reads = r_merged.into_inner().unwrap();
        let writes = w_merged.into_inner().unwrap();
        let eng_stall = db.engine_stall_ms().zip(st0).map(|(a, b)| (a - b).max(0.0));
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: phase_name,
            threads: args.threads,
            elapsed_s,
            reads: &reads,
            writes: &writes,
            engine_stall_ms: eng_stall,
            io: ProcIo::read().delta(io0),
            mem: ProcMem::read(),
            dir_bytes: dir_bytes(&args.dir),
            extra: db.extra_json(),
            reopen_fields: None,
        });
    }

    // ---- Phase 6: Close, drop caches as far as possible, reopen, first get ----
    {
        let io0 = ProcIo::read();
        let t_total = Instant::now();

        let t_close = Instant::now();
        db.close();
        let close_ms = t_close.elapsed().as_secs_f64() * 1e3;

        let t_drop = Instant::now();
        let (evicted_files, evicted_bytes) = drop_dir_caches(&args.dir);
        let drop_cache_ms = t_drop.elapsed().as_secs_f64() * 1e3;

        let io_before_reopen = ProcIo::read();
        let t_reopen = Instant::now();
        let db2 = open_fn();
        let reopen_ms = t_reopen.elapsed().as_secs_f64() * 1e3;
        let reopen_io = ProcIo::read().delta(io_before_reopen);

        // Key id = n / 3: written early in phase 1 and very cold in zipf -> on disk.
        let cold_id = n / 3;
        let cold_kb = key_bytes(cold_id);
        let io_before_get = ProcIo::read();
        let t_get = Instant::now();
        if !db2.get_verify(&cold_kb, vlen, false) {
            eprintln!("MISSING KEY {cold_id} on reopen first get");
            std::process::abort();
        }
        let first_get_ns = t_get.elapsed().as_nanos() as u64;
        let first_get_io = ProcIo::read().delta(io_before_get);
        let mut rh = Hist::new();
        rh.record(first_get_ns);

        let extra = db2.extra_json();
        let mem = ProcMem::read();
        let total_io = ProcIo::read().delta(io0);
        let elapsed_s = t_total.elapsed().as_secs_f64();
        let reopen_fields = format!(
            "\"close_ms\":{close_ms:.2},\"drop_cache_ms\":{drop_cache_ms:.2},\
             \"evicted_files\":{evicted_files},\"evicted_bytes\":{evicted_bytes},\
             \"reopen_ms\":{reopen_ms:.2},\"reopen_io_read_bytes\":{},\
             \"first_get_us\":{:.2},\"first_get_io_read_bytes\":{}",
            reopen_io.read_bytes,
            first_get_ns as f64 / 1e3,
            first_get_io.read_bytes,
        );
        emit_json(&PhaseReport {
            engine: &args.engine,
            preset: preset_label,
            phase: "reopen",
            threads: 1,
            elapsed_s,
            reads: &rh,
            writes: &empty,
            engine_stall_ms: None,
            io: total_io,
            mem,
            dir_bytes: dir_bytes(&args.dir),
            extra,
            reopen_fields: Some(reopen_fields),
        });
        db2.close();
    }
}

fn ensure_dir_ready(dir: &Path) {
    std::fs::create_dir_all(dir).expect("failed to create data dir");
    let non_empty = std::fs::read_dir(dir)
        .expect("failed to read data dir")
        .next()
        .is_some();
    if non_empty {
        eprintln!("error: data directory {} is not empty", dir.display());
        std::process::exit(1);
    }
}

fn main() {
    let args = parse_args();
    ensure_dir_ready(&args.dir);

    match args.engine.as_str() {
        "kiban" => {
            let cfg = KibanConfig {
                memory_mib: args.memory_mib,
                hot_mib: args.hot_mib,
                ckpt_mib: args.kiban_ckpt_mib,
                lanes: args.kiban_lanes,
                arena_kb: args.kiban_arena_kb,
                commit_ms: 5,
            };
            let label = format!("hot{}m", cfg.effective_hot_mib());
            let dir = args.dir.clone();
            run_suite(&args, &label, || KibanStore::open(&dir, cfg.clone()));
        }
        "rocksdb" => {
            let mut cfg = RocksConfig::from_preset(&args.preset, args.memory_mib)
                .unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            apply_rocks_overrides(&mut cfg, &args.rocks_overrides);
            let label = cfg.preset.clone();
            let dir = args.dir.clone();
            run_suite(&args, &label, || RocksStore::open(&dir, cfg.clone()));
        }
        _ => unreachable!(),
    }
}

//! Open-loop mixed read/write file-backed benchmark with concurrent compaction,
//! explicit durability-sync semantics, scheduled-arrival (backlog-inclusive) vs
//! service latency percentiles, and full reopen verification.
//!
//! Run `cargo run --release --example open_loop -- --help` for usage.

use kiban_omega::{
    compress::LangCodec,
    db::{KibanOmega, KibanOmegaOptions},
    wal::FileBackend,
};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const MAX_LANES: usize = 16;
const TEMPLATE: &[u8] = b"memory: the quick brown fox jumped over the lazy dog. ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncMode {
    /// Foreground writes call `put_key` only (in-memory WAL append; zero foreground
    /// `fdatasync`). Durability relies on background flusher, compaction, or final `sync_all`.
    Buffered,
    /// Foreground writes call `put_key`, and every `sync_every` writes on a lane calls
    /// `wal().flush_and_sync_lane(lane)` (data + parity `fdatasync`).
    Batch,
    /// Every foreground write calls `put_key` then `wal().wait_durable(tok)` (commit-path
    /// data-only `fdatasync`; parity is synced later by background flusher or `sync_all`).
    Commit,
    /// Every foreground write calls `put_key` then `wal().flush_and_sync_lane(lane)`
    /// (data + parity `fdatasync`).
    Full,
}

impl SyncMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Buffered => "buffered",
            Self::Batch => "batch",
            Self::Commit => "commit",
            Self::Full => "full",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "buffered" => Ok(Self::Buffered),
            "batch" => Ok(Self::Batch),
            "commit" => Ok(Self::Commit),
            "full" => Ok(Self::Full),
            other => Err(format!(
                "invalid --sync-mode '{other}': expected buffered, batch, commit, or full"
            )),
        }
    }
}

#[derive(Clone, Debug)]
struct Config {
    dir: PathBuf,
    lanes: usize,
    keys: usize,
    value_size: usize,
    rate: f64,
    ops: usize,
    write_pct: usize,
    seed: u64,
    compactions: usize,
    sync_mode: SyncMode,
    sync_every: usize,
    bg_flusher: bool,
    bg_flush_ms: u64,
    max_queue: usize,
    parity: bool,
    dedup: bool,
    arena_mib: usize,
}

fn print_usage() {
    eprintln!(
        "\
Usage: open_loop --dir <fresh_dir> [options]

Options:
  --dir <path>           Fresh database directory (required; must not exist)
  --lanes <n>            WAL lanes & single-lane workers, 1..={MAX_LANES} (default: 4)
  --keys <n>             Preloaded key count, multiple of --lanes (default: 4096)
  --value-size <bytes>   Value size >= 16 (default: 256)
  --rate <ops/s>         Fixed aggregate offered arrival rate > 0 (default: 5000)
  --ops <n>              Total scheduled operations >= --lanes (default: 4000)
  --write-pct <0..100>   Write percentage of scheduled ops (default: 20)
  --seed <u64>           Deterministic PRNG seed (default: 42)
  --compactions <n>      Concurrent db.compact() calls during run (default: 2)
  --sync-mode <mode>     buffered | batch | commit | full (default: batch)
  --sync-every <n>       Writes per lane sync in batch mode (default: 64)
  --bg-flusher           Enable WAL background flusher (default: off)
  --bg-flush-ms <ms>     Background flusher sleep interval in ms (default: 2)
  --max-queue <n>        Safety cap on total queued backlog ops (default: 262144)
  --parity <bool>        Enable GF(2^8) parity frames (default: true)
  --dedup <bool>         Enable DedupManifold during compaction (default: false)
  --arena-mib <n>        ValueManifold arena capacity in MiB (default: 8)
  --help                 Show this help text"
    );
}

fn parse_bool(flag: &str, s: &str) -> Result<bool, String> {
    match s {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("invalid boolean for {flag}: '{s}'")),
    }
}

fn parse_args() -> Result<Option<Config>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(None);
    }

    let mut dir: Option<PathBuf> = None;
    let mut lanes = 4usize;
    let mut keys = 4096usize;
    let mut value_size = 256usize;
    let mut rate = 5000.0f64;
    let mut ops = 4000usize;
    let mut write_pct = 20usize;
    let mut seed = 42u64;
    let mut compactions = 2usize;
    let mut sync_mode = SyncMode::Batch;
    let mut sync_every = 64usize;
    let mut bg_flusher = false;
    let mut bg_flush_ms = 2u64;
    let mut max_queue = 262_144usize;
    let mut parity = true;
    let mut dedup = false;
    let mut arena_mib = 8usize;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--dir" => dir = Some(PathBuf::from(next(&mut i)?)),
            "--lanes" => lanes = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--keys" => keys = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--value-size" => {
                value_size = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--rate" => rate = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--ops" => ops = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--write-pct" => {
                write_pct = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--seed" => seed = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--compactions" => {
                compactions = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--sync-mode" => sync_mode = SyncMode::parse(next(&mut i)?)?,
            "--sync-every" => {
                sync_every = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--bg-flusher" => bg_flusher = true,
            "--bg-flush-ms" => {
                bg_flush_ms = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--max-queue" => {
                max_queue = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--parity" => parity = parse_bool(flag, next(&mut i)?)?,
            "--dedup" => dedup = parse_bool(flag, next(&mut i)?)?,
            "--arena-mib" => {
                arena_mib = next(&mut i)?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let dir = dir.ok_or_else(|| "--dir <fresh_dir> is required".to_string())?;
    if lanes == 0 || lanes > MAX_LANES {
        return Err(format!("--lanes must be in 1..={MAX_LANES}"));
    }
    if keys < lanes || !keys.is_multiple_of(lanes) {
        return Err("--keys must be >= --lanes and a multiple of --lanes".to_string());
    }
    if value_size < 16 {
        return Err("--value-size must be >= 16".to_string());
    }
    if !rate.is_finite() || rate <= 0.0 {
        return Err("--rate must be finite and > 0".to_string());
    }
    if ops < lanes {
        return Err("--ops must be >= --lanes".to_string());
    }
    if write_pct > 100 {
        return Err("--write-pct must be in 0..=100".to_string());
    }
    if sync_every == 0 {
        return Err("--sync-every must be >= 1".to_string());
    }
    if max_queue == 0 {
        return Err("--max-queue must be >= 1".to_string());
    }
    if arena_mib == 0 {
        return Err("--arena-mib must be >= 1".to_string());
    }
    if dir.exists() {
        return Err(format!(
            "--dir '{}' already exists; pass a fresh directory path",
            dir.display()
        ));
    }

    Ok(Some(Config {
        dir,
        lanes,
        keys,
        value_size,
        rate,
        ops,
        write_pct,
        seed,
        compactions,
        sync_mode,
        sync_every,
        bg_flusher,
        bg_flush_ms,
        max_queue,
        parity,
        dedup,
        arena_mib,
    }))
}

#[inline]
fn key(id: usize) -> [u8; 11] {
    let mut k = *b"kv:00000000";
    k[3..].copy_from_slice(&(id as u64).to_le_bytes());
    k
}

#[inline]
fn fill(buf: &mut [u8], id: usize, version: u64) {
    buf[..8].copy_from_slice(&(id as u64).to_le_bytes());
    buf[8..16].copy_from_slice(&version.to_le_bytes());
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn scheduled_time(run_start: Instant, seq: u64, rate: f64) -> Instant {
    let offset_ns = ((seq as f64) * 1_000_000_000.0 / rate).round() as u64;
    run_start + Duration::from_nanos(offset_ns)
}

#[derive(Clone, Copy)]
struct Request {
    scheduled_at: Instant,
    key_id: usize,
    is_write: bool,
    version: u64,
}

struct LaneQueue {
    buf: Mutex<VecDeque<Request>>,
    cv: Condvar,
}

impl LaneQueue {
    fn new() -> Self {
        Self {
            buf: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }

    fn push(&self, req: Request) -> (usize, Instant) {
        let mut q = self.buf.lock().unwrap();
        let enqueued_at = Instant::now();
        q.push_back(req);
        let depth = q.len();
        self.cv.notify_one();
        (depth, enqueued_at)
    }

    fn pop(&self, done: &AtomicBool) -> Option<Request> {
        let mut q = self.buf.lock().unwrap();
        loop {
            if let Some(req) = q.pop_front() {
                return Some(req);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
            q = self.cv.wait(q).unwrap();
        }
    }
}

#[derive(Default)]
struct WorkerStats {
    read_queue_ns: Vec<u64>,
    read_service_ns: Vec<u64>,
    read_arrival_ns: Vec<u64>,
    write_queue_ns: Vec<u64>,
    write_put_ns: Vec<u64>,
    write_sync_wait_ns: Vec<u64>,
    write_service_ns: Vec<u64>,
    write_arrival_ns: Vec<u64>,
    sync_batch_ns: Vec<u64>,
    buffered_only_writes: usize,
    data_only_synced_writes: usize,
    data_and_parity_synced_writes: usize,
    max_lane_queue_wait_ns: u64,
}

impl WorkerStats {
    fn merge(&mut self, other: Self) {
        self.read_queue_ns.extend(other.read_queue_ns);
        self.read_service_ns.extend(other.read_service_ns);
        self.read_arrival_ns.extend(other.read_arrival_ns);
        self.write_queue_ns.extend(other.write_queue_ns);
        self.write_put_ns.extend(other.write_put_ns);
        self.write_sync_wait_ns.extend(other.write_sync_wait_ns);
        self.write_service_ns.extend(other.write_service_ns);
        self.write_arrival_ns.extend(other.write_arrival_ns);
        self.sync_batch_ns.extend(other.sync_batch_ns);
        self.buffered_only_writes += other.buffered_only_writes;
        self.data_only_synced_writes += other.data_only_synced_writes;
        self.data_and_parity_synced_writes += other.data_and_parity_synced_writes;
        self.max_lane_queue_wait_ns = self
            .max_lane_queue_wait_ns
            .max(other.max_lane_queue_wait_ns);
    }
}

struct CompactSample {
    index: usize,
    scheduled_offset_ms: f64,
    start_offset_ms: f64,
    duration_ms: f64,
    transport_keys_indexed: usize,
    cold_compressed_records: usize,
    dedup_rebased_records: usize,
    lthash_verified: bool,
    crc_combine_verified: bool,
}

/// Nearest-rank percentile index for `p_mille` in `0..=1000` (e.g. 999 => p99.9).
fn percentile_idx(len: usize, p_mille: usize) -> usize {
    debug_assert!(len > 0);
    let rank = ((len as u128) * (p_mille as u128)).div_ceil(1000) as usize;
    rank.saturating_sub(1).min(len - 1)
}

fn print_latency(label: &str, mut samples_ns: Vec<u64>) {
    if samples_ns.is_empty() {
        println!("latency.{label} n=0");
        return;
    }
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let sum: u128 = samples_ns.iter().map(|&x| x as u128).sum();
    let mean_us = (sum as f64 / n as f64) / 1000.0;
    let p = |mille: usize| samples_ns[percentile_idx(n, mille)] as f64 / 1000.0;
    println!(
        "latency.{label} n={n} mean_us={mean_us:.2} p50_us={:.2} p90_us={:.2} p95_us={:.2} p99_us={:.2} p999_us={:.2} max_us={:.2}",
        p(500),
        p(900),
        p(950),
        p(990),
        p(999),
        samples_ns[n - 1] as f64 / 1000.0,
    );
}

fn update_max(target: &AtomicUsize, candidate: usize) {
    let mut cur = target.load(Ordering::Relaxed);
    while candidate > cur {
        match target.compare_exchange_weak(cur, candidate, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

fn read_vm_hwm() -> Option<String> {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .map(str::to_string)
        })
}

fn run(cfg: &Config) -> Result<(), String> {
    std::fs::create_dir(&cfg.dir)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.dir.display()))?;

    let template: Vec<u8> = TEMPLATE
        .iter()
        .copied()
        .cycle()
        .take(cfg.value_size)
        .collect();
    let opts = KibanOmegaOptions {
        num_lanes: cfg.lanes,
        enable_parity: cfg.parity,
        bg_flush_interval: Duration::from_millis(cfg.bg_flush_ms),
        arena_capacity: cfg.arena_mib << 20,
        enable_dedup: cfg.dedup,
        lang_codec: Some(LangCodec::train([template.as_slice()])),
        ..Default::default()
    };

    let open_db = || {
        let backend = FileBackend::open(&cfg.dir, cfg.lanes)
            .map_err(|e| format!("FileBackend::open failed: {e}"))?;
        let db = KibanOmega::open_with_backend(Arc::new(backend), opts.clone())
            .map_err(|e| format!("KibanOmega::open_with_backend failed: {e}"))?;
        Ok::<_, String>(db)
    };

    let db = open_db()?;
    if cfg.bg_flusher {
        db.wal().start_background_flusher();
    }

    let keys_per_lane = cfg.keys / cfg.lanes;
    let load_start = Instant::now();
    std::thread::scope(|scope| {
        for lane in 0..cfg.lanes {
            let db = &db;
            let mut val = template.clone();
            scope.spawn(move || {
                for j in 0..keys_per_lane {
                    let id = j * cfg.lanes + lane;
                    fill(&mut val, id, 0);
                    db.put_key(lane as u16, &key(id), &val)
                        .expect("load put_key failed");
                    if j % 2048 == 2047 {
                        db.wal()
                            .flush_and_sync_lane(lane as u16)
                            .expect("load flush_and_sync_lane failed");
                    }
                }
            });
        }
    });
    db.sync_all()
        .map_err(|e| format!("initial sync_all failed: {e}"))?;
    let load_secs = load_start.elapsed().as_secs_f64();

    let offered_duration_secs = cfg.ops as f64 / cfg.rate;
    println!(
        "config dir={} lanes={} keys={} value_size={} rate={:.2} ops={} offered_secs={:.3} write_pct={} seed={} compactions={} sync_mode={} sync_every={} bg_flusher={} bg_flush_ms={} parity={} dedup={} arena_mib={}",
        cfg.dir.display(),
        cfg.lanes,
        cfg.keys,
        cfg.value_size,
        cfg.rate,
        cfg.ops,
        offered_duration_secs,
        cfg.write_pct,
        cfg.seed,
        cfg.compactions,
        cfg.sync_mode.as_str(),
        cfg.sync_every,
        cfg.bg_flusher,
        cfg.bg_flush_ms,
        cfg.parity,
        cfg.dedup,
        cfg.arena_mib,
    );
    println!(
        "load keys={} value_size={} elapsed_secs={load_secs:.4}",
        cfg.keys, cfg.value_size
    );

    let queues: Vec<LaneQueue> = (0..cfg.lanes).map(|_| LaneQueue::new()).collect();
    let done = AtomicBool::new(false);
    let in_flight = AtomicUsize::new(0);
    let max_in_flight = AtomicUsize::new(0);
    let max_lane_depths: Vec<AtomicUsize> = (0..cfg.lanes).map(|_| AtomicUsize::new(0)).collect();
    let overflowed = AtomicBool::new(false);

    // Pre-initialize oracle versions to 0; mutated solely by the generator thread
    // before pushing requests to per-lane FIFO queues so each worker observes an
    // exact deterministic expected version for every read.
    let mut versions = vec![vec![0u64; keys_per_lane]; cfg.lanes];

    let run_start = Instant::now();
    let (worker_stats, compact_samples, gen_lag_ns, dispatch_secs, total_secs) =
        std::thread::scope(|scope| {
            let worker_handles: Vec<_> = (0..cfg.lanes)
                .map(|lane| {
                    let db = &db;
                    let queue = &queues[lane];
                    let done = &done;
                    let in_flight = &in_flight;
                    let sync_mode = cfg.sync_mode;
                    let sync_every = cfg.sync_every;
                    let mut buf = template.clone();
                    scope.spawn(move || {
                        let mut st = WorkerStats::default();
                        let mut pending_since_sync = 0usize;
                        while let Some(req) = queue.pop(done) {
                            let dequeued_at = Instant::now();
                            in_flight.fetch_sub(1, Ordering::Relaxed);
                            let queue_wait_ns = dequeued_at
                                .saturating_duration_since(req.scheduled_at)
                                .as_nanos() as u64;
                            st.max_lane_queue_wait_ns =
                                st.max_lane_queue_wait_ns.max(queue_wait_ns);
                            fill(&mut buf, req.key_id, req.version);
                            let k = key(req.key_id);

                            if req.is_write {
                                let put_start = Instant::now();
                                let tok = db
                                    .put_key(lane as u16, &k, &buf)
                                    .expect("open-loop put_key failed");
                                let put_ns = put_start.elapsed().as_nanos() as u64;
                                let mut sync_ns = 0u64;
                                match sync_mode {
                                    SyncMode::Buffered => {
                                        st.buffered_only_writes += 1;
                                    }
                                    SyncMode::Batch => {
                                        pending_since_sync += 1;
                                        if pending_since_sync >= sync_every {
                                            let sync_start = Instant::now();
                                            db.wal()
                                                .flush_and_sync_lane(lane as u16)
                                                .expect("batch flush_and_sync_lane failed");
                                            sync_ns = sync_start.elapsed().as_nanos() as u64;
                                            st.sync_batch_ns.push(sync_ns);
                                            st.data_and_parity_synced_writes += 1;
                                            pending_since_sync = 0;
                                        } else {
                                            st.buffered_only_writes += 1;
                                        }
                                    }
                                    SyncMode::Commit => {
                                        let sync_start = Instant::now();
                                        let _gate = db.wal().wait_durable(tok);
                                        sync_ns = sync_start.elapsed().as_nanos() as u64;
                                        st.data_only_synced_writes += 1;
                                    }
                                    SyncMode::Full => {
                                        let sync_start = Instant::now();
                                        db.wal()
                                            .flush_and_sync_lane(lane as u16)
                                            .expect("full flush_and_sync_lane failed");
                                        sync_ns = sync_start.elapsed().as_nanos() as u64;
                                        st.data_and_parity_synced_writes += 1;
                                    }
                                }
                                let done_at = Instant::now();
                                let service_ns =
                                    done_at.saturating_duration_since(dequeued_at).as_nanos()
                                        as u64;
                                let arrival_ns = done_at
                                    .saturating_duration_since(req.scheduled_at)
                                    .as_nanos()
                                    as u64;
                                st.write_queue_ns.push(queue_wait_ns);
                                st.write_put_ns.push(put_ns);
                                st.write_sync_wait_ns.push(sync_ns);
                                st.write_service_ns.push(service_ns);
                                st.write_arrival_ns.push(arrival_ns);
                            } else {
                                let got = db
                                    .get_key(&k)
                                    .unwrap_or_else(|| panic!("missing key {}", req.key_id));
                                let done_at = Instant::now();
                                assert!(
                                    got == buf,
                                    "payload mismatch for key {} (lane {lane}) expected version {}",
                                    req.key_id,
                                    req.version
                                );
                                let service_ns =
                                    done_at.saturating_duration_since(dequeued_at).as_nanos()
                                        as u64;
                                let arrival_ns = done_at
                                    .saturating_duration_since(req.scheduled_at)
                                    .as_nanos()
                                    as u64;
                                st.read_queue_ns.push(queue_wait_ns);
                                st.read_service_ns.push(service_ns);
                                st.read_arrival_ns.push(arrival_ns);
                            }
                        }
                        st
                    })
                })
                .collect();

            let compact_handle = scope.spawn(|| {
                let mut samples = Vec::with_capacity(cfg.compactions);
                for c in 0..cfg.compactions {
                    let frac = (c + 1) as f64 / (cfg.compactions + 1) as f64;
                    let target = run_start + Duration::from_secs_f64(offered_duration_secs * frac);
                    let now = Instant::now();
                    if target > now {
                        std::thread::sleep(target - now);
                    }
                    let start = Instant::now();
                    let report = db.try_compact().expect("open-loop compaction failed");
                    let dur = start.elapsed();
                    samples.push(CompactSample {
                        index: c,
                        scheduled_offset_ms: target
                            .saturating_duration_since(run_start)
                            .as_secs_f64()
                            * 1000.0,
                        start_offset_ms: start.saturating_duration_since(run_start).as_secs_f64()
                            * 1000.0,
                        duration_ms: dur.as_secs_f64() * 1000.0,
                        transport_keys_indexed: report.transport_keys_indexed,
                        cold_compressed_records: report.cold_compressed_records,
                        dedup_rebased_records: report.dedup_rebased_records,
                        lthash_verified: report.lthash_verified,
                        crc_combine_verified: report.crc_combine_verified,
                    });
                }
                samples
            });

            // Open-loop request generator: schedules requests at ideal timestamps
            // `run_start + seq / rate` independent of worker completion times.
            let mut rng = if cfg.seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                cfg.seed
            };
            let mut gen_lag_ns = Vec::with_capacity(cfg.ops);
            for seq in 0..cfg.ops {
                let sched = scheduled_time(run_start, seq as u64, cfg.rate);
                let now = Instant::now();
                if sched > now {
                    let rem = sched - now;
                    if rem > Duration::from_millis(1) {
                        std::thread::sleep(rem - Duration::from_micros(500));
                    }
                    while Instant::now() < sched {
                        std::hint::spin_loop();
                    }
                }

                let cur_in_flight = in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                if cur_in_flight > cfg.max_queue {
                    overflowed.store(true, Ordering::Release);
                    in_flight.fetch_sub(1, Ordering::Relaxed);
                    break;
                }
                update_max(&max_in_flight, cur_in_flight);

                let lane = (xorshift64(&mut rng) as usize) % cfg.lanes;
                let j = (xorshift64(&mut rng) as usize) % keys_per_lane;
                let is_write = (xorshift64(&mut rng) as usize) % 100 < cfg.write_pct;
                if is_write {
                    versions[lane][j] += 1;
                }
                let version = versions[lane][j];
                let key_id = j * cfg.lanes + lane;
                let (depth, enqueued_at) = queues[lane].push(Request {
                    scheduled_at: sched,
                    key_id,
                    is_write,
                    version,
                });
                gen_lag_ns.push(enqueued_at.saturating_duration_since(sched).as_nanos() as u64);
                update_max(&max_lane_depths[lane], depth);
            }
            let dispatch_secs = run_start.elapsed().as_secs_f64();

            done.store(true, Ordering::Release);
            for q in &queues {
                let _guard = q.buf.lock().unwrap();
                q.cv.notify_all();
            }

            let mut merged = WorkerStats::default();
            for handle in worker_handles {
                merged.merge(handle.join().expect("worker thread panicked"));
            }
            let total_secs = run_start.elapsed().as_secs_f64();
            let compact_samples = compact_handle.join().expect("compaction thread panicked");
            (
                merged,
                compact_samples,
                gen_lag_ns,
                dispatch_secs,
                total_secs,
            )
        });

    if overflowed.load(Ordering::Acquire) {
        return Err(format!(
            "backlog exceeded --max-queue ({}); lower --rate, reduce --ops, or raise --max-queue",
            cfg.max_queue
        ));
    }

    for sample in &compact_samples {
        assert!(
            sample.lthash_verified && sample.crc_combine_verified,
            "compaction {} integrity failed: lthash={} crc={}",
            sample.index,
            sample.lthash_verified,
            sample.crc_combine_verified
        );
    }

    let final_sync_start = Instant::now();
    db.sync_all()
        .map_err(|e| format!("final sync_all failed: {e}"))?;
    let final_sync_secs = final_sync_start.elapsed().as_secs_f64();
    let total_with_sync_secs = run_start.elapsed().as_secs_f64();
    db.wal().stop_background_flusher();

    let reads = worker_stats.read_arrival_ns.len();
    let writes = worker_stats.write_arrival_ns.len();
    let total_ops = reads + writes;
    assert_eq!(total_ops, cfg.ops, "completed op count mismatch");

    let drain_secs = (total_secs - dispatch_secs).max(0.0);
    let max_lane_depth: usize = max_lane_depths
        .iter()
        .map(|d| d.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);

    let total_compressed: usize = compact_samples
        .iter()
        .map(|s| s.cold_compressed_records)
        .sum();
    for s in &compact_samples {
        println!(
            "compaction idx={} sched_ms={:.2} start_ms={:.2} duration_ms={:.2} indexed={} cold_compressed={} dedup_rebased={} lthash={} crc={}",
            s.index,
            s.scheduled_offset_ms,
            s.start_offset_ms,
            s.duration_ms,
            s.transport_keys_indexed,
            s.cold_compressed_records,
            s.dedup_rebased_records,
            s.lthash_verified,
            s.crc_combine_verified,
        );
    }
    if cfg.compactions > 0 && cfg.value_size >= 64 {
        assert!(
            total_compressed > 0,
            "expected at least one cold-compressed record across {} compactions",
            cfg.compactions
        );
    }

    println!(
        "throughput ops={} reads={} writes={} offered_ops_s={:.2} dispatch_ops_s={:.2} achieved_ops_s={:.2} achieved_with_sync_ops_s={:.2} read_ops_s={:.2} write_ops_s={:.2}",
        total_ops,
        reads,
        writes,
        cfg.rate,
        total_ops as f64 / dispatch_secs.max(1e-9),
        total_ops as f64 / total_secs.max(1e-9),
        total_ops as f64 / total_with_sync_secs.max(1e-9),
        reads as f64 / total_secs.max(1e-9),
        writes as f64 / total_secs.max(1e-9),
    );
    println!(
        "timing dispatch_secs={dispatch_secs:.4} drain_secs={drain_secs:.4} total_secs={total_secs:.4} final_sync_ms={:.2} total_with_sync_secs={total_with_sync_secs:.4}",
        final_sync_secs * 1000.0
    );
    println!(
        "backlog max_pending_dispatch_or_queued={} max_single_lane_depth={} final_pending={}",
        max_in_flight.load(Ordering::Relaxed),
        max_lane_depth,
        in_flight.load(Ordering::Relaxed),
    );
    println!(
        "durability sync_mode={} sync_every={} bg_flusher={} buffered_only_writes={} data_only_synced_writes={} data_and_parity_synced_writes={} batch_sync_calls={} final_sync_ms={:.2}",
        cfg.sync_mode.as_str(),
        cfg.sync_every,
        cfg.bg_flusher,
        worker_stats.buffered_only_writes,
        worker_stats.data_only_synced_writes,
        worker_stats.data_and_parity_synced_writes,
        worker_stats.sync_batch_ns.len(),
        final_sync_secs * 1000.0,
    );

    // Combine read + write latency slices for overall open-loop summary.
    let mut all_queue = Vec::with_capacity(total_ops);
    all_queue.extend_from_slice(&worker_stats.read_queue_ns);
    all_queue.extend_from_slice(&worker_stats.write_queue_ns);
    let mut all_service = Vec::with_capacity(total_ops);
    all_service.extend_from_slice(&worker_stats.read_service_ns);
    all_service.extend_from_slice(&worker_stats.write_service_ns);
    let mut all_arrival = Vec::with_capacity(total_ops);
    all_arrival.extend_from_slice(&worker_stats.read_arrival_ns);
    all_arrival.extend_from_slice(&worker_stats.write_arrival_ns);

    print_latency("gen_lag", gen_lag_ns);
    print_latency("all_queue_wait", all_queue);
    print_latency("all_service", all_service);
    print_latency("all_arrival", all_arrival);
    print_latency("read_queue_wait", worker_stats.read_queue_ns);
    print_latency("read_service", worker_stats.read_service_ns);
    print_latency("read_arrival", worker_stats.read_arrival_ns);
    print_latency("write_queue_wait", worker_stats.write_queue_ns);
    print_latency("write_put_service", worker_stats.write_put_ns);
    if !matches!(cfg.sync_mode, SyncMode::Buffered) {
        print_latency("write_sync_wait", worker_stats.write_sync_wait_ns);
    }
    print_latency("write_service", worker_stats.write_service_ns);
    print_latency("write_arrival", worker_stats.write_arrival_ns);
    if !worker_stats.sync_batch_ns.is_empty() {
        print_latency("sync_batch", worker_stats.sync_batch_ns);
    }

    drop(db);

    let reopen_start = Instant::now();
    let recovered = open_db()?;
    let reopen_ms = reopen_start.elapsed().as_secs_f64() * 1000.0;

    let verify_start = Instant::now();
    let mut expected = template;
    for id in 0..cfg.keys {
        fill(&mut expected, id, versions[id % cfg.lanes][id / cfg.lanes]);
        let got = recovered
            .get_key(&key(id))
            .unwrap_or_else(|| panic!("reopen missing key {id}"));
        assert!(
            got == expected,
            "reopen mismatch for key {id} expected version {}",
            versions[id % cfg.lanes][id / cfg.lanes]
        );
    }
    let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
    let hwm = read_vm_hwm().unwrap_or_else(|| "VmHWM: unavailable".to_string());
    println!(
        "reopen reopen_ms={reopen_ms:.2} verify_ms={verify_ms:.2} verified_keys={} frames_healed={} {hwm}",
        cfg.keys,
        recovered.frames_healed_on_open()
    );
    Ok(())
}

fn main() {
    match parse_args() {
        Ok(Some(cfg)) => {
            if let Err(err) = run(&cfg) {
                eprintln!("error: {err}");
                std::process::exit(1);
            }
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("error: {err}");
            print_usage();
            std::process::exit(1);
        }
    }
}

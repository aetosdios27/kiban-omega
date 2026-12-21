//! Memory and recovery profiling probe for `kiban-omega`.
//!
//! Runs isolated subprocesses (`write`, `reopen-wal`, `reopen-db`) so each
//! phase reports an uncontaminated Linux `VmHWM` (peak RSS) alongside staged
//! steady `VmRSS`, `RssAnon`, `RssFile`, `VmSize`, and `VmData` from
//! `/proc/self/status`.
//!
//! Note: `kiban-omega` has no separate checkpoint/snapshot file on disk today;
//! `compact()` acts as the log-rewrite boundary over per-lane WAL + parity
//! files (`kiban_omega.meta`, `wal_lane_XX.log`, `wal_lane_XX.par`).
//!
//! Example:
//! ```sh
//! cargo run --release --example memory_profile -- \
//!   --workload kv --keys 16384 --value-bytes 512 --lanes 8 --overwrite-pct 25
//! ```

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::{FileBackend, StorageBackend, WalConfig, WalEngine};

const TEMPLATE: &[u8] = b"memory: the quick brown fox jumped over the lazy dog. ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Workload {
    Kv,
    Minted,
}

impl Workload {
    fn as_str(self) -> &'static str {
        match self {
            Self::Kv => "kv",
            Self::Minted => "minted",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodecMode {
    Trained,
    None,
}

impl CodecMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Trained => "trained",
            Self::None => "none",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    All,
    Write,
    ReopenWal,
    ReopenDb,
}

#[derive(Clone, Debug)]
struct Config {
    phase: Phase,
    dir: Option<PathBuf>,
    manifest: Option<PathBuf>,
    workload: Workload,
    keys: usize,
    value_bytes: usize,
    lanes: usize,
    arena_kib: usize,
    codec: CodecMode,
    dedup: bool,
    parity: bool,
    sieve_kib: usize,
    overwrite_pct: usize,
    keep_dir: bool,
    skip_lthash_ref: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            phase: Phase::All,
            dir: None,
            manifest: None,
            workload: Workload::Kv,
            keys: 16_384,
            value_bytes: 512,
            lanes: 4,
            arena_kib: 4_096,
            codec: CodecMode::Trained,
            dedup: false,
            parity: true,
            sieve_kib: 32 * 1024,
            overwrite_pct: 0,
            keep_dir: false,
            skip_lthash_ref: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ProcMem {
    vm_size_kib: u64,
    vm_hwm_kib: u64,
    vm_rss_kib: u64,
    rss_anon_kib: u64,
    rss_file_kib: u64,
    vm_data_kib: u64,
}

impl ProcMem {
    fn sample() -> Self {
        let text = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
        let mut mem = Self::default();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "VmSize:" => mem.vm_size_kib = v,
                "VmHWM:" => mem.vm_hwm_kib = v,
                "VmRSS:" => mem.vm_rss_kib = v,
                "RssAnon:" => mem.rss_anon_kib = v,
                "RssFile:" => mem.rss_file_kib = v,
                "VmData:" => mem.vm_data_kib = v,
                _ => {}
            }
        }
        mem
    }

    fn print_row(&self, phase: &str, stage: &str, prev_rss_kib: u64, elapsed_ms: Option<f64>) {
        let delta = self.vm_rss_kib as i64 - prev_rss_kib as i64;
        let t = elapsed_ms
            .map(|ms| format!("{ms:9.2}"))
            .unwrap_or_else(|| "        -".to_string());
        println!(
            "MEM phase={phase:<10} stage={stage:<24} rss_kib={:>8} ({:>6.2} MiB) delta_kib={delta:>+8} \
             hwm_kib={:>8} ({:>6.2} MiB) anon_kib={:>8} file_kib={:>7} data_kib={:>8} vm_kib={:>9} ms={t}",
            self.vm_rss_kib,
            self.vm_rss_kib as f64 / 1024.0,
            self.vm_hwm_kib,
            self.vm_hwm_kib as f64 / 1024.0,
            self.rss_anon_kib,
            self.rss_file_kib,
            self.vm_data_kib,
            self.vm_size_kib,
        );
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DiskUsage {
    meta_bytes: u64,
    wal_log_bytes: u64,
    wal_par_bytes: u64,
    other_bytes: u64,
    alloc_bytes: u64,
    file_count: usize,
}

impl DiskUsage {
    fn total_logical(&self) -> u64 {
        self.meta_bytes + self.wal_log_bytes + self.wal_par_bytes + self.other_bytes
    }

    fn scan(dir: &Path) -> Self {
        let mut usage = Self::default();
        let Ok(entries) = fs::read_dir(dir) else {
            return usage;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            let len = meta.len();
            usage.alloc_bytes += meta.blocks() * 512;
            usage.file_count += 1;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == "kiban_omega.meta" {
                usage.meta_bytes += len;
            } else if name.ends_with(".log") {
                usage.wal_log_bytes += len;
            } else if name.ends_with(".par") {
                usage.wal_par_bytes += len;
            } else {
                usage.other_bytes += len;
            }
        }
        usage
    }

    fn print_row(&self, stage: &str, logical_payload_bytes: u64) {
        let total = self.total_logical();
        let ratio = if logical_payload_bytes > 0 {
            total as f64 / logical_payload_bytes as f64
        } else {
            0.0
        };
        println!(
            "DISK stage={stage:<24} files={} meta_b={} wal_log_b={} wal_par_b={} other_b={} \
             total_b={} ({:.2} MiB) alloc_b={} ({:.2} MiB) vs_payload={:.2}x",
            self.file_count,
            self.meta_bytes,
            self.wal_log_bytes,
            self.wal_par_bytes,
            self.other_bytes,
            total,
            total as f64 / (1024.0 * 1024.0),
            self.alloc_bytes,
            self.alloc_bytes as f64 / (1024.0 * 1024.0),
            ratio,
        );
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ShardSummary {
    live_count: usize,
    live_keys_len: usize,
    minted_log_len: usize,
    manifold_arenas: usize,
    manifold_live_records: usize,
    remap_table_bytes: usize,
}

impl ShardSummary {
    fn from_wal<B: StorageBackend>(wal: &WalEngine<B>) -> Self {
        let mut s = Self {
            live_count: wal.total_live_count(),
            ..Self::default()
        };
        for lane in 0..wal.num_lanes() {
            wal.with_shard(lane, |st| {
                s.live_keys_len += st.live_keys.len();
                s.minted_log_len += st.minted_log.len();
                s.manifold_arenas += st.manifold.num_arenas();
                s.manifold_live_records += st.manifold.live_records();
                s.remap_table_bytes += st.manifold.remap_table_bytes();
            });
        }
        s
    }

    fn print_row(&self, phase: &str, stage: &str) {
        println!(
            "STATE phase={phase:<10} stage={stage:<24} live_count={} live_keys_btree={} \
             minted_log={} manifold_arenas={} manifold_live_records={} remap_bytes={}",
            self.live_count,
            self.live_keys_len,
            self.minted_log_len,
            self.manifold_arenas,
            self.manifold_live_records,
            self.remap_table_bytes,
        );
    }
}

fn make_template(value_bytes: usize) -> Vec<u8> {
    TEMPLATE
        .iter()
        .copied()
        .cycle()
        .take(value_bytes)
        .collect()
}

fn make_key(id: usize) -> [u8; 11] {
    let mut k = *b"kv:00000000";
    k[3..].copy_from_slice(&(id as u64).to_le_bytes());
    k
}

fn fill_value(buf: &mut [u8], id: usize, version: u64) {
    buf[..8].copy_from_slice(&(id as u64).to_le_bytes());
    buf[8..16].copy_from_slice(&version.to_le_bytes());
}

fn is_overwritten(id: usize, keys: usize, overwrite_pct: usize) -> bool {
    if overwrite_pct == 0 {
        return false;
    }
    if overwrite_pct == 100 {
        return true;
    }
    let cutoff = (keys.saturating_mul(overwrite_pct)) / 100;
    id < cutoff
}

fn expected_version(id: usize, keys: usize, overwrite_pct: usize) -> u64 {
    if is_overwritten(id, keys, overwrite_pct) {
        1
    } else {
        0
    }
}

fn build_opts(cfg: &Config, template: &[u8]) -> KibanOmegaOptions {
    let lang_codec = match cfg.codec {
        CodecMode::Trained => Some(LangCodec::train([template])),
        CodecMode::None => None,
    };
    KibanOmegaOptions {
        num_lanes: cfg.lanes,
        enable_parity: cfg.parity,
        bg_flush_interval: Duration::from_millis(2),
        arena_capacity: cfg.arena_kib * 1024,
        enable_dedup: cfg.dedup,
        lang_codec,
        compression_policy: CompressionPolicy::HotRawColdRans,
        sieve_cache_bytes: cfg.sieve_kib * 1024,
        ..Default::default()
    }
}

fn save_manifest(path: &Path, items: &[(MemoryId, u32, u64)]) {
    let file = File::create(path).expect("create manifest");
    let mut w = BufWriter::new(file);
    w.write_all(&(items.len() as u64).to_le_bytes()).unwrap();
    for &(id, agent, key_idx) in items {
        w.write_all(&id.to_le_bytes()).unwrap();
        w.write_all(&agent.to_le_bytes()).unwrap();
        w.write_all(&key_idx.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
}

fn load_manifest(path: &Path) -> Vec<(MemoryId, u32, u64)> {
    let file = File::open(path).expect("open manifest");
    let mut r = BufReader::new(file);
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf).unwrap();
    let count = u64::from_le_bytes(len_buf) as usize;
    let mut out = Vec::with_capacity(count);
    let mut row = [0u8; 28];
    for _ in 0..count {
        r.read_exact(&mut row).unwrap();
        let id = MemoryId::from_le_bytes(row[0..16].try_into().unwrap());
        let agent = u32::from_le_bytes(row[16..20].try_into().unwrap());
        let key_idx = u64::from_le_bytes(row[20..28].try_into().unwrap());
        out.push((id, agent, key_idx));
    }
    out
}

fn lane_frame_counts<B: StorageBackend>(backend: &B, lanes: usize) -> Vec<u64> {
    (0..lanes)
        .map(|l| backend.lane_frame_count(l as u16).unwrap_or(0))
        .collect()
}

fn run_write(cfg: &Config, dir: &Path, manifest_path: &Path) {
    let phase = "write";
    let start_mem = ProcMem::sample();
    start_mem.print_row(phase, "process_start", start_mem.vm_rss_kib, None);
    let mut prev = start_mem.vm_rss_kib;

    if dir.exists() && dir.read_dir().map(|mut d| d.next().is_some()).unwrap_or(false) {
        panic!("write phase requires an empty or new dir: {}", dir.display());
    }
    fs::create_dir_all(dir).expect("create db dir");

    let template = make_template(cfg.value_bytes);
    let opts = build_opts(cfg, &template);
    let logical_payload = (cfg.keys as u64) * (cfg.value_bytes as u64);

    let t = Instant::now();
    let backend = Arc::new(FileBackend::open(dir, cfg.lanes).expect("open FileBackend"));
    let db = KibanOmega::open_with_backend(backend, opts.clone()).expect("open KibanOmega");
    let open_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_open_empty", prev, Some(open_ms));
    prev = m.vm_rss_kib;
    DiskUsage::scan(dir).print_row("after_open_empty", logical_payload);
    ShardSummary::from_wal(db.wal()).print_row(phase, "after_open_empty");

    let mut value_buf = template.clone();
    let mut minted_manifest: Vec<(MemoryId, u32, u64)> = match cfg.workload {
        Workload::Minted => Vec::with_capacity(cfg.keys),
        Workload::Kv => Vec::new(),
    };
    let num_agents = (cfg.lanes * 4).min(64) as u32;

    let t = Instant::now();
    match cfg.workload {
        Workload::Kv => {
            for id in 0..cfg.keys {
                let lane = (id % cfg.lanes) as u16;
                fill_value(&mut value_buf, id, 0);
                db.put_key(lane, &make_key(id), &value_buf)
                    .expect("put_key");
            }
        }
        Workload::Minted => {
            for id in 0..cfg.keys {
                let agent = (id as u32) % num_agents;
                fill_value(&mut value_buf, id, 0);
                let (mem_id, _) = db
                    .put_new(agent, 1.0 + (id % 100) as f64, 1_700_000_000.0 + id as f64, &value_buf)
                    .expect("put_new");
                minted_manifest.push((mem_id, agent, id as u64));
            }
        }
    }
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_load", prev, Some(load_ms));
    prev = m.vm_rss_kib;
    println!(
        "RATE phase={phase:<10} stage=load keys={} value_bytes={} logical_mib={:.2} ms={load_ms:.2} keys_per_s={:.0}",
        cfg.keys,
        cfg.value_bytes,
        logical_payload as f64 / (1024.0 * 1024.0),
        cfg.keys as f64 / (load_ms / 1000.0).max(1e-9),
    );
    DiskUsage::scan(dir).print_row("after_load", logical_payload);
    ShardSummary::from_wal(db.wal()).print_row(phase, "after_load");

    let t = Instant::now();
    db.sync_all().expect("sync_all");
    let sync_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_sync", prev, Some(sync_ms));
    prev = m.vm_rss_kib;
    DiskUsage::scan(dir).print_row("after_sync", logical_payload);
    let pre_frames = lane_frame_counts(db.wal().backend().as_ref(), cfg.lanes);
    println!("FRAMES stage=after_sync lanes={pre_frames:?}");

    if !cfg.skip_lthash_ref {
        let t = Instant::now();
        let _lt = db.wal().compute_logical_lthash(opts.lang_codec.as_ref());
        let lt_ms = t.elapsed().as_secs_f64() * 1000.0;
        let m = ProcMem::sample();
        m.print_row(phase, "after_lthash_ref", prev, Some(lt_ms));
        prev = m.vm_rss_kib;
        println!(
            "REF phase={phase:<10} metric=compute_logical_lthash_1x ms={lt_ms:.2} (compact calls this twice)"
        );
    }

    let t = Instant::now();
    let report = db.compact();
    let compact_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_compact", prev, Some(compact_ms));
    prev = m.vm_rss_kib;
    println!(
        "COMPACT stage=compact1 ms={compact_ms:.2} indexed={} cold_compressed={} dedup_rebased={} \
         lthash_ok={} crc_combine_ok={}",
        report.transport_keys_indexed,
        report.cold_compressed_records,
        report.dedup_rebased_records,
        report.lthash_verified,
        report.crc_combine_verified,
    );
    assert!(
        report.lthash_verified && report.crc_combine_verified,
        "compact1 integrity failed: {report:?}"
    );
    if cfg.codec == CodecMode::Trained {
        assert!(
            report.cold_compressed_records > 0,
            "expected cold_compressed_records > 0 with trained codec"
        );
    }
    let dstats = db.dedup_stats();
    println!(
        "DEDUP stage=compact1 logical_writes={} logical_b={} device_b={} wa={:.3} exact_hits={} near_hits={} raw={}",
        dstats.logical_writes,
        dstats.logical_bytes_written,
        dstats.device_bytes_written,
        dstats.write_amplification(),
        dstats.exact_dedup_hits,
        dstats.near_dup_hits,
        dstats.raw_writes,
    );
    DiskUsage::scan(dir).print_row("after_compact1", logical_payload);
    ShardSummary::from_wal(db.wal()).print_row(phase, "after_compact1");
    let post_frames = lane_frame_counts(db.wal().backend().as_ref(), cfg.lanes);
    println!("FRAMES stage=after_compact1 lanes={post_frames:?}");

    if cfg.overwrite_pct > 0 {
        let mut ow_count = 0usize;
        let t = Instant::now();
        for id in 0..cfg.keys {
            if is_overwritten(id, cfg.keys, cfg.overwrite_pct) {
                let lane = (id % cfg.lanes) as u16;
                fill_value(&mut value_buf, id, 1);
                db.put_key(lane, &make_key(id), &value_buf)
                    .expect("overwrite put_key");
                ow_count += 1;
            }
        }
        let ow_ms = t.elapsed().as_secs_f64() * 1000.0;
        let m = ProcMem::sample();
        m.print_row(phase, "after_overwrite", prev, Some(ow_ms));
        prev = m.vm_rss_kib;
        println!("RATE phase={phase:<10} stage=overwrite count={ow_count} ms={ow_ms:.2}");
        ShardSummary::from_wal(db.wal()).print_row(phase, "after_overwrite");

        let t = Instant::now();
        db.sync_all().expect("sync_all overwrite");
        let sync2_ms = t.elapsed().as_secs_f64() * 1000.0;
        let m = ProcMem::sample();
        m.print_row(phase, "after_overwrite_sync", prev, Some(sync2_ms));
        prev = m.vm_rss_kib;
        DiskUsage::scan(dir).print_row("after_overwrite_sync", logical_payload);

        let t = Instant::now();
        let rep2 = db.compact();
        let c2_ms = t.elapsed().as_secs_f64() * 1000.0;
        let m = ProcMem::sample();
        m.print_row(phase, "after_compact2", prev, Some(c2_ms));
        prev = m.vm_rss_kib;
        println!(
            "COMPACT stage=compact2 ms={c2_ms:.2} indexed={} cold_compressed={} dedup_rebased={} \
             lthash_ok={} crc_combine_ok={}",
            rep2.transport_keys_indexed,
            rep2.cold_compressed_records,
            rep2.dedup_rebased_records,
            rep2.lthash_verified,
            rep2.crc_combine_verified,
        );
        assert!(
            rep2.lthash_verified && rep2.crc_combine_verified,
            "compact2 integrity failed: {rep2:?}"
        );
        DiskUsage::scan(dir).print_row("after_compact2", logical_payload);
        ShardSummary::from_wal(db.wal()).print_row(phase, "after_compact2");
        let f2 = lane_frame_counts(db.wal().backend().as_ref(), cfg.lanes);
        println!("FRAMES stage=after_compact2 lanes={f2:?}");
    }

    let t = Instant::now();
    match cfg.workload {
        Workload::Kv => {
            for id in 0..cfg.keys {
                let ver = expected_version(id, cfg.keys, cfg.overwrite_pct);
                fill_value(&mut value_buf, id, ver);
                let got = db.get_key(&make_key(id)).expect("missing live key");
                assert_eq!(got, value_buf, "live kv mismatch for key {id}");
            }
        }
        Workload::Minted => {
            for &(mem_id, _agent, key_idx) in &minted_manifest {
                fill_value(&mut value_buf, key_idx as usize, 0);
                let got = db
                    .get_id(mem_id)
                    .expect("get_id error")
                    .expect("missing minted id");
                assert_eq!(got, value_buf, "live minted mismatch for key {key_idx}");
            }
            for agent in 0..num_agents.min(cfg.keys as u32) {
                assert!(!db.top_important(agent, 5).is_empty());
                assert!(!db.recent_for_agent(agent, 5).is_empty());
            }
            save_manifest(manifest_path, &minted_manifest);
        }
    }
    let verify_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_verify_live", prev, Some(verify_ms));
    prev = m.vm_rss_kib;

    // Report steady per-key RSS relative to live payload (note: includes glibc freelist/baseline).
    let steady_bytes = m.vm_rss_kib * 1024;
    let peak_bytes = m.vm_hwm_kib * 1024;
    println!(
        "RATIO phase={phase:<10} steady_rss_b_per_key={:.1} peak_hwm_b_per_key={:.1} \
         steady_vs_payload={:.2}x peak_vs_payload={:.2}x",
        steady_bytes as f64 / cfg.keys as f64,
        peak_bytes as f64 / cfg.keys as f64,
        steady_bytes as f64 / logical_payload as f64,
        peak_bytes as f64 / logical_payload as f64,
    );

    drop(minted_manifest);
    drop(db);
    let m = ProcMem::sample();
    m.print_row(phase, "after_drop", prev, None);
}

fn run_reopen_wal(cfg: &Config, dir: &Path) {
    let phase = "reopen-wal";
    assert!(dir.join("kiban_omega.meta").exists(), "missing meta in {}", dir.display());
    let start_mem = ProcMem::sample();
    start_mem.print_row(phase, "process_start", start_mem.vm_rss_kib, None);
    let mut prev = start_mem.vm_rss_kib;

    let template = make_template(cfg.value_bytes);
    let opts = build_opts(cfg, &template);
    let wal_cfg = WalConfig {
        num_lanes: opts.num_lanes,
        enable_parity: opts.enable_parity,
        bg_flush_interval: opts.bg_flush_interval,
        arena_capacity: opts.arena_capacity,
    };

    let t = Instant::now();
    let backend = Arc::new(FileBackend::open(dir, cfg.lanes).expect("open FileBackend"));
    let backend_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_backend_open", prev, Some(backend_ms));
    prev = m.vm_rss_kib;
    let frames = lane_frame_counts(backend.as_ref(), cfg.lanes);
    println!("FRAMES stage=reopen_start lanes={frames:?}");

    let t = Instant::now();
    let recovered = WalEngine::recover(
        backend.as_ref(),
        opts.num_lanes,
        opts.arena_capacity,
        opts.enable_parity,
    )
    .expect("WalEngine::recover");
    let recover_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_wal_recover", prev, Some(recover_ms));
    prev = m.vm_rss_kib;
    println!(
        "RECOVER frames_replayed={} records_replayed={} healed_by_parity={} repaired_frames={} \
         rec_live_keys={} rec_manifold_arenas={} rec_manifold_live={}",
        recovered.frames_replayed,
        recovered.records_replayed,
        recovered.frames_healed_by_parity,
        recovered.repaired_frames.len(),
        recovered.state.live_keys.len(),
        recovered.state.manifold.num_arenas(),
        recovered.state.manifold.live_records(),
    );

    let t = Instant::now();
    let wal = WalEngine::from_recovered(backend, wal_cfg, recovered);
    let from_rec_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_wal_from_rec", prev, Some(from_rec_ms));
    prev = m.vm_rss_kib;
    ShardSummary::from_wal(&wal).print_row(phase, "after_wal_from_rec");

    // Verify compressed vs raw payload count in the recovered sharded ValueManifold.
    let mut comp_recs = 0usize;
    let mut raw_recs = 0usize;
    let mut decoded_ok = 0usize;
    let mut value_buf = template.clone();
    let t = Instant::now();
    for lane in 0..cfg.lanes {
        wal.with_shard(lane, |st| {
            for (k, entry) in &st.live_keys {
                if entry.is_delete {
                    continue;
                }
                let Some((_, raw, is_comp)) = st
                    .manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                else {
                    panic!("missing manifold payload for key {k:?}");
                };
                if is_comp {
                    comp_recs += 1;
                } else {
                    raw_recs += 1;
                }
                if cfg.workload == Workload::Kv && k.starts_with(b"kv:") && k.len() == 11 {
                    let id = u64::from_le_bytes(k[3..11].try_into().unwrap()) as usize;
                    let ver = expected_version(id, cfg.keys, cfg.overwrite_pct);
                    fill_value(&mut value_buf, id, ver);
                    let decoded = if is_comp {
                        opts.lang_codec
                            .as_ref()
                            .and_then(|c| c.decode(raw))
                            .expect("decode compressed kv")
                    } else {
                        raw.to_vec()
                    };
                    assert_eq!(decoded, value_buf, "wal reopen kv mismatch for {id}");
                    decoded_ok += 1;
                }
            }
        });
    }
    let verify_ms = t.elapsed().as_secs_f64() * 1000.0;
    if cfg.workload == Workload::Kv {
        assert_eq!(decoded_ok, cfg.keys, "wal reopen key count mismatch");
    }
    let m = ProcMem::sample();
    m.print_row(phase, "after_wal_verify", prev, Some(verify_ms));
    prev = m.vm_rss_kib;
    println!(
        "WAL_CHECK compressed_recs={comp_recs} raw_recs={raw_recs} kv_decoded_ok={decoded_ok}"
    );
    println!(
        "REOPEN_WAL_SUMMARY backend_ms={backend_ms:.2} recover_ms={recover_ms:.2} \
         from_recovered_ms={from_rec_ms:.2} wal_total_ms={:.2} hwm_kib={}",
        backend_ms + recover_ms + from_rec_ms,
        m.vm_hwm_kib,
    );

    drop(wal);
    let m = ProcMem::sample();
    m.print_row(phase, "after_drop", prev, None);
}

fn run_reopen_db(cfg: &Config, dir: &Path, manifest_path: &Path) {
    let phase = "reopen-db";
    assert!(dir.join("kiban_omega.meta").exists(), "missing meta in {}", dir.display());
    let start_mem = ProcMem::sample();
    start_mem.print_row(phase, "process_start", start_mem.vm_rss_kib, None);
    let mut prev = start_mem.vm_rss_kib;

    let template = make_template(cfg.value_bytes);
    let opts = build_opts(cfg, &template);
    let logical_payload = (cfg.keys as u64) * (cfg.value_bytes as u64);

    let t = Instant::now();
    let backend = Arc::new(FileBackend::open(dir, cfg.lanes).expect("open FileBackend"));
    let db = KibanOmega::open_with_backend(backend, opts).expect("reopen KibanOmega");
    let open_ms = t.elapsed().as_secs_f64() * 1000.0;
    let m = ProcMem::sample();
    m.print_row(phase, "after_open_db", prev, Some(open_ms));
    prev = m.vm_rss_kib;
    ShardSummary::from_wal(db.wal()).print_row(phase, "after_open_db");
    println!(
        "REOPEN_DB_SUMMARY open_ms={open_ms:.2} frames_healed={} hwm_kib={} rss_kib={}",
        db.frames_healed_on_open(),
        m.vm_hwm_kib,
        m.vm_rss_kib,
    );

    let mut value_buf = template.clone();
    let verify_ms = match cfg.workload {
        Workload::Kv => {
            let t = Instant::now();
            for id in 0..cfg.keys {
                let ver = expected_version(id, cfg.keys, cfg.overwrite_pct);
                fill_value(&mut value_buf, id, ver);
                let got = db.get_key(&make_key(id)).expect("missing reopened key");
                assert_eq!(got, value_buf, "reopen kv mismatch for key {id}");
            }
            t.elapsed().as_secs_f64() * 1000.0
        }
        Workload::Minted => {
            let manifest = load_manifest(manifest_path);
            assert_eq!(manifest.len(), cfg.keys, "manifest length mismatch");
            let mm = ProcMem::sample();
            mm.print_row(phase, "after_manifest_load", prev, None);
            prev = mm.vm_rss_kib;

            let t = Instant::now();
            let mut agents = 0u32;
            for &(mem_id, agent, key_idx) in &manifest {
                agents = agents.max(agent + 1);
                fill_value(&mut value_buf, key_idx as usize, 0);
                let got = db
                    .get_id(mem_id)
                    .expect("reopen get_id error")
                    .expect("missing reopened minted id");
                assert_eq!(got, value_buf, "reopen minted mismatch for key {key_idx}");
            }
            for agent in 0..agents {
                assert!(!db.top_important(agent, 5).is_empty());
                assert!(!db.recent_for_agent(agent, 5).is_empty());
            }
            t.elapsed().as_secs_f64() * 1000.0
        }
    };
    let m = ProcMem::sample();
    m.print_row(phase, "after_verify_all", prev, Some(verify_ms));
    prev = m.vm_rss_kib;
    let steady_bytes = m.vm_rss_kib * 1024;
    let peak_bytes = m.vm_hwm_kib * 1024;
    println!(
        "RATIO phase={phase:<10} steady_rss_b_per_key={:.1} peak_hwm_b_per_key={:.1} \
         steady_vs_payload={:.2}x peak_vs_payload={:.2}x",
        steady_bytes as f64 / cfg.keys as f64,
        peak_bytes as f64 / cfg.keys as f64,
        steady_bytes as f64 / logical_payload as f64,
        peak_bytes as f64 / logical_payload as f64,
    );
    println!("VERIFY phase={phase:<10} workload={} keys={} status=ok", cfg.workload.as_str(), cfg.keys);

    drop(db);
    let m = ProcMem::sample();
    m.print_row(phase, "after_drop", prev, None);
}

fn spawn_phase(exe: &Path, cfg: &Config, dir: &Path, manifest: &Path, phase: &str) {
    let mut cmd = Command::new(exe);
    cmd.arg("--phase")
        .arg(phase)
        .arg("--dir")
        .arg(dir)
        .arg("--manifest")
        .arg(manifest)
        .arg("--workload")
        .arg(cfg.workload.as_str())
        .arg("--keys")
        .arg(cfg.keys.to_string())
        .arg("--value-bytes")
        .arg(cfg.value_bytes.to_string())
        .arg("--lanes")
        .arg(cfg.lanes.to_string())
        .arg("--arena-kib")
        .arg(cfg.arena_kib.to_string())
        .arg("--codec")
        .arg(cfg.codec.as_str())
        .arg("--dedup")
        .arg(if cfg.dedup { "on" } else { "off" })
        .arg("--parity")
        .arg(if cfg.parity { "on" } else { "off" })
        .arg("--sieve-kib")
        .arg(cfg.sieve_kib.to_string())
        .arg("--overwrite-pct")
        .arg(cfg.overwrite_pct.to_string());
    if cfg.skip_lthash_ref {
        cmd.arg("--skip-lthash-ref");
    }
    let status = cmd.status().expect("spawn child phase");
    assert!(status.success(), "phase {phase} failed with {status}");
}

fn parse_bool_toggle(flag: &str, val: &str) -> bool {
    match val {
        "on" | "true" | "1" => true,
        "off" | "false" | "0" => false,
        _ => panic!("invalid value for {flag}: {val} (expected on|off)"),
    }
}

fn parse_args() -> Config {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i)
                .cloned()
                .unwrap_or_else(|| panic!("missing argument for {flag}"))
        };
        match flag {
            "--phase" => {
                cfg.phase = match next(&mut i).as_str() {
                    "all" => Phase::All,
                    "write" => Phase::Write,
                    "reopen-wal" => Phase::ReopenWal,
                    "reopen-db" => Phase::ReopenDb,
                    other => panic!("unknown --phase: {other}"),
                };
            }
            "--dir" => cfg.dir = Some(PathBuf::from(next(&mut i))),
            "--manifest" => cfg.manifest = Some(PathBuf::from(next(&mut i))),
            "--workload" => {
                cfg.workload = match next(&mut i).as_str() {
                    "kv" => Workload::Kv,
                    "minted" => Workload::Minted,
                    other => panic!("unknown --workload: {other}"),
                };
            }
            "--keys" => cfg.keys = next(&mut i).parse().expect("invalid --keys"),
            "--value-bytes" => {
                cfg.value_bytes = next(&mut i).parse().expect("invalid --value-bytes");
            }
            "--lanes" => cfg.lanes = next(&mut i).parse().expect("invalid --lanes"),
            "--arena-kib" => cfg.arena_kib = next(&mut i).parse().expect("invalid --arena-kib"),
            "--codec" => {
                cfg.codec = match next(&mut i).as_str() {
                    "trained" => CodecMode::Trained,
                    "none" => CodecMode::None,
                    other => panic!("unknown --codec: {other}"),
                };
            }
            "--dedup" => cfg.dedup = parse_bool_toggle(flag, &next(&mut i)),
            "--parity" => cfg.parity = parse_bool_toggle(flag, &next(&mut i)),
            "--sieve-kib" => cfg.sieve_kib = next(&mut i).parse().expect("invalid --sieve-kib"),
            "--overwrite-pct" => {
                cfg.overwrite_pct = next(&mut i).parse().expect("invalid --overwrite-pct");
            }
            "--keep-dir" => cfg.keep_dir = true,
            "--skip-lthash-ref" => cfg.skip_lthash_ref = true,
            "--help" | "-h" => {
                println!(
                    "Usage: memory_profile [OPTIONS]\n\
                     Options:\n\
                       --phase all|write|reopen-wal|reopen-db  (default: all)\n\
                       --dir <path>                            (default: unique temp dir)\n\
                       --workload kv|minted                    (default: kv)\n\
                       --keys <n>                              (default: 16384)\n\
                       --value-bytes <n>=16                    (default: 512)\n\
                       --lanes <1..=16>                        (default: 4)\n\
                       --arena-kib <n>                         (default: 4096)\n\
                       --codec trained|none                    (default: trained)\n\
                       --dedup on|off                          (default: off)\n\
                       --parity on|off                         (default: on)\n\
                       --sieve-kib <n>                         (default: 32768)\n\
                       --overwrite-pct <0..=100>               (default: 0, kv only)\n\
                       --skip-lthash-ref                       skip pre-compact 1x LtHash ref\n\
                       --keep-dir                              keep temp directory"
                );
                std::process::exit(0);
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    assert!(cfg.keys > 0, "--keys must be > 0");
    assert!(cfg.value_bytes >= 16, "--value-bytes must be >= 16");
    assert!((1..=16).contains(&cfg.lanes), "--lanes must be in 1..=16");
    assert!(cfg.overwrite_pct <= 100, "--overwrite-pct must be <= 100");
    if cfg.workload == Workload::Minted && cfg.overwrite_pct > 0 {
        panic!("--overwrite-pct is only supported for --workload kv");
    }
    cfg
}

fn default_temp_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "kiban_omega_memprof_{}_{nanos}",
        std::process::id()
    ))
}

fn main() {
    let cfg = parse_args();
    let owned_temp = cfg.dir.is_none();
    let dir = cfg.dir.clone().unwrap_or_else(default_temp_dir);
    let manifest = cfg
        .manifest
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{}.manifest", dir.display())));

    match cfg.phase {
        Phase::All => {
            println!(
                "CONFIG workload={} keys={} value_bytes={} logical_mib={:.2} lanes={} arena_kib={} \
                 codec={} dedup={} parity={} sieve_kib={} overwrite_pct={} dir={}",
                cfg.workload.as_str(),
                cfg.keys,
                cfg.value_bytes,
                (cfg.keys as f64 * cfg.value_bytes as f64) / (1024.0 * 1024.0),
                cfg.lanes,
                cfg.arena_kib,
                cfg.codec.as_str(),
                cfg.dedup,
                cfg.parity,
                cfg.sieve_kib,
                cfg.overwrite_pct,
                dir.display(),
            );
            let exe = std::env::current_exe().expect("current_exe");
            println!("--- PHASE write ---");
            spawn_phase(&exe, &cfg, &dir, &manifest, "write");
            println!("--- PHASE reopen-wal ---");
            spawn_phase(&exe, &cfg, &dir, &manifest, "reopen-wal");
            println!("--- PHASE reopen-db ---");
            spawn_phase(&exe, &cfg, &dir, &manifest, "reopen-db");

            if owned_temp && !cfg.keep_dir {
                let _ = fs::remove_dir_all(&dir);
                let _ = fs::remove_file(&manifest);
            }
        }
        Phase::Write => run_write(&cfg, &dir, &manifest),
        Phase::ReopenWal => run_reopen_wal(&cfg, &dir),
        Phase::ReopenDb => run_reopen_db(&cfg, &dir, &manifest),
    }
}

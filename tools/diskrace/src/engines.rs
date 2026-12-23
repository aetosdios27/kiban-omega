use crate::stats::{ProcIo, json_str};
use crate::workload::verify_value;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};
use kiban_omega::wal::FileBackend;
use rocksdb::statistics::Ticker;
use rocksdb::{
    BlockBasedIndexType, BlockBasedOptions, Cache, CompactionPri, DB, DBCompactionStyle,
    DBCompressionType, DataBlockIndexType, Options, ReadOptions, UniversalCompactOptions,
    WaitForCompactOptions, WriteOptions,
};
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub trait Store: Send + Sync {
    fn put(&self, key: &[u8], val: &[u8]);
    /// Returns true if found and verified, false if absent. Aborts on mismatch.
    fn get_verify(&self, key: &[u8], expected_len: usize, require_gen0: bool) -> bool;
    /// Scans up to `limit` pairs starting at `start`, verifies ordering and values.
    fn scan_verify(&self, start: &[u8], limit: usize, expected_len: usize, require_gen0: bool) -> usize;
    fn sync(&self);
    fn settle(&self);
    /// Engine-reported cumulative stall time in ms, if available.
    fn engine_stall_ms(&self) -> Option<f64>;
    fn extra_json(&self) -> String;
    fn close(self);
}

// ------------------------------------------------------------------ Kiban

#[derive(Clone, Debug)]
pub struct KibanConfig {
    pub memory_mib: usize,
    pub hot_mib: Option<usize>,
    pub ckpt_mib: Option<u64>,
    pub lanes: usize,
    pub arena_kb: Option<usize>,
    pub commit_ms: u64,
}

impl KibanConfig {
    pub fn effective_hot_mib(&self) -> usize {
        self.hot_mib.unwrap_or_else(|| (self.memory_mib / 4).max(16))
    }

    pub fn effective_ckpt_bytes(&self) -> u64 {
        self.ckpt_mib.map_or(4u64 << 30, |m| m << 20)
    }
}

pub struct KibanStore {
    db: KibanOmega<FileBackend>,
    dir: PathBuf,
    cfg: KibanConfig,
}

impl KibanStore {
    pub fn open(dir: &Path, cfg: KibanConfig) -> Self {
        let hot_mib = cfg.effective_hot_mib();
        let mut opts = KibanOmegaOptions {
            num_lanes: cfg.lanes,
            pocket_l0: Some(PocketL0Config {
                memory_budget: hot_mib << 20,
                commit_interval: Duration::from_millis(cfg.commit_ms),
                journal_checkpoint_bytes: cfg.effective_ckpt_bytes(),
                cold_on_disk: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        if let Some(kb) = cfg.arena_kb {
            opts.arena_capacity = (kb << 10).max(4096);
        }
        let db = KibanOmega::open(dir, opts).expect("failed to open kiban-omega");
        Self { db, dir: dir.to_path_buf(), cfg }
    }

    fn cold_run_files(&self) -> usize {
        let Ok(rd) = fs::read_dir(self.dir.join("cold")) else {
            return 0;
        };
        rd.flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("run"))
            .count()
    }
}

impl Store for KibanStore {
    #[inline]
    fn put(&self, key: &[u8], val: &[u8]) {
        self.db.put(key, val).expect("kiban put failed");
    }

    #[inline]
    fn get_verify(&self, key: &[u8], expected_len: usize, require_gen0: bool) -> bool {
        thread_local!(static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
        BUF.with_borrow_mut(|buf| {
            if !self.db.get_into(key, buf) {
                return false;
            }
            if !verify_value(key, buf, expected_len, require_gen0) {
                eprintln!(
                    "CORRUPT VALUE in kiban for key {:016x} (len {}, expected {})",
                    u64::from_be_bytes(key.try_into().unwrap()),
                    buf.len(),
                    expected_len
                );
                std::process::abort();
            }
            true
        })
    }

    fn scan_verify(&self, start: &[u8], limit: usize, expected_len: usize, require_gen0: bool) -> usize {
        let rows = self.db.scan(start, None, limit);
        let mut prev: Option<[u8; 8]> = None;
        for (k, v) in &rows {
            if k.len() != 8 || k.as_slice() < start {
                eprintln!("INVALID SCAN KEY in kiban");
                std::process::abort();
            }
            let cur: [u8; 8] = k.as_slice().try_into().unwrap();
            if let Some(p) = prev {
                if cur <= p {
                    eprintln!("OUT-OF-ORDER SCAN in kiban");
                    std::process::abort();
                }
            }
            if !verify_value(k, v, expected_len, require_gen0) {
                eprintln!("CORRUPT SCAN VALUE in kiban");
                std::process::abort();
            }
            prev = Some(cur);
        }
        rows.len()
    }

    fn sync(&self) {
        self.db.sync_all().expect("kiban sync_all failed");
    }

    fn settle(&self) {
        // Wait for background draining and run merges to finish naturally.
        let mut stable = 0u32;
        let mut last_sig = (0usize, 0u64, 0u64, 0u64);
        let t0 = Instant::now();
        loop {
            let hot_u = self.db.pocket_l0_stats().map_or(0.0, |s| s.usage);
            let ds = self.db.disk_stats().unwrap_or_default();
            let run_files = self.cold_run_files();
            let io_w = ProcIo::read().write_bytes;
            let sig = (ds.runs, ds.bytes, ds.entries, io_w);
            // Active merge writes an unlisted .run file until MANIFEST swaps.
            let busy = hot_u >= 0.75 || run_files != ds.runs || sig != last_sig;
            if busy {
                stable = 0;
                last_sig = sig;
            } else {
                stable += 1;
                if stable >= 10 {
                    break;
                }
            }
            if t0.elapsed() > Duration::from_secs(180) {
                eprintln!("warning: kiban settle timed out after 180s");
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn engine_stall_ms(&self) -> Option<f64> {
        None
    }

    fn extra_json(&self) -> String {
        let hot = self.db.pocket_l0_stats();
        let disk = self.db.disk_stats().unwrap_or_default();
        format!(
            "{{\"hot_mib_budget\":{},\"hot_entries\":{},\"hot_mem_mb\":{:.2},\"hot_usage\":{:.3},\"disk_runs\":{},\"disk_entries\":{},\"disk_mb\":{:.2},\"disk_meta_mb\":{:.2}}}",
            self.cfg.effective_hot_mib(),
            hot.map_or(0, |h| h.entries),
            hot.map_or(0.0, |h| h.memory_bytes as f64 / 1048576.0),
            hot.map_or(0.0, |h| h.usage),
            disk.runs,
            disk.entries,
            disk.bytes as f64 / 1048576.0,
            disk.memory_bytes as f64 / 1048576.0,
        )
    }

    fn close(self) {
        self.sync();
        drop(self.db);
    }
}

// ---------------------------------------------------------------- RocksDB

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheType {
    Lru,
    HyperClock,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterKind {
    None,
    Bloom10,
    Bloom12,
    Ribbon10,
    Ribbon12,
    Hybrid10,
    Hybrid12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactionKind {
    Leveled,
    Universal,
}

#[derive(Clone, Debug)]
pub struct RocksConfig {
    pub preset: String,
    pub direct_reads: bool,
    pub direct_flush: bool,
    pub cache_type: CacheType,
    pub cache_mib: usize,
    pub wb_mib: usize,
    pub wb_num: i32,
    pub wb_merge: i32,
    pub db_wb_mib: usize,
    pub bg_jobs: i32,
    pub subcompactions: u32,
    pub filter: FilterKind,
    pub cache_index_and_filter: bool,
    pub pin_l0_index_and_filter: bool,
    pub partition_filters: bool,
    pub dynamic_sizes: bool,
    pub base_mib: u64,
    pub file_mib: u64,
    pub pipelined_write: bool,
    pub concurrent_memtable: bool,
    pub unordered_write: bool,
    pub manual_wal_flush: bool,
    pub bytes_per_sync_kb: u64,
    pub wal_bytes_per_sync_kb: u64,
    pub compaction: CompactionKind,
    pub l0_trigger: i32,
    pub l0_slowdown: i32,
    pub l0_stop: i32,
    pub block_kb: usize,
    pub block_hash_index: bool,
    pub compaction_readahead_kb: usize,
    pub stats: bool,
    pub commit_ms: u64,
}

impl RocksConfig {
    /// Construct a named preset scaled proportionally to `memory_mib`.
    pub fn from_preset(name: &str, memory_mib: usize) -> Result<Self, String> {
        let scale = (memory_mib as f64 / 1024.0).max(0.25);
        let wb_mib = ((64.0 * scale).round() as usize).clamp(16, 64);
        let base_mib = ((256.0 * scale).round() as u64).clamp(64, 256);
        let file_mib = ((64.0 * scale).round() as u64).clamp(16, 64);
        // Reserve headroom for write buffers + compaction/runtime overhead under Direct I/O.
        let direct_cache_mib = ((memory_mib as f64 * 0.38) as usize).max(64);
        let small_cache_mib = ((memory_mib as f64 * 0.06) as usize).clamp(16, 64);

        let mut cfg = Self {
            preset: name.to_string(),
            direct_reads: false,
            direct_flush: false,
            cache_type: CacheType::HyperClock,
            cache_mib: small_cache_mib,
            wb_mib,
            wb_num: 3,
            wb_merge: 1,
            db_wb_mib: wb_mib * 3,
            bg_jobs: 6,
            subcompactions: 4,
            filter: FilterKind::Ribbon10,
            cache_index_and_filter: false,
            pin_l0_index_and_filter: false,
            partition_filters: false,
            dynamic_sizes: true,
            base_mib,
            file_mib,
            pipelined_write: true,
            concurrent_memtable: true,
            unordered_write: false,
            manual_wal_flush: true,
            bytes_per_sync_kb: 1024,
            wal_bytes_per_sync_kb: 0,
            compaction: CompactionKind::Leveled,
            l0_trigger: 4,
            l0_slowdown: 20,
            l0_stop: 36,
            block_kb: 4,
            block_hash_index: false,
            compaction_readahead_kb: 2048,
            stats: false,
            commit_ms: 5,
        };

        match name {
            // Untuned RocksDB baseline (no compression, basic bloom10, defaults).
            "baseline" => {
                cfg.direct_reads = false;
                cfg.direct_flush = false;
                cfg.cache_type = CacheType::Lru;
                cfg.cache_mib = 32;
                cfg.wb_mib = 64.min(memory_mib / 4);
                cfg.wb_num = 2;
                cfg.db_wb_mib = 0;
                cfg.bg_jobs = 2;
                cfg.subcompactions = 1;
                cfg.filter = FilterKind::Bloom10;
                cfg.cache_index_and_filter = false;
                cfg.dynamic_sizes = false;
                cfg.pipelined_write = false;
                cfg.concurrent_memtable = true;
                cfg.manual_wal_flush = false;
                cfg.bytes_per_sync_kb = 0;
                cfg.compaction_readahead_kb = 0;
            }
            // Buffered I/O (OS page cache) + HyperClock small cache + Ribbon filter + tuned leveled.
            "buffered" => {
                cfg.direct_reads = false;
                cfg.direct_flush = false;
                cfg.cache_type = CacheType::HyperClock;
                cfg.cache_mib = small_cache_mib;
                cfg.filter = FilterKind::Ribbon10;
                cfg.cache_index_and_filter = false;
            }
            // Best read / balanced leveled preset from 5M/256m and 40M/1g sweeps.
            "balanced" | "read" => {
                cfg.direct_reads = false;
                cfg.cache_type = CacheType::HyperClock;
                cfg.cache_index_and_filter = false;
                cfg.l0_trigger = 4;
                if memory_mib >= 512 {
                    cfg.direct_flush = true;
                    cfg.cache_mib = (memory_mib / 8).clamp(64, 128);
                    cfg.wb_num = 4;
                    cfg.db_wb_mib = wb_mib * 4;
                    cfg.bg_jobs = 8;
                    cfg.base_mib = 512;
                    cfg.filter = FilterKind::Hybrid12;
                } else {
                    cfg.direct_flush = false;
                    cfg.cache_mib = small_cache_mib;
                    cfg.wb_num = 3;
                    cfg.db_wb_mib = wb_mib * 3;
                    cfg.bg_jobs = 6;
                    cfg.filter = FilterKind::Ribbon10;
                }
            }
            // Direct I/O + large HyperClock block cache (for comparing against OS page cache).
            "direct" => {
                cfg.direct_reads = true;
                cfg.direct_flush = true;
                cfg.cache_type = CacheType::HyperClock;
                cfg.cache_mib = direct_cache_mib;
                cfg.filter = FilterKind::Ribbon10;
                cfg.cache_index_and_filter = true;
                cfg.pin_l0_index_and_filter = true;
                cfg.partition_filters = true;
            }
            // Best write / zipf-mixed preset: universal compaction + direct flush + buffered reads.
            "universal" | "write" => {
                cfg.direct_reads = false;
                cfg.direct_flush = true;
                cfg.cache_type = CacheType::HyperClock;
                cfg.compaction = CompactionKind::Universal;
                cfg.cache_index_and_filter = false;
                cfg.l0_trigger = 8;
                cfg.l0_slowdown = 24;
                cfg.l0_stop = 40;
                cfg.wb_num = 4;
                cfg.db_wb_mib = wb_mib * 4;
                if memory_mib >= 512 {
                    cfg.cache_mib = (memory_mib / 8).clamp(64, 128);
                    cfg.bg_jobs = 8;
                    cfg.filter = FilterKind::Bloom12;
                } else {
                    cfg.cache_mib = small_cache_mib;
                    cfg.bg_jobs = 6;
                    cfg.filter = FilterKind::Bloom10;
                }
            }
            _ => return Err(format!("unknown rocksdb preset: {name}")),
        }
        Ok(cfg)
    }

    pub fn build_options(&self) -> (Options, Option<Cache>) {
        let mut opts = Options::default();
        opts.create_if_missing(true);
        opts.set_compression_type(DBCompressionType::None);
        opts.set_max_open_files(-1);
        opts.set_use_fsync(false);
        opts.set_enable_write_thread_adaptive_yield(true);
        opts.set_avoid_unnecessary_blocking_io(true);
        if self.stats {
            opts.enable_statistics();
        }

        // Direct I/O vs OS page cache.
        opts.set_use_direct_reads(self.direct_reads);
        opts.set_use_direct_io_for_flush_and_compaction(self.direct_flush);

        // Write buffers.
        opts.set_write_buffer_size(self.wb_mib << 20);
        opts.set_max_write_buffer_number(self.wb_num);
        opts.set_min_write_buffer_number_to_merge(self.wb_merge);
        if self.db_wb_mib > 0 {
            opts.set_db_write_buffer_size(self.db_wb_mib << 20);
        }

        // Background parallelism.
        opts.set_max_background_jobs(self.bg_jobs);
        opts.set_max_subcompactions(self.subcompactions);

        // Write path concurrency & WAL flushing.
        opts.set_allow_concurrent_memtable_write(self.concurrent_memtable);
        if self.unordered_write {
            opts.set_enable_pipelined_write(false);
            opts.set_unordered_write(true);
        } else {
            opts.set_enable_pipelined_write(self.pipelined_write);
        }
        opts.set_manual_wal_flush(self.manual_wal_flush);

        if self.bytes_per_sync_kb > 0 {
            opts.set_bytes_per_sync(self.bytes_per_sync_kb << 10);
        }
        if self.wal_bytes_per_sync_kb > 0 {
            opts.set_wal_bytes_per_sync(self.wal_bytes_per_sync_kb << 10);
        }
        if self.compaction_readahead_kb > 0 {
            opts.set_compaction_readahead_size(self.compaction_readahead_kb << 10);
        }

        // Compaction shape.
        opts.set_level_zero_file_num_compaction_trigger(self.l0_trigger);
        opts.set_level_zero_slowdown_writes_trigger(self.l0_slowdown);
        opts.set_level_zero_stop_writes_trigger(self.l0_stop);
        opts.set_target_file_size_base(self.file_mib << 20);
        opts.set_max_bytes_for_level_base(self.base_mib << 20);

        match self.compaction {
            CompactionKind::Leveled => {
                opts.set_compaction_style(DBCompactionStyle::Level);
                opts.set_level_compaction_dynamic_level_bytes(self.dynamic_sizes);
                opts.set_compaction_pri(CompactionPri::MinOverlappingRatio);
            }
            CompactionKind::Universal => {
                opts.set_compaction_style(DBCompactionStyle::Universal);
                let mut uco = UniversalCompactOptions::default();
                uco.set_size_ratio(1);
                uco.set_min_merge_width(2);
                uco.set_max_size_amplification_percent(200);
                opts.set_universal_compaction_options(&uco);
            }
        }

        // Table / block / filter / cache options.
        let mut bb = BlockBasedOptions::default();
        bb.set_format_version(6);
        bb.set_block_size(self.block_kb << 10);
        bb.set_optimize_filters_for_memory(true);
        if self.block_hash_index {
            bb.set_data_block_index_type(DataBlockIndexType::BinaryAndHash);
            bb.set_data_block_hash_ratio(0.75);
        }

        let cache = match self.cache_type {
            CacheType::Lru => {
                let c = Cache::new_lru_cache(self.cache_mib << 20);
                bb.set_block_cache(&c);
                Some(c)
            }
            CacheType::HyperClock => {
                // Estimated entry charge ~ block_size (4 KiB).
                let c = Cache::new_hyper_clock_cache(self.cache_mib << 20, self.block_kb << 10);
                bb.set_block_cache(&c);
                Some(c)
            }
            CacheType::None => {
                bb.disable_cache();
                None
            }
        };

        match self.filter {
            FilterKind::None => {}
            FilterKind::Bloom10 => bb.set_bloom_filter(10.0, false),
            FilterKind::Bloom12 => bb.set_bloom_filter(12.0, false),
            FilterKind::Ribbon10 => bb.set_ribbon_filter(10.0),
            FilterKind::Ribbon12 => bb.set_ribbon_filter(12.0),
            FilterKind::Hybrid10 => bb.set_hybrid_ribbon_filter(10.0, 2),
            FilterKind::Hybrid12 => bb.set_hybrid_ribbon_filter(12.0, 2),
        }

        if self.cache_index_and_filter && cache.is_some() {
            bb.set_cache_index_and_filter_blocks(true);
            bb.set_cache_index_and_filter_blocks_with_high_priority(true);
            bb.set_pin_l0_filter_and_index_blocks_in_cache(self.pin_l0_index_and_filter);
            if self.partition_filters {
                bb.set_partition_filters(true);
                bb.set_index_type(BlockBasedIndexType::TwoLevelIndexSearch);
                bb.set_pin_top_level_index_and_filter(true);
            }
        } else {
            bb.set_cache_index_and_filter_blocks(false);
        }

        opts.set_block_based_table_factory(&bb);
        (opts, cache)
    }
}

pub struct RocksStore {
    db: Arc<DB>,
    opts: Options,
    wo: WriteOptions,
    _cache: Option<Cache>,
    cfg: RocksConfig,
    stop: Arc<(Mutex<bool>, Condvar)>,
    flusher: Option<JoinHandle<()>>,
}

impl RocksStore {
    pub fn open(dir: &Path, cfg: RocksConfig) -> Self {
        let (opts, cache) = cfg.build_options();
        let db = Arc::new(DB::open(&opts, dir).expect("failed to open rocksdb"));
        let mut wo = WriteOptions::default();
        wo.set_sync(false);
        wo.disable_wal(false);

        // Background thread syncing the WAL every `commit_ms` (5 ms), matching kiban-omega.
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let flusher = {
            let db = db.clone();
            let stop = stop.clone();
            let interval = Duration::from_millis(cfg.commit_ms);
            thread::Builder::new()
                .name("rocks-wal-sync".into())
                .spawn(move || {
                    let (lock, cv) = &*stop;
                    let mut guard = lock.lock().unwrap();
                    while !*guard {
                        let (g, _) = cv.wait_timeout(guard, interval).unwrap();
                        guard = g;
                        if *guard {
                            break;
                        }
                        drop(guard);
                        if let Err(e) = db.flush_wal(true) {
                            eprintln!("rocksdb flush_wal failed: {e}");
                        }
                        guard = lock.lock().unwrap();
                    }
                })
                .expect("spawn rocks-wal-sync")
        };

        Self { db, opts, wo, _cache: cache, cfg, stop, flusher: Some(flusher) }
    }

    fn prop_u64(&self, name: &str) -> u64 {
        self.db.property_int_value(name).ok().flatten().unwrap_or(0)
    }
}

impl Store for RocksStore {
    #[inline]
    fn put(&self, key: &[u8], val: &[u8]) {
        // WAL on, sync=false (background thread calls flush_wal(true) every 5 ms).
        self.db.put_opt(key, val, &self.wo).expect("rocksdb put failed");
    }

    #[inline]
    fn get_verify(&self, key: &[u8], expected_len: usize, require_gen0: bool) -> bool {
        let Some(slice) = self.db.get_pinned(key).expect("rocksdb get failed") else {
            return false;
        };
        if !verify_value(key, &slice, expected_len, require_gen0) {
            eprintln!(
                "CORRUPT VALUE in rocksdb for key {:016x} (len {}, expected {})",
                u64::from_be_bytes(key.try_into().unwrap()),
                slice.len(),
                expected_len
            );
            std::process::abort();
        }
        true
    }

    fn scan_verify(&self, start: &[u8], limit: usize, expected_len: usize, require_gen0: bool) -> usize {
        let mut ro = ReadOptions::default();
        ro.set_auto_readahead_size(true);
        let mut it = self.db.raw_iterator_opt(ro);
        it.seek(start);
        let mut count = 0usize;
        let mut prev: Option<[u8; 8]> = None;
        while count < limit && it.valid() {
            let k = it.key().unwrap();
            let v = it.value().unwrap();
            if k.len() != 8 || k < start {
                eprintln!("INVALID SCAN KEY in rocksdb");
                std::process::abort();
            }
            let cur: [u8; 8] = k.try_into().unwrap();
            if let Some(p) = prev {
                if cur <= p {
                    eprintln!("OUT-OF-ORDER SCAN in rocksdb");
                    std::process::abort();
                }
            }
            if !verify_value(k, v, expected_len, require_gen0) {
                eprintln!("CORRUPT SCAN VALUE in rocksdb");
                std::process::abort();
            }
            prev = Some(cur);
            count += 1;
            it.next();
        }
        it.status().expect("rocksdb iterator error");
        count
    }

    fn sync(&self) {
        self.db.flush_wal(true).expect("rocksdb flush_wal failed");
    }

    fn settle(&self) {
        let mut wopts = WaitForCompactOptions::default();
        wopts.set_flush(false);
        self.db.wait_for_compact(&wopts).expect("rocksdb wait_for_compact failed");
    }

    fn engine_stall_ms(&self) -> Option<f64> {
        self.cfg.stats.then(|| self.opts.get_ticker_count(Ticker::StallMicros) as f64 / 1e3)
    }

    fn extra_json(&self) -> String {
        let l0 = self.prop_u64("rocksdb.num-files-at-level0");
        let sst = self.prop_u64("rocksdb.total-sst-files-size");
        let mem = self.prop_u64("rocksdb.cur-size-all-mem-tables");
        let bc = self.prop_u64("rocksdb.block-cache-usage");
        let tbl_readers = self.prop_u64("rocksdb.estimate-table-readers-mem");
        let pending = self.prop_u64("rocksdb.estimate-pending-compaction-bytes");
        let running = self.prop_u64("rocksdb.num-running-compactions");
        format!(
            "{{\"preset\":{},\"direct_reads\":{},\"direct_flush\":{},\"l0_files\":{},\"sst_mb\":{:.2},\"memtable_mb\":{:.2},\"block_cache_mb\":{:.2},\"table_readers_mb\":{:.2},\"pending_compact_mb\":{:.2},\"running_compactions\":{}}}",
            json_str(&self.cfg.preset),
            self.cfg.direct_reads,
            self.cfg.direct_flush,
            l0,
            sst as f64 / 1048576.0,
            mem as f64 / 1048576.0,
            bc as f64 / 1048576.0,
            tbl_readers as f64 / 1048576.0,
            pending as f64 / 1048576.0,
            running,
        )
    }

    fn close(mut self) {
        {
            let (lock, cv) = &*self.stop;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        if let Some(h) = self.flusher.take() {
            let _ = h.join();
        }
        let _ = self.db.flush_wal(true);
        drop(self);
    }
}

impl Drop for RocksStore {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap() = true;
        cv.notify_all();
        if let Some(h) = self.flusher.take() {
            let _ = h.join();
        }
    }
}

/// Prevent dead_code warning if tests don't touch everything.
#[allow(dead_code)]
pub static _KEEP_ALIVE: AtomicBool = AtomicBool::new(false);

//! Single-threaded benchmark for `live_keys` lookup, growth stall, memory per key,
//! and put-overwrite cost on up to 2M keys with random access.
//!
//! Run:
//!   cargo run --offline --release --example live_keys_bench -- [keys] [ops]
//!
//! Defaults: keys = 2_000_000, ops = 500_000 (use env `BENCH_MODE=map|wal|all`).

use std::hint::black_box;
use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};

use kiban_omega::algebra::{HlcStamp, ValueLocator};
use kiban_omega::crystal::BaseEntry;
use kiban_omega::filter::monkey::hash_key_64;
use kiban_omega::wal::backend::StorageBackend;
use kiban_omega::wal::frame::FRAME_SIZE;
use kiban_omega::wal::{WalConfig, WalEngine};

struct NullBackend;

impl StorageBackend for NullBackend {
    fn write_frame(&self, _lane_id: u16, _frame_idx: u64, _frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
        Ok(())
    }
    fn fdatasync_lane(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }
    fn read_frame(&self, _lane_id: u16, _frame_idx: u64, _out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
        Ok(false)
    }
    fn lane_frame_count(&self, _lane_id: u16) -> io::Result<u64> {
        Ok(0)
    }
    fn write_parity_frame(&self, _lane_id: u16, _stripe_idx: u64, _parity: &[u8; FRAME_SIZE]) -> io::Result<()> {
        Ok(())
    }
    fn fdatasync_parity(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }
    fn read_parity_frame(&self, _lane_id: u16, _stripe_idx: u64, _out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
        Ok(false)
    }
    fn truncate_lane(&self, _lane_id: u16, _data_frames: u64, _parity_frames: u64) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[inline(always)]
fn make_key(i: u64) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[0..3].copy_from_slice(b"kv:");
    k[3..11].copy_from_slice(&i.to_le_bytes());
    k[11..16].copy_from_slice(b":user");
    k
}

fn read_vm_rss_bytes() -> usize {
    let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let pages: usize = statm
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    pages * 4096
}

fn bench_btree_baseline(n_keys: usize, n_ops: usize) {
    let mut map = std::collections::BTreeMap::<Vec<u8>, BaseEntry>::new();
    let rss_before = read_vm_rss_bytes();
    let mut worst_insert = Duration::ZERO;
    let t_grow = Instant::now();
    for i in 0..n_keys as u64 {
        let k = make_key(i);
        let t0 = Instant::now();
        let key_vec = k.to_vec();
        let entry = BaseEntry {
            key: key_vec.clone(),
            stamp: HlcStamp::new(i + 1, 0),
            locator: ValueLocator::new(0, i),
            is_delete: false,
            rank_metric: None,
            field: None,
            decay_meta: None,
        };
        map.insert(key_vec, entry);
        let dt = t0.elapsed();
        if dt > worst_insert {
            worst_insert = dt;
        }
    }
    let grow_ms = t_grow.elapsed().as_secs_f64() * 1000.0;
    let rss_after = read_vm_rss_bytes();
    let rss_delta = rss_after.saturating_sub(rss_before);

    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let t_get = Instant::now();
    let mut acc = 0u64;
    for _ in 0..n_ops {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        if let Some(e) = map.get(k.as_slice()) {
            acc = acc.wrapping_add(e.locator.0);
        }
    }
    let lookup_ns = t_get.elapsed().as_nanos() as f64 / n_ops as f64;
    black_box(acc);

    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let t_ow = Instant::now();
    for s in 0..n_ops as u64 {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        if let Some(slot) = map.get_mut(k.as_slice()) {
            slot.stamp = HlcStamp::new(n_keys as u64 + s + 1, 0);
            slot.locator = ValueLocator::new(1, s);
        }
    }
    let ow_ns = t_ow.elapsed().as_nanos() as f64 / n_ops as f64;

    println!(
        "btree_baseline keys={n_keys} ops={n_ops} base_entry_sz={} grow_ms={grow_ms:.2} worst_insert_us={:.2} lookup_ns={lookup_ns:.1} overwrite_ns={ow_ns:.1} rss_bytes_per_key={:.1}",
        std::mem::size_of::<BaseEntry>(),
        worst_insert.as_secs_f64() * 1_000_000.0,
        rss_delta as f64 / n_keys as f64,
    );
}

fn bench_wal_engine(n_keys: usize, n_ops: usize) {
    let backend = Arc::new(NullBackend);
    let cfg = WalConfig {
        num_lanes: 1,
        enable_parity: false,
        bg_flush_interval: Duration::from_secs(3600),
        arena_capacity: 1024 * 1024,
    };
    let wal = WalEngine::new(backend, cfg);
    let val = [b'v'; 32];

    let rss_before = read_vm_rss_bytes();
    let mut worst_insert = Duration::ZERO;
    let t_grow = Instant::now();
    for i in 0..n_keys as u64 {
        let k = make_key(i);
        let t0 = Instant::now();
        wal.put(0, b"kv:", &k, &val, None, None).unwrap();
        let dt = t0.elapsed();
        if dt > worst_insert {
            worst_insert = dt;
        }
    }
    let grow_ms = t_grow.elapsed().as_secs_f64() * 1000.0;
    let rss_after = read_vm_rss_bytes();
    let rss_delta = rss_after.saturating_sub(rss_before);

    // Measure pure live_keys lookup (both unhashed and precomputed hash).
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let t_get = Instant::now();
    let mut acc = 0u64;
    wal.with_shard(0, |st| {
        for _ in 0..n_ops {
            let idx = rng.next_u64() % (n_keys as u64);
            let k = make_key(idx);
            if let Some(e) = st.live_keys.get(k.as_slice()) {
                acc = acc.wrapping_add(e.locator.0);
            }
        }
    });
    let lookup_ns = t_get.elapsed().as_nanos() as f64 / n_ops as f64;
    black_box(acc);

    // Measure random overwrites via WalEngine::put (no external hash passed).
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut val_ow = [b'w'; 32];
    let t_ow = Instant::now();
    for s in 0..n_ops as u64 {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        val_ow[0] = s as u8;
        black_box(wal.put(0, b"kv:", &k, &val_ow, None, None).unwrap());
    }
    let wal_put_ns = t_ow.elapsed().as_nanos() as f64 / n_ops as f64;

    // Also precomputed-hash call timing (same key hashes as put_ordered).
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut hashes_acc = 0u64;
    let t_hash = Instant::now();
    for _ in 0..n_ops {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        hashes_acc = hashes_acc.wrapping_add(hash_key_64(&k).max(1));
    }
    let hash_ns = t_hash.elapsed().as_nanos() as f64 / n_ops as f64;
    black_box(hashes_acc);

    println!(
        "wal_engine keys={n_keys} ops={n_ops} grow_ms={grow_ms:.2} worst_insert_us={:.2} lookup_ns={lookup_ns:.1} wal_put_ow_ns={wal_put_ns:.1} hash_ns={hash_ns:.1} rss_total_bytes_per_key={:.1}",
        worst_insert.as_secs_f64() * 1_000_000.0,
        rss_delta as f64 / n_keys as f64,
    );
}

fn bench_live_key_map(n_keys: usize, n_ops: usize) {
    let mut map = kiban_omega::wal::LiveKeyMap::new();
    let rss_before = read_vm_rss_bytes();
    let mut worst_insert = Duration::ZERO;
    let t_grow = Instant::now();
    for i in 0..n_keys as u64 {
        let k = make_key(i);
        let h = hash_key_64(&k).max(1);
        let t0 = Instant::now();
        map.upsert_hashed(
            &k,
            h,
            |_| {},
            || BaseEntry {
                key: k.to_vec(),
                stamp: HlcStamp::new(i + 1, 0),
                locator: ValueLocator::new(0, i),
                is_delete: false,
                rank_metric: None,
                field: None,
                decay_meta: None,
            },
        );
        let dt = t0.elapsed();
        if dt > worst_insert {
            worst_insert = dt;
        }
    }
    let grow_ms = t_grow.elapsed().as_secs_f64() * 1000.0;
    let rss_after = read_vm_rss_bytes();
    let rss_delta = rss_after.saturating_sub(rss_before);
    let stats = map.memory_stats();

    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let t_get = Instant::now();
    let mut acc = 0u64;
    for _ in 0..n_ops {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        let h = hash_key_64(&k).max(1);
        if let Some(e) = map.get_hashed(k.as_slice(), h) {
            acc = acc.wrapping_add(e.locator.0);
        }
    }
    let lookup_hashed_ns = t_get.elapsed().as_nanos() as f64 / n_ops as f64;
    black_box(acc);

    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let t_ow = Instant::now();
    for s in 0..n_ops as u64 {
        let idx = rng.next_u64() % (n_keys as u64);
        let k = make_key(idx);
        let h = hash_key_64(&k).max(1);
        if let Some(slot) = map.get_mut_hashed(k.as_slice(), h) {
            slot.stamp = HlcStamp::new(n_keys as u64 + s + 1, 0);
            slot.locator = ValueLocator::new(1, s);
        }
    }
    let ow_hashed_ns = t_ow.elapsed().as_nanos() as f64 / n_ops as f64;

    println!(
        "live_keys_map keys={n_keys} ops={n_ops} shards={} dir_entries={} grow_ms={grow_ms:.2} worst_insert_us={:.2} lookup_hashed_ns={lookup_hashed_ns:.1} overwrite_hashed_ns={ow_hashed_ns:.1} idx_bytes_per_key={:.1} tracked_bytes_per_key={:.1} rss_bytes_per_key={:.1}",
        stats.shards,
        stats.dir_entries,
        worst_insert.as_secs_f64() * 1_000_000.0,
        stats.index_overhead_bytes() as f64 / n_keys as f64,
        stats.total_bytes() as f64 / n_keys as f64,
        rss_delta as f64 / n_keys as f64,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_keys: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    let n_ops: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500_000);
    let mode = std::env::var("BENCH_MODE").unwrap_or_else(|_| "all".to_string());

    if mode == "btree" || mode == "all" {
        bench_btree_baseline(n_keys, n_ops);
    }
    if mode == "live" || mode == "all" {
        bench_live_key_map(n_keys, n_ops);
    }
    if mode == "wal" || mode == "all" {
        bench_wal_engine(n_keys, n_ops);
    }
}

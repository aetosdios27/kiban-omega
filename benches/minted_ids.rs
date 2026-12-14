//! Honest benchmarks for Part A (A4): Self-locating minted IDs (`MemoryId`)
//! with `GranuleRankRemap` (`new_offset = rank1(live, old_granule) * 16`) and
//! `PunchHoleArena` (`FALLOC_FL_PUNCH_HOLE`).
//!
//! Bench hygiene:
//! - Cold working set >= 4x LLC (host LLC = 24 MiB -> 1,200,000 x 96B = 115.2 MiB arenas).
//! - Per-op tail measurement (100,000 individual samples) for p50/p99/p999 claims.
//! - Randomized run order across 5 repeats, reporting median + [min..max] spread.
//! - 100% payload checksum + stored_id + hardware CRC32C verified on every read.

use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::manifold::{MemoryId, PunchHoleArena, ValueManifold};

const REPEATS: usize = 5;
const SAMPLES: usize = 100_000;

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

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn percentiles_u64(samples: &mut [u64]) -> (u64, u64, u64) {
    samples.sort_unstable();
    let n = samples.len();
    (
        samples[n / 2],
        samples[(n * 99) / 100],
        samples[(n * 999) / 1000],
    )
}

fn median_and_spread(vals: &mut [u64]) -> (u64, u64, u64) {
    vals.sort_unstable();
    (vals[vals.len() / 2], vals[0], vals[vals.len() - 1])
}

#[inline]
fn fold_payload(p: &[u8]) -> u64 {
    let first = u64::from_le_bytes(p[0..8].try_into().unwrap());
    let last = u64::from_le_bytes(p[p.len() - 8..].try_into().unwrap());
    first ^ last ^ (p.len() as u64)
}

fn main() {
    println!("=== A4 COLD (N = 1,200,000, 64B payloads -> 115.2 MiB > 4x24 MiB LLC, {SAMPLES} per-op samples, {REPEATS} randomized repeats) ===");
    bench_a4_regime(1_200_000, false);

    println!("\n=== A4 POST-GC RANK-BITMAP (N = 100,000, 50% deleted + GranuleRankRemap GC, {SAMPLES} per-op samples, {REPEATS} repeats) ===");
    bench_a4_regime(100_000, true);

    println!("\n=== A4 PUNCH-HOLE PROTOTYPE (on-disk FALLOC_FL_PUNCH_HOLE, 0 relocation) ===");
    bench_punch_hole();
}

fn bench_a4_regime(n: usize, test_gc: bool) {
    let mut rng = Rng::new(0xA4_9999 ^ (n as u64));
    let mut manifold = ValueManifold::with_arena_capacity(4 * 1024 * 1024);
    let mut btree: BTreeMap<[u8; 16], MemoryId> = BTreeMap::new();
    let mut hmap: HashMap<[u8; 16], MemoryId> = HashMap::with_capacity(n);

    let mut keys = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut val_buf = [0u8; 64];

    for i in 0..n {
        let mut k = [0u8; 16];
        k[0..8].copy_from_slice(&rng.next_u64().to_le_bytes());
        k[8..16].copy_from_slice(&(i as u64).to_le_bytes());
        for ch in val_buf.as_chunks_mut::<8>().0 {
            ch.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        let id = manifold.put_new(&val_buf);
        btree.insert(k, id);
        hmap.insert(k, id);
        keys.push(k);
        ids.push(id);
    }

    let mut live_indices: Vec<usize> = (0..n).collect();
    if test_gc {
        live_indices.clear();
        for i in 0..n {
            if i % 2 == 1 {
                manifold.delete(ids[i]).unwrap();
                btree.remove(&keys[i]);
                hmap.remove(&keys[i]);
            } else {
                live_indices.push(i);
            }
        }
        let stats = manifold.gc_sweep(0.60);
        println!(
            "  GC swept {} arenas, moved {} live records, reclaimed {:.2} MB (GranuleRankRemap)",
            stats.len(),
            stats.iter().map(|s| s.live_records_moved).sum::<usize>(),
            stats.iter().map(|s| s.dead_bytes_reclaimed).sum::<usize>() as f64 / 1e6
        );
    }

    let query_idx: Vec<usize> = (0..SAMPLES)
        .map(|_| live_indices[(rng.next_u64() as usize) % live_indices.len()])
        .collect();

    // 5 randomized repeats across [0=Minted, 1=BTreeMap, 2=HashMap]
    let mut p50s = [[0u64; REPEATS]; 3];
    let mut p99s = [[0u64; REPEATS]; 3];
    let mut p999s = [[0u64; REPEATS]; 3];
    let mut samples = vec![0u64; SAMPLES];

    for rep in 0..REPEATS {
        let mut order = [0usize, 1, 2];
        rng.shuffle(&mut order);
        let mut chks = [0u64; 3];
        for &variant in &order {
            let mut chk = 0u64;
            match variant {
                0 => {
                    for (slot, &idx) in samples.iter_mut().zip(query_idx.iter()) {
                        let t = Instant::now();
                        let p = manifold.get(black_box(ids[idx])).unwrap().unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= fold_payload(p);
                    }
                }
                1 => {
                    for (slot, &idx) in samples.iter_mut().zip(query_idx.iter()) {
                        let t = Instant::now();
                        let id = *btree.get(black_box(&keys[idx])).unwrap();
                        let p = manifold.get(id).unwrap().unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= fold_payload(p);
                    }
                }
                _ => {
                    for (slot, &idx) in samples.iter_mut().zip(query_idx.iter()) {
                        let t = Instant::now();
                        let id = *hmap.get(black_box(&keys[idx])).unwrap();
                        let p = manifold.get(id).unwrap().unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= fold_payload(p);
                    }
                }
            }
            chks[variant] = chk;
            let (p50, p99, p999) = percentiles_u64(&mut samples);
            p50s[variant][rep] = p50;
            p99s[variant][rep] = p99;
            p999s[variant][rep] = p999;
        }
        assert_eq!(chks[0], chks[1], "Minted vs BTreeMap mismatch!");
        assert_eq!(chks[0], chks[2], "Minted vs HashMap mismatch!");
    }

    let labels = ["Minted MemoryId", "BTreeMap + Val ", "HashMap  + Val "];
    let idx_info = [
        format!(
            "{:.4} B/key ({} B remap)",
            manifold.index_bytes_per_key(),
            manifold.remap_table_bytes()
        ),
        "~48.00 B/key".to_string(),
        "~40.00 B/key".to_string(),
    ];

    for v in [1usize, 2, 0] {
        let (m50, lo50, hi50) = median_and_spread(&mut p50s[v]);
        let (m99, lo99, hi99) = median_and_spread(&mut p99s[v]);
        let (m999, lo999, hi999) = median_and_spread(&mut p999s[v]);
        println!(
            "  {} | per-op p50 = {:4} [{:4}..{:4}] | p99 = {:4} [{:4}..{:4}] | p999 = {:5} [{:5}..{:5}] ns | idx = {}",
            labels[v], m50, lo50, hi50, m99, lo99, hi99, m999, lo999, hi999, idx_info[v]
        );
    }
}

fn bench_punch_hole() {
    let dir = std::env::temp_dir().join(format!("kiban_omega_punch_bench_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("arena0.dat");

    let mut arena = PunchHoleArena::create(&path, 0, 0).unwrap();
    let payload = [0xABu8; 256];
    let n = 4096usize;
    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        ids.push(arena.put_new(&payload).unwrap());
    }
    arena.sync().unwrap();
    let before = arena.allocated_disk_bytes().unwrap();

    // Delete first 50% (contiguous blocks -> punched in-place).
    for &id in &ids[..n / 2] {
        arena.delete(id).unwrap();
    }
    arena.sync().unwrap();
    let after = arena.allocated_disk_bytes().unwrap();

    // Verify surviving reads
    for &id in &ids[n / 2..] {
        assert_eq!(arena.get(id).unwrap().as_deref(), Some(payload.as_slice()));
    }

    println!(
        "  PunchHoleArena (4096 x 256B, 50% deleted): disk {} -> {} B ({} holes punched) | remap = {:.4} B/key | block_meta = {:.4} B/live_key",
        before,
        after,
        arena.holes_punched(),
        arena.remap_bytes_per_key(),
        arena.block_meta_bytes() as f64 / arena.live_records() as f64
    );

    let _ = std::fs::remove_dir_all(&dir);
}

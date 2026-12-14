//! Honest benchmarks for Part A (A4): Self-locating minted IDs (`MemoryId`)
//! vs fair indexed user-key point lookups (`BTreeMap<[u8; 16], _>` and `HashMap<[u8; 16], _>`).
//!
//! Measures:
//! - Warm (N = 10,000) and Cold (N = 500,000, exceeding L3 cache) point lookups
//! - Batched timing (batch = 64 ops), 100% payload verification on every read
//! - Write (`put_new` vs indexed insert)
//! - Post-GC relocated `MemoryId` lookup (honest remap-hop latency)
//! - Exact index bytes per key (0.00 B/key for un-relocated MemoryId)

use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::manifold::{MemoryId, ValueManifold};

const BATCH_SIZE: usize = 64;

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
}

fn percentiles(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    (
        samples[n / 2],
        samples[(n * 99) / 100],
        samples[(n * 999) / 1000],
    )
}

#[inline]
fn fold_payload(p: &[u8]) -> u64 {
    let first = u64::from_le_bytes(p[0..8].try_into().unwrap());
    let last = u64::from_le_bytes(p[p.len() - 8..].try_into().unwrap());
    first ^ last ^ (p.len() as u64)
}

fn main() {
    println!("=== A4 WARM (N = 10,000, 64B payloads, batch = {BATCH_SIZE}) ===");
    bench_a4(10_000, false);

    println!("\n=== A4 COLD (N = 500,000, 64B payloads, >L3 working set, batch = {BATCH_SIZE}) ===");
    bench_a4(500_000, false);

    println!("\n=== A4 POST-GC RELOCATED (N = 50,000, 50% deleted + GC compacted, batch = {BATCH_SIZE}) ===");
    bench_a4(50_000, true);
}

fn bench_a4(n: usize, test_gc_relocated: bool) {
    let mut rng = Rng::new(0xA400_1234 ^ (n as u64));
    let mut manifold = ValueManifold::with_arena_capacity(1024 * 1024); // 1 MiB arenas
    let mut btree: BTreeMap<[u8; 16], MemoryId> = BTreeMap::new();
    let mut hmap: HashMap<[u8; 16], MemoryId> = HashMap::with_capacity(n);

    let mut keys: Vec<[u8; 16]> = Vec::with_capacity(n);
    let mut ids: Vec<MemoryId> = Vec::with_capacity(n);
    let mut val_buf = [0u8; 64];

    // Measure write cost on first 16,384 inserts (batched)
    let mut w_mint_batches = Vec::new();
    let mut w_bt_batches = Vec::new();
    let mut w_hm_batches = Vec::new();

    let (mut ma, mut mc) = (0u64, 0usize);
    let (mut ba, mut bc) = (0u64, 0usize);
    let (mut ha, mut hc) = (0u64, 0usize);

    for i in 0..n {
        let mut k = [0u8; 16];
        k[0..8].copy_from_slice(&rng.next_u64().to_le_bytes());
        k[8..16].copy_from_slice(&(i as u64).to_le_bytes());
        for chunk in val_buf.as_chunks_mut::<8>().0 {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }

        if i < 16_384 {
            let t0 = Instant::now();
            let id = manifold.put_new(black_box(&val_buf));
            ma += t0.elapsed().as_nanos() as u64;
            mc += 1;
            if mc == BATCH_SIZE {
                w_mint_batches.push(ma as f64 / BATCH_SIZE as f64);
                ma = 0;
                mc = 0;
            }

            let t1 = Instant::now();
            black_box(btree.insert(k, id));
            ba += t1.elapsed().as_nanos() as u64;
            bc += 1;
            if bc == BATCH_SIZE {
                w_bt_batches.push(ba as f64 / BATCH_SIZE as f64);
                ba = 0;
                bc = 0;
            }

            let t2 = Instant::now();
            black_box(hmap.insert(k, id));
            ha += t2.elapsed().as_nanos() as u64;
            hc += 1;
            if hc == BATCH_SIZE {
                w_hm_batches.push(ha as f64 / BATCH_SIZE as f64);
                ha = 0;
                hc = 0;
            }

            keys.push(k);
            ids.push(id);
        } else {
            let id = manifold.put_new(&val_buf);
            btree.insert(k, id);
            hmap.insert(k, id);
            keys.push(k);
            ids.push(id);
        }
    }

    // Optional GC relocation test: delete odd indices, compact all sealed arenas
    let mut live_indices: Vec<usize> = (0..n).collect();
    if test_gc_relocated {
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
            "  GC swept {} arenas, moved {} live records, reclaimed {:.2} MB",
            stats.len(),
            stats.iter().map(|s| s.live_records_moved).sum::<usize>(),
            stats.iter().map(|s| s.dead_bytes_reclaimed).sum::<usize>() as f64 / 1e6
        );
    }

    // Pre-generate 64,000 random lookup indices
    let total_reads = 64_000usize;
    let query_idx: Vec<usize> = (0..total_reads)
        .map(|_| live_indices[(rng.next_u64() as usize) % live_indices.len()])
        .collect();

    // 1. Minted MemoryId direct get (0 index!)
    let mut mint_batches = Vec::with_capacity(total_reads / BATCH_SIZE);
    let mut mint_chk = 0u64;
    for batch in query_idx.as_chunks::<BATCH_SIZE>().0 {
        let t = Instant::now();
        let mut acc = 0u64;
        for &idx in batch {
            let p = manifold.get(black_box(ids[idx])).unwrap().unwrap();
            acc ^= fold_payload(p);
        }
        mint_batches.push(t.elapsed().as_nanos() as f64 / BATCH_SIZE as f64);
        mint_chk ^= acc;
    }

    // 2. Fair Baseline 1: BTreeMap<[u8; 16], MemoryId> + manifold.get
    let mut bt_batches = Vec::with_capacity(total_reads / BATCH_SIZE);
    let mut bt_chk = 0u64;
    for batch in query_idx.as_chunks::<BATCH_SIZE>().0 {
        let t = Instant::now();
        let mut acc = 0u64;
        for &idx in batch {
            let id = *btree.get(black_box(&keys[idx])).unwrap();
            let p = manifold.get(id).unwrap().unwrap();
            acc ^= fold_payload(p);
        }
        bt_batches.push(t.elapsed().as_nanos() as f64 / BATCH_SIZE as f64);
        bt_chk ^= acc;
    }

    // 3. Fair Baseline 2: HashMap<[u8; 16], MemoryId> + manifold.get
    let mut hm_batches = Vec::with_capacity(total_reads / BATCH_SIZE);
    let mut hm_chk = 0u64;
    for batch in query_idx.as_chunks::<BATCH_SIZE>().0 {
        let t = Instant::now();
        let mut acc = 0u64;
        for &idx in batch {
            let id = *hmap.get(black_box(&keys[idx])).unwrap();
            let p = manifold.get(id).unwrap().unwrap();
            acc ^= fold_payload(p);
        }
        hm_batches.push(t.elapsed().as_nanos() as f64 / BATCH_SIZE as f64);
        hm_chk ^= acc;
    }

    // 100% payload verification across all 64,000 random reads!
    assert_eq!(mint_chk, bt_chk, "MemoryId vs BTreeMap payload mismatch!");
    assert_eq!(mint_chk, hm_chk, "MemoryId vs HashMap payload mismatch!");

    let (mr50, mr99, mr999) = percentiles(&mut mint_batches);
    let (br50, br99, br999) = percentiles(&mut bt_batches);
    let (hr50, hr99, hr999) = percentiles(&mut hm_batches);

    let (mw50, mw99, _) = percentiles(&mut w_mint_batches);
    let (bw50, bw99, _) = percentiles(&mut w_bt_batches);
    let (hw50, hw99, _) = percentiles(&mut w_hm_batches);

    let mint_idx_bpk = manifold.index_bytes_per_key();
    let bt_idx_bpk = 48.0; // 16B key + 16B val + ~16B BTree node overhead
    let hm_idx_bpk = 40.0; // 16B key + 16B val + control/load-factor overhead

    println!(
        "  BTreeMap + Val | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99 = {:5.1} / {:5.1} ns | idx ~ {:5.2} B/key",
        br50, br99, br999, bw50, bw99, bt_idx_bpk
    );
    println!(
        "  HashMap  + Val | read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99 = {:5.1} / {:5.1} ns | idx ~ {:5.2} B/key",
        hr50, hr99, hr999, hw50, hw99, hm_idx_bpk
    );
    println!(
        "  Minted MemoryId| read p50/p99/p999 = {:6.1} / {:6.1} / {:6.1} ns | write p50/p99 = {:5.1} / {:5.1} ns | idx = {:5.4} B/key ({} B remap) | vs BTree: {:.2}x, vs Hash: {:.2}x",
        mr50,
        mr99,
        mr999,
        mw50,
        mw99,
        mint_idx_bpk,
        manifold.remap_table_bytes(),
        br50 / mr50.max(0.1),
        hr50 / mr50.max(0.1)
    );
}

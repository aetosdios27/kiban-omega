//! B9 — Garsia-Wachs Optimal Compaction Planner vs Classical Leveled & Size-Tiered
//! across 3 real key-value workloads (100,000 writes × 1 KB = 100 MB logical each):
//!   1. Uniform random inserts/overwrites
//!   2. Zipfian hot-key overwrites
//!   3. Time-ordered / append-heavy agent-memory stream
//!
//! Merges real sorted key sets so overwrite deduplication and key-range overlap
//! are 100% exact, measuring real Write Amplification (WA) and Read Amplification (RA).

use std::collections::BTreeSet;

use kiban_omega::compaction::{CompactionPolicy, RunMeta, SimCompactionStats, pick_kway_merge};

const RECORD_BYTES: u64 = 1024; // 1 KB per logical record
const FLUSH_RECORDS: usize = 1024; // 1 MB memtable flush
const TOTAL_WRITES: usize = 100_000; // ~100 MB logical user writes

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

#[derive(Clone)]
struct RealRun {
    id: u64,
    level: usize,
    keys: Vec<u64>, // sorted unique keys
}

impl RealRun {
    fn size_bytes(&self) -> u64 {
        self.keys.len() as u64 * RECORD_BYTES
    }

    fn meta(&self) -> RunMeta {
        RunMeta {
            id: self.id,
            size_bytes: self.size_bytes(),
            min_key: self.keys.first().copied().unwrap_or(0).to_be_bytes().to_vec(),
            max_key: self.keys.last().copied().unwrap_or(0).to_be_bytes().to_vec(),
        }
    }
}

fn merge_sorted_keys(runs: &[&RealRun]) -> Vec<u64> {
    let mut set = BTreeSet::new();
    for r in runs {
        for &k in &r.keys {
            set.insert(k);
        }
    }
    set.into_iter().collect()
}

fn run_workload(ops: &[u64], policy: CompactionPolicy) -> SimCompactionStats {
    let logical_bytes = ops.len() as u64 * RECORD_BYTES;
    let mut device_bytes = 0u64;
    let mut next_id = 1u64;
    let mut runs: Vec<RealRun> = Vec::new();
    let mut compactions = 0usize;
    let mut disjoint_concats = 0usize;
    let mut run_count_sum = 0usize;
    let mut run_count_samples = 0usize;
    let mut max_run_count = 0usize;

    let mut memtable = BTreeSet::new();
    for (idx, &k) in ops.iter().enumerate() {
        memtable.insert(k);
        if memtable.len() >= FLUSH_RECORDS || idx + 1 == ops.len() {
            let flushed_keys: Vec<u64> = memtable.iter().copied().collect();
            memtable.clear();
            let flush_bytes = flushed_keys.len() as u64 * RECORD_BYTES;
            device_bytes += flush_bytes;

            runs.insert(
                0,
                RealRun {
                    id: next_id,
                    level: 0,
                    keys: flushed_keys,
                },
            );
            next_id += 1;

            // Execute compaction according to policy.
            match policy {
                CompactionPolicy::Leveled { size_ratio } => {
                    // Classical leveled: L0 max 2 runs; level L capacity = 2 * T^L MB.
                    loop {
                        let mut did_merge = false;
                        // Compact L0 into L1 when L0 has >= 2 runs.
                        let l0_indices: Vec<usize> = runs
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| r.level == 0)
                            .map(|(i, _)| i)
                            .collect();
                        if l0_indices.len() >= 2 {
                            let target_indices: Vec<usize> = runs
                                .iter()
                                .enumerate()
                                .filter(|(_, r)| r.level <= 1)
                                .map(|(i, _)| i)
                                .collect();
                            let refs: Vec<&RealRun> =
                                target_indices.iter().map(|&i| &runs[i]).collect();
                            let merged = merge_sorted_keys(&refs);
                            device_bytes += merged.len() as u64 * RECORD_BYTES;
                            for &i in target_indices.iter().rev() {
                                runs.remove(i);
                            }
                            runs.push(RealRun {
                                id: next_id,
                                level: 1,
                                keys: merged,
                            });
                            next_id += 1;
                            compactions += 1;
                            did_merge = true;
                        } else {
                            // Check level capacity L1, L2, ...
                            for lvl in 1..6usize {
                                let cap_bytes =
                                    (2 * size_ratio.pow(lvl as u32)) as u64 * 1024 * 1024;
                                let lvl_bytes: u64 = runs
                                    .iter()
                                    .filter(|r| r.level == lvl)
                                    .map(RealRun::size_bytes)
                                    .sum();
                                if lvl_bytes > cap_bytes {
                                    let target_indices: Vec<usize> = runs
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, r)| r.level == lvl || r.level == lvl + 1)
                                        .map(|(i, _)| i)
                                        .collect();
                                    let refs: Vec<&RealRun> =
                                        target_indices.iter().map(|&i| &runs[i]).collect();
                                    let merged = merge_sorted_keys(&refs);
                                    device_bytes += merged.len() as u64 * RECORD_BYTES;
                                    for &i in target_indices.iter().rev() {
                                        runs.remove(i);
                                    }
                                    runs.push(RealRun {
                                        id: next_id,
                                        level: lvl + 1,
                                        keys: merged,
                                    });
                                    next_id += 1;
                                    compactions += 1;
                                    did_merge = true;
                                    break;
                                }
                            }
                        }
                        if !did_merge {
                            break;
                        }
                    }
                }
                CompactionPolicy::SizeTiered { min_merge } => {
                    // Merge `min_merge` runs in the same log2 size tier.
                    loop {
                        let mut tier_buckets: [Vec<usize>; 32] = Default::default();
                        for (i, r) in runs.iter().enumerate() {
                            let bucket = (r.keys.len().max(1).ilog2() / 2) as usize;
                            tier_buckets[bucket.min(31)].push(i);
                        }
                        let mut merged_any = false;
                        for bucket in &tier_buckets {
                            if bucket.len() >= min_merge {
                                let pick = &bucket[..min_merge];
                                let refs: Vec<&RealRun> = pick.iter().map(|&i| &runs[i]).collect();
                                let merged = merge_sorted_keys(&refs);
                                device_bytes += merged.len() as u64 * RECORD_BYTES;
                                let mut sorted_idx = pick.to_vec();
                                sorted_idx.sort_unstable();
                                for &i in sorted_idx.iter().rev() {
                                    runs.remove(i);
                                }
                                runs.push(RealRun {
                                    id: next_id,
                                    level: 0,
                                    keys: merged,
                                });
                                next_id += 1;
                                compactions += 1;
                                merged_any = true;
                                break;
                            }
                        }
                        if !merged_any {
                            break;
                        }
                    }
                }
                CompactionPolicy::GarsiaWachs { max_runs, max_k } => {
                    // Keep run count <= max_runs by picking the Garsia-Wachs optimal adjacent merge!
                    while runs.len() > max_runs {
                        let metas: Vec<RunMeta> = runs.iter().map(RealRun::meta).collect();
                        let Some(plan) = pick_kway_merge(&metas, max_k) else {
                            break;
                        };
                        let refs: Vec<&RealRun> = (plan.start..=plan.end).map(|i| &runs[i]).collect();
                        let merged = merge_sorted_keys(&refs);
                        if plan.is_disjoint_concat {
                            // Strictly disjoint key ranges -> pure metadata splice, 0 bytes rewritten!
                            disjoint_concats += 1;
                        } else {
                            device_bytes += merged.len() as u64 * RECORD_BYTES;
                        }
                        runs.drain(plan.start..=plan.end);
                        runs.insert(
                            plan.start,
                            RealRun {
                                id: next_id,
                                level: 0,
                                keys: merged,
                            },
                        );
                        next_id += 1;
                        compactions += 1;
                    }
                }
            }

            run_count_sum += runs.len();
            run_count_samples += 1;
            max_run_count = max_run_count.max(runs.len());
        }
    }

    SimCompactionStats {
        logical_bytes_written: logical_bytes,
        total_device_bytes_written: device_bytes,
        write_amplification: device_bytes as f64 / logical_bytes as f64,
        avg_run_count: run_count_sum as f64 / run_count_samples.max(1) as f64,
        max_run_count,
        compactions_executed: compactions,
        disjoint_concats,
    }
}

fn main() {
    let mut rng = Rng::new(0xB9_C001);

    // 1. Uniform random inserts/overwrites (key space = 25,000 -> 4x overwrites)
    let uniform_ops: Vec<u64> = (0..TOTAL_WRITES)
        .map(|_| rng.next_u64() % 25_000)
        .collect();

    // 2. Zipfian hot-key overwrites (80% of writes hit 10% hot keys)
    let zipf_ops: Vec<u64> = (0..TOTAL_WRITES)
        .map(|_| {
            if rng.next_u64() % 10 < 8 {
                rng.next_u64() % 2_500
            } else {
                2_500 + (rng.next_u64() % 22_500)
            }
        })
        .collect();

    // 3. Time-ordered / append-heavy agent-memory stream
    let append_ops: Vec<u64> = (0..TOTAL_WRITES as u64).collect();

    let workloads: &[(&str, &[u64])] = &[
        ("1. Uniform Random (4x overwrites)", &uniform_ops),
        ("2. Zipfian Hot-Key (80/10 skew)  ", &zipf_ops),
        ("3. Time-Ordered Agent Append     ", &append_ops),
    ];

    let policies: &[(&str, CompactionPolicy)] = &[
        ("Classical Leveled (T=4)", CompactionPolicy::Leveled { size_ratio: 4 }),
        ("Size-Tiered (min=4)    ", CompactionPolicy::SizeTiered { min_merge: 4 }),
        (
            "B9 Garsia-Wachs (k<=4) ",
            CompactionPolicy::GarsiaWachs {
                max_runs: 6,
                max_k: 4,
            },
        ),
    ];

    println!("=== B9: Garsia-Wachs vs Leveled vs Size-Tiered (100k writes x 1 KB = 100 MB logical) ===");
    for &(wname, ops) in workloads {
        println!("\n[{wname}]");
        for &(pname, pol) in policies {
            let st = run_workload(ops, pol);
            println!(
                "  {} | WA = {:5.2}x ({:6.1} MB dev) | avg_runs = {:4.2} (max {:2}) | compactions = {:3} (disjoint = {:2})",
                pname,
                st.write_amplification,
                st.total_device_bytes_written as f64 / 1e6,
                st.avg_run_count,
                st.max_run_count,
                st.compactions_executed,
                st.disjoint_concats
            );
        }
    }
}

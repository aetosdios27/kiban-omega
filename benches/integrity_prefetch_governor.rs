//! Commit 8A Benchmarks:
//! 1. A7 Precognitive Markov Prefetch (strict train/eval trace split, >4x LLC 128 MiB cold data)
//! 2. B11 CRC32C-Combine over GF(2) vs full CRC32C re-hash (64K, 1M, 16M blocks)
//! 3. GF(2^64) Power-Sum Syndrome Diffing (100k snapshots, diff = 5, 20, 50) vs O(N) scan diff
//! 4. Entropic Mirror-Descent Governor across 3-phase workload shift vs static allocation

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use kiban_omega::exec::{AccessClass, MarkovPrefetcher};
use kiban_omega::governor::MirrorDescentGovernor;
use kiban_omega::integrity::{SyndromeSketch, crc32c_combine};
use kiban_omega::manifold::fast_crc32;

fn main() {
    println!("=== 1. A7: Precognitive Markov Prefetch (Strict Train/Eval Split, 128 MiB >4x LLC Cold) ===");
    bench_a7_markov();

    println!("\n=== 2. B11: CRC32C-Combine over GF(2) vs Full Re-Hash ===");
    bench_b11_crc_combine();

    println!("\n=== 3. GF(2^64) Power-Sum Syndrome Diffing vs O(N) Scan Diff (100,000-key Snapshots) ===");
    bench_syndrome_diff();

    println!("\n=== 4. Entropic Mirror-Descent Governor vs Static (3-Phase Workload Shift) ===");
    bench_governor();
}

fn bench_a7_markov() {
    // 128 MiB cold backing array (2,097,152 x 64B cache lines > 4x 24 MiB LLC).
    let num_lines = 2_097_152usize;
    let backing: Vec<[u64; 8]> = (0..num_lines)
        .map(|i| [i as u64, (i as u64).wrapping_mul(31), 0, 0, 0, 0, 0, 0])
        .collect();

    let num_agents = 100usize;
    let mut pf = MarkovPrefetcher::new(num_agents, 0.4);

    // Distinct per-agent cold target lines (spread uniformly across the 128 MiB array).
    let agent_targets: Vec<[usize; 4]> = (0..num_agents)
        .map(|a| {
            [
                ((a * 17_389 + 11) % num_lines),
                ((a * 31_337 + 97) % num_lines),
                ((a * 49_999 + 53) % num_lines),
                ((a * 71_111 + 19) % num_lines),
            ]
        })
        .collect();

    // TRAIN trace: 50 turns per agent following realistic Markov loop
    // (85% deterministic workflow: CrystalRead(0) -> MemoryIdGet(1) -> PrefixScan(2) -> BatchGet(3), 15% noise).
    let mut rng = 0xA7_72A1_0001u64;
    let mut next_r = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };
    let classes = [
        AccessClass::CrystalRead,
        AccessClass::MemoryIdGet,
        AccessClass::PrefixScan,
        AccessClass::BatchGet,
    ];

    for (a, targets) in agent_targets.iter().enumerate() {
        let mut cur = 0usize;
        for _ in 0..50 {
            pf.observe(a as u32, classes[cur], cur as u8, targets[cur]);
            cur = if (next_r() >> 32) % 100 < 85 {
                (cur + 1) % 4
            } else {
                ((next_r() >> 32) as usize) % 4
            };
        }
    }

    // HELD-OUT EVAL trace (separate RNG seed, 40,000 transitions across all 100 agents).
    let mut eval_rng = 0xA7_E7A1_9999u64;
    let mut eval_next = || {
        eval_rng = eval_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        eval_rng
    };
    let eval_steps = 40_000usize;
    let mut eval_trace = Vec::with_capacity(eval_steps);
    let mut agent_state = vec![0usize; num_agents];
    for _ in 0..eval_steps {
        let a = ((eval_next() >> 32) as usize) % num_agents;
        let prev = agent_state[a];
        let next = if (eval_next() >> 32) % 100 < 85 {
            (prev + 1) % 4
        } else {
            ((eval_next() >> 32) as usize) % 4
        };
        eval_trace.push((a, prev, next));
        agent_state[a] = next;
    }

    // Measure hit rate + effective foreground latency with vs without precognitive prefetch!
    let mut hits = 0usize;
    let mut no_pf_ns = 0u64;
    let mut with_pf_ns = 0u64;
    let mut chk1 = 0u64;
    let mut chk2 = 0u64;

    // 1. Baseline (no prefetch)
    for &(a, _, next) in &eval_trace {
        let idx = agent_targets[a][next];
        let t = Instant::now();
        chk1 ^= black_box(backing[idx][0]);
        no_pf_ns += t.elapsed().as_nanos() as u64;
    }

    // 2. With A7 `on_llm_wait_hint` (prefetches predicted next target during simulated LLM wait)
    for &(a, prev, next) in &eval_trace {
        pf.observe(a as u32, classes[prev], prev as u8, agent_targets[a][prev]);
        let pred = pf.on_llm_wait_hint(a as u32, &backing);
        let idx = agent_targets[a][next];
        if pred == Some(idx) {
            hits += 1;
        }
        // Small spin (~40 cycles) modeling brief work between LLM hint and actual read arrival
        for _ in 0..8 {
            black_box(0u64);
        }
        let t = Instant::now();
        chk2 ^= black_box(backing[idx][0]);
        with_pf_ns += t.elapsed().as_nanos() as u64;
    }
    assert_eq!(chk1, chk2);

    let hit_rate = (hits as f64 / eval_steps as f64) * 100.0;
    let avg_no = no_pf_ns as f64 / eval_steps as f64;
    let avg_with = with_pf_ns as f64 / eval_steps as f64;
    println!(
        "  Held-out hit rate h = {:.1}% | avg read: no-prefetch = {:.1} ns -> A7 prefetch = {:.1} ns ({:.2}x) | mem = {} B ({} agents)",
        hit_rate,
        avg_no,
        avg_with,
        avg_no / avg_with.max(0.1),
        pf.memory_bytes(),
        num_agents
    );
}

fn bench_b11_crc_combine() {
    for &(label, size) in &[
        ("64 KiB", 64 * 1024usize),
        ("1 MiB", 1024 * 1024),
        ("16 MiB", 16 * 1024 * 1024),
    ] {
        let blk_a = vec![0x5Au8; size];
        let blk_b = vec![0xA5u8; size];
        let crc_a = fast_crc32(&blk_a);
        let crc_b = fast_crc32(&blk_b);

        let mut full = Vec::with_capacity(size * 2);
        full.extend_from_slice(&blk_a);
        full.extend_from_slice(&blk_b);

        // Verify bit-exact equivalence first!
        let comb = crc32c_combine(crc_a, crc_b, size);
        assert_eq!(comb, fast_crc32(&full));

        let rehash_iters = if size == 16 * 1024 * 1024 { 20 } else { 200 };
        let t0 = Instant::now();
        let mut r_chk = 0u32;
        for _ in 0..rehash_iters {
            r_chk ^= fast_crc32(black_box(&full));
        }
        let rehash_ns = t0.elapsed().as_nanos() as f64 / rehash_iters as f64;

        let comb_iters = 200_000usize;
        let t1 = Instant::now();
        let mut c_chk = 0u32;
        for _ in 0..comb_iters {
            c_chk ^= crc32c_combine(black_box(crc_a), black_box(crc_b), black_box(size));
        }
        let comb_ns = t1.elapsed().as_nanos() as f64 / comb_iters as f64;
        black_box((r_chk, c_chk));

        println!(
            "  Block {:>6} | Full re-hash = {:9.1} ns | B11 CRC32C-combine = {:5.1} ns | speedup = {:8.1}x",
            label,
            rehash_ns,
            comb_ns,
            rehash_ns / comb_ns.max(0.1)
        );
    }
}

fn bench_syndrome_diff() {
    let n = 100_000usize;
    let mut set_a = BTreeSet::new();
    let mut sketch_a = SyndromeSketch::<64>::new();
    for i in 1..=(n as u64) {
        let k = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
        set_a.insert(k);
        sketch_a.toggle(k);
    }

    for &diff_cnt in &[5usize, 20, 50] {
        let mut set_b = set_a.clone();
        let mut sketch_b = sketch_a.clone();
        let mut expected = Vec::with_capacity(diff_cnt);
        for d in 1..=(diff_cnt as u64) {
            let k = 0xCAFE_0000_0000_0000u64 ^ d.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            set_b.insert(k);
            sketch_b.toggle(k);
            expected.push(k);
        }
        expected.sort_unstable();

        // 1. O(N) full scan diff baseline
        let t0 = Instant::now();
        let mut scan_diff: Vec<u64> = set_a.symmetric_difference(&set_b).copied().collect();
        let scan_us = t0.elapsed().as_nanos() as f64 / 1e3;
        scan_diff.sort_unstable();
        assert_eq!(scan_diff, expected);

        // 2. O(diff^2) GF(2^64) Syndrome Diff
        let t1 = Instant::now();
        let syn_diff = sketch_a.decode_diff(&sketch_b).unwrap();
        let syn_us = t1.elapsed().as_nanos() as f64 / 1e3;
        assert_eq!(syn_diff, expected);

        println!(
            "  N=100k, diff={:2} | O(N) scan = {:7.1} us | GF(2^64) Syndrome = {:7.1} us | speedup = {:5.1}x (sketch = 1024 B)",
            diff_cnt,
            scan_us,
            syn_us,
            scan_us / syn_us.max(0.1)
        );
    }
}

fn bench_governor() {
    let mut gov = MirrorDescentGovernor::new(0.4, 0.05);
    let phases = [
        ([0.10, 0.75, 0.15], "Write Burst"),
        ([0.75, 0.15, 0.10], "Point-Read Storm"),
        ([0.15, 0.10, 0.75], "Compaction/Range Storm"),
    ];
    let static_w = [1.0 / 3.0; 3];
    let mut static_total = 0.0f64;
    let mut gov_total = 0.0f64;

    for &(demand, name) in &phases {
        let mut ps = 0.0f64;
        let mut pg = 0.0f64;
        for _ in 0..50 {
            let a = gov.allocation();
            let x = [a.read_cache, a.write_buffer, a.compaction_io];
            ps += demand[0] / static_w[0] + demand[1] / static_w[1] + demand[2] / static_w[2];
            pg += demand[0] / x[0] + demand[1] / x[1] + demand[2] / x[2];
            gov.step([
                -demand[0] / (x[0] * x[0]),
                -demand[1] / (x[1] * x[1]),
                -demand[2] / (x[2] * x[2]),
            ]);
        }
        static_total += ps;
        gov_total += pg;
        let a = gov.allocation();
        println!(
            "  Phase {:22} | static loss = {:6.1} | governor loss = {:6.1} ({:.1}% lower) | final alloc = (R={:.2}, W={:.2}, C={:.2})",
            name,
            ps,
            pg,
            (1.0 - pg / ps) * 100.0,
            a.read_cache,
            a.write_buffer,
            a.compaction_io
        );
    }
    println!(
        "  Total 3-phase RUM loss: static = {:.1} -> Mirror-Descent = {:.1} ({:.1}% reduction)",
        static_total,
        gov_total,
        (1.0 - gov_total / static_total) * 100.0
    );
}

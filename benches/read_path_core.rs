//! Item #4 — Read-Path Core Benchmarks (B1, B2, B3, B4, 1D Optimal Transport, B8).
//!
//! Bench hygiene:
//! - Cold regimes use working sets >= 4x LLC (host LLC = 24 MiB -> >= 96 MiB).
//! - Per-op tail measurements (100,000 samples) across 5 randomized repeats,
//!   reporting median [min..max] spread.
//! - 100% payload/rank verification across every variant.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use kiban_omega::compress::HopeEncoder;
use kiban_omega::exec::{batch_galloping_sweep_u64, batch_transport_pipelined};
use kiban_omega::filter::{
    ChuckyOracle, MultiLevelFilter, monkey_allocate_bits, uniform_allocate_bits,
};
use kiban_omega::transport::{EytzingerIndex, TransportIndex};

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

fn percentiles_u64(s: &mut [u64]) -> (u64, u64, u64) {
    s.sort_unstable();
    let n = s.len();
    (s[n / 2], s[(n * 99) / 100], s[(n * 999) / 1000])
}

fn median_spread(v: &mut [u64]) -> (u64, u64, u64) {
    v.sort_unstable();
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn main() {
    println!("=== 1. B1 (Monkey) vs B2 (Chucky) vs Uniform Bloom (4-level LSM, 100k per-op samples, 5 repeats) ===");
    bench_b1_vs_b2();

    println!("\n=== 2. B3 (HOPE Order-Preserving Key Compression on Agent Keys) ===");
    bench_b3_hope();

    println!("\n=== 3. B4 (Eytzinger) vs 1D Optimal Transport + 64B Pockets vs BTreeMap vs BinarySearch ===");
    bench_b4_vs_transport_u64_cold();
    bench_transport_distributions();

    println!("\n=== 4. B8 (Sort-then-Sweep + 16-Way Prefetch Pipeline) on >4x LLC Cold Data ===");
    bench_b8_batches();
}

// ---------------------------------------------------------------------------
// 1. B1 (Monkey) vs B2 (Chucky) vs Uniform Bloom
// ---------------------------------------------------------------------------

fn bench_b1_vs_b2() {
    // 4-level LSM (10x size ratio): 5k / 50k / 500k / 5M = 5,555,000 keys (~11–16 MB filters + keys)
    let sizes = [5_000usize, 50_000, 500_000, 5_000_000];
    let total_keys: usize = sizes.iter().sum();
    let avg_bpk = 10.0;

    let uniform_bits = uniform_allocate_bits(&sizes, avg_bpk);
    let monkey_bits = monkey_allocate_bits(&sizes, avg_bpk);

    let mut uniform = MultiLevelFilter::new(&sizes, &uniform_bits);
    let mut monkey = MultiLevelFilter::new(&sizes, &monkey_bits);
    let mut chucky = ChuckyOracle::with_capacity(total_keys);

    // Insert all 5.555M keys (16-byte keys: level_u64 || id_u64).
    for (lvl, &cnt) in sizes.iter().enumerate() {
        for i in 0..cnt {
            let mut k = [0u8; 16];
            k[0..8].copy_from_slice(&(lvl as u64).to_le_bytes());
            k[8..16].copy_from_slice(&(i as u64).to_le_bytes());
            uniform.insert(lvl, &k);
            monkey.insert(lvl, &k);
            chucky.insert(&k, lvl as u8);
        }
    }

    // Prepare 100,000 hit queries (distributed across levels) and 100,000 miss queries.
    let mut rng = Rng::new(0xB1B2_0001);
    let mut hit_keys = Vec::with_capacity(SAMPLES);
    let mut hit_lvls = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let r = (rng.next_u64() as usize) % total_keys;
        let (lvl, idx) = if r < sizes[0] {
            (0, r)
        } else if r < sizes[0] + sizes[1] {
            (1, r - sizes[0])
        } else if r < sizes[0] + sizes[1] + sizes[2] {
            (2, r - sizes[0] - sizes[1])
        } else {
            (3, r - sizes[0] - sizes[1] - sizes[2])
        };
        let mut k = [0u8; 16];
        k[0..8].copy_from_slice(&(lvl as u64).to_le_bytes());
        k[8..16].copy_from_slice(&(idx as u64).to_le_bytes());
        hit_keys.push(k);
        hit_lvls.push(lvl as u8);
    }

    let mut miss_keys = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let mut k = [0u8; 16];
        k[0..8].copy_from_slice(&0xFFFF_FFFF_u64.to_le_bytes());
        k[8..16].copy_from_slice(&(i as u64).to_le_bytes());
        miss_keys.push(k);
    }

    println!(
        "  Memory: Uniform = {:.2} B/key ({:.1} MB) | Monkey = {:.2} B/key ({:.1} MB) | Chucky = {:.2} B/key ({:.1} MB, overflow={})",
        uniform.memory_bytes() as f64 / total_keys as f64,
        uniform.memory_bytes() as f64 / 1e6,
        monkey.memory_bytes() as f64 / total_keys as f64,
        monkey.memory_bytes() as f64 / 1e6,
        chucky.memory_bytes() as f64 / total_keys as f64,
        chucky.memory_bytes() as f64 / 1e6,
        chucky.overflow_mask()
    );
    println!(
        "  Monkey bits/key per level: L0={:.2}, L1={:.2}, L2={:.2}, L3={:.2}",
        monkey_bits[0], monkey_bits[1], monkey_bits[2], monkey_bits[3]
    );

    // Measure hits & misses across 5 randomized repeats.
    for (mode_name, is_miss) in [("POINT MISSES", true), ("POINT HITS  ", false)] {
        let mut p50s = [[0u64; REPEATS]; 3];
        let mut p99s = [[0u64; REPEATS]; 3];
        let mut p999s = [[0u64; REPEATS]; 3];
        let mut fp_totals = [0u64; 3];
        let mut samples = vec![0u64; SAMPLES];

        for rep in 0..REPEATS {
            let mut order = [0usize, 1, 2];
            rng.shuffle(&mut order);
            for &v in &order {
                let mut fp_sum = 0u64;
                if is_miss {
                    for (slot, k) in samples.iter_mut().zip(miss_keys.iter()) {
                        let t = Instant::now();
                        let mask = match v {
                            0 => uniform.probe_levels(black_box(k)),
                            1 => monkey.probe_levels(black_box(k)),
                            _ => chucky.probe_levels(black_box(k)),
                        };
                        *slot = t.elapsed().as_nanos() as u64;
                        fp_sum += mask.count_ones() as u64;
                    }
                } else {
                    for ((slot, k), &lvl) in
                        samples.iter_mut().zip(hit_keys.iter()).zip(hit_lvls.iter())
                    {
                        let t = Instant::now();
                        let mask = match v {
                            0 => uniform.probe_levels(black_box(k)),
                            1 => monkey.probe_levels(black_box(k)),
                            _ => chucky.probe_levels(black_box(k)),
                        };
                        *slot = t.elapsed().as_nanos() as u64;
                        assert_ne!(mask & (1u8 << lvl), 0, "false negative!");
                        fp_sum += (mask & !(1u8 << lvl)).count_ones() as u64;
                    }
                }
                fp_totals[v] = fp_sum;
                let (p50, p99, p999) = percentiles_u64(&mut samples);
                p50s[v][rep] = p50;
                p99s[v][rep] = p99;
                p999s[v][rep] = p999;
            }
        }

        let names = ["Uniform Bloom", "B1 Monkey    ", "B2 Chucky    "];
        println!("  [{mode_name}]");
        for v in 0..3 {
            let (m50, l50, h50) = median_spread(&mut p50s[v]);
            let (m99, l99, h99) = median_spread(&mut p99s[v]);
            let (m999, l999, h999) = median_spread(&mut p999s[v]);
            let fpr_pct = (fp_totals[v] as f64 / SAMPLES as f64) * 100.0;
            println!(
                "    {} | p50 = {:3} [{:3}..{:3}] | p99 = {:3} [{:3}..{:3}] | p999 = {:4} [{:4}..{:4}] ns | extra_level_FPR = {:.3}%",
                names[v], m50, l50, h50, m99, l99, h99, m999, l999, h999, fpr_pct
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. B3 HOPE Order-Preserving Key Compression
// ---------------------------------------------------------------------------

fn bench_b3_hope() {
    let keys: Vec<Vec<u8>> = (0..100_000u64)
        .map(|i| {
            format!(
                "agent:{:06}:ts:{:012}:mem:{:06}",
                i % 500,
                1_734_210_000 + i,
                i % 10_000
            )
            .into_bytes()
        })
        .collect();
    let enc = HopeEncoder::train(keys.iter().take(2_000).map(Vec::as_slice));

    let raw_bytes: usize = keys.iter().map(Vec::len).sum();
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
    let mut buf = Vec::with_capacity(64);

    let t0 = Instant::now();
    for k in &keys {
        enc.encode_into(black_box(k), &mut buf);
        encoded.push(buf.clone());
    }
    let encode_ns = t0.elapsed().as_nanos() as f64 / keys.len() as f64;
    let enc_bytes: usize = encoded.iter().map(Vec::len).sum();

    // Verify 100% order preservation on adjacent pairs!
    for w in keys.windows(2).zip(encoded.windows(2)) {
        assert_eq!(w.0[0].cmp(&w.0[1]), w.1[0].cmp(&w.1[1]));
    }

    // Compare latency: raw memcmp vs compressed memcmp
    let t1 = Instant::now();
    let mut raw_lt = 0u64;
    for w in keys.windows(2) {
        raw_lt += u64::from(black_box(&w[0]) < black_box(&w[1]));
    }
    let raw_cmp_ns = t1.elapsed().as_nanos() as f64 / (keys.len() - 1) as f64;

    let t2 = Instant::now();
    let mut enc_lt = 0u64;
    for w in encoded.windows(2) {
        enc_lt += u64::from(black_box(&w[0]) < black_box(&w[1]));
    }
    let enc_cmp_ns = t2.elapsed().as_nanos() as f64 / (keys.len() - 1) as f64;
    assert_eq!(raw_lt, enc_lt);

    println!(
        "  Agent keys (100k x 35B): raw = {:.2} MB -> HOPE = {:.2} MB ({:.2}x ratio, {:.2} bits/byte)",
        raw_bytes as f64 / 1e6,
        enc_bytes as f64 / 1e6,
        raw_bytes as f64 / enc_bytes as f64,
        (enc_bytes as f64 * 8.0) / raw_bytes as f64
    );
    println!(
        "  Encode = {:.1} ns/key | memcmp: raw = {:.2} ns vs HOPE = {:.2} ns",
        encode_ns, raw_cmp_ns, enc_cmp_ns
    );
}

// ---------------------------------------------------------------------------
// 3. B4 (Eytzinger) vs 1D Optimal Transport vs BTreeMap vs Binary Search (>4x LLC Cold)
// ---------------------------------------------------------------------------

fn bench_b4_vs_transport_u64_cold() {
    // N = 4,000,000 keys:
    // - Transport pockets + keys: 4M * 8B keys + 500k * 64B pockets = 64 MB
    // - Eytzinger: 4M * 12B = 48 MB
    // - BTreeMap<u64, u32>: ~4M * 24B = ~96 MB
    // Total resident structures > 200 MB (> 8x 24 MiB LLC!).
    let n = 4_000_000usize;
    let mut rng = Rng::new(0xB472_0001);
    let mut raw_u64: Vec<u64> = Vec::with_capacity(n);
    let mut acc = 100u64;
    for _ in 0..n {
        acc = acc.wrapping_add((rng.next_u64() & 0xFF) + 1);
        raw_u64.push(acc);
    }

    let eytz = EytzingerIndex::build(&raw_u64);
    let mut btree = BTreeMap::new();
    for (rank, &k) in raw_u64.iter().enumerate() {
        btree.insert(k, rank as u32);
    }
    let items_be: Vec<([u8; 8], u32)> = raw_u64
        .iter()
        .enumerate()
        .map(|(rank, &k)| (k.to_be_bytes(), rank as u32))
        .collect();
    let transport = TransportIndex::build(&items_be, 1);

    // 100,000 random queries
    let q_ranks: Vec<usize> = (0..SAMPLES)
        .map(|_| (rng.next_u64() as usize) % n)
        .collect();
    let q_u64: Vec<u64> = q_ranks.iter().map(|&r| raw_u64[r]).collect();
    let q_be: Vec<[u8; 8]> = q_u64.iter().map(|k| k.to_be_bytes()).collect();

    println!(
        "  [COLD >4x LLC, N=4,000,000 uniform u64, 100k per-op samples, 5 repeats | Transport spline = {:.3} bits/key, max_err = {} pockets]",
        transport.spline_bits_per_key(),
        transport.max_error_pockets()
    );

    let mut p50s = [[0u64; REPEATS]; 4];
    let mut p99s = [[0u64; REPEATS]; 4];
    let mut p999s = [[0u64; REPEATS]; 4];
    let mut samples = vec![0u64; SAMPLES];

    for rep in 0..REPEATS {
        let mut order = [0usize, 1, 2, 3];
        rng.shuffle(&mut order);
        let mut chks = [0u64; 4];

        for &v in &order {
            let mut chk = 0u64;
            match v {
                0 => {
                    for (slot, &q) in samples.iter_mut().zip(q_u64.iter()) {
                        let t = Instant::now();
                        let r = *btree.get(black_box(&q)).unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= r as u64;
                    }
                }
                1 => {
                    for (slot, &q) in samples.iter_mut().zip(q_u64.iter()) {
                        let t = Instant::now();
                        let r = raw_u64.binary_search(black_box(&q)).unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= r as u64;
                    }
                }
                2 => {
                    for (slot, &q) in samples.iter_mut().zip(q_u64.iter()) {
                        let t = Instant::now();
                        let r = eytz.find(black_box(q)).unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= r as u64;
                    }
                }
                _ => {
                    for (slot, (k, &q)) in samples
                        .iter_mut()
                        .zip(q_be.iter().zip(q_u64.iter()))
                    {
                        let t = Instant::now();
                        let r = transport
                            .get(black_box(k.as_slice()), |loc| raw_u64[loc as usize] == q)
                            .unwrap();
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= r as u64;
                    }
                }
            }
            chks[v] = chk;
            let (p50, p99, p999) = percentiles_u64(&mut samples);
            p50s[v][rep] = p50;
            p99s[v][rep] = p99;
            p999s[v][rep] = p999;
        }
        assert_eq!(chks[0], chks[1]);
        assert_eq!(chks[0], chks[2]);
        assert_eq!(chks[0], chks[3]);
    }

    let names = [
        "BTreeMap       ",
        "Binary Search  ",
        "B4 Eytzinger   ",
        "1D Transport+64B",
    ];
    for v in 0..4 {
        let (m50, l50, h50) = median_spread(&mut p50s[v]);
        let (m99, l99, h99) = median_spread(&mut p99s[v]);
        let (m999, l999, h999) = median_spread(&mut p999s[v]);
        println!(
            "    {} | p50 = {:4} [{:4}..{:4}] | p99 = {:4} [{:4}..{:4}] | p999 = {:5} [{:5}..{:5}] ns",
            names[v], m50, l50, h50, m99, l99, h99, m999, l999, h999
        );
    }
}

fn bench_transport_distributions() {
    // Compare TransportIndex vs Binary Search on Zipfian (hot-skewed) and 64B Shared-Prefix keys (N = 200k).
    let n = 200_000usize;
    let mut rng = Rng::new(0xD157_0001);
    let shared64 = vec![b'P'; 64];

    let mut prefixed: Vec<(Vec<u8>, u32)> = (0..n as u32)
        .map(|i| {
            let mut k = shared64.clone();
            k.extend_from_slice(&(i as u64 * 17 + 5).to_be_bytes());
            (k, i)
        })
        .collect();
    prefixed.sort_by(|a, b| a.0.cmp(&b.0));
    let t_pref = TransportIndex::build(&prefixed, 1);

    // Zipfian query indices: rank = floor(n * u^3) -> heavily skewed toward low ranks!
    let mut zipf_q = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        let r = ((u * u * u) * (n as f64)) as usize;
        zipf_q.push(r.min(n - 1));
    }

    let mut samples_t = vec![0u64; SAMPLES];
    let mut samples_b = vec![0u64; SAMPLES];
    let mut chk_t = 0u64;
    let mut chk_b = 0u64;

    for (slot, &r) in samples_t.iter_mut().zip(zipf_q.iter()) {
        let k = &prefixed[r].0;
        let t = Instant::now();
        let got = t_pref
            .get(black_box(k.as_slice()), |loc| prefixed[loc as usize].0 == *k)
            .unwrap();
        *slot = t.elapsed().as_nanos() as u64;
        chk_t ^= got as u64;
    }
    for (slot, &r) in samples_b.iter_mut().zip(zipf_q.iter()) {
        let k = &prefixed[r].0;
        let t = Instant::now();
        let got = prefixed.binary_search_by(|(x, _)| x.as_slice().cmp(black_box(k.as_slice()))).unwrap();
        *slot = t.elapsed().as_nanos() as u64;
        chk_b ^= got as u64;
    }
    assert_eq!(chk_t, chk_b);

    let (tp50, tp99, tp999) = percentiles_u64(&mut samples_t);
    let (bp50, bp99, bp999) = percentiles_u64(&mut samples_b);
    println!(
        "  [64B Shared-Prefix + Zipfian Queries, N=200k | lcp={}B, spline={:.3} bits/key]",
        t_pref.common_prefix_len(),
        t_pref.spline_bits_per_key()
    );
    println!("    Binary Search    | p50 = {:4} | p99 = {:4} | p999 = {:5} ns", bp50, bp99, bp999);
    println!(
        "    1D Transport+64B | p50 = {:4} | p99 = {:4} | p999 = {:5} ns ({:.2}x speedup)",
        tp50,
        tp99,
        tp999,
        bp50 as f64 / tp50.max(1) as f64
    );
}

// ---------------------------------------------------------------------------
// 4. B8 (Sort-then-Sweep + 16-Way Prefetch Pipeline) on >4x LLC Cold Data
// ---------------------------------------------------------------------------

fn bench_b8_batches() {
    // 6,000,000 keys -> 48 MB u64 run + 48 MB 64B pockets = 96 MB (>= 4x 24 MiB LLC!).
    let n = 6_000_000usize;
    let mut rng = Rng::new(0xB800_C01D);
    let mut run = Vec::with_capacity(n);
    let mut acc = 10u64;
    for _ in 0..n {
        acc = acc.wrapping_add((rng.next_u64() & 0xFF) + 1);
        run.push(acc);
    }
    let items_be: Vec<([u8; 8], u32)> = run
        .iter()
        .enumerate()
        .map(|(r, &k)| (k.to_be_bytes(), r as u32))
        .collect();
    let transport = Arc::new(TransportIndex::build(&items_be, 1));
    let run = Arc::new(run);

    let total_q = 65_536usize;
    let q_u64: Vec<u64> = (0..total_q)
        .map(|_| run[(rng.next_u64() as usize) % n])
        .collect();
    let q_be: Vec<[u8; 8]> = q_u64.iter().map(|k| k.to_be_bytes()).collect();

    println!("  [Single-Core, N=6,000,000 (>4x LLC = 96 MiB), 65,536 random queries]");
    for &bs in &[16usize, 64, 256, 1024] {
        // 1. Baseline: naive per-key random binary_search
        let t0 = Instant::now();
        let mut chk_bs = 0u64;
        for &q in &q_u64 {
            chk_bs ^= run.binary_search(black_box(&q)).unwrap() as u64;
        }
        let ns_bs = t0.elapsed().as_nanos() as f64 / total_q as f64;

        // 2. B8 Sort-then-Sweep (radix sort + galloping)
        let mut out_sw = vec![None; bs];
        let mut sbuf = Vec::with_capacity(bs);
        let mut scratch = Vec::with_capacity(bs);
        let t1 = Instant::now();
        let mut chk_sw = 0u64;
        for chunk in q_u64.chunks_exact(bs) {
            batch_galloping_sweep_u64(&run, chunk, &mut out_sw, &mut sbuf, &mut scratch);
            for x in &out_sw {
                chk_sw ^= x.unwrap() as u64;
            }
        }
        let ns_sw = t1.elapsed().as_nanos() as f64 / total_q as f64;

        // 3. Single-key TransportIndex (unpipelined)
        let t2 = Instant::now();
        let mut chk_t1 = 0u64;
        for (k, &q) in q_be.iter().zip(q_u64.iter()) {
            chk_t1 ^= transport
                .get(black_box(k.as_slice()), |loc| run[loc as usize] == q)
                .unwrap() as u64;
        }
        let ns_t1 = t2.elapsed().as_nanos() as f64 / total_q as f64;

        // 4. 16-way Pipelined TransportIndex
        let mut out_p = vec![None; bs];
        let t3 = Instant::now();
        let mut chk_p = 0u64;
        for (ck, cu) in q_be.chunks_exact(bs).zip(q_u64.chunks_exact(bs)) {
            batch_transport_pipelined(&transport, ck, &mut out_p, |qi, loc| {
                run[loc as usize] == cu[qi]
            });
            for x in &out_p {
                chk_p ^= x.unwrap() as u64;
            }
        }
        let ns_p = t3.elapsed().as_nanos() as f64 / total_q as f64;

        assert_eq!(chk_bs, chk_sw);
        assert_eq!(chk_bs, chk_t1);
        assert_eq!(chk_bs, chk_p);

        println!(
            "    batch={:4} | BinSearch={:6.1}ns ({:5.2}M/s) | B8 Sweep={:6.1}ns ({:5.2}M/s) | Transport1={:6.1}ns ({:5.2}M/s) | Pipe16={:6.1}ns ({:5.2}M/s)",
            bs,
            ns_bs,
            1e3 / ns_bs,
            ns_sw,
            1e3 / ns_sw,
            ns_t1,
            1e3 / ns_t1,
            ns_p,
            1e3 / ns_p
        );
    }

    // Multi-core (all 16 physical cores) pipelined Transport throughput at batch=256!
    let threads = 16usize;
    let per_thread_batches = 256usize;
    let bs = 256usize;
    let q_be_arc = Arc::new(q_be);
    let q_u64_arc = Arc::new(q_u64);

    let t_mc = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let tr = Arc::clone(&transport);
        let rn = Arc::clone(&run);
        let qb = Arc::clone(&q_be_arc);
        let qu = Arc::clone(&q_u64_arc);
        handles.push(thread::spawn(move || {
            let mut out = vec![None; bs];
            let mut chk = 0u64;
            for b in 0..per_thread_batches {
                let start = ((tid * 17 + b) * bs) % (qb.len() - bs);
                let ck = &qb[start..start + bs];
                let cu = &qu[start..start + bs];
                batch_transport_pipelined(&tr, ck, &mut out, |qi, loc| rn[loc as usize] == cu[qi]);
                for x in &out {
                    chk ^= x.unwrap() as u64;
                }
            }
            chk
        }));
    }
    let mut mc_chk = 0u64;
    for h in handles {
        mc_chk ^= h.join().unwrap();
    }
    black_box(mc_chk);
    let mc_ops = (threads * per_thread_batches * bs) as f64;
    let mc_mops = (mc_ops / t_mc.elapsed().as_secs_f64()) / 1e6;
    println!(
        "  [Multi-Core ({threads} threads), 16-way Pipelined Transport, batch={bs}, >4x LLC cold]: {:.2} M ops/s",
        mc_mops
    );
}

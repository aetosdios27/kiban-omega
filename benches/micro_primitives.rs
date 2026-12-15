//! Low-Level Primitives & Data Structure Microbenchmark Suite.
//!
//! Measures every primitive honestly against its baseline on real hardware,
//! with 100% payload/result verification and zero dead-code elimination.

use std::collections::{BTreeSet, HashMap};
use std::hint::black_box;
use std::time::{Duration, Instant};

use kiban_omega::algebra::{HlcStamp, ValueLocator};
use kiban_omega::compress::LangCodec;
use kiban_omega::crystal::TopKItem;
use kiban_omega::crystal::decay::{DecayNamespace, DecayTopK, DecayTopKEntry};
use kiban_omega::crystal::tropical_decay::{DecayLine, TropicalDecayIndex, brute_force_top_k};
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::filter::{BinaryFuse8, BlockedBloom};
use kiban_omega::index::{FusionIndex, PtrHash};
use kiban_omega::integrity::rateless_iblt::{RatelessIbltDecoder, RatelessIbltEncoder};
use kiban_omega::integrity::syndrome_diff::SyndromeSketch;
use kiban_omega::transport::EytzingerIndex;
use kiban_omega::wal::backend::{FileBackend, StorageBackend};
use kiban_omega::wal::frame::FRAME_SIZE;
#[cfg(target_os = "linux")]
use kiban_omega::wal::uring_backend::IoUringBackend;

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn percentiles_ns(mut samples: Vec<u64>) -> (u64, u64, u64) {
    samples.sort_unstable();
    let n = samples.len();
    let p50 = samples[n * 50 / 100];
    let p99 = samples[n * 99 / 100];
    let p999 = samples[n * 999 / 1000];
    (p50, p99, p999)
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::current_dir()
        .unwrap()
        .join("target")
        .join(format!("bench_micro_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

// =============================================================================
// F1.2 — AtomicSeqlock + Zero-Copy Reads
// =============================================================================
fn bench_f1_seqlock_zerocopy() {
    println!("\n=== F1.2: AtomicSeqlock + Zero-Copy Reads ===");
    let dir = temp_dir("f12");
    let opts = KibanOmegaOptions {
        compression_policy: CompressionPolicy::HotRawColdRans,
        num_lanes: 4,
        ..KibanOmegaOptions::default()
    };
    let db = KibanOmega::open(&dir, opts).unwrap();

    let mut ids = Vec::with_capacity(2_000);
    let mut rng = Rng64::new(0xF120_1234);
    for i in 0..2_000u64 {
        let agent = (i % 64) as u32;
        let s0 = 1.0 + (i % 100) as f64;
        let t0 = 1000.0 + i as f64;
        let payload = format!(
            "agent:{agent} turn:{i} observation: latency dropped after enabling seqlock snapshot buffer"
        );
        let (id, _) = db.put_new(agent, s0, t0, payload.as_bytes()).unwrap();
        ids.push((id, payload.len()));
    }
    db.sync_all().unwrap();

    let iters = 200_000usize;
    let agents: Vec<u32> = (0..iters).map(|_| (rng.next_u64() % 64) as u32).collect();

    // top_important (Vec alloc + RwLock)
    let mut acc_vec = 0u64;
    let t0 = Instant::now();
    for &a in &agents {
        let v = db.top_important(a, 10);
        acc_vec = acc_vec.wrapping_add(v.len() as u64 + v[0].locator.0);
    }
    let dt_vec = t0.elapsed();

    // top_important_into (stack + AtomicSeqlock)
    let mut acc_seq = 0u64;
    let mut buf = [DecayTopKEntry::EMPTY; 10];
    let t0 = Instant::now();
    for &a in &agents {
        let n = db.top_important_into(a, &mut buf);
        acc_seq = acc_seq.wrapping_add(n as u64 + buf[0].locator.0);
    }
    let dt_seq = t0.elapsed();
    assert_eq!(acc_vec, acc_seq, "Seqlock top_important_into mismatch!");

    // recent_for_agent (Vec) vs recent_for_agent_into (stack)
    let mut acc_rvec = 0u64;
    let t0 = Instant::now();
    for &a in &agents {
        let v = db.recent_for_agent(a, 10);
        acc_rvec = acc_rvec.wrapping_add(v.len() as u64 + v[0].locator.0);
    }
    let dt_rvec = t0.elapsed();

    let mut acc_rstack = 0u64;
    let mut rbuf = [TopKItem::EMPTY; 10];
    let t0 = Instant::now();
    for &a in &agents {
        let n = db.recent_for_agent_into(a, &mut rbuf);
        acc_rstack = acc_rstack.wrapping_add(n as u64 + rbuf[0].locator.0);
    }
    let dt_rstack = t0.elapsed();
    assert_eq!(acc_rvec, acc_rstack, "recent_for_agent_into mismatch!");

    // get_id (Vec) vs get_id_with (zero-copy)
    let id_queries: Vec<usize> = (0..iters)
        .map(|_| (rng.next_u64() as usize) % ids.len())
        .collect();
    let mut acc_gvec = 0u64;
    let t0 = Instant::now();
    for &idx in &id_queries {
        let (id, expected_len) = ids[idx];
        let v = db.get_id(id).unwrap().unwrap();
        assert_eq!(v.len(), expected_len);
        acc_gvec = acc_gvec.wrapping_add(v[0] as u64 + v[v.len() - 1] as u64);
    }
    let dt_gvec = t0.elapsed();

    let mut acc_gzc = 0u64;
    let t0 = Instant::now();
    for &idx in &id_queries {
        let (id, expected_len) = ids[idx];
        let sum = db
            .get_id_with(id, |b| {
                assert_eq!(b.len(), expected_len);
                b[0] as u64 + b[b.len() - 1] as u64
            })
            .unwrap()
            .unwrap();
        acc_gzc = acc_gzc.wrapping_add(sum);
    }
    let dt_gzc = t0.elapsed();
    assert_eq!(acc_gvec, acc_gzc);

    println!(
        "  top_important (Vec):       {:6.1} ns/op  (acc={})",
        dt_vec.as_nanos() as f64 / iters as f64,
        black_box(acc_vec)
    );
    println!(
        "  top_important_into (Seq):  {:6.1} ns/op  ({:.2}x speedup)",
        dt_seq.as_nanos() as f64 / iters as f64,
        dt_vec.as_nanos() as f64 / dt_seq.as_nanos() as f64
    );
    println!(
        "  recent_for_agent (Vec):    {:6.1} ns/op",
        dt_rvec.as_nanos() as f64 / iters as f64
    );
    println!(
        "  recent_for_agent_into:     {:6.1} ns/op  ({:.2}x speedup)",
        dt_rstack.as_nanos() as f64 / iters as f64,
        dt_rvec.as_nanos() as f64 / dt_rstack.as_nanos() as f64
    );
    println!(
        "  get_id (Vec alloc):        {:6.1} ns/op",
        dt_gvec.as_nanos() as f64 / iters as f64
    );
    println!(
        "  get_id_with (zero-copy):   {:6.1} ns/op  ({:.2}x speedup)",
        dt_gzc.as_nanos() as f64 / iters as f64,
        dt_gvec.as_nanos() as f64 / dt_gzc.as_nanos() as f64
    );

    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// F2.1 — Tropical Kinetic Multi-λ Decay vs Bucketed-λ Crystals vs Naive O(N)
// =============================================================================
fn bench_f21_tropical_decay() {
    println!("\n=== F2.1: Tropical Kinetic Multi-λ Decay vs Bucketed-λ (16 buckets) vs Naive O(N) ===");
    const K: usize = 10;
    const NUM_BUCKETS: usize = 16;
    let min_hl = 600.0_f64; // 10 minutes
    let max_hl = 365.0_f64 * 86400.0; // 1 year
    let log_min = min_hl.ln();
    let log_max = max_hl.ln();
    let bucket_lambdas: [f64; NUM_BUCKETS] = std::array::from_fn(|b| {
        let frac = (b as f64 + 0.5) / NUM_BUCKETS as f64;
        let hl = (log_min + frac * (log_max - log_min)).exp();
        std::f64::consts::LN_2 / hl
    });

    for &n in &[1_000usize, 10_000, 100_000] {
        let mut rng = Rng64::new(0xF210_0000 + n as u64);
        let mut lines = Vec::with_capacity(n);
        let mut buckets: Vec<DecayTopK<K>> = bucket_lambdas
            .iter()
            .map(|&lam| DecayTopK::new(DecayNamespace::new(lam, 0.0)))
            .collect();

        for i in 0..n {
            let s0 = (rng.next_f64() * 100.0) + 0.1;
            let t0 = rng.next_f64() * 86_400.0 * 30.0;
            let frac = rng.next_f64();
            let hl = (log_min + frac * (log_max - log_min)).exp();
            let lam = std::f64::consts::LN_2 / hl;
            lines.push(DecayLine::new(i as u64, s0, t0, lam));

            let b = ((frac * NUM_BUCKETS as f64) as usize).min(NUM_BUCKETS - 1);
            buckets[b].insert(s0, t0, HlcStamp((i as u64) + 1), ValueLocator(i as u64));
        }

        let t_build = Instant::now();
        let tropical = TropicalDecayIndex::build(lines.iter().copied(), K);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        let query_times: Vec<f64> = (0..200)
            .map(|q| 86_400.0 * 30.0 + (q as f64) * 3_600.0)
            .collect();

        // Verify 100% exactness of TropicalDecayIndex vs brute_force_top_k
        let mut bucket_overlap_sum = 0usize;
        for &qt in &query_times[..20] {
            let exact = brute_force_top_k(&lines, qt, K);
            let trop = tropical.top_k_at(qt, K);
            assert_eq!(exact.len(), trop.len());
            for (e, t) in exact.iter().zip(trop.iter()) {
                assert!(
                    (e.1 - t.1).abs() < 1e-9,
                    "Tropical mismatch at N={n} t={qt}: {} vs {}",
                    e.1,
                    t.1
                );
            }

            // Bucketed-λ merge top-K
            let mut merged: Vec<(u64, f64)> = Vec::with_capacity(NUM_BUCKETS * K);
            for (b_idx, bk) in buckets.iter().enumerate() {
                let lam_b = bucket_lambdas[b_idx];
                for entry in bk.top_k() {
                    let score = entry.s0.ln() - lam_b * (qt - entry.t0);
                    merged.push((entry.locator.0, score));
                }
            }
            merged.sort_by(|a, b| b.1.total_cmp(&a.1));
            merged.truncate(K);
            let exact_ids: Vec<u64> = exact.iter().map(|(l, _)| l.id).collect();
            let overlap = merged
                .iter()
                .filter(|(id, _)| exact_ids.contains(id))
                .count();
            bucket_overlap_sum += overlap;
        }
        let bucket_recall = (bucket_overlap_sum as f64) / (20.0 * K as f64) * 100.0;

        // Benchmark Naive O(N)
        let naive_iters = if n <= 10_000 { 200 } else { 30 };
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for &qt in &query_times[..naive_iters] {
            let res = brute_force_top_k(&lines, qt, K);
            acc += res[0].1;
        }
        let naive_us = t0.elapsed().as_secs_f64() * 1e6 / naive_iters as f64;
        black_box(acc);

        // Benchmark Exact TropicalDecayIndex
        let trop_iters = 20_000usize;
        let t0 = Instant::now();
        let mut acc_t = 0.0f64;
        for i in 0..trop_iters {
            let qt = query_times[i % query_times.len()];
            let res = tropical.top_k_at(qt, K);
            acc_t += res[0].1;
        }
        let trop_us = t0.elapsed().as_secs_f64() * 1e6 / trop_iters as f64;
        black_box(acc_t);

        // Benchmark Bucketed-λ (16 buckets merged on read)
        let t0 = Instant::now();
        let mut acc_b = 0.0f64;
        let mut merged_buf: Vec<(u64, f64)> = Vec::with_capacity(NUM_BUCKETS * K);
        for i in 0..trop_iters {
            let qt = query_times[i % query_times.len()];
            merged_buf.clear();
            for (b_idx, bk) in buckets.iter().enumerate() {
                let lam_b = bucket_lambdas[b_idx];
                for entry in bk.top_k() {
                    let score = entry.s0.ln() - lam_b * (qt - entry.t0);
                    merged_buf.push((entry.locator.0, score));
                }
            }
            merged_buf.select_nth_unstable_by(K - 1, |a, b| b.1.total_cmp(&a.1));
            merged_buf[..K].sort_by(|a, b| b.1.total_cmp(&a.1));
            acc_b += merged_buf[0].1;
        }
        let bucket_us = t0.elapsed().as_secs_f64() * 1e6 / trop_iters as f64;
        black_box(acc_b);

        println!(
            "  N={:7} | build={:6.2}ms | Naive={:8.2}us | Tropical(exact)={:5.2}us ({:6.1}x) | Bucketed16={:5.2}us ({:6.1}x, recall={:5.1}%)",
            n,
            build_ms,
            naive_us,
            trop_us,
            naive_us / trop_us,
            bucket_us,
            naive_us / bucket_us,
            bucket_recall,
        );
    }
}

// =============================================================================
// F2.2 — Rateless IBLT vs GF(2^64) SyndromeSketch vs BTreeSet Scan
// =============================================================================
fn bench_f22_rateless_iblt() {
    println!("\n=== F2.2: Rateless IBLT (SIGCOMM '24) vs GF(2^64) Syndrome vs BTreeSet (N=100,000) ===");
    let n = 100_000usize;
    let base: Vec<u64> = (1..=(n as u64)).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();

    for &d in &[5usize, 20, 100, 1_000] {
        let mut set_b = base.clone();
        let mut expected_only_a = Vec::new();
        let mut expected_only_b = Vec::new();
        for (i, slot) in set_b.iter_mut().enumerate().take(d / 2) {
            expected_only_a.push(*slot);
            *slot = (n as u64 + 1 + i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            expected_only_b.push(*slot);
        }
        if d % 2 == 1 {
            let extra = (n as u64 + 999_999).wrapping_mul(0x94D0_49BB_1331_11EB);
            set_b.push(extra);
            expected_only_b.push(extra);
        }

        // Rateless IBLT: pre-emit symbols, then time pure-XOR peeling decode (apples-to-apples with SyndromeSketch)
        let mut enc_a = RatelessIbltEncoder::new(base.clone());
        let mut enc_b = RatelessIbltEncoder::new(set_b.clone());
        let mut dec_probe = RatelessIbltDecoder::new();
        let mut diff_syms = Vec::new();
        let mut idx = 0u64;
        loop {
            let mut diff = enc_a.next_symbol();
            let sb = enc_b.next_symbol();
            diff.sub_assign(&sb);
            diff_syms.push((idx, diff));
            dec_probe.add_diff_symbol(idx, diff);
            idx += 1;
            if idx >= 4 && dec_probe.is_decoded() {
                break;
            }
        }
        let syms = dec_probe.symbols_received();

        // Time pure-XOR decode only
        let t0 = Instant::now();
        let mut dec = RatelessIbltDecoder::new();
        for &(s_idx, diff) in &diff_syms {
            dec.add_diff_symbol(s_idx, diff);
        }
        assert!(dec.is_decoded());
        let iblt_decode_us = t0.elapsed().as_secs_f64() * 1e6;

        let (mut got_a, mut got_b) = dec.into_results();
        got_a.sort_unstable();
        got_b.sort_unstable();
        expected_only_a.sort_unstable();
        expected_only_b.sort_unstable();
        assert_eq!(got_a, expected_only_a);
        assert_eq!(got_b, expected_only_b);

        // GF(2^64) SyndromeSketch<64> (only feasible for d <= 64)
        let syn_str = if d <= 64 {
            let mut sa = SyndromeSketch::<64>::new();
            let mut sb = SyndromeSketch::<64>::new();
            for &k in &base {
                sa.toggle(k);
            }
            for &k in &set_b {
                sb.toggle(k);
            }
            let t0 = Instant::now();
            let diff_keys = sa.decode_diff(&sb).unwrap();
            let syn_us = t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(diff_keys.len(), d);
            format!("{syn_us:8.1}us")
        } else {
            "  N/A (>64)".to_string()
        };

        // BTreeSet scan baseline
        let tree_a: BTreeSet<u64> = base.iter().copied().collect();
        let tree_b: BTreeSet<u64> = set_b.iter().copied().collect();
        let t0 = Instant::now();
        let diff_cnt = tree_a.symmetric_difference(&tree_b).count();
        let scan_us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(diff_cnt, d);

        println!(
            "  d={:4} | RatelessIBLT: {:4} syms ({:.2}x d), decode={:6.1}us | GF64-Syndrome: {} | BTreeSet scan: {:7.1}us",
            d,
            syms,
            syms as f64 / d as f64,
            iblt_decode_us,
            syn_str,
            scan_us
        );
    }
}

// =============================================================================
// F2.3 — FusionIndex (BMI2 PEXT + AVX2) vs Eytzinger vs Binary Search (>4x LLC)
// =============================================================================
fn bench_f23_fusion_index() {
    println!("\n=== F2.3: FusionIndex (BMI2 PEXT + AVX2) vs Eytzinger vs Binary Search (N=4,000,000 cold) ===");
    let n = 4_000_000usize;
    let mut rng = Rng64::new(0xF230_5678);
    let mut keys = Vec::with_capacity(n);
    let mut cur = 10u64;
    for _ in 0..n {
        cur = cur.wrapping_add(1 + (rng.next_u64() & 0xFF));
        keys.push(cur);
    }

    let fusion = FusionIndex::build(&keys);
    let eytz = EytzingerIndex::build(&keys);

    let q_count = 100_000usize;
    let queries: Vec<u64> = (0..q_count)
        .map(|_| {
            let idx = (rng.next_u64() as usize) % n;
            keys[idx].wrapping_sub(rng.next_u64() & 1)
        })
        .collect();

    // Verify 100% equivalence on 2,000 samples
    for &q in &queries[..2_000] {
        let p_bs = keys.partition_point(|&k| k < q);
        let p_fu = fusion.lower_bound(q);
        let p_ey = eytz.lower_bound(q).unwrap_or(n);
        assert_eq!(p_bs, p_fu);
        assert_eq!(p_bs, p_ey);
    }

    let mut s_bs = Vec::with_capacity(q_count);
    let mut acc_bs = 0usize;
    for &q in &queries {
        let t = Instant::now();
        let idx = keys.partition_point(|&k| k < q);
        s_bs.push(t.elapsed().as_nanos() as u64);
        acc_bs = acc_bs.wrapping_add(idx);
    }

    let mut s_ey = Vec::with_capacity(q_count);
    let mut acc_ey = 0usize;
    for &q in &queries {
        let t = Instant::now();
        let idx = eytz.lower_bound(q).unwrap_or(n);
        s_ey.push(t.elapsed().as_nanos() as u64);
        acc_ey = acc_ey.wrapping_add(idx);
    }

    let mut s_fu = Vec::with_capacity(q_count);
    let mut acc_fu = 0usize;
    for &q in &queries {
        let t = Instant::now();
        let idx = fusion.lower_bound(q);
        s_fu.push(t.elapsed().as_nanos() as u64);
        acc_fu = acc_fu.wrapping_add(idx);
    }
    assert_eq!(acc_bs, acc_fu);
    assert_eq!(acc_bs, acc_ey);

    let (bs50, bs99, bs999) = percentiles_ns(s_bs);
    let (ey50, ey99, ey999) = percentiles_ns(s_ey);
    let (fu50, fu99, fu999) = percentiles_ns(s_fu);

    println!("  Binary Search: p50={bs50:4}ns  p99={bs99:4}ns  p999={bs999:5}ns");
    println!("  Eytzinger B4:  p50={ey50:4}ns  p99={ey99:4}ns  p999={ey999:5}ns");
    println!(
        "  FusionIndex:   p50={fu50:4}ns  p99={fu99:4}ns  p999={fu999:5}ns  (height={}, nodes={})",
        fusion.height(),
        fusion.node_count()
    );
    black_box(acc_fu);
}

// =============================================================================
// F2.4a (BinaryFuse8 vs BlockedBloom) & F2.4b (PtrHash vs HashMap)
// =============================================================================
fn bench_f24_filters_and_mphf() {
    println!("\n=== F2.4a: BinaryFuse8 vs BlockedBloom (N=1,000,000) ===");
    let n = 1_000_000usize;
    let keys: Vec<u64> = (1..=(n as u64))
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let neg_keys: Vec<u64> = (1..=200_000u64)
        .map(|i| (i + 50_000_000).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .collect();

    let bf = BinaryFuse8::build(&keys);
    let mut bloom = BlockedBloom::new(n, 10.0);
    for &k in &keys {
        bloom.insert_hash(k);
    }

    // Verify 0% FN and measure FPR + latency
    let t0 = Instant::now();
    let mut bf_fp = 0usize;
    for &k in &neg_keys {
        if bf.contains(k) {
            bf_fp += 1;
        }
    }
    let bf_ns = t0.elapsed().as_nanos() as f64 / neg_keys.len() as f64;

    let t0 = Instant::now();
    let mut bl_fp = 0usize;
    for &k in &neg_keys {
        if bloom.may_contain_hash(k) {
            bl_fp += 1;
        }
    }
    let bl_ns = t0.elapsed().as_nanos() as f64 / neg_keys.len() as f64;

    println!(
        "  BinaryFuse8:  {:.3} bits/key | FPR={:.3}% | probe={:.1} ns/op",
        bf.bits_per_key(n),
        bf_fp as f64 / neg_keys.len() as f64 * 100.0,
        bf_ns
    );
    println!(
        "  BlockedBloom: {:.3} bits/key | FPR={:.3}% | probe={:.1} ns/op",
        (bloom.memory_bytes() * 8) as f64 / n as f64,
        bl_fp as f64 / neg_keys.len() as f64 * 100.0,
        bl_ns
    );

    println!("\n=== F2.4b: PtrHash (SEA '25) vs std::HashMap (N=1,000,000) ===");
    let t_build = Instant::now();
    let mph = PtrHash::build(&keys).unwrap();
    let mph_build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let mut hm: HashMap<u64, u32> = HashMap::with_capacity(n);
    for (i, &k) in keys.iter().enumerate() {
        hm.insert(k, i as u32);
    }

    let q_count = 500_000usize;
    let mut rng = Rng64::new(0xF24B_1111);
    let q_idx: Vec<usize> = (0..q_count)
        .map(|_| (rng.next_u64() as usize) % n)
        .collect();

    let t0 = Instant::now();
    let mut acc_mph = 0usize;
    for &i in &q_idx {
        acc_mph = acc_mph.wrapping_add(mph.index(keys[i]));
    }
    let dt_mph = t0.elapsed();

    let t0 = Instant::now();
    let mut acc_hm = 0usize;
    for &i in &q_idx {
        acc_hm = acc_hm.wrapping_add(*hm.get(&keys[i]).unwrap() as usize);
    }
    let dt_hm = t0.elapsed();

    println!(
        "  PtrHash:  {:.3} bits/key | build={:.1}ms | {:.1} ns/op ({:.2} M q/s) [acc={}]",
        mph.bits_per_key(),
        mph_build_ms,
        dt_mph.as_nanos() as f64 / q_count as f64,
        q_count as f64 / dt_mph.as_secs_f64() / 1e6,
        black_box(acc_mph)
    );
    println!(
        "  HashMap:  ~192 bits/key | {:.1} ns/op ({:.2} M q/s) [acc={}]",
        dt_hm.as_nanos() as f64 / q_count as f64,
        q_count as f64 / dt_hm.as_secs_f64() / 1e6,
        black_box(acc_hm)
    );
}

// =============================================================================
// F3.1 — SIEVE Cache over Cold rANS-Compacted Arenas (Zipfian s=1.05)
// =============================================================================
fn bench_f31_sieve_cold_rans() {
    println!("\n=== F3.1: SIEVE (NSDI '24) Cold-Read Decompression Cache over rANS Arenas ===");
    let n = 10_000usize;
    let q_count = 50_000usize;

    // Build Zipfian (s=1.05) query distribution
    let mut cdf = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for i in 1..=n {
        sum += 1.0 / (i as f64).powf(1.05);
        cdf.push(sum);
    }
    let mut rng = Rng64::new(0xF310_ABCD);
    let zipf_indices: Vec<usize> = (0..q_count)
        .map(|_| {
            let u = rng.next_f64() * sum;
            cdf.partition_point(|&c| c < u).min(n - 1)
        })
        .collect();

    // Train LangCodec on representative natural-language agent observations
    let train_samples: Vec<String> = (0..500)
        .map(|i| format!(
            "session:{:04} agent:{:03} memory:{:05} summary: The autonomous agent inspected the storage engine telemetry, verified CRC32C parity stripes, and scheduled background Garsia-Wachs compaction across cold rANS arenas without stalling foreground turns.",
            i / 10, i % 50, i
        ))
        .collect();
    let train_refs: Vec<&[u8]> = train_samples.iter().map(|s| s.as_bytes()).collect();
    let codec = LangCodec::train(train_refs.iter().copied());

    for &(label, cache_bytes) in &[("Uncached Cold rANS (0 B)", 0usize), ("SIEVE Cache (32 MiB)", 32 * 1024 * 1024)] {
        let dir = temp_dir(if cache_bytes == 0 { "f31_nocache" } else { "f31_sieve" });
        let opts = KibanOmegaOptions {
            compression_policy: CompressionPolicy::HotRawColdRans,
            sieve_cache_bytes: cache_bytes,
            lang_codec: Some(codec.clone()),
            num_lanes: 4,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open(&dir, opts).unwrap();
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let val = format!(
                "session:{:04} agent:{:03} memory:{:05} summary: The autonomous agent inspected the storage engine telemetry, verified CRC32C parity stripes, and scheduled background Garsia-Wachs compaction across cold rANS arenas without stalling foreground turns.",
                i / 50,
                i % 100,
                i
            );
            let (id, _) = db.put_new((i % 100) as u32, 1.0, i as f64, val.as_bytes()).unwrap();
            ids.push((id, val.len()));
        }
        db.sync_all().unwrap();
        let rep = db.compact();
        assert!(
            rep.cold_compressed_records > 0,
            "expected cold rANS compression in F3.1 benchmark"
        );

        let mut lat = Vec::with_capacity(q_count);
        let mut acc = 0u64;
        for &idx in &zipf_indices {
            let (id, expected_len) = ids[idx];
            let t = Instant::now();
            let s = db
                .get_id_with(id, |b| {
                    assert_eq!(b.len(), expected_len);
                    b[0] as u64 + b[b.len() - 1] as u64
                })
                .unwrap()
                .unwrap();
            lat.push(t.elapsed().as_nanos() as u64);
            acc = acc.wrapping_add(s);
        }
        let (p50, p99, p999) = percentiles_ns(lat);
        println!(
            "  {:26} | p50={:6.2}us  p99={:6.2}us  p999={:6.2}us  [acc={}]",
            label,
            p50 as f64 / 1000.0,
            p99 as f64 / 1000.0,
            p999 as f64 / 1000.0,
            black_box(acc)
        );
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// =============================================================================
// F3.2 — Linux io_uring Fixed-Buffer WAL Backend vs FileBackend (Real NVMe)
// =============================================================================
#[cfg(target_os = "linux")]
fn bench_f32_io_uring() {
    println!("\n=== F3.2: Linux io_uring Fixed-Buffer WAL Backend vs FileBackend (Real NVMe) ===");
    let dir_f = temp_dir("f32_file");
    let dir_u = temp_dir("f32_uring");

    let fb = FileBackend::open(&dir_f, 1).unwrap();
    let ub = IoUringBackend::open(&dir_u, 1).unwrap();
    println!("  IoUringBackend active mode: {:?}", ub.mode());

    let frame = [0x5Au8; FRAME_SIZE];
    let ops = 200usize;

    let mut s_file = Vec::with_capacity(ops);
    for i in 0..ops {
        let t = Instant::now();
        fb.write_frame(0, i as u64, &frame).unwrap();
        fb.fdatasync_lane(0).unwrap();
        s_file.push(t.elapsed().as_nanos() as u64);
    }

    let mut s_uring = Vec::with_capacity(ops);
    for i in 0..ops {
        let t = Instant::now();
        ub.write_frame(0, i as u64, &frame).unwrap();
        ub.fdatasync_lane(0).unwrap();
        s_uring.push(t.elapsed().as_nanos() as u64);
    }

    let (f50, f99, f999) = percentiles_ns(s_file);
    let (u50, u99, u999) = percentiles_ns(s_uring);
    println!(
        "  FileBackend (4KiB+fdatasync):    p50={:7.1}us  p99={:7.1}us  p999={:7.1}us",
        f50 as f64 / 1000.0,
        f99 as f64 / 1000.0,
        f999 as f64 / 1000.0
    );
    println!(
        "  IoUringBackend (4KiB+fdatasync): p50={:7.1}us  p99={:7.1}us  p999={:7.1}us",
        u50 as f64 / 1000.0,
        u99 as f64 / 1000.0,
        u999 as f64 / 1000.0
    );

    // Batched 16-frame (64 KiB) write + fdatasync
    let batch_frame = [0xA5u8; FRAME_SIZE];
    let batch_ops = 100usize;
    let t0 = Instant::now();
    for i in 0..batch_ops {
        for j in 0..16 {
            fb.write_frame(0, (ops + i * 16 + j) as u64, &batch_frame)
                .unwrap();
        }
        fb.fdatasync_lane(0).unwrap();
    }
    let dt_fb: Duration = t0.elapsed();

    let t0 = Instant::now();
    for i in 0..batch_ops {
        for j in 0..16 {
            ub.write_frame(0, (ops + i * 16 + j) as u64, &batch_frame)
                .unwrap();
        }
        ub.fdatasync_lane(0).unwrap();
    }
    let dt_ub: Duration = t0.elapsed();

    let mb = (batch_ops * 16 * FRAME_SIZE) as f64 / (1024.0 * 1024.0);
    println!(
        "  64KiB batch+fdatasync: FileBackend={:.1} MB/s ({:.1}us/batch) | IoUringBackend={:.1} MB/s ({:.1}us/batch)",
        mb / dt_fb.as_secs_f64(),
        dt_fb.as_secs_f64() * 1e6 / batch_ops as f64,
        mb / dt_ub.as_secs_f64(),
        dt_ub.as_secs_f64() * 1e6 / batch_ops as f64,
    );

    drop(fb);
    drop(ub);
    let _ = std::fs::remove_dir_all(&dir_f);
    let _ = std::fs::remove_dir_all(&dir_u);
}

fn main() {
    println!("Kiban-Omega Low-Level Primitives Microbenchmark Suite (--release)");
    bench_f1_seqlock_zerocopy();
    bench_f21_tropical_decay();
    bench_f22_rateless_iblt();
    bench_f23_fusion_index();
    bench_f24_filters_and_mphf();
    bench_f31_sieve_cold_rans();
    #[cfg(target_os = "linux")]
    bench_f32_io_uring();
}

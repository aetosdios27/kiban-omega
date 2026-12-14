//! Honest benchmarks for Part A:
//! - A3: Time-Invariant Decay Ranking (`DecayTopK<10>`) vs Naive Rescore + Min-Heap (`N = 1k, 10k, 100k`)
//! - A2: Query Crystals (`CrystalRegistry`) vs Scratch Recompute (`N = 10k`), plus write maintenance & memory

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::algebra::{CoreHlc, HlcStamp, ValueLocator};
use kiban_omega::crystal::{
    BaseEntry, CrystalRegistry, CrystalWrite, DecayNamespace, DecayTopK, naive_decay_topk,
};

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

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-9)
    }
}

fn percentiles(samples_ns: &mut [u64]) -> (u64, u64, u64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let p50 = samples_ns[n / 2];
    let p99 = samples_ns[(n * 99) / 100];
    let p999 = samples_ns[(n * 999) / 1000];
    (p50, p99, p999)
}

fn main() {
    println!("=== A3: Time-Invariant Decay Ranking vs Naive Rescore+Heap ===");
    for &n in &[1_000usize, 10_000, 100_000] {
        bench_a3_decay(n);
    }

    println!("\n=== A2: Query Crystals (Registry) vs Scratch Recompute (N = 10,000) ===");
    bench_a2_crystals(10_000);
}

fn bench_a3_decay(n: usize) {
    let mut rng = Rng::new(0xA300_0000 ^ (n as u64));
    let ns = DecayNamespace::from_half_life(86_400.0 * 7.0, 0.0);
    let mut crystal = DecayTopK::<10>::new(ns);
    let mut hlc = CoreHlc::new(0);

    let mut raw: Vec<(f64, f64, HlcStamp, ValueLocator)> = Vec::with_capacity(n);
    let mut write_samples = Vec::with_capacity(n.min(10_000));

    for i in 0..n {
        let s0 = 0.01 + rng.next_f64_unit() * 100.0;
        let t0 = rng.next_f64_unit() * (86_400.0 * 30.0);
        let stamp = hlc.next((i as u64) + 1);
        let loc = ValueLocator::new(0, (i as u64) * 64);
        raw.push((s0, t0, stamp, loc));

        if i < 10_000 {
            let t = Instant::now();
            black_box(crystal.insert(black_box(s0), black_box(t0), stamp, loc));
            write_samples.push(t.elapsed().as_nanos() as u64);
        } else {
            crystal.insert(s0, t0, stamp, loc);
        }
    }

    let now = 86_400.0 * 45.0;

    // 100% payload verification before timing
    let expected = naive_decay_topk(&raw, ns.lambda(), now, 10);
    let got = crystal.top_k();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected.iter()) {
        assert_eq!(g.locator, e.2, "A3 verification mismatch at N={n}");
    }

    // Measure baseline (naive rescore + heap)
    let base_iters = match n {
        1_000 => 1_000,
        10_000 => 200,
        _ => 40,
    };
    let mut base_samples = Vec::with_capacity(base_iters);
    for _ in 0..base_iters {
        let t = Instant::now();
        let res = naive_decay_topk(black_box(&raw), ns.lambda(), black_box(now), 10);
        base_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(res[0].2, expected[0].2);
    }
    let (bp50, bp99, bp999) = percentiles(&mut base_samples);

    // Measure DecayTopK<10> crystal read (batched 1000x to beat clock quantization, plus single-op)
    let read_batches = 2_000usize;
    let batch_size = 1_000usize;
    let mut crystal_samples = Vec::with_capacity(read_batches);
    for _ in 0..read_batches {
        let t = Instant::now();
        let mut checksum = 0u64;
        for _ in 0..batch_size {
            let slice = black_box(&crystal).top_k();
            checksum ^= slice[0].locator.0 ^ slice[9].locator.0;
        }
        let dt_ns = t.elapsed().as_nanos() as f64 / batch_size as f64;
        black_box(checksum);
        crystal_samples.push(dt_ns.round() as u64);
    }
    let (cp50, cp99, cp999) = percentiles(&mut crystal_samples);

    // Per-write insert p50/p99/p999
    let (wp50, wp99, wp999) = percentiles(&mut write_samples);
    let mem_bytes = std::mem::size_of_val(&crystal);

    println!(
        "N={:6} | baseline p50/p99/p999 = {:7} / {:7} / {:7} ns | crystal p50/p99/p999 = {:3} / {:3} / {:3} ns | speedup(p50) = {:8.1}x | write p50/p99/p999 = {}/{}/{} ns | mem = {} B",
        n,
        bp50,
        bp99,
        bp999,
        cp50,
        cp99,
        cp999,
        bp50 as f64 / (cp50.max(1) as f64),
        wp50,
        wp99,
        wp999,
        mem_bytes
    );
}

fn bench_a2_crystals(n: usize) {
    let mut rng = Rng::new(0xA200_0000);
    let mut hlc = CoreHlc::new(0);
    let ns = DecayNamespace::from_half_life(86_400.0, 0.0);
    let prefix = b"agent:omega:";
    let fields = [
        b"goal".as_slice(),
        b"plan".as_slice(),
        b"status".as_slice(),
        b"memory".as_slice(),
    ];

    let mut reg = CrystalRegistry::new();
    let mut base: Vec<BaseEntry> = Vec::with_capacity(n);
    let mut write_samples = Vec::with_capacity(n);

    for i in 0..n {
        let key = format!("agent:omega:m{:06}", i).into_bytes();
        let stamp = hlc.next((i as u64) + 1);
        let loc = ValueLocator::new(0, (i as u64) * 64);
        let s0 = 0.1 + rng.next_f64_unit() * 50.0;
        let rank_metric = Some(ns.rank_key(s0, i as f64).0);
        let field = Some(fields[i % fields.len()]);

        let w = CrystalWrite {
            key: &key,
            prefix,
            value: b"agent thought payload",
            stamp,
            locator: loc,
            is_delete: false,
            rank_metric,
            field,
        };

        let t = Instant::now();
        reg.apply_write(black_box(&w), false, i + 1, Vec::new);
        write_samples.push(t.elapsed().as_nanos() as u64);

        base.push(BaseEntry {
            key,
            stamp,
            locator: loc,
            is_delete: false,
            rank_metric,
            field: field.map(|f| f.to_vec()),
        });
    }

    // Verify 100% equivalence with scratch rebuild
    let scratch = CrystalRegistry::rebuild_from_base(prefix, &base, None);
    let live = reg.get(prefix).unwrap();
    assert_eq!(live.top_recent.top_k(), scratch.top_recent.top_k());
    assert_eq!(live.top_ranked.top_k(), scratch.top_ranked.top_k());
    assert_eq!(live.max_by.top_k(), scratch.max_by.top_k());
    assert_eq!(live.count.live(), scratch.count.live());
    assert_eq!(live.latest_per_field, scratch.latest_per_field);

    // Baseline: scratch recompute from base (100 samples)
    let mut base_samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        let rebuilt = CrystalRegistry::rebuild_from_base(prefix, black_box(&base), None);
        base_samples.push(t.elapsed().as_nanos() as u64);
        assert_eq!(rebuilt.count.live(), n as u64);
    }
    let (bp50, bp99, bp999) = percentiles(&mut base_samples);

    // Crystal read: registry lookup + reading top_recent, top_ranked, max_by, count, latest_per_field, seen_set
    let read_iters = 5_000usize;
    let probe_key = b"agent:omega:m005000";
    let mut read_samples = Vec::with_capacity(read_iters);
    for _ in 0..read_iters {
        let t = Instant::now();
        let c = reg.get(black_box(prefix)).unwrap();
        let out = c.top_recent.top_k()[0].locator.0
            ^ c.top_ranked.top_k()[0].locator.0
            ^ c.max_by.top_k()[0].locator.0
            ^ c.count.live()
            ^ c.latest_per_field.get_live(b"goal").unwrap().1.0
            ^ (c.seen_set.may_contain(probe_key) as u64);
        read_samples.push(t.elapsed().as_nanos() as u64);
        black_box(out);
    }
    let (rp50, rp99, rp999) = percentiles(&mut read_samples);
    let (wp50, wp99, wp999) = percentiles(&mut write_samples);
    let mem_bytes = live.memory_bytes();

    println!(
        "Scratch recompute (N={}): p50/p99/p999 = {} / {} / {} ns",
        n, bp50, bp99, bp999
    );
    println!(
        "Crystal all-6-views read:    p50/p99/p999 = {} / {} / {} ns (speedup p50 = {:.1}x)",
        rp50,
        rp99,
        rp999,
        bp50 as f64 / (rp50.max(1) as f64)
    );
    println!(
        "Crystal write maintenance:   p50/p99/p999 = {} / {} / {} ns",
        wp50, wp99, wp999
    );
    println!("Memory per prefix bundle:    {} bytes (6 crystals incl. overflow buffers)", mem_bytes);
}

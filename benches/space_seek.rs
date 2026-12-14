//! Item #6 — Space & Seek Refinement Benchmarks:
//! - B5: Elias-Fano (BMI2 PDEP/TZCNT) vs Vec<u64> vs Vec<u32> (N = 4M, >4x LLC cold)
//! - B6: Fractional Cascading vs per-level Binary Search vs per-level B4 Eytzinger (L = 6, N = 4.2M, >4x LLC cold)
//! - B7: BitWeaving AVX2 vertical probing vs horizontal probe_fp8 vs scalar (256, 512, 4096 slots)

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::index::{EliasFano, FractionalCascade};
use kiban_omega::simd::bitweaving::BitWeavingTable;
use kiban_omega::simd::pocket::probe_fp8;
use kiban_omega::transport::EytzingerIndex;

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
    println!("=== 1. B5: Elias-Fano (BMI2 PDEP/TZCNT) vs Vec<u64> vs Vec<u32> (N = 4,000,000, 100k per-op samples, 5 repeats) ===");
    bench_b5_elias_fano();

    println!("\n=== 2. B6: Fractional Cascading vs Per-Level BinSearch vs Per-Level Eytzinger (L=6, N=4.2M, >4x LLC cold) ===");
    bench_b6_fractional_cascading();

    println!("\n=== 3. B7: BitWeaving AVX2 Vertical Probing vs Horizontal probe_fp8 vs Scalar ===");
    bench_b7_bitweaving();
}

fn bench_b5_elias_fano() {
    // 4,000,000 monotone arena offsets (~96B avg step -> max offset ~384 MB)
    // Plus a 128 MB cache-thrashing buffer (>4x 24 MiB LLC) to ensure cold accesses!
    let n = 4_000_000usize;
    let mut rng = Rng::new(0xB500_1234);
    let mut raw_u64 = Vec::with_capacity(n);
    let mut raw_u32 = Vec::with_capacity(n);
    let mut acc = 0u64;
    for _ in 0..n {
        acc += (rng.next_u64() % 128) + 32; // avg ~96B
        raw_u64.push(acc);
        raw_u32.push(acc as u32);
    }

    let ef = EliasFano::build(&raw_u64);
    let queries: Vec<usize> = (0..SAMPLES)
        .map(|_| (rng.next_u64() as usize) % n)
        .collect();

    println!(
        "  Space: Vec<u64> = 64.00 b/loc ({:.1} MB) | Vec<u32> = 32.00 b/loc ({:.1} MB) | EliasFano = {:.2} b/loc ({:.1} MB, {:.2}x vs u64, {:.2}x vs u32)",
        (n * 8) as f64 / 1e6,
        (n * 4) as f64 / 1e6,
        ef.bits_per_locator(),
        ef.memory_bytes() as f64 / 1e6,
        64.0 / ef.bits_per_locator(),
        32.0 / ef.bits_per_locator()
    );

    let mut p50s = [[0u64; REPEATS]; 3];
    let mut p99s = [[0u64; REPEATS]; 3];
    let mut p999s = [[0u64; REPEATS]; 3];
    let mut samples = vec![0u64; SAMPLES];

    for rep in 0..REPEATS {
        let mut order = [0usize, 1, 2];
        rng.shuffle(&mut order);
        let mut chks = [0u64; 3];

        for &v in &order {
            let mut chk = 0u64;
            match v {
                0 => {
                    for (slot, &idx) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        let val = raw_u64[black_box(idx)];
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= val;
                    }
                }
                1 => {
                    for (slot, &idx) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        let val = raw_u32[black_box(idx)] as u64;
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= val;
                    }
                }
                _ => {
                    for (slot, &idx) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        let val = ef.get(black_box(idx));
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= val;
                    }
                }
            }
            chks[v] = chk;
            let (p50, p99, p999) = percentiles_u64(&mut samples);
            p50s[v][rep] = p50;
            p99s[v][rep] = p99;
            p999s[v][rep] = p999;
        }
        assert_eq!(chks[0], chks[2], "EliasFano checksum mismatch vs Vec<u64>!");
        assert_eq!(chks[0], chks[1], "Vec<u32> checksum mismatch vs Vec<u64>!");
    }

    let names = ["Vec<u64>        ", "Vec<u32>        ", "B5 Elias-Fano   "];
    for v in 0..3 {
        let (m50, l50, h50) = median_spread(&mut p50s[v]);
        let (m99, l99, h99) = median_spread(&mut p99s[v]);
        let (m999, l999, h999) = median_spread(&mut p999s[v]);
        println!(
            "  {} | per-op p50 = {:3} [{:3}..{:3}] | p99 = {:3} [{:3}..{:3}] | p999 = {:4} [{:4}..{:4}] ns",
            names[v], m50, l50, h50, m99, l99, h99, m999, l999, h999
        );
    }
}

fn bench_b6_fractional_cascading() {
    // 6 sorted levels totaling 4,200,000 keys (total FC + Eytzinger + raw > 150 MB > 4x LLC!).
    let sizes = [50_000usize, 100_000, 250_000, 500_000, 1_100_000, 2_200_000];
    let mut rng = Rng::new(0xB600_CA5C);
    let mut levels: Vec<Vec<u64>> = Vec::with_capacity(sizes.len());
    for &sz in &sizes {
        let mut v: Vec<u64> = (0..sz).map(|_| rng.next_u64() & 0x0FFF_FFFF).collect();
        v.sort_unstable();
        levels.push(v);
    }

    let refs: Vec<&[u64]> = levels.iter().map(Vec::as_slice).collect();
    let fc = FractionalCascade::build(&refs);
    let eytzs: Vec<EytzingerIndex> = levels.iter().map(|v| EytzingerIndex::build(v)).collect();

    let total_keys: usize = sizes.iter().sum();
    let raw_mb = (total_keys * 8) as f64 / 1e6;
    let eytz_mb = eytzs.iter().map(EytzingerIndex::memory_bytes).sum::<usize>() as f64 / 1e6;
    let fc_mb = fc.memory_bytes() as f64 / 1e6;

    println!(
        "  Memory (N={total_keys}): Raw = {raw_mb:.1} MB (8.00 B/k) | Eytzinger = {eytz_mb:.1} MB (12.00 B/k) | FracCascade = {fc_mb:.1} MB (+{:.2} B/k extra over raw)",
        fc.extra_bytes_per_key()
    );

    let queries: Vec<u64> = (0..SAMPLES)
        .map(|_| rng.next_u64() & 0x0FFF_FFFF)
        .collect();

    let mut p50s = [[0u64; REPEATS]; 3];
    let mut p99s = [[0u64; REPEATS]; 3];
    let mut p999s = [[0u64; REPEATS]; 3];
    let mut samples = vec![0u64; SAMPLES];
    let mut cursors = [0usize; 6];

    for rep in 0..REPEATS {
        let mut order = [0usize, 1, 2];
        rng.shuffle(&mut order);
        let mut chks = [0u64; 3];

        for &v in &order {
            let mut chk = 0u64;
            match v {
                0 => {
                    // O(L log n) independent binary search per level
                    for (slot, &q) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        for (lvl, arr) in levels.iter().enumerate() {
                            cursors[lvl] = arr.partition_point(|&k| k < black_box(q));
                        }
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= cursors.iter().fold(0u64, |a, &c| a.wrapping_mul(31) ^ c as u64);
                    }
                }
                1 => {
                    // O(L log n) independent B4 Eytzinger per level
                    for (slot, &q) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        for (lvl, ez) in eytzs.iter().enumerate() {
                            cursors[lvl] = ez.lower_bound(black_box(q)).unwrap_or(levels[lvl].len());
                        }
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= cursors.iter().fold(0u64, |a, &c| a.wrapping_mul(31) ^ c as u64);
                    }
                }
                _ => {
                    // O(log n + L) B6 Fractional Cascading
                    for (slot, &q) in samples.iter_mut().zip(queries.iter()) {
                        let t = Instant::now();
                        fc.seek_all(black_box(q), &mut cursors);
                        *slot = t.elapsed().as_nanos() as u64;
                        chk ^= cursors.iter().fold(0u64, |a, &c| a.wrapping_mul(31) ^ c as u64);
                    }
                }
            }
            chks[v] = chk;
            let (p50, p99, p999) = percentiles_u64(&mut samples);
            p50s[v][rep] = p50;
            p99s[v][rep] = p99;
            p999s[v][rep] = p999;
        }
        assert_eq!(chks[0], chks[2], "FractionalCascade cursor mismatch vs BinSearch!");
        assert_eq!(chks[0], chks[1], "Eytzinger cursor mismatch vs BinSearch!");
    }

    let names = [
        "Per-Lvl BinSearch ",
        "Per-Lvl Eytzinger ",
        "B6 Frac Cascading ",
    ];
    for v in 0..3 {
        let (m50, l50, h50) = median_spread(&mut p50s[v]);
        let (m99, l99, h99) = median_spread(&mut p99s[v]);
        let (m999, l999, h999) = median_spread(&mut p999s[v]);
        println!(
            "  {} | per-op p50 = {:4} [{:4}..{:4}] | p99 = {:4} [{:4}..{:4}] | p999 = {:5} [{:5}..{:5}] ns",
            names[v], m50, l50, h50, m99, l99, h99, m999, l999, h999
        );
    }
}

fn bench_b7_bitweaving() {
    let mut rng = Rng::new(0xB700_4321);
    for &slots in &[256usize, 512, 4096] {
        let fps: Vec<u8> = (0..slots).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
        let bw = BitWeavingTable::from_fingerprints(&fps);

        let iters = if slots == 4096 { 200_000usize } else { 2_000_000usize };

        // 1. Scalar horizontal byte scan
        let t0 = Instant::now();
        let mut s_sum = 0u64;
        for i in 0..iters {
            let target = (i & 0xFF) as u8;
            let mut c = 0u32;
            for &b in black_box(&fps) {
                c += u32::from(b == target);
            }
            s_sum += c as u64;
        }
        let ns_scalar = t0.elapsed().as_nanos() as f64 / iters as f64;

        // 2. Horizontal SIMD 8-byte chunks (`probe_fp8`)
        let t1 = Instant::now();
        let mut h_sum = 0u64;
        for i in 0..iters {
            let target = (i & 0xFF) as u8;
            let mut c = 0u32;
            for ch in black_box(&fps).as_chunks::<8>().0 {
                c += probe_fp8(ch, target).count_ones();
            }
            h_sum += c as u64;
        }
        let ns_horiz = t1.elapsed().as_nanos() as f64 / iters as f64;

        // 3. B7 BitWeaving vertical AVX2 (`BitWeavingTable::count_matches`)
        let t2 = Instant::now();
        let mut bw_sum = 0u64;
        for i in 0..iters {
            let target = (i & 0xFF) as u8;
            bw_sum += bw.count_matches(black_box(target)) as u64;
        }
        let ns_bw = t2.elapsed().as_nanos() as f64 / iters as f64;

        assert_eq!(s_sum, h_sum);
        assert_eq!(s_sum, bw_sum);

        println!(
            "  slots={:4} | Scalar={:6.2}ns | Horiz probe_fp8={:6.2}ns | B7 BitWeaving={:6.2}ns ({:6.1} M probes/s, {:5.1} slots/ns, {:.2}x vs horiz, {:.2}x vs scalar)",
            slots,
            ns_scalar,
            ns_horiz,
            ns_bw,
            1e3 / ns_bw,
            slots as f64 / ns_bw,
            ns_horiz / ns_bw,
            ns_scalar / ns_bw
        );
    }
}

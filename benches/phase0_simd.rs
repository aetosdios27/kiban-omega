//! Phase 0 honest microbenchmarks:
//! - `LtHash` group update (`add_assign`) — scalar vs runtime-dispatched SIMD
//! - `LtHash::from_kv` XOF expansion cost (showing why it stays off the hot `put()` path)
//! - `GF(2^8)` `gf256_mul_acc` & `ldc_reconstruct_stripe` throughput (GB/s/core)
//! - `TopKLattice<10>` `insert` (write-side summary cost) & `join` (read-side merge cost)

use std::hint::black_box;
use std::time::Instant;

use kiban_omega::algebra::{HlcStamp, JoinSemilattice, TopKLattice, ValueLocator};
use kiban_omega::integrity::LtHash;
use kiban_omega::simd::SimdTier;
use kiban_omega::simd::gf256::{
    gf256_mul_acc, gf256_mul_acc_scalar, ldc_encode_parity, ldc_reconstruct_stripe,
};
use kiban_omega::simd::lthash::{lthash_add_assign, lthash_add_assign_scalar};

fn main() {
    let tier = SimdTier::detect();
    println!("=== Kiban-Omega Phase 0 Benchmarks (SIMD tier: {}) ===", tier.as_str());

    bench_lthash();
    bench_gf256();
    bench_topk();
}

fn bench_lthash() {
    let mut a = LtHash::from_kv(b"bench_key_alpha", b"bench_value_payload_0123456789");
    let b = LtHash::from_kv(b"bench_key_beta", b"bench_value_payload_9876543210");
    let mut a_scalar = a.clone();

    // Verify 100% equivalence before timing.
    lthash_add_assign(&mut a.lanes, &b.lanes);
    lthash_add_assign_scalar(&mut a_scalar.lanes, &b.lanes);
    assert_eq!(a, a_scalar);

    let iters = 5_000_000u64;

    // Dispatched SIMD LtHash add_assign
    let t0 = Instant::now();
    for _ in 0..iters {
        lthash_add_assign(black_box(&mut a.lanes), black_box(&b.lanes));
    }
    let dt_simd = t0.elapsed();
    let ns_simd = dt_simd.as_nanos() as f64 / iters as f64;

    // Scalar reference LtHash add_assign
    let t1 = Instant::now();
    for _ in 0..iters {
        lthash_add_assign_scalar(black_box(&mut a_scalar.lanes), black_box(&b.lanes));
    }
    let dt_scalar = t1.elapsed();
    let ns_scalar = dt_scalar.as_nanos() as f64 / iters as f64;
    assert_eq!(a, a_scalar);

    // LtHash::from_kv (XOF expansion of a 16B key + 64B value)
    let kv_iters = 200_000u64;
    let key = b"user:00000000042";
    let val = [0xABu8; 64];
    let mut acc = LtHash::zero();
    let t2 = Instant::now();
    for _ in 0..kv_iters {
        let elem = LtHash::from_kv(black_box(key), black_box(&val));
        acc.add_assign(&elem);
    }
    let dt_kv = t2.elapsed();
    black_box(&acc);
    let ns_kv = dt_kv.as_nanos() as f64 / kv_iters as f64;

    println!(
        "LtHash add_assign (2048B):  SIMD = {:6.2} ns/op | Scalar = {:6.2} ns/op | speedup = {:.2}x",
        ns_simd,
        ns_scalar,
        ns_scalar / ns_simd
    );
    println!(
        "LtHash::from_kv (16B+64B):  {:6.1} ns/op (kept at flush/compaction/checkpoint, off hot put())",
        ns_kv
    );
}

fn bench_gf256() {
    // 4 KB WAL frame / stripe size (L1-resident) and 64 KB stripe (L2-resident).
    for &stripe_len in &[4096usize, 65536usize] {
        let k = 8usize;
        let stripes: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                (0..stripe_len)
                    .map(|j| ((i * 131 + j * 17 + 7) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = stripes.iter().map(|v| v.as_slice()).collect();
        let mut parity = vec![0u8; stripe_len];
        ldc_encode_parity(&refs, &mut parity);

        let missing = 5usize; // non-unit coeff (6) -> exercises full mul_acc + inverse scale
        let surviving: Vec<(usize, &[u8])> = stripes
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != missing)
            .map(|(i, v)| (i, v.as_slice()))
            .collect();

        // 100% payload verification before timing
        let mut recovered = vec![0u8; stripe_len];
        ldc_reconstruct_stripe(missing, &surviving, &parity, &mut recovered);
        assert_eq!(recovered, stripes[missing], "LDC reconstruction mismatch!");

        // Raw single-stripe gf256_mul_acc throughput
        let mut dst = vec![0x5Au8; stripe_len];
        let src = &stripes[3];
        let raw_iters = if stripe_len == 4096 { 2_000_000u64 } else { 100_000u64 };

        let t0 = Instant::now();
        for _ in 0..raw_iters {
            gf256_mul_acc(black_box(&mut dst), black_box(src), black_box(0x57));
        }
        let dt_mul = t0.elapsed();
        let gbs_mul = (raw_iters as f64 * stripe_len as f64) / dt_mul.as_secs_f64() / 1e9;

        // Scalar comparison (fewer iterations)
        let scalar_iters = raw_iters / 50;
        let mut dst_s = vec![0x5Au8; stripe_len];
        let t1 = Instant::now();
        for _ in 0..scalar_iters {
            gf256_mul_acc_scalar(black_box(&mut dst_s), black_box(src), black_box(0x57));
        }
        let dt_scalar = t1.elapsed();
        let gbs_scalar = (scalar_iters as f64 * stripe_len as f64) / dt_scalar.as_secs_f64() / 1e9;

        // Full 8-stripe LDC reconstruction throughput (counts all k=8 stripes read: 7 surviving + 1 parity)
        let rec_iters = if stripe_len == 4096 { 200_000u64 } else { 15_000u64 };
        let t2 = Instant::now();
        for _ in 0..rec_iters {
            ldc_reconstruct_stripe(
                black_box(missing),
                black_box(&surviving),
                black_box(&parity),
                black_box(&mut recovered),
            );
        }
        let dt_rec = t2.elapsed();
        // Verify 100% of reconstructed payload after loop
        assert_eq!(recovered, stripes[missing]);
        let gbs_rec_input =
            (rec_iters as f64 * (k as f64 * stripe_len as f64)) / dt_rec.as_secs_f64() / 1e9;
        let gbs_rec_out = (rec_iters as f64 * stripe_len as f64) / dt_rec.as_secs_f64() / 1e9;

        println!(
            "GF(2^8) mul_acc ({:5}B):   SIMD = {:6.2} GB/s | Scalar = {:5.2} GB/s ({:.1}x)",
            stripe_len,
            gbs_mul,
            gbs_scalar,
            gbs_mul / gbs_scalar
        );
        println!(
            "GF(2^8) LDC rec k=8 ({:5}B): input_scan = {:6.2} GB/s | output = {:5.2} GB/s",
            stripe_len, gbs_rec_input, gbs_rec_out
        );
    }
}

fn bench_topk() {
    let mut a = TopKLattice::<10>::bottom();
    let mut b = TopKLattice::<10>::bottom();
    for i in 0..10u64 {
        a.insert(HlcStamp::new(100 + i * 2, 0), ValueLocator::new(1, i * 64));
        b.insert(HlcStamp::new(101 + i * 2, 1), ValueLocator::new(2, i * 64));
    }

    let iters = 10_000_000u64;
    let t0 = Instant::now();
    let mut acc = TopKLattice::<10>::bottom();
    for _ in 0..iters {
        acc = black_box(&a).join(black_box(&b));
    }
    let dt_join = t0.elapsed();
    black_box(&acc);
    let ns_join = dt_join.as_nanos() as f64 / iters as f64;

    let mut target = a;
    let t1 = Instant::now();
    for i in 0..iters {
        target.insert(
            black_box(HlcStamp::new(1_000 + i, 0)),
            black_box(ValueLocator::new(3, i)),
        );
    }
    let dt_ins = t1.elapsed();
    black_box(&target);
    let ns_ins = dt_ins.as_nanos() as f64 / iters as f64;

    println!(
        "TopKLattice<10>:            join = {:6.2} ns/op | insert = {:6.2} ns/op",
        ns_join, ns_ins
    );
}

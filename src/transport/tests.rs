use crate::simd::pocket::{probe_fp8, probe_fp8_scalar};
use crate::transport::{EytzingerIndex, TransportIndex};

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

#[test]
fn differential_simd_probe_fp8_vs_scalar() {
    let mut rng = Rng::new(0xF00D_8888);
    for _ in 0..2_000 {
        let mut fps = [0u8; 8];
        fps.copy_from_slice(&rng.next_u64().to_le_bytes());
        for target in [0u8, 1, 127, 255, fps[0], fps[3], fps[7]] {
            assert_eq!(probe_fp8(&fps, target), probe_fp8_scalar(&fps, target));
        }
    }
}

#[test]
fn b4_eytzinger_matches_std_binary_search_exact() {
    let mut rng = Rng::new(0xE172_1234);
    for &n in &[0usize, 1, 2, 3, 7, 15, 16, 17, 100, 10_000] {
        let mut keys: Vec<u64> = (0..n).map(|_| rng.next_u64() & 0x0FFF_FFFF).collect();
        keys.sort_unstable();
        keys.dedup();
        let eytz = EytzingerIndex::build(&keys);

        // Every present key must be found at its exact sorted rank.
        for (rank, &k) in keys.iter().enumerate() {
            assert_eq!(eytz.find(k), Some(rank));
            assert_eq!(eytz.lower_bound(k), Some(rank));
        }

        // Random queries (hits and misses) must match `partition_point` 100%.
        for _ in 0..500 {
            let q = rng.next_u64() & 0x0FFF_FFFF;
            let exp_lb = {
                let p = keys.partition_point(|&x| x < q);
                if p < keys.len() { Some(p) } else { None }
            };
            assert_eq!(eytz.lower_bound(q), exp_lb);
            let exp_find = keys.binary_search(&q).ok();
            assert_eq!(eytz.find(q), exp_find);
        }
    }
}

#[test]
fn transport_index_uniform_zipf_and_64b_shared_prefix() {
    let mut rng = Rng::new(0x72A5_9027);

    // 1. Uniform random 16-byte keys
    let mut uniform: Vec<(Vec<u8>, u32)> = (0..10_000u32)
        .map(|i| {
            let mut k = vec![0u8; 16];
            k[0..8].copy_from_slice(&rng.next_u64().to_be_bytes());
            k[8..16].copy_from_slice(&(i as u64).to_be_bytes());
            (k, i)
        })
        .collect();
    uniform.sort_by(|a, b| a.0.cmp(&b.0));
    let u_items: Vec<(Vec<u8>, u32)> = uniform
        .into_iter()
        .enumerate()
        .map(|(rank, (k, _))| (k, rank as u32))
        .collect();
    let t_u = TransportIndex::build(&u_items, 1);
    for (rank, (k, _)) in u_items.iter().enumerate() {
        let got = t_u.get(k, |loc| u_items[loc as usize].0 == *k);
        assert_eq!(got, Some(rank as u32));
    }
    assert_eq!(t_u.get(b"nonexistent_key_zzz", |_| true), None);

    // 2. Adversarial 64-byte shared-prefix keys!
    let shared = vec![b'X'; 64];
    let mut prefixed: Vec<(Vec<u8>, u32)> = (0..10_000u32)
        .map(|i| {
            let mut k = shared.clone();
            k.extend_from_slice(&(i as u64 * 13).to_be_bytes());
            (k, i)
        })
        .collect();
    prefixed.sort_by(|a, b| a.0.cmp(&b.0));
    let t_p = TransportIndex::build(&prefixed, 1);
    assert!(t_p.common_prefix_len() >= 64);
    assert!(
        t_p.spline_bits_per_key() < 2.0,
        "expected < 2 bits/key spline overhead on linear shared-prefix keys, got {:.2}",
        t_p.spline_bits_per_key()
    );
    for (rank, (k, _)) in prefixed.iter().enumerate() {
        let got = t_p.get(k, |loc| prefixed[loc as usize].0 == *k);
        assert_eq!(got, Some(rank as u32));
    }
}

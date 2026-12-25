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

/// Differential harness checking `get`, `prefetch_key` + `probe_prefetched`,
/// `seek_pocket`, `max_error_pockets`, and pocket slot invariants against a
/// sorted-slice `binary_search` oracle.
fn assert_matches_oracle(label: &str, mut keys: Vec<Vec<u8>>, queries: &[Vec<u8>]) {
    keys.sort();
    keys.dedup();
    let items: Vec<(&[u8], u32)> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.as_slice(), i as u32))
        .collect();
    for &err_bound in &[0usize, 1, 4] {
        let idx = TransportIndex::build(&items, err_bound);
        assert_eq!(idx.num_keys(), keys.len(), "{label}");
        assert_eq!(
            idx.num_pockets(),
            keys.len().div_ceil(crate::transport::POCKET_SLOTS),
            "{label}"
        );

        // Verify exact slot invariants: populated slots have non-zero fps,
        // trailing partial pocket slots are zeroed with MAX locator.
        for (p_idx, pocket) in idx.pockets().iter().enumerate() {
            let start = p_idx * crate::transport::POCKET_SLOTS;
            let count = (keys.len() - start).min(crate::transport::POCKET_SLOTS);
            for s in 0..count {
                assert_ne!(pocket.fingerprints[s], 0, "{label} zero fp at p={p_idx} s={s}");
                assert_eq!(pocket.locators[s], (start + s) as u32, "{label}");
                assert_eq!(pocket.version_mask[s], 1, "{label}");
            }
            for s in count..crate::transport::POCKET_SLOTS {
                assert_eq!(pocket.fingerprints[s], 0, "{label}");
                assert_eq!(pocket.locators[s], u32::MAX, "{label}");
                assert_eq!(pocket.version_mask[s], 0, "{label}");
            }
        }

        // Verify streaming `max_error_pockets()` matches `predict_pocket()` exactly.
        let mut recomputed_max_err = 0usize;
        for (p_id, pocket) in idx.pockets().iter().enumerate() {
            let pred = idx.predict_pocket(pocket.min_coord);
            recomputed_max_err = recomputed_max_err.max(pred.abs_diff(p_id));
        }
        assert_eq!(
            idx.max_error_pockets(),
            recomputed_max_err,
            "{label} err_bound={err_bound}"
        );

        // Every present key must be found via `get`, `prefetch_key`+`probe_prefetched`,
        // AND arbitrary mispredicted `pred` values (0, last, ±1, ±2).
        for (rank, k) in keys.iter().enumerate() {
            let ks = k.as_slice();
            let got = idx.get(ks, |loc| keys[loc as usize].as_slice() == ks);
            assert_eq!(got, Some(rank as u32), "{label} get rank={rank}");

            let (pred, coord, fp) = idx
                .prefetch_key(ks)
                .unwrap_or_else(|| panic!("{label} prefetch_key returned None at rank={rank}"));
            assert_ne!(fp, 0, "{label}");
            let got_pf = idx.probe_prefetched(pred, coord, fp, |loc| {
                keys[loc as usize].as_slice() == ks
            });
            assert_eq!(got_pf, Some(rank as u32), "{label} pf rank={rank}");
            for steps in [0, 1, 8] {
                let got = idx.probe_within(steps, pred, coord, fp, |loc| keys[loc as usize].as_slice() == ks);
                assert!(got.is_none_or(|g| g == Some(rank as u32)), "{label} steps={steps} rank={rank}");
            }

            if idx.num_pockets() > 0 && (rank % 7 == 0 || keys.len() <= 64) {
                let actual_p = rank / crate::transport::POCKET_SLOTS;
                for wrong_pred in [
                    0,
                    idx.num_pockets() - 1,
                    actual_p.saturating_sub(2),
                    actual_p.saturating_sub(1),
                    (actual_p + 1).min(idx.num_pockets() - 1),
                    (actual_p + 2).min(idx.num_pockets() - 1),
                ] {
                    let got_w = idx.probe_prefetched(wrong_pred, coord, fp, |loc| {
                        keys[loc as usize].as_slice() == ks
                    });
                    assert_eq!(
                        got_w,
                        Some(rank as u32),
                        "{label} wrong_pred={wrong_pred} rank={rank}"
                    );
                }
            }

            // `seek_pocket` must return a starting pocket <= the pocket containing `k`.
            let sp = idx.seek_pocket(ks);
            assert!(
                sp <= rank / crate::transport::POCKET_SLOTS,
                "{label} seek_pocket skipped key at rank={rank}: sp={sp}"
            );
        }

        // Differential check on hit + miss queries.
        for q in queries {
            let qs = q.as_slice();
            let expected = keys.binary_search_by(|k| k.as_slice().cmp(qs)).ok().map(|i| i as u32);
            let got = idx.get(qs, |loc| keys[loc as usize].as_slice() == qs);
            assert_eq!(got, expected, "{label} query={qs:?}");

            let got_pf = idx
                .prefetch_key(qs)
                .and_then(|(pred, coord, fp)| {
                    idx.probe_prefetched(pred, coord, fp, |loc| {
                        keys[loc as usize].as_slice() == qs
                    })
                });
            assert_eq!(got_pf, expected, "{label} pf query={qs:?}");
            if let Some((pred, coord, fp)) = idx.prefetch_key(qs) {
                for steps in [0, 1, 8] {
                    let got = idx.probe_within(steps, pred, coord, fp, |loc| keys[loc as usize].as_slice() == qs);
                    assert!(got.is_none_or(|g| g == expected), "{label} steps={steps} query={qs:?}");
                }
            }

            let sp = idx.seek_pocket(qs);
            if let Some(rank) = expected {
                assert!(
                    sp <= rank as usize / crate::transport::POCKET_SLOTS,
                    "{label} seek_pocket query={qs:?}"
                );
            } else {
                let ins = keys.partition_point(|k| k.as_slice() < qs);
                if ins < keys.len() {
                    assert!(
                        sp <= ins / crate::transport::POCKET_SLOTS,
                        "{label} seek_pocket miss query={qs:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn differential_transport_edge_cases_and_boundaries() {
    // 1. Pocket boundary sizes (including empty, single key, exact multiples, remainders).
    for n in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 24, 25, 63, 64, 65] {
        let keys: Vec<Vec<u8>> = (0..n).map(|i| (i as u64 * 3).to_be_bytes().to_vec()).collect();
        let mut queries = vec![
            vec![],
            vec![0u8; 8],
            vec![0xFFu8; 8],
            vec![0u8; 1],
            vec![0u8; 12],
        ];
        for i in 0..n + 2 {
            queries.push((i as u64 * 3 + 1).to_be_bytes().to_vec());
        }
        assert_matches_oracle(&format!("boundary_n={n}"), keys, &queries);
    }

    // 2. Keys differing only in length / trailing NUL bytes / byte 8 / middle / tail.
    let tricky_keys = vec![
        vec![],
        b"a".to_vec(),
        b"a\0".to_vec(),
        b"a\0\0".to_vec(),
        b"abcdefgh".to_vec(),
        b"abcdefgh\0".to_vec(),
        b"abcdefgh\x01".to_vec(),
        b"abcdefgh01234567".to_vec(),
        b"abcdefgh01234567\0".to_vec(),
        b"abcdefgh01234567X".to_vec(),
        b"abcdefgh01234567Y".to_vec(),
        b"abcdefgh____MID1____tail".to_vec(),
        b"abcdefgh____MID2____tail".to_vec(),
        b"abcdefgh____MID2____taiZ".to_vec(),
    ];
    let tricky_queries = vec![
        b"a\0\0\0".to_vec(),
        b"abcdefgg".to_vec(),
        b"abcdefgi".to_vec(),
        b"abcdefgh\x02".to_vec(),
        b"abcdefgh01234568".to_vec(),
        b"abcdefgh____MID3____tail".to_vec(),
        b"zzzz".to_vec(),
    ];
    assert_matches_oracle("tricky_lengths_and_tails", tricky_keys, &tricky_queries);

    // 3. Degenerate case: ALL keys share the exact same 8-byte dyadic prefix (`min_coord == max_coord`).
    let same_prefix_keys: Vec<Vec<u8>> = (0..100u32)
        .map(|i| {
            let mut k = b"FIXEDPRE01234567".to_vec();
            k.extend_from_slice(&i.to_be_bytes());
            k
        })
        .collect();
    let mut same_prefix_queries = vec![
        b"FIXEDPRE01234566".to_vec(),
        b"FIXEDPRE01234568".to_vec(),
        b"FIXEDPRE01234567".to_vec(),
        b"FIX".to_vec(),
    ];
    for i in [0u32, 7, 8, 9, 50, 99, 100, 999] {
        let mut k = b"FIXEDPRE01234567".to_vec();
        k.extend_from_slice(&i.to_be_bytes());
        same_prefix_queries.push(k);
    }
    assert_matches_oracle("same_8b_dyadic_prefix", same_prefix_keys, &same_prefix_queries);

    // 4. Multi-pocket colliding 8-byte dyadic prefixes interspersed with distinct prefixes.
    let mut colliding = Vec::new();
    for g in 0..8u64 {
        for j in 0..20u64 {
            let mut k = Vec::with_capacity(20);
            k.extend_from_slice(b"grp:");
            k.extend_from_slice(&(g * 1000).to_be_bytes());
            k.extend_from_slice(&j.to_be_bytes());
            colliding.push(k);
        }
    }
    let mut colliding_q = Vec::new();
    for g in 0..9u64 {
        for j in [0u64, 19, 20, 99] {
            let mut k = Vec::with_capacity(20);
            k.extend_from_slice(b"grp:");
            k.extend_from_slice(&(g * 1000).to_be_bytes());
            k.extend_from_slice(&j.to_be_bytes());
            colliding_q.push(k);
        }
    }
    assert_matches_oracle("colliding_multi_pocket", colliding, &colliding_q);
}

#[test]
fn differential_transport_sustained_kv_le_and_clustered_knots() {
    // 1. Exact `examples/sustained.rs` key distribution (single-shard subset of 32-shard hash).
    let mut kv_keys: Vec<Vec<u8>> = (0..16_384u64)
        .map(|i| {
            let mut k = *b"kv:00000000";
            k[3..].copy_from_slice(&i.to_le_bytes());
            k.to_vec()
        })
        .collect();
    let mut kv_queries: Vec<Vec<u8>> = (16_384..17_000u64)
        .map(|i| {
            let mut k = *b"kv:00000000";
            k[3..].copy_from_slice(&i.to_le_bytes());
            k.to_vec()
        })
        .collect();
    kv_queries.push(b"kv".to_vec());
    kv_queries.push(b"kw:".to_vec());
    kv_queries.push(b"ku:".to_vec());
    kv_keys.sort();
    assert_matches_oracle("sustained_kv_le", kv_keys, &kv_queries);

    // 2. Strongly clustered keys to force many knots into a single radix bucket (`hi - lo > 16`).
    let mut clustered: Vec<Vec<u8>> = Vec::with_capacity(8_000);
    for i in 0..4_000u64 {
        // Dense oscillating slope in the lower 0.01% of the coord space.
        let x = i * i * 3 + (i % 7);
        clustered.push(x.to_be_bytes().to_vec());
    }
    // Single huge outlier forces `range` to span the whole u64 space, packing all
    // dense knots into radix bucket 0 (exercises the binary search path!).
    clustered.push(u64::MAX.to_be_bytes().to_vec());
    let clustered_q: Vec<Vec<u8>> = (0..500u64)
        .map(|i| (i * 199 + 1).to_be_bytes().to_vec())
        .chain([0u64, u64::MAX - 1, u64::MAX].into_iter().map(|x| x.to_be_bytes().to_vec()))
        .collect();
    assert_matches_oracle("clustered_radix_bucket", clustered, &clustered_q);
}

#[test]
fn pocket_fingerprint_nonzero_and_sensitive_to_all_regions() {
    use crate::transport::pockets::pocket_fingerprint;

    let samples: [&[u8]; 12] = [
        b"",
        b"a",
        b"a\0",
        b"a\0\0",
        b"01234567",
        b"012345678",
        b"012345679",
        b"0123456789abcdef",
        b"0123456789abcdeg",
        b"prefix__0123456789abcdef__tail_A",
        b"prefix__0123456789abcdef__tail_B",
        b"prefix__01234567X9abcdef__tail_B",
    ];
    let mut distinct = std::collections::HashSet::new();
    for s in samples {
        let fp = pocket_fingerprint(s);
        assert_ne!(fp, 0);
        distinct.insert(fp);
    }
    assert!(
        distinct.len() >= 10,
        "expected strong fingerprint spread, got {} distinct out of {}",
        distinct.len(),
        samples.len()
    );

    // Uniformity check over 4096 sequential keys (expect near all 255 values covered).
    let mut seen = [false; 256];
    for i in 0..4096u64 {
        let mut k = *b"kv:00000000";
        k[3..].copy_from_slice(&i.to_le_bytes());
        let fp = pocket_fingerprint(&k);
        assert_ne!(fp, 0);
        seen[fp as usize] = true;
    }
    let covered = seen[1..].iter().filter(|&&b| b).count();
    assert!(covered >= 245, "expected >= 245/255 fps covered, got {covered}");
}

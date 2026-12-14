use crate::compaction::{RunMeta, garsia_wachs_plan, optimal_alphabetic_dp, pick_kway_merge};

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
fn property_b9_garsia_wachs_matches_bruteforce_dp_exact() {
    let mut rng = Rng::new(0xB9_6A25_1A00);

    // Exhaustive small & adversarial patterns: equal, ascending, descending, sawtooth, geometric.
    let adversarial: Vec<Vec<u64>> = vec![
        vec![],
        vec![42],
        vec![10, 20],
        vec![1, 1, 1, 1, 1, 1, 1, 1],
        vec![1, 2, 4, 8, 16, 32, 64, 128],
        vec![128, 64, 32, 16, 8, 4, 2, 1],
        vec![100, 1, 100, 1, 100, 1, 100, 1],
        vec![1, 1000, 1, 1, 1000, 1, 50, 50, 1, 1000],
    ];
    for w in &adversarial {
        let gw = garsia_wachs_plan(w);
        let dp = optimal_alphabetic_dp(w);
        assert_eq!(
            gw.weighted_path_length, dp,
            "Garsia-Wachs != DP on adversarial weights {w:?}: gw={} vs dp={dp}",
            gw.weighted_path_length
        );
    }

    // 2,000 random weight vectors of length 1..=12.
    for trial in 0..2_000 {
        let n = (rng.next_u64() as usize % 12) + 1;
        let w: Vec<u64> = (0..n)
            .map(|_| match trial % 3 {
                0 => (rng.next_u64() % 1_000) + 1,
                1 => 1u64 << (rng.next_u64() % 16), // geometric run sizes
                _ => (rng.next_u64() % 10) + 1,     // frequent ties
            })
            .collect();
        let gw = garsia_wachs_plan(&w);
        let dp = optimal_alphabetic_dp(&w);
        assert_eq!(
            gw.weighted_path_length, dp,
            "Garsia-Wachs != DP on trial {trial} weights {w:?}: gw={} vs dp={dp}",
            gw.weighted_path_length
        );
    }
}

#[test]
fn b9_kway_merge_detects_disjoint_append_runs_zero_rewrite() {
    let runs = vec![
        RunMeta {
            id: 0,
            size_bytes: 1_000_000,
            min_key: b"ts:0000".to_vec(),
            max_key: b"ts:0999".to_vec(),
        },
        RunMeta {
            id: 1,
            size_bytes: 1_000_000,
            min_key: b"ts:1000".to_vec(),
            max_key: b"ts:1999".to_vec(),
        },
        RunMeta {
            id: 2,
            size_bytes: 1_000_000,
            min_key: b"ts:2000".to_vec(),
            max_key: b"ts:2999".to_vec(),
        },
    ];
    let plan = pick_kway_merge(&runs, 4).unwrap();
    assert!(plan.is_disjoint_concat);
    assert_eq!(plan.estimated_bytes, 0);
}

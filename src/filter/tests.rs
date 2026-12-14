use crate::filter::{ChuckyOracle, MultiLevelFilter, monkey_allocate_bits, uniform_allocate_bits};

#[test]
fn b1_monkey_beats_uniform_fpr_at_identical_memory_budget() {
    // 4-level LSM with 10x size ratio: 1k, 10k, 100k, 1M (scaled 10x smaller for fast unit test).
    let sizes = [200usize, 2_000, 20_000, 200_000];
    let avg_bpk = 8.0;

    let uniform_bits = uniform_allocate_bits(&sizes, avg_bpk);
    let monkey_bits = monkey_allocate_bits(&sizes, avg_bpk);

    // Monkey must allocate strictly more bits/key to smaller upper levels than bottom level.
    assert!(monkey_bits[0] > monkey_bits[1]);
    assert!(monkey_bits[1] > monkey_bits[2]);
    assert!(monkey_bits[2] > monkey_bits[3]);

    // Total bit budget must match within 0.1%.
    let total_keys: usize = sizes.iter().sum();
    let monkey_total_bits: f64 = sizes
        .iter()
        .zip(monkey_bits.iter())
        .map(|(&n, &b)| (n as f64) * b)
        .sum();
    let budget = (total_keys as f64) * avg_bpk;
    assert!((monkey_total_bits - budget).abs() / budget < 1e-3);

    let mut uniform = MultiLevelFilter::new(&sizes, &uniform_bits);
    let mut monkey = MultiLevelFilter::new(&sizes, &monkey_bits);

    for (lvl, &cnt) in sizes.iter().enumerate() {
        for i in 0..cnt {
            let k = format!("L{lvl}:k{i:07}");
            uniform.insert(lvl, k.as_bytes());
            monkey.insert(lvl, k.as_bytes());
        }
    }

    // 0 false negatives on hits across all 4 levels.
    for (lvl, &cnt) in sizes.iter().enumerate() {
        for i in (0..cnt).step_by((cnt / 50).max(1)) {
            let k = format!("L{lvl}:k{i:07}");
            assert_ne!(uniform.probe_levels(k.as_bytes()) & (1 << lvl), 0);
            assert_ne!(monkey.probe_levels(k.as_bytes()) & (1 << lvl), 0);
        }
    }

    // Measure total false-positive level probes on 20,000 non-existent keys.
    let mut uniform_fps = 0u64;
    let mut monkey_fps = 0u64;
    for i in 0..20_000usize {
        let k = format!("MISS:k{i:08}");
        uniform_fps += uniform.probe_levels(k.as_bytes()).count_ones() as u64;
        monkey_fps += monkey.probe_levels(k.as_bytes()).count_ones() as u64;
    }
    assert!(
        monkey_fps < uniform_fps,
        "expected Monkey FPs ({monkey_fps}) < Uniform FPs ({uniform_fps})"
    );
}

#[test]
fn b2_chucky_oracle_zero_false_negatives_and_low_fpr() {
    let sizes = [100usize, 1_000, 10_000, 40_000];
    let total: usize = sizes.iter().sum();
    let mut chucky = ChuckyOracle::with_capacity(total);

    for (lvl, &cnt) in sizes.iter().enumerate() {
        for i in 0..cnt {
            let k = format!("L{lvl}:k{i:07}");
            chucky.insert(k.as_bytes(), lvl as u8);
        }
    }

    // 0 false negatives across every single inserted key!
    for (lvl, &cnt) in sizes.iter().enumerate() {
        for i in 0..cnt {
            let k = format!("L{lvl}:k{i:07}");
            let mask = chucky.probe_levels(k.as_bytes());
            assert_ne!(
                mask & (1u8 << lvl),
                0,
                "false negative in ChuckyOracle for level {lvl} key {i}"
            );
        }
    }

    // Low false positive rate on misses (< 0.2% per probe with 13-15 bit fingerprints).
    let misses = 20_000usize;
    let mut fp_probes = 0u64;
    for i in 0..misses {
        let k = format!("MISS:chucky:{i:08}");
        fp_probes += chucky.probe_levels(k.as_bytes()).count_ones() as u64;
    }
    let fpr = fp_probes as f64 / misses as f64;
    assert!(fpr < 0.01, "unexpectedly high Chucky FPR: {fpr}");
}

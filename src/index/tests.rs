use crate::index::{EliasFano, FractionalCascade, select1_in_word, select1_in_word_scalar};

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
fn differential_b5_select1_bmi2_vs_scalar() {
    let mut rng = Rng::new(0xB5_5E1E_C701);
    let edge_words = [
        1u64,
        1u64 << 63,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        0x5555_5555_5555_5555,
        0x8000_0000_0000_0001,
    ];
    for &w in &edge_words {
        for r in 0..w.count_ones() {
            assert_eq!(select1_in_word(w, r), select1_in_word_scalar(w, r));
        }
    }
    for _ in 0..2_000 {
        let w = rng.next_u64();
        let pop = w.count_ones();
        if pop == 0 {
            continue;
        }
        for r in 0..pop {
            assert_eq!(select1_in_word(w, r), select1_in_word_scalar(w, r));
        }
    }
}

#[test]
fn property_b5_elias_fano_exact_roundtrip_and_compression() {
    let mut rng = Rng::new(0xB5EF_0001);
    let n = 50_000usize;
    let mut vals = Vec::with_capacity(n);
    let mut acc = 0u64;
    for _ in 0..n {
        acc += (rng.next_u64() % 192) + 16; // realistic arena offsets (~112 B avg)
        vals.push(acc);
    }

    let ef = EliasFano::build(&vals);
    assert_eq!(ef.len(), n);
    assert!(
        ef.bits_per_locator() < 12.0,
        "expected < 12 bits/locator, got {:.2}",
        ef.bits_per_locator()
    );

    // 100% exact roundtrip on every single element!
    for (i, &expected) in vals.iter().enumerate() {
        assert_eq!(ef.get(i), expected, "EliasFano mismatch at index {i}");
    }

    // Also test duplicates / flat runs (gap = 0).
    let dups = vec![0u64, 0, 0, 5, 5, 100, 100, 100, 999999];
    let ef_d = EliasFano::build(&dups);
    for (i, &expected) in dups.iter().enumerate() {
        assert_eq!(ef_d.get(i), expected);
    }
}

#[test]
fn property_b6_fractional_cascading_10k_seeks_exact() {
    let mut rng = Rng::new(0xB6_CA5C_ADE1);
    let sizes = [100usize, 300, 900, 2_700, 8_100, 20_000];
    let mut levels: Vec<Vec<u64>> = Vec::new();
    for &sz in &sizes {
        let mut v: Vec<u64> = (0..sz).map(|_| rng.next_u64() % 100_000).collect();
        v.sort_unstable();
        levels.push(v);
    }

    let refs: Vec<&[u64]> = levels.iter().map(Vec::as_slice).collect();
    let fc = FractionalCascade::build(&refs);

    let mut got = vec![0usize; levels.len()];
    let boundary_queries = [0u64, 1, 50_000, 99_999, 100_000, u64::MAX];
    for &q in &boundary_queries {
        fc.seek_all(q, &mut got);
        for (lvl, arr) in levels.iter().enumerate() {
            let exp = arr.partition_point(|&k| k < q);
            assert_eq!(got[lvl], exp, "boundary mismatch q={q} lvl={lvl}");
        }
    }

    // 10,000 random seek queries (hits, misses, duplicates).
    for step in 0..10_000usize {
        let q = if step % 3 == 0 {
            let lvl = step % levels.len();
            levels[lvl][(rng.next_u64() as usize) % levels[lvl].len()]
        } else {
            rng.next_u64() % 105_000
        };
        fc.seek_all(q, &mut got);
        for (lvl, arr) in levels.iter().enumerate() {
            let exp = arr.partition_point(|&k| k < q);
            assert_eq!(got[lvl], exp, "random mismatch step={step} q={q} lvl={lvl}");
        }
    }
}

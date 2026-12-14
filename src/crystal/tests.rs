use std::collections::BTreeMap;

use crate::algebra::{CoreHlc, HlcStamp, JoinSemilattice, ValueLocator};
use crate::crystal::{
    BaseEntry, CountSummary, CrystalRegistry, CrystalWrite, DecayNamespace, DecayTopK,
    LatestPerFieldSummary, RankKey, TopKItem, TopKSummary, decode_f64_ordered, encode_f64_ordered,
    naive_decay_topk,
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
        // Uniform in (0, 1]
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-12)
    }
}

#[test]
fn property_f64_ordered_encoding() {
    let specials = [
        f64::MIN,
        -1e100,
        -1.0,
        -1e-12,
        -f64::MIN_POSITIVE,
        -0.0,
        0.0,
        f64::MIN_POSITIVE,
        1e-12,
        1.0,
        1e100,
        f64::MAX,
    ];
    for &x in &specials {
        let code = encode_f64_ordered(x);
        let back = decode_f64_ordered(code);
        assert_eq!(back, if x == 0.0 { 0.0 } else { x });
    }
    for w in specials.windows(2) {
        let a = w[0];
        let b = w[1];
        if a < b {
            assert!(
                encode_f64_ordered(a) < encode_f64_ordered(b),
                "order violation for {a} < {b}"
            );
        } else if a == b {
            assert_eq!(encode_f64_ordered(a), encode_f64_ordered(b));
        }
    }
}

#[test]
fn property_a3_decay_ranking_matches_naive_and_10_year_rebase() {
    let mut rng = Rng::new(0xA3_DECA_1234);
    let half_life = 86_400.0 * 7.0; // 7-day half-life
    let ns = DecayNamespace::from_half_life(half_life, 0.0);
    let mut crystal = DecayTopK::<10>::new(ns);
    let mut hlc = CoreHlc::new(0);

    let mut raw_items = Vec::with_capacity(2_000);
    for i in 0..2_000u64 {
        let s0 = 0.01 + rng.next_f64_unit() * 100.0;
        let t0 = rng.next_f64_unit() * (86_400.0 * 30.0); // spread across 30 days
        let stamp = hlc.next(i + 1);
        let loc = ValueLocator::new(0, i * 64);
        crystal.insert(s0, t0, stamp, loc);
        raw_items.push((s0, t0, stamp, loc));
    }

    // Verify exact top-10 match at multiple future query timestamps (now = 30d, 60d, 180d).
    for &now in &[86_400.0 * 30.0, 86_400.0 * 60.0, 86_400.0 * 180.0] {
        let baseline = naive_decay_topk(&raw_items, ns.lambda(), now, 10);
        let fast = crystal.top_k();
        assert_eq!(fast.len(), baseline.len());
        for (idx, (f, b)) in fast.iter().zip(baseline.iter()).enumerate() {
            assert_eq!(
                f.locator, b.2,
                "rank {idx} mismatch at now={now}: crystal={:?} vs naive={:?}",
                f, b
            );
            // Verify score_at reproduces exact decayed score within floating-point tolerance.
            let rel_err = (ns.score_at(f.rank, now) - b.0).abs() / b.0.max(1e-300);
            assert!(rel_err < 1e-12, "score_at rel_err={rel_err} too large");
        }
    }

    // 10-year span precision test with periodic rebasing (120 monthly rebases).
    // Even with a 1-day half-life (lambda ~ 8e-6 /s), 10 years = 3.15576e8 s -> lambda*t0 ~ 2530.
    let mut long_ns = DecayNamespace::from_half_life(86_400.0, 0.0);
    let month_secs = 30.4375 * 86_400.0;
    let mut keys = Vec::new();

    for month in 0..120u64 {
        let base_t = month as f64 * month_secs;
        long_ns.rebase(base_t, &mut keys);
        // Insert two items at the exact same timestamp whose importance differs by only 1e-9.
        let k_low = long_ns.rank_key(1.0, base_t + 100.0);
        let k_high = long_ns.rank_key(1.0 + 1e-9, base_t + 100.0);
        assert!(
            k_low < k_high,
            "precision lost at month {month} (t={base_t})"
        );
        keys.push(k_low);
        keys.push(k_high);
    }
    // Check that every adjacent pair inserted at the same month kept its strict order
    // across all 120 rebases!
    for pair in keys.as_chunks::<2>().0 {
        assert!(pair[0] < pair[1], "order lost after 10 years of rebasing");
    }

    // Explicit lambda change re-ranks cleanly.
    let mut rerank_ns = ns;
    let new_lambda = std::f64::consts::LN_2 / 3600.0; // 1-hour half-life
    let reranked = rerank_ns.rerank_with_new_lambda(new_lambda, 86_400.0 * 30.0, raw_items.iter().copied());
    let mut new_crystal = DecayTopK::<10>::new(rerank_ns);
    for (rk, st, loc) in reranked {
        new_crystal.insert_ranked(rk, st, loc);
    }
    let baseline_new = naive_decay_topk(&raw_items, new_lambda, 86_400.0 * 30.0, 10);
    for (f, b) in new_crystal.top_k().iter().zip(baseline_new.iter()) {
        assert_eq!(f.locator, b.2);
    }
}

#[test]
fn property_a2_crystal_semilattice_axioms() {
    let mut rng = Rng::new(0xC215_7A15);
    let gen_top = |rng: &mut Rng| -> TopKSummary<4, 4> {
        let mut s = TopKSummary::<4, 4>::bottom();
        for _ in 0..(rng.next_u64() % 10) {
            let sc = rng.next_u64() % 20 + 1;
            let st = HlcStamp::new(rng.next_u64() % 20 + 1, 0);
            let loc = ValueLocator::new(0, sc);
            let k = format!("k{}", rng.next_u64() % 15).into_bytes();
            s.insert_item(TopKItem {
                score: sc,
                stamp: st,
                locator: loc,
                key: k,
            });
        }
        s
    };

    for _ in 0..300 {
        let a = gen_top(&mut rng);
        let b = gen_top(&mut rng);
        let c = gen_top(&mut rng);
        assert_eq!(a.join(&TopKSummary::bottom()), a);
        assert_eq!(a.join(&a), a);
        assert_eq!(a.join(&b), b.join(&a));
        assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));

        let ca = CountSummary {
            inserts: rng.next_u64() % 100,
            deletes: rng.next_u64() % 100,
        };
        let cb = CountSummary {
            inserts: rng.next_u64() % 100,
            deletes: rng.next_u64() % 100,
        };
        let cc = CountSummary {
            inserts: rng.next_u64() % 100,
            deletes: rng.next_u64() % 100,
        };
        assert_eq!(ca.join(&cb), cb.join(&ca));
        assert_eq!(ca.join(&ca), ca);
        assert_eq!(ca.join(&cb).join(&cc), ca.join(&cb.join(&cc)));
    }
}

#[test]
fn property_a2_registry_matches_scratch_across_writes_deletes_underflow_and_recovery() {
    let mut rng = Rng::new(0x5EED_C215_7A15);
    let mut hlc = CoreHlc::new(0);
    let prefix = b"agent:alpha:";
    let decay_ns = DecayNamespace::from_half_life(3600.0, 0.0);

    let mut registry = CrystalRegistry::new();
    // Ground-truth base state: key -> BaseEntry (latest LWW version).
    let mut base_state: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
    // Full WAL log for snapshot and crash-recovery checks.
    let mut wal_log: Vec<BaseEntry> = Vec::new();

    let key_space = 40usize;
    let fields = [b"goal".as_slice(), b"mood".as_slice(), b"plan".as_slice(), b"note".as_slice()];

    let snapshot_capture_step = 150usize;
    let mut captured_snap_stamp = HlcStamp::ZERO;
    let mut captured_snap_base: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();

    for step in 1..=350usize {
        // Deliberately trigger heavy deletes of top-ranked keys during steps 200..240
        // to force overflow-buffer underflow and verify the fallback recompute path!
        let (key, is_delete) = if (200..240).contains(&step) {
            if let Some(c) = registry.get(prefix) {
                if let Some(top) = c.top_ranked.top_k().first() {
                    (top.key.clone(), true)
                } else {
                    (format!("agent:alpha:k{:02}", rng.next_u64() as usize % key_space).into_bytes(), false)
                }
            } else {
                (format!("agent:alpha:k{:02}", rng.next_u64() as usize % key_space).into_bytes(), false)
            }
        } else {
            let k = format!("agent:alpha:k{:02}", rng.next_u64() as usize % key_space).into_bytes();
            let del = rng.next_u64().is_multiple_of(5);
            (k, del)
        };

        let stamp = hlc.next(step as u64 * 100);
        let loc = ValueLocator::new(0, step as u64 * 128);
        let s0 = 0.5 + rng.next_f64_unit() * 50.0;
        let rank_metric = if is_delete {
            None
        } else {
            Some(decay_ns.rank_key(s0, step as f64).0)
        };
        let field = Some(fields[(rng.next_u64() as usize) % fields.len()]);

        let existed_live_before = base_state.get(&key).is_some_and(|e| !e.is_delete);
        let entry = BaseEntry {
            key: key.clone(),
            stamp,
            locator: loc,
            is_delete,
            rank_metric,
            field: field.map(|f| f.to_vec()),
        };
        base_state.insert(key.clone(), entry.clone());
        wal_log.push(entry);

        let live_after = base_state.values().filter(|e| !e.is_delete).count();
        let write = CrystalWrite {
            key: &key,
            prefix,
            value: b"payload",
            stamp,
            locator: loc,
            is_delete,
            rank_metric,
            field,
        };

        registry.apply_write(&write, existed_live_before, live_after, || {
            base_state.values().cloned().collect()
        });

        // Verify crystal answers == scratch recomputation from base_state!
        let c = registry.get(prefix).expect("prefix registered");
        assert_eq!(c.count.live() as usize, live_after, "count mismatch at step {step}");

        // Scratch Top-10 recency
        let mut live_vec: Vec<&BaseEntry> = base_state.values().filter(|e| !e.is_delete).collect();
        live_vec.sort_by(|a, b| {
            (b.stamp.as_u64(), b.locator.0, b.key.as_slice())
                .cmp(&(a.stamp.as_u64(), a.locator.0, a.key.as_slice()))
        });
        let exp_recent: Vec<&[u8]> = live_vec.iter().take(10).map(|e| e.key.as_slice()).collect();
        let got_recent: Vec<&[u8]> = c.top_recent.top_k().iter().map(|it| it.key.as_slice()).collect();
        assert_eq!(got_recent, exp_recent, "top_recent mismatch at step {step}");

        // Scratch Top-10 decay-ranked + MaxBy
        live_vec.sort_by(|a, b| {
            (b.rank_metric.unwrap_or(0), b.stamp.as_u64(), b.locator.0, b.key.as_slice())
                .cmp(&(a.rank_metric.unwrap_or(0), a.stamp.as_u64(), a.locator.0, a.key.as_slice()))
        });
        let exp_ranked: Vec<&[u8]> = live_vec.iter().take(10).map(|e| e.key.as_slice()).collect();
        let got_ranked: Vec<&[u8]> = c.top_ranked.top_k().iter().map(|it| it.key.as_slice()).collect();
        assert_eq!(got_ranked, exp_ranked, "top_ranked mismatch at step {step}");

        let exp_max = exp_ranked.first().copied();
        let got_max = c.max_by.top_k().first().map(|it| it.key.as_slice());
        assert_eq!(got_max, exp_max, "max_by mismatch at step {step}");

        // Scratch LatestPerField across full WAL
        let mut exp_fields = LatestPerFieldSummary::bottom();
        for w in &wal_log {
            if let Some(ref f) = w.field {
                let fv = crate::crystal::views::FieldVersion {
                    stamp: w.stamp,
                    locator: w.locator,
                    is_delete: w.is_delete,
                };
                exp_fields.fields.insert(f.clone(), fv);
            }
        }
        assert_eq!(c.latest_per_field, exp_fields, "latest_per_field mismatch at step {step}");

        // SeenSet must have 0 false negatives for every ever-inserted key.
        for e in &wal_log {
            if !e.is_delete {
                assert!(c.seen_set.may_contain(&e.key));
            }
        }

        if step == snapshot_capture_step {
            captured_snap_stamp = stamp;
            captured_snap_base = base_state.clone();
        }
    }

    // Confirm the underflow recompute fallback was actually exercised!
    let final_c = registry.get(prefix).unwrap();
    assert!(
        final_c.recompute_count > 0,
        "expected overflow-buffer underflow recompute path to be exercised"
    );

    // Crash recovery rebuild check: rebuilding from base_state matches live crystals.
    let base_vec: Vec<BaseEntry> = base_state.values().cloned().collect();
    let recovered = CrystalRegistry::rebuild_from_base(prefix, &base_vec, None);
    assert_eq!(recovered.top_recent.top_k(), final_c.top_recent.top_k());
    assert_eq!(recovered.top_ranked.top_k(), final_c.top_ranked.top_k());
    assert_eq!(recovered.max_by.top_k(), final_c.max_by.top_k());
    assert_eq!(recovered.count.live(), final_c.count.live());

    // Snapshot rebuild check at `captured_snap_stamp`.
    let snap_vec: Vec<BaseEntry> = captured_snap_base.values().cloned().collect();
    let snap_c = CrystalRegistry::rebuild_from_base(prefix, &snap_vec, Some(captured_snap_stamp));
    let expected_snap_live = captured_snap_base.values().filter(|e| !e.is_delete).count() as u64;
    assert_eq!(snap_c.count.live(), expected_snap_live);
    assert_eq!(
        RankKey(snap_c.top_ranked.top_k()[0].score).0,
        captured_snap_base
            .values()
            .filter(|e| !e.is_delete)
            .filter_map(|e| e.rank_metric)
            .max()
            .unwrap()
    );
}

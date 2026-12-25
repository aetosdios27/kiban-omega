use std::collections::BTreeMap;

use proptest::prelude::*;

use crate::algebra::{CoreHlc, HlcStamp, JoinSemilattice, ValueLocator};
use crate::crystal::{
    BaseEntry, CountSummary, CrystalRegistry, CrystalWrite, DecayNamespace, DecayTopK, InlineKey,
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
        let t0 = rng.next_f64_unit() * (86_400.0 * 30.0);
        let stamp = hlc.next(i + 1);
        let loc = ValueLocator::new(0, i * 64);
        crystal.insert(s0, t0, stamp, loc);
        raw_items.push((s0, t0, stamp, loc));
    }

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
            let rel_err = (ns.score_at(f.rank, now) - b.0).abs() / b.0.max(1e-300);
            assert!(rel_err < 1e-12, "score_at rel_err={rel_err} too large");
        }
    }

    // 10-year span precision test with periodic rebasing (120 monthly rebases).
    let mut long_ns = DecayNamespace::from_half_life(86_400.0, 0.0);
    let month_secs = 30.4375 * 86_400.0;
    let mut keys = Vec::new();

    for month in 0..120u64 {
        let base_t = month as f64 * month_secs;
        long_ns.rebase(base_t, &mut keys);
        let k_low = long_ns.rank_key(1.0, base_t + 100.0);
        let k_high = long_ns.rank_key(1.0 + 1e-9, base_t + 100.0);
        assert!(k_low < k_high, "precision lost at month {month} (t={base_t})");
        keys.push(k_low);
        keys.push(k_high);
    }
    for pair in keys.as_chunks::<2>().0 {
        assert!(pair[0] < pair[1], "order lost after 10 years of rebasing");
    }

    // Explicit lambda change re-ranks cleanly.
    let mut rerank_ns = ns;
    let new_lambda = std::f64::consts::LN_2 / 3600.0;
    let reranked =
        rerank_ns.rerank_with_new_lambda(new_lambda, 86_400.0 * 30.0, raw_items.iter().copied());
    let mut new_crystal = DecayTopK::<10>::new(rerank_ns);
    for ((rk, st, loc), &(s0, t0, _, _)) in reranked.into_iter().zip(raw_items.iter()) {
        new_crystal.insert_ranked(rk, s0, t0, st, loc);
    }
    let baseline_new = naive_decay_topk(&raw_items, new_lambda, 86_400.0 * 30.0, 10);
    for (f, b) in new_crystal.top_k().iter().zip(baseline_new.iter()) {
        assert_eq!(f.locator, b.2);
    }
}

#[test]
fn property_a2_crystal_semilattice_axioms() {
    let mut rng = Rng::new(0xC215_7A15);
    let gen_top = |rng: &mut Rng| -> TopKSummary<4, 8> {
        let mut s = TopKSummary::<4, 8>::bottom();
        for _ in 0..(rng.next_u64() % 10) {
            let sc = rng.next_u64() % 20 + 1;
            let st = HlcStamp::new(rng.next_u64() % 20 + 1, 0);
            let loc = ValueLocator::new(0, sc);
            let k = format!("k{}", rng.next_u64() % 15);
            s.insert_item(TopKItem {
                score: sc,
                stamp: st,
                locator: loc,
                key: InlineKey::from_slice(k.as_bytes()),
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

/// Regression test: 350-step write/overwrite/delete stress specifically forcing
/// overflow-buffer underflow + fallback recompute + rebuild-from-base & snapshot checks.
#[test]
fn regression_a2_350_step_underflow_and_rebuild() {
    let mut rng = Rng::new(0x5EED_C215_7A15);
    let mut hlc = CoreHlc::new(0);
    let prefix = b"agent:alpha:";
    let decay_ns = DecayNamespace::from_half_life(3600.0, 0.0);

    let mut registry = CrystalRegistry::new();
    let mut base_state: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
    let mut wal_log: Vec<BaseEntry> = Vec::new();

    let key_space = 40usize;
    let fields = [
        b"goal".as_slice(),
        b"mood".as_slice(),
        b"plan".as_slice(),
        b"note".as_slice(),
    ];

    let snapshot_capture_step = 150usize;
    let mut captured_snap_stamp = HlcStamp::ZERO;
    let mut captured_snap_base: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();

    for step in 1..=350usize {
        let (key, is_delete) = if (200..240).contains(&step) {
            if let Some(c) = registry.get(prefix) {
                if let Some(top) = c.top_ranked.as_deref().and_then(|t| t.top_k().first()) {
                    (top.key.as_bytes().to_vec(), true)
                } else {
                    (
                        format!("agent:alpha:k{:02}", rng.next_u64() as usize % key_space)
                            .into_bytes(),
                        false,
                    )
                }
            } else {
                (
                    format!("agent:alpha:k{:02}", rng.next_u64() as usize % key_space)
                        .into_bytes(),
                    false,
                )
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
            decay_meta: None,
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

        let c = registry.get(prefix).expect("prefix registered");
        assert_eq!(c.count.live() as usize, live_after);

        let mut live_vec: Vec<&BaseEntry> = base_state.values().filter(|e| !e.is_delete).collect();
        live_vec.sort_by(|a, b| {
            (
                b.stamp.as_u64(),
                b.locator.0,
                InlineKey::from_slice(&b.key),
            )
                .cmp(&(
                    a.stamp.as_u64(),
                    a.locator.0,
                    InlineKey::from_slice(&a.key),
                ))
        });
        let exp_recent: Vec<InlineKey> = live_vec
            .iter()
            .take(10)
            .map(|e| InlineKey::from_slice(&e.key))
            .collect();
        let got_recent: Vec<InlineKey> = c
            .top_recent
            .as_deref()
            .unwrap()
            .top_k()
            .iter()
            .map(|it| it.key)
            .collect();
        assert_eq!(got_recent, exp_recent, "top_recent mismatch at step {step}");

        live_vec.sort_by(|a, b| {
            (
                b.rank_metric.unwrap_or(0),
                b.stamp.as_u64(),
                b.locator.0,
                InlineKey::from_slice(&b.key),
            )
                .cmp(&(
                    a.rank_metric.unwrap_or(0),
                    a.stamp.as_u64(),
                    a.locator.0,
                    InlineKey::from_slice(&a.key),
                ))
        });
        let exp_ranked: Vec<InlineKey> = live_vec
            .iter()
            .take(10)
            .map(|e| InlineKey::from_slice(&e.key))
            .collect();
        let got_ranked: Vec<InlineKey> = c
            .top_ranked
            .as_deref()
            .unwrap()
            .top_k()
            .iter()
            .map(|it| it.key)
            .collect();
        assert_eq!(got_ranked, exp_ranked, "top_ranked mismatch at step {step}");

        let exp_max = exp_ranked.first().copied();
        let got_max = c
            .max_by
            .as_deref()
            .unwrap()
            .top_k()
            .first()
            .map(|it| it.key);
        assert_eq!(got_max, exp_max, "max_by mismatch at step {step}");

        let mut exp_fields = LatestPerFieldSummary::bottom();
        for w in &wal_log {
            if let Some(ref f) = w.field {
                exp_fields.apply_in_place(f, w.stamp, w.locator, w.is_delete);
            }
        }
        assert_eq!(c.latest_per_field.as_deref().unwrap(), &exp_fields);

        for e in &wal_log {
            if !e.is_delete {
                assert!(c.seen_set.as_deref().unwrap().may_contain(&e.key));
            }
        }

        if step == snapshot_capture_step {
            captured_snap_stamp = stamp;
            captured_snap_base = base_state.clone();
        }
    }

    let final_c = registry.get(prefix).unwrap();
    assert!(
        final_c.recompute_count > 0,
        "expected overflow-buffer underflow recompute path to be exercised"
    );

    // Rebuild-from-base equivalence check.
    let base_vec: Vec<BaseEntry> = base_state.values().cloned().collect();
    let recovered = CrystalRegistry::rebuild_from_base(prefix, &base_vec, None);
    assert_eq!(
        recovered.top_recent.as_deref().unwrap().top_k(),
        final_c.top_recent.as_deref().unwrap().top_k()
    );
    assert_eq!(
        recovered.top_ranked.as_deref().unwrap().top_k(),
        final_c.top_ranked.as_deref().unwrap().top_k()
    );
    assert_eq!(
        recovered.max_by.as_deref().unwrap().top_k(),
        final_c.max_by.as_deref().unwrap().top_k()
    );
    assert_eq!(recovered.count.live(), final_c.count.live());

    // Snapshot-at-HlcStamp equivalence check.
    let snap_vec: Vec<BaseEntry> = captured_snap_base.values().cloned().collect();
    let snap_c = CrystalRegistry::rebuild_from_base(prefix, &snap_vec, Some(captured_snap_stamp));
    let expected_snap_live = captured_snap_base.values().filter(|e| !e.is_delete).count() as u64;
    assert_eq!(snap_c.count.live(), expected_snap_live);
    assert_eq!(
        RankKey(snap_c.top_ranked.as_deref().unwrap().top_k()[0].score).0,
        captured_snap_base
            .values()
            .filter(|e| !e.is_delete)
            .filter_map(|e| e.rank_metric)
            .max()
            .unwrap()
    );
}

#[derive(Clone, Debug)]
enum Op {
    Put { key_id: u8, score: u16, field_id: u8 },
    Delete { key_id: u8, field_id: u8 },
    SnapshotCheck,
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        6 => (0u8..28, 1u16..1000, 0u8..4).prop_map(|(key_id, score, field_id)| Op::Put { key_id, score, field_id }),
        3 => (0u8..28, 0u8..4).prop_map(|(key_id, field_id)| Op::Delete { key_id, field_id }),
        1 => Just(Op::SnapshotCheck),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 10_000,
        max_shrink_iters: 256,
        .. ProptestConfig::default()
    })]

    /// 10,000-case proptest proving crystal-vs-recompute equivalence across arbitrary
    /// write/overwrite/delete/snapshot interleavings.
    #[test]
    fn proptest_a2_crystal_vs_recompute_10k_cases(ops in prop::collection::vec(arb_op(), 1..48)) {
        let prefix = b"ag:p:";
        let fields = [b"f0".as_slice(), b"f1".as_slice(), b"f2".as_slice(), b"f3".as_slice()];
        let mut hlc = CoreHlc::new(0);
        let mut reg = CrystalRegistry::new();
        let mut base: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
        let mut snapshots: Vec<(HlcStamp, Vec<BaseEntry>)> = Vec::new();

        for (step, op) in ops.into_iter().enumerate() {
            match op {
                Op::Put { key_id, score, field_id } => {
                    let key = format!("ag:p:k{:02}", key_id).into_bytes();
                    let stamp = hlc.next((step as u64) + 1);
                    let loc = ValueLocator::new(0, (step as u64) + 1);
                    let field = fields[field_id as usize];
                    let existed = base.get(&key).is_some_and(|e| !e.is_delete);
                    let entry = BaseEntry {
                        key: key.clone(),
                        stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: Some(score as u64),
                        field: Some(field.to_vec()),
                        decay_meta: None,
                    };
                    base.insert(key.clone(), entry);
                    let live_after = base.values().filter(|e| !e.is_delete).count();
                    let w = CrystalWrite {
                        key: &key,
                        prefix,
                        value: b"v",
                        stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: Some(score as u64),
                        field: Some(field),
                    };
                    reg.apply_write(&w, existed, live_after, || base.values().cloned().collect());
                }
                Op::Delete { key_id, field_id } => {
                    let key = format!("ag:p:k{:02}", key_id).into_bytes();
                    let stamp = hlc.next((step as u64) + 1);
                    let loc = ValueLocator::new(0, (step as u64) + 1);
                    let field = fields[field_id as usize];
                    let existed = base.get(&key).is_some_and(|e| !e.is_delete);
                    let entry = BaseEntry {
                        key: key.clone(),
                        stamp,
                        locator: loc,
                        is_delete: true,
                        rank_metric: None,
                        field: Some(field.to_vec()),
                        decay_meta: None,
                    };
                    base.insert(key.clone(), entry);
                    let live_after = base.values().filter(|e| !e.is_delete).count();
                    let w = CrystalWrite {
                        key: &key,
                        prefix,
                        value: &[],
                        stamp,
                        locator: loc,
                        is_delete: true,
                        rank_metric: None,
                        field: Some(field),
                    };
                    reg.apply_write(&w, existed, live_after, || base.values().cloned().collect());
                }
                Op::SnapshotCheck => {
                    let snap_stamp = HlcStamp::new((step as u64) + 1, 0);
                    snapshots.push((snap_stamp, base.values().cloned().collect()));
                }
            }
        }

        // Verify live crystal equals scratch rebuild-from-base on every view.
        if let Some(live) = reg.get(prefix) {
            let base_vec: Vec<BaseEntry> = base.values().cloned().collect();
            let scratch = CrystalRegistry::rebuild_from_base(prefix, &base_vec, None);
            prop_assert_eq!(live.count.live(), scratch.count.live());
            prop_assert_eq!(
                live.top_recent.as_deref().unwrap().top_k(),
                scratch.top_recent.as_deref().unwrap().top_k()
            );
            prop_assert_eq!(
                live.top_ranked.as_deref().unwrap().top_k(),
                scratch.top_ranked.as_deref().unwrap().top_k()
            );
            prop_assert_eq!(
                live.max_by.as_deref().unwrap().top_k(),
                scratch.max_by.as_deref().unwrap().top_k()
            );
            // SeenSet: every currently live key must be present (0 false negatives).
            for e in &base_vec {
                if !e.is_delete {
                    prop_assert!(live.seen_set.as_deref().unwrap().may_contain(&e.key));
                }
            }
        }

        // Verify every captured snapshot matches rebuild_from_base(..., Some(snap_stamp)).
        for (snap_ts, snap_base) in snapshots {
            let sc = CrystalRegistry::rebuild_from_base(prefix, &snap_base, Some(snap_ts));
            let exp_live = snap_base
                .iter()
                .filter(|e| e.stamp <= snap_ts && !e.is_delete)
                .count() as u64;
            prop_assert_eq!(sc.count.live(), exp_live);
        }
    }
}

/// Version 0.1.0 wrote checkpoints with top lists for ordered keys, and with lists of agents
/// that had lost entries.
#[test]
fn lists_from_older_checkpoints_are_dropped_or_repaired() {
    let agent = b"ag:000001:";
    let mut old = CrystalRegistry::new();
    old.register_prefix(b"kv:", crate::crystal::CrystalMask::ALL);
    let mut base = Vec::new();
    for i in 1..=30u64 {
        let e = BaseEntry {
            key: format!("ag:000001:m{i:010}").into_bytes(),
            stamp: HlcStamp::new(i, 0),
            locator: ValueLocator::new(0, i),
            is_delete: false,
            rank_metric: Some(7),
            field: None,
            decay_meta: None,
        };
        let w = |key, prefix| CrystalWrite {
            key,
            prefix,
            value: &[],
            stamp: e.stamp,
            locator: e.locator,
            is_delete: false,
            rank_metric: e.rank_metric,
            field: None,
        };
        old.apply_write(&w(b"some key", b"kv:"), false, 0, Vec::new);
        // The count goes up, but the entries get lost, as they did.
        old.apply_write(&w(&e.key, agent), false, 0, Vec::new);
        base.push(e);
    }
    old.lose_top_lists(agent);
    assert!(old.get(b"kv:").unwrap().top_recent.is_some());
    assert!(old.get(agent).unwrap().top_recent.as_deref().unwrap().is_empty());

    let mut bytes = Vec::new();
    old.encode_snapshot_into(&mut bytes);
    let (mut new, used) = CrystalRegistry::decode_snapshot(&bytes).unwrap();
    assert_eq!(used, bytes.len());
    let kv = new.get(b"kv:").unwrap();
    assert!(kv.top_recent.is_none() && kv.top_ranked.is_none() && kv.max_by.is_none());
    assert_eq!(kv.count.live(), 30);

    new.finish_replay(Default::default(), || Box::new(base.iter().map(std::borrow::Cow::Borrowed)));
    let want = CrystalRegistry::rebuild_from_base(agent, &base, None);
    let got = new.get(agent).unwrap();
    assert_eq!(got.top_recent.as_deref().unwrap().top_k(), want.top_recent.as_deref().unwrap().top_k());
    assert_eq!(got.top_ranked.as_deref().unwrap().top_k(), want.top_ranked.as_deref().unwrap().top_k());
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 2_000, .. ProptestConfig::default() })]

    /// Few ranks, so nearly everything ties, and few enough keys that lists run short. The
    /// lists have to match a plain sort, whether scans happen at once or after a replay.
    #[test]
    fn tied_ranks_keep_lists_exact(
        ops in prop::collection::vec((0u8..40, 1u64..4, prop::bool::weighted(0.4)), 1..160),
    ) {
        let prefix = b"ag:000001:";
        let mut live = CrystalRegistry::new();
        let mut replayed = CrystalRegistry::new();
        let mut base: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
        let check = |reg: &CrystalRegistry, base: &BTreeMap<Vec<u8>, BaseEntry>| {
            let c = reg.get(prefix).unwrap();
            let mut all: Vec<_> = base.values().filter(|e| !e.is_delete).collect();
            all.sort_by_key(|e| std::cmp::Reverse(e.stamp));
            let want: Vec<_> = all.iter().take(10).map(|e| e.stamp).collect();
            let got: Vec<_> = c.top_recent.as_deref().unwrap().top_k().iter().map(|i| i.stamp).collect();
            assert_eq!(got, want);
            all.sort_by_key(|e| std::cmp::Reverse((e.rank_metric, e.stamp)));
            let want: Vec<_> = all.iter().take(10).map(|e| e.stamp).collect();
            let got: Vec<_> = c.top_ranked.as_deref().unwrap().top_k().iter().map(|i| i.stamp).collect();
            assert_eq!(got, want);
            let got = c.max_by.as_deref().unwrap().top_k().first().map(|i| i.stamp);
            assert_eq!(got, want.first().copied());
        };
        for (step, (id, rank, is_delete)) in ops.into_iter().enumerate() {
            let e = BaseEntry {
                key: format!("ag:000001:m{id:010}").into_bytes(),
                stamp: HlcStamp::new(step as u64 + 1, 0),
                locator: ValueLocator::new(0, step as u64 + 1),
                is_delete,
                rank_metric: (!is_delete).then_some(rank),
                field: None,
                decay_meta: None,
            };
            let existed = base.insert(e.key.clone(), e.clone()).is_some_and(|old| !old.is_delete);
            let w = CrystalWrite {
                key: &e.key,
                prefix,
                value: &[],
                stamp: e.stamp,
                locator: e.locator,
                is_delete,
                rank_metric: e.rank_metric,
                field: None,
            };
            live.apply_counted(&w, existed, || base.values().cloned().collect());
            replayed.replay_write(&w, existed);
            check(&live, &base);
        }
        replayed.finish_replay(Default::default(), || Box::new(base.values().map(std::borrow::Cow::Borrowed)));
        check(&replayed, &base);
    }
}

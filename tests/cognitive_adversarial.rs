//! Adversarial public-API tests for Kiban-Omega cognitive retrieval correctness.
//!
//! Covers:
//! 1. Supersession & bitemporal versioning (`fact_key`, out-of-order writes, time-travel, PPR bridges)
//! 2. Namespace isolation (`agent_id`, `format_agent_prefix` wraparound, `put_key` `\x00cog:` boundary)
//! 3. Persistence after reopen (persisted core vs. in-memory-only cognitive APIs, compaction, corrupt records)
//! 4. Retrieval with near duplicates (exact ties, f16 collapse, spam crowding, recenter boundary, feedback)
//! 5. Deletion where supported (lower-level indexes + WAL sidecar gap at facade level)
//!
//! Tests prefixed with `gap_` deterministically reproduce currently observed gaps/bugs so the
//! suite passes honestly and flags what should flip when fixed.

use std::collections::{HashMap, HashSet};
use std::io::ErrorKind;
use std::sync::Arc;

use kiban_omega::cognitive::{
    Bitemporal, CognitiveHit, CognitiveRecord, HybridWeights, TimeTravel,
};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::session_burst::DEFAULT_SESSION_GAP_SECS;
use kiban_omega::retrieval::{
    AbstentionDecision, ConstraintSchema, HippoRagGraph, PredicateRule, Reason, SeismicIndex,
    TypedCoverageConfig,
};
use kiban_omega::sim::SimBackend;
use kiban_omega::vector::{HyperbolicConfig, HyperbolicIndex, TurboQuantConfig, TurboQuantIndex};

fn test_opts() -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes: 2,
        enable_parity: false,
        arena_capacity: 512 * 1024,
        sieve_cache_bytes: 8 * 1024,
        ..KibanOmegaOptions::default()
    }
}

fn open_sim(backend: Arc<SimBackend>) -> KibanOmega<SimBackend> {
    KibanOmega::open_with_backend(backend, test_opts()).expect("open_with_backend failed")
}

fn one_hot(dim: usize, idx: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[idx % dim] = 1.0;
    v
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

fn hit_flag(hits: &[CognitiveHit], id: MemoryId) -> Option<bool> {
    hits.iter()
        .find(|h| h.memory_id == id)
        .map(|h| h.superseded)
}

fn hit_graph_score(hits: &[CognitiveHit], id: MemoryId) -> f32 {
    hits.iter()
        .find(|h| h.memory_id == id)
        .map(|h| h.graph_score)
        .unwrap_or(0.0)
}

fn view_sorted(hits: &[CognitiveHit]) -> Vec<(MemoryId, bool)> {
    let mut out: Vec<(MemoryId, bool)> = hits.iter().map(|h| (h.memory_id, h.superseded)).collect();
    out.sort_by_key(|&(id, _)| id.0);
    out
}

fn xorshift_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
}

// ============================================================================
// 1. Supersession & bitemporal correctness
// ============================================================================

#[test]
fn supersession_normalizes_fact_key_and_survives_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 1;
    let emb = one_hot(16, 0);

    let (v1, _) = db
        .put_memory_cognitive(
            agent,
            "User lives in Berlin",
            &emb,
            &["Berlin"],
            1e-9,
            1.0,
            100.0,
            Some("  User_City  "),
        )
        .unwrap();
    let (v2, _) = db
        .put_memory_cognitive(
            agent,
            "User lives in Tokyo",
            &emb,
            &["Tokyo"],
            1e-9,
            1.0,
            200.0,
            Some("user_city"),
        )
        .unwrap();
    let (v3, _) = db
        .put_memory_cognitive(
            agent,
            "User lives in Lisbon",
            &emb,
            &["Lisbon"],
            1e-9,
            1.0,
            300.0,
            Some("USER_CITY"),
        )
        .unwrap();
    // Blank/whitespace fact keys normalize to None and must not supersede each other.
    let (blank1, _) = db
        .put_memory_cognitive(
            agent,
            "User favorite snack pretzels",
            &emb,
            &[],
            1e-9,
            1.0,
            310.0,
            Some("   "),
        )
        .unwrap();
    let (blank2, _) = db
        .put_memory_cognitive(
            agent,
            "User favorite snack olives",
            &emb,
            &[],
            1e-9,
            1.0,
            320.0,
            Some(""),
        )
        .unwrap();
    // Distinct punctuation creates a separate fact key chain.
    let (dash_key, _) = db
        .put_memory_cognitive(
            agent,
            "User backup city Oslo",
            &emb,
            &["Oslo"],
            1e-9,
            1.0,
            330.0,
            Some("user-city"),
        )
        .unwrap();

    db.sync_all().unwrap();

    let check = |engine: &KibanOmega<SimBackend>| {
        let hits = engine.search_cognitive(
            agent,
            "User lives",
            &emb,
            400.0,
            10,
            HybridWeights::default(),
        );
        assert_eq!(hit_flag(&hits, v1), Some(true));
        assert_eq!(hit_flag(&hits, v2), Some(true));
        assert_eq!(hit_flag(&hits, v3), Some(false));
        assert_eq!(hit_flag(&hits, blank1), Some(false));
        assert_eq!(hit_flag(&hits, blank2), Some(false));
        assert_eq!(hit_flag(&hits, dash_key), Some(false));
        assert_eq!(hits[0].memory_id, v3);
    };

    check(&db);
    drop(db);
    let reopened = open_sim(backend);
    check(&reopened);
}

#[test]
fn supersession_out_of_order_and_retroactive_bitemporal_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 2;
    let emb = one_hot(16, 1);
    let bt = |vf: f64, tx: f64| Bitemporal {
        valid_from: vf,
        valid_to: f64::INFINITY,
        tx_time: tx,
    };

    // Intentionally insert out of valid_from and tx_time order.
    let (bob, _) = db
        .put_memory_bitemporal(
            agent,
            "Bob is CEO",
            &emb,
            &[],
            1e-9,
            1.0,
            250.0,
            Some("ceo"),
            bt(200.0, 250.0),
        )
        .unwrap();
    let (alice, _) = db
        .put_memory_bitemporal(
            agent,
            "Alice is CEO",
            &emb,
            &[],
            1e-9,
            1.0,
            100.0,
            Some("ceo"),
            bt(100.0, 100.0),
        )
        .unwrap();
    let (carol, _) = db
        .put_memory_bitemporal(
            agent,
            "Carol is CEO",
            &emb,
            &[],
            1e-9,
            1.0,
            300.0,
            Some("ceo"),
            bt(150.0, 300.0),
        )
        .unwrap();

    db.sync_all().unwrap();

    let assert_views = |engine: &KibanOmega<SimBackend>| {
        let query = |tt: TimeTravel| {
            view_sorted(&engine.search_cognitive_time_travel(
                agent,
                "CEO",
                &emb,
                1000.0,
                10,
                HybridWeights::default(),
                tt,
            ))
        };

        let mut expected_default = vec![(alice, true), (bob, false), (carol, true)];
        expected_default.sort_by_key(|&(id, _)| id.0);
        assert_eq!(query(TimeTravel::default()), expected_default);

        // as_of_valid
        assert_eq!(
            query(TimeTravel {
                as_of_valid: Some(120.0),
                ..Default::default()
            }),
            vec![(alice, false)]
        );
        let mut exp_170 = vec![(alice, true), (carol, false)];
        exp_170.sort_by_key(|&(id, _)| id.0);
        assert_eq!(
            query(TimeTravel {
                as_of_valid: Some(170.0),
                ..Default::default()
            }),
            exp_170
        );

        // as_of_valid + as_of_tx
        assert!(
            query(TimeTravel {
                as_of_valid: Some(170.0),
                as_of_tx: Some(50.0),
                ..Default::default()
            })
            .is_empty()
        );
        assert_eq!(
            query(TimeTravel {
                as_of_valid: Some(220.0),
                as_of_tx: Some(230.0),
                ..Default::default()
            }),
            vec![(alice, false)]
        );
        assert_eq!(
            query(TimeTravel {
                as_of_valid: Some(170.0),
                as_of_tx: Some(260.0),
                ..Default::default()
            }),
            vec![(alice, false)]
        );
        assert_eq!(
            query(TimeTravel {
                as_of_valid: Some(170.0),
                as_of_tx: Some(310.0),
                ..Default::default()
            }),
            exp_170
        );

        // valid_between
        let mut exp_between = vec![(alice, false), (carol, false)];
        exp_between.sort_by_key(|&(id, _)| id.0);
        assert_eq!(
            query(TimeTravel {
                valid_between: Some((120.0, 180.0)),
                ..Default::default()
            }),
            exp_between
        );
    };

    assert_views(&db);
    drop(db);
    let reopened = open_sim(backend);
    assert_views(&reopened);
}

#[test]
fn supersession_rejects_nan_and_inverted_intervals() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let emb = one_hot(8, 0);

    let bad = [
        Bitemporal {
            valid_from: 20.0,
            valid_to: 10.0,
            tx_time: 10.0,
        },
        Bitemporal {
            valid_from: f64::NAN,
            valid_to: 10.0,
            tx_time: 10.0,
        },
        Bitemporal {
            valid_from: 10.0,
            valid_to: f64::NAN,
            tx_time: 10.0,
        },
        Bitemporal {
            valid_from: 10.0,
            valid_to: 20.0,
            tx_time: f64::NAN,
        },
    ];
    for bt in bad {
        let err = db
            .put_memory_bitemporal(1, "bad fact", &emb, &[], 1e-9, 1.0, 10.0, Some("k"), bt)
            .expect_err("expected InvalidInput");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn gap_empty_and_expired_interval_supersedes_open_ended_in_default_view() {
    // GAP: `put_memory_bitemporal` accepts empty half-open intervals `[t, t)` (`valid_from == valid_to`),
    // and `version_key` ignores `valid_to`. An empty or already-expired version therefore supersedes
    // an open-ended live fact in `TimeTravel::default()` even though it is not valid at `now_t`.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 3;
    let emb = one_hot(16, 2);

    let (live, _) = db
        .put_memory_bitemporal(
            agent,
            "Alice is CEO",
            &emb,
            &[],
            1e-9,
            1.0,
            100.0,
            Some("ceo"),
            Bitemporal {
                valid_from: 100.0,
                valid_to: f64::INFINITY,
                tx_time: 100.0,
            },
        )
        .unwrap();
    let (empty_iv, _) = db
        .put_memory_bitemporal(
            agent,
            "Ghost CEO empty interval",
            &emb,
            &[],
            1e-9,
            1.0,
            200.0,
            Some("ceo"),
            Bitemporal {
                valid_from: 500.0,
                valid_to: 500.0,
                tx_time: 200.0,
            },
        )
        .unwrap();

    // Empty interval is invisible at valid time 500.0 and 499.9.
    let at_500 = db.search_cognitive_time_travel(
        agent,
        "CEO",
        &emb,
        1000.0,
        10,
        HybridWeights::default(),
        TimeTravel {
            as_of_valid: Some(500.0),
            ..Default::default()
        },
    );
    assert_eq!(hit_flag(&at_500, empty_iv), None);
    assert_eq!(hit_flag(&at_500, live), Some(false));

    // Observed gap: in the default view, the empty interval wins and supersedes `live`.
    let default_hits =
        db.search_cognitive(agent, "CEO", &emb, 1000.0, 10, HybridWeights::default());
    assert_eq!(hit_flag(&default_hits, empty_iv), Some(false));
    assert_eq!(hit_flag(&default_hits, live), Some(true));

    // Same issue for an already-expired interval [600, 601) queried at now_t = 1000.0.
    let (expired, _) = db
        .put_memory_bitemporal(
            agent,
            "Interim CEO expired",
            &emb,
            &[],
            1e-9,
            1.0,
            600.0,
            Some("ceo"),
            Bitemporal {
                valid_from: 600.0,
                valid_to: 601.0,
                tx_time: 600.0,
            },
        )
        .unwrap();
    let default_after =
        db.search_cognitive(agent, "CEO", &emb, 1000.0, 10, HybridWeights::default());
    assert_eq!(hit_flag(&default_after, expired), Some(false));
    assert_eq!(hit_flag(&default_after, live), Some(true));
}

#[test]
fn valid_between_respects_exclusive_valid_to() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 4;
    let emb = one_hot(16, 3);

    let (id, _) = db
        .put_memory_bitemporal(
            agent,
            "Promo CEO discount",
            &emb,
            &[],
            1e-9,
            1.0,
            100.0,
            None,
            Bitemporal {
                valid_from: 100.0,
                valid_to: 200.0,
                tx_time: 100.0,
            },
        )
        .unwrap();

    let at_end = db.search_cognitive_time_travel(
        agent,
        "CEO",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        TimeTravel {
            as_of_valid: Some(200.0),
            ..Default::default()
        },
    );
    assert!(at_end.is_empty());

    let between = db.search_cognitive_time_travel(
        agent,
        "CEO",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        TimeTravel {
            valid_between: Some((200.0, 300.0)),
            ..Default::default()
        },
    );
    assert_eq!(hit_flag(&between, id), None);
}

#[test]
fn gap_time_travel_lexical_filter_happens_after_top_cand_k() {
    // GAP: `SeismicIndex::search` truncates to `cand_k` (`max(k*6, 32) * 4 = 128` for `k = 1`)
    // before time-travel visibility filtering. 150 invisible newer docs with higher BM25 crowd
    // out the single visible historical doc completely.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 5;

    let (old_id, _) = db
        .put_memory_bitemporal(
            agent,
            "quarterly report alpha",
            &[],
            &[],
            1e-9,
            1.0,
            10.0,
            None,
            Bitemporal::point(10.0),
        )
        .unwrap();
    for i in 0..150 {
        db.put_memory_bitemporal(
            agent,
            "quarterly quarterly quarterly report report alpha alpha",
            &[],
            &[],
            1e-9,
            1.0,
            100.0 + i as f64,
            None,
            Bitemporal::point(100.0 + i as f64),
        )
        .unwrap();
    }
    db.seal_cognitive_index(agent);

    let lex_only = HybridWeights {
        semantic: 0.0,
        lexical: 1.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };
    let hits = db.search_cognitive_time_travel(
        agent,
        "quarterly report alpha",
        &[],
        500.0,
        1,
        lex_only,
        TimeTravel {
            as_of_tx: Some(10.0),
            ..Default::default()
        },
    );
    assert!(
        !hits.iter().any(|h| h.memory_id == old_id),
        "expected gap: historical doc dropped behind 150 invisible newer BM25 hits"
    );
    assert!(hits.is_empty());
}

#[test]
fn gap_supersession_flood_crowds_active_version_out_of_lexical_pool() {
    // GAP: Under default view, superseded versions are NOT excluded from lexical/semantic candidate
    // pools; they are only penalized by `supersede_penalty` after `cand_k` truncation.
    // With 80 superseded versions carrying repeated matching terms, the active version is evicted
    // from the lexical-only `cand_k = 32` pool for `k = 5`.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 6;

    for i in 0..80 {
        db.put_memory_cognitive(
            agent,
            "status status status deploy deploy green",
            &[],
            &[],
            1e-9,
            1.0,
            1.0 + i as f64,
            Some("deploy_status"),
        )
        .unwrap();
    }
    let (active, _) = db
        .put_memory_cognitive(
            agent,
            "status deploy green",
            &[],
            &[],
            1e-9,
            1.0,
            200.0,
            Some("deploy_status"),
        )
        .unwrap();
    db.seal_cognitive_index(agent);

    let lex_only = HybridWeights {
        semantic: 0.0,
        lexical: 1.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };
    let hits = db.search_cognitive(agent, "status deploy green", &[], 200.0, 5, lex_only);
    assert_eq!(hits.len(), 5);
    assert!(
        hits.iter().all(|h| h.superseded),
        "expected gap: all top-5 hits are superseded when 80 superseded versions dominate BM25 cand_k"
    );
    assert!(hit_flag(&hits, active).is_none());
}

#[test]
fn supersession_ppr_blocks_superseded_and_future_bridges_across_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 8;
    let t1 = 100.0;
    let t2 = 200.0;

    let (_hub, _) = db
        .put_memory_bitemporal(
            agent,
            "Alpha hub Bridge",
            &[],
            &["Alpha", "Bridge"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        )
        .unwrap();
    let (gamma, _) = db
        .put_memory_bitemporal(
            agent,
            "Gamma target",
            &[],
            &["Gamma"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        )
        .unwrap();
    let (delta, _) = db
        .put_memory_bitemporal(
            agent,
            "Delta target",
            &[],
            &["Delta"],
            1e-9,
            1.0,
            t1,
            None,
            Bitemporal::point(t1),
        )
        .unwrap();
    let (_route_v1, _) = db
        .put_memory_bitemporal(
            agent,
            "Bridge routes to Gamma",
            &[],
            &["Bridge", "Gamma"],
            1e-9,
            1.0,
            t1,
            Some("route"),
            Bitemporal::point(t1),
        )
        .unwrap();
    let (_route_v2, _) = db
        .put_memory_bitemporal(
            agent,
            "Bridge routes to Delta",
            &[],
            &["Bridge", "Delta"],
            1e-9,
            1.0,
            t2,
            Some("route"),
            Bitemporal::point(t2),
        )
        .unwrap();
    db.sync_all().unwrap();

    let graph_only = HybridWeights {
        semantic: 0.0,
        lexical: 0.0,
        graph: 1.0,
        temporal: 0.0,
        ..Default::default()
    };
    let check = |engine: &KibanOmega<SimBackend>| {
        let at_t1 = engine.search_cognitive_time_travel(
            agent,
            "Alpha",
            &[],
            t2,
            10,
            graph_only,
            TimeTravel {
                as_of_tx: Some(t1),
                ..Default::default()
            },
        );
        assert!(hit_graph_score(&at_t1, gamma) > 0.0);
        assert_eq!(hit_graph_score(&at_t1, delta), 0.0);

        let at_t2 = engine.search_cognitive_time_travel(
            agent,
            "Alpha",
            &[],
            t2,
            10,
            graph_only,
            TimeTravel {
                as_of_tx: Some(t2),
                ..Default::default()
            },
        );
        assert!(hit_graph_score(&at_t2, delta) > 0.0);
        assert_eq!(hit_graph_score(&at_t2, gamma), 0.0);
    };

    check(&db);
    drop(db);
    let reopened = open_sim(backend);
    check(&reopened);
}

#[test]
fn gap_equal_tx_valid_t0_tie_break_differs_after_reopen() {
    // GAP: `db.rs` sorts recovered `CognitiveRecord`s by `(tx_time, t0)` only (not `slot` or
    // `MemoryId`), and iterates ordered shards in hash order. When multiple versions of the same
    // `fact_key` share identical `(valid_from, tx_time, t0)`, the winning version can flip on reopen.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 9;
    let emb = one_hot(16, 4);
    let bt = Bitemporal {
        valid_from: 50.0,
        valid_to: f64::INFINITY,
        tx_time: 50.0,
    };

    let mut ids = Vec::new();
    for i in 0..24 {
        let (id, _) = db
            .put_memory_bitemporal(
                agent,
                &format!("tied fact version {i}"),
                &emb,
                &[],
                1e-9,
                1.0,
                50.0,
                Some("tie"),
                bt,
            )
            .unwrap();
        ids.push(id);
    }
    db.sync_all().unwrap();

    let winner_before = db
        .search_cognitive(
            agent,
            "tied fact",
            &emb,
            100.0,
            30,
            HybridWeights::default(),
        )
        .into_iter()
        .find(|h| !h.superseded)
        .unwrap()
        .memory_id;
    assert_eq!(winner_before, *ids.last().unwrap());

    drop(db);
    let reopened = open_sim(backend);
    let winner_after = reopened
        .search_cognitive(
            agent,
            "tied fact",
            &emb,
            100.0,
            30,
            HybridWeights::default(),
        )
        .into_iter()
        .find(|h| !h.superseded)
        .unwrap()
        .memory_id;
    assert_ne!(
        winner_before, winner_after,
        "expected gap: shard-hash replay order flips winner among equal (valid_from, tx_time, t0) versions"
    );
}

// ============================================================================
// 2. Namespace isolation
// ============================================================================

#[test]
fn agent_namespace_isolation_across_all_cognitive_apis() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let a1 = 10u32;
    let a2 = 20u32;
    let ghost = 999u32;
    let emb = one_hot(16, 5);
    let mut emb_alt = vec![0.0f32; 16];
    emb_alt[5] = 0.8;
    emb_alt[6] = 0.6;

    let (a1_m1, _) = db
        .put_memory_cognitive(
            a1,
            "Project Helios secret vault key",
            &emb,
            &["Helios", "Vault"],
            1e-9,
            1.0,
            100.0,
            Some("shared_key"),
        )
        .unwrap();
    let (a1_m2, _) = db
        .put_memory_cognitive(
            a1,
            "Vault connects to Polaris",
            &emb_alt,
            &["Vault", "Polaris"],
            1e-9,
            1.0,
            110.0,
            None,
        )
        .unwrap();
    let (a2_m1, _) = db
        .put_memory_cognitive(
            a2,
            "Project Helios public brochure",
            &emb,
            &["Helios"],
            1e-9,
            1.0,
            200.0,
            Some("shared_key"),
        )
        .unwrap();

    // Hyperbolic write only on Agent 1.
    db.put_memory_cognitive_hyperbolic(
        a1,
        "Helios root",
        &emb,
        Some(0.5),
        &["Helios"],
        1e-9,
        1.0,
        120.0,
        None,
        Bitemporal::point(120.0),
    )
    .unwrap();

    // Constraint schema only on Agent 1.
    let mut schema = ConstraintSchema::with_default_stopwords();
    schema.predicates.push(PredicateRule::new(
        "reverted",
        vec!["reverted".into()],
        vec![vec!["reverted".into()]],
    ));
    db.set_cognitive_constraint_schema(a1, schema);

    // Feedback + static offset only on Agent 1.
    assert!(db.record_cognitive_feedback(a1, 1, &emb, &[a1_m2], &[a1_m1]));
    db.set_cognitive_static_offset(a1, one_hot(16, 6));

    // Agent 1 feedback must reject Agent 2's MemoryId as unknown.
    assert!(!db.record_cognitive_feedback(a1, 2, &emb, &[a2_m1], &[]));

    db.sync_all().unwrap();

    let check_persisted = |engine: &KibanOmega<SimBackend>| {
        let h1 = engine.search_cognitive(
            a1,
            "Helios Polaris secret",
            &emb,
            300.0,
            10,
            HybridWeights::default(),
        );
        let h2 = engine.search_cognitive(
            a2,
            "Helios Polaris secret",
            &emb,
            300.0,
            10,
            HybridWeights::default(),
        );
        let ids1: HashSet<MemoryId> = h1.iter().map(|h| h.memory_id).collect();
        let ids2: HashSet<MemoryId> = h2.iter().map(|h| h.memory_id).collect();
        assert!(ids1.contains(&a1_m1));
        assert!(ids1.contains(&a1_m2));
        assert!(!ids1.contains(&a2_m1));
        assert!(ids2.contains(&a2_m1));
        assert!(!ids2.contains(&a1_m1));
        assert!(!ids2.contains(&a1_m2));
        // Agent 2's write with the same fact_key must NOT supersede Agent 1's memory.
        assert_eq!(hit_flag(&h1, a1_m1), Some(false));
        assert_eq!(hit_flag(&h2, a2_m1), Some(false));
        // Unknown agent returns empty.
        assert!(
            engine
                .search_cognitive(ghost, "Helios", &emb, 300.0, 10, HybridWeights::default())
                .is_empty()
        );
    };

    check_persisted(&db);

    // Hyperbolic isolation.
    assert!(
        !db.search_cognitive_hyperbolic(a1, &emb, None, None, None, 5, 16)
            .is_empty()
    );
    assert!(
        db.search_cognitive_hyperbolic(a2, &emb, None, None, None, 5, 16)
            .is_empty()
    );

    // Constraint schema isolation: Agent 1 runs Stage-2 verification, Agent 2 does not.
    let o1 = db.search_cognitive_with_abstention(
        a1,
        "Did Helios get reverted?",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        0.2,
    );
    let o2 = db.search_cognitive_with_abstention(
        a2,
        "Did Helios get reverted?",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        0.2,
    );
    assert!(o1.verification.is_some());
    assert_eq!(
        o1.decision,
        AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
    );
    assert!(o2.verification.is_none());
    assert_eq!(o2.decision, AbstentionDecision::Answer);

    // Empty/unknown agent abstention behavior.
    let o_ghost_hi = db.search_cognitive_with_abstention(
        ghost,
        "Helios",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        0.1,
    );
    assert_eq!(
        o_ghost_hi.decision,
        AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
    );
    let o_ghost_zero = db.search_cognitive_with_abstention(
        ghost,
        "Helios",
        &emb,
        300.0,
        5,
        HybridWeights::default(),
        0.0,
    );
    assert_eq!(o_ghost_zero.decision, AbstentionDecision::Answer);
    assert!(o_ghost_zero.hits.is_empty());

    drop(db);
    let reopened = open_sim(backend);
    check_persisted(&reopened);
}

#[test]
fn full_agent_id_isolated_on_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let a = 7u32;
    let b = 1_000_007u32;
    let emb = one_hot(16, 7);

    let (id_a, _) = db
        .put_memory_cognitive(a, "Agent seven memory", &emb, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();
    let (id_b, _) = db
        .put_memory_cognitive(
            b,
            "Agent million seven memory",
            &emb,
            &[],
            1e-9,
            5.0,
            100.0,
            None,
        )
        .unwrap();
    db.sync_all().unwrap();

    assert_eq!(db.top_important(a, 10).len(), 1);
    assert_eq!(db.top_important(b, 10).len(), 1);

    drop(db);
    let reopened = open_sim(backend);

    // Cognitive retrieval remains isolated (full u32 key in HashMap + CognitiveRecord::wal_key).
    let ha = reopened.search_cognitive(a, "memory", &emb, 200.0, 5, HybridWeights::default());
    let hb = reopened.search_cognitive(b, "memory", &emb, 200.0, 5, HybridWeights::default());
    assert_eq!(
        ha.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        vec![id_a]
    );
    assert_eq!(
        hb.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        vec![id_b]
    );

    assert_eq!(reopened.top_important(a, 10).len(), 1);
    assert_eq!(reopened.top_important(b, 10).len(), 1);
}

#[test]
fn reserved_sidecar_rejects_cross_agent_reference() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let emb = one_hot(16, 8);

    let (secret_id, _) = db
        .put_memory_cognitive(
            1,
            "Agent1 private payroll token",
            &emb,
            &["Payroll"],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();

    let forged = CognitiveRecord {
        agent_id: 2,
        memory_id: secret_id,
        lambda: 1e-9,
        s0: 1.0,
        t0: 100.0,
        fact_key: None,
        entities: vec!["Payroll".into()],
        embedding: emb.clone(),
        bitemporal: Bitemporal::point(100.0),
    };
    let wal_key = CognitiveRecord::wal_key(2, secret_id);
    assert_eq!(
        db.put_key(0, &wal_key, &forged.encode())
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
    db.wal()
        .put(0, b"kv:", &wal_key, &forged.encode(), None, None)
        .unwrap();
    db.sync_all().unwrap();
    drop(db);
    assert_invalid_reopen(backend);
}

// ============================================================================
// 3. Persistence after reopen
// ============================================================================

#[test]
fn cognitive_core_persists_across_reopen_compact_and_crash_reboot() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 30u32;

    let emb_1536: Vec<f32> = {
        let mut v: Vec<f32> = (0..1536).map(|i| ((i as f32) * 0.013).sin()).collect();
        normalize(&mut v);
        v
    };
    let (id1, _) = db
        .put_memory_cognitive(
            agent,
            "Atlas links to Beacon",
            &emb_1536,
            &["Atlas", "Beacon"],
            0.01,
            2.0,
            100.0,
            None,
        )
        .unwrap();
    let (id2, _) = db
        .put_memory_cognitive(
            agent,
            "Beacon routes to Citadel",
            &[],
            &["Beacon", "Citadel"],
            1e-9,
            1.0,
            105.0,
            None,
        )
        .unwrap();
    let (id3, _) = db
        .put_memory_cognitive(agent, "", &emb_1536, &[], 1e-9, 1.0, 110.0, None)
        .unwrap();

    let report = db.compact();
    assert!(report.lthash_verified);
    assert!(report.crc_combine_verified);
    db.sync_all().unwrap();
    drop(db);

    let crashed = Arc::new(backend.crash_and_reboot(42));
    let reopened = open_sim(crashed);
    // Do NOT call seal_cognitive_index — reopen must auto-seal.
    let hits = reopened.search_cognitive(
        agent,
        "Atlas",
        &emb_1536,
        200.0,
        10,
        HybridWeights::default(),
    );
    let ids: HashSet<MemoryId> = hits.iter().map(|h| h.memory_id).collect();
    assert!(ids.contains(&id1));
    assert!(ids.contains(&id2));
    assert!(ids.contains(&id3));
    assert!(
        hit_graph_score(&hits, id2) > 0.0,
        "2-hop PPR hit must survive compact + reboot"
    );
}

#[test]
fn gap_feedback_and_static_offset_lost_on_reopen() {
    // GAP: `KernelFeedbackMemory` receipts and `static_query_offset` are in-memory only and are
    // NOT written to `CognitiveRecord` or replayed on `open_with_backend`.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 31u32;

    let mut q = vec![0.0f32; 16];
    q[0] = 0.8;
    q[1] = 0.6;
    let mut vec_a = vec![0.0f32; 16];
    vec_a[0] = 0.99;
    vec_a[1] = 0.141_067;
    let mut vec_b = vec![0.0f32; 16];
    vec_b[0] = 0.6;
    vec_b[1] = 0.8;
    normalize(&mut q);
    normalize(&mut vec_a);
    normalize(&mut vec_b);

    let (id_a, _) = db
        .put_memory_cognitive(agent, "alpha", &vec_a, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();
    let (id_b, _) = db
        .put_memory_cognitive(agent, "beta", &vec_b, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();

    let sem_only = HybridWeights {
        semantic: 1.0,
        lexical: 0.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };
    let before = db.search_cognitive(agent, "", &q, 100.0, 2, sem_only);
    assert_eq!(before[0].memory_id, id_b);

    // Apply strong static offset pushing query toward `vec_a` and record feedback preferring `id_a`.
    db.set_cognitive_static_offset(agent, vec_a.iter().map(|&x| x * 2.0).collect());
    assert!(db.record_cognitive_feedback(agent, 1, &q, &[id_a], &[id_b]));
    let warped = db.search_cognitive(agent, "", &q, 100.0, 2, sem_only);
    assert_eq!(warped[0].memory_id, id_a);

    db.sync_all().unwrap();
    drop(db);

    let reopened = open_sim(backend);
    let after_reopen = reopened.search_cognitive(agent, "", &q, 100.0, 2, sem_only);
    // Observed gap: ranking reverts to pre-offset/pre-feedback order.
    assert_eq!(after_reopen[0].memory_id, id_b);
}

#[test]
fn gap_context_metadata_and_external_boundary_lost_on_reopen() {
    // GAP: `put_memory_cognitive_with_context` attaches `channel`, `kind`, `is_external`,
    // `typed_entities`, and `speakers` only in RAM. After reopen, `allow_external = false`
    // no longer excludes external decoys in `search_cognitive_sessions`.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 32u32;
    let emb = one_hot(16, 0);

    let (internal_id, _) = db
        .put_memory_cognitive_with_context(
            agent,
            "Internal compaction status report",
            &emb,
            &[],
            1e-9,
            1.0,
            1_000.0,
            None,
            "#eng",
            "slack",
            false,
            HashMap::new(),
            vec!["alice".into()],
        )
        .unwrap();
    let (external_id, _) = db
        .put_memory_cognitive_with_context(
            agent,
            "External vendor compaction compaction compaction announcement",
            &emb,
            &[],
            1e-9,
            1.0,
            1_010.0,
            None,
            "#vendor",
            "slack",
            true,
            HashMap::new(),
            vec!["mallory".into()],
        )
        .unwrap();

    let cfg = TypedCoverageConfig {
        pool_size: 10,
        prefix_k: 2,
        ..Default::default()
    };
    let before = db.search_cognitive_sessions(
        agent,
        "compaction",
        &emb,
        2_000.0,
        2,
        HybridWeights::default(),
        &cfg,
        false,
        DEFAULT_SESSION_GAP_SECS,
    );
    let pos_int_before = before
        .iter()
        .position(|h| h.memory_id == internal_id)
        .unwrap();
    let pos_ext_before = before.iter().position(|h| h.memory_id == external_id);
    assert!(pos_ext_before.is_none_or(|p| pos_int_before < p));

    db.sync_all().unwrap();
    drop(db);

    let reopened = open_sim(backend);
    let after = reopened.search_cognitive_sessions(
        agent,
        "compaction",
        &emb,
        2_000.0,
        2,
        HybridWeights::default(),
        &cfg,
        false,
        DEFAULT_SESSION_GAP_SECS,
    );
    // Observed gap: `is_external = true` was lost, so the stronger BM25 decoy now outranks internal!
    assert_eq!(after[0].memory_id, external_id);
}

#[test]
fn gap_constraint_schema_lost_on_reopen() {
    // GAP: `ConstraintSchema` is in-memory only. After reopen, `search_cognitive_with_abstention`
    // silently downgrades from Stage-2 `OOD-B` verification to Stage-1 cosine-only gating.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 33u32;
    let emb = one_hot(16, 1);

    let mut schema = ConstraintSchema::with_default_stopwords();
    schema.predicates.push(PredicateRule::new(
        "reverted",
        vec!["reverted".into()],
        vec![vec!["reverted".into()]],
    ));
    db.set_cognitive_constraint_schema(agent, schema);
    db.put_memory_cognitive_with_context(
        agent,
        "PR merged cleanly with green checks",
        &emb,
        &[],
        1e-9,
        1.0,
        100.0,
        None,
        "pr-1",
        "code_review",
        false,
        HashMap::new(),
        vec!["alice".into()],
    )
    .unwrap();

    let before = db.search_cognitive_with_abstention(
        agent,
        "Was the PR reverted?",
        &emb,
        200.0,
        5,
        HybridWeights::default(),
        0.2,
    );
    assert!(before.verification.is_some());
    assert_eq!(
        before.decision,
        AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
    );

    db.sync_all().unwrap();
    drop(db);

    let reopened = open_sim(backend);
    let after = reopened.search_cognitive_with_abstention(
        agent,
        "Was the PR reverted?",
        &emb,
        200.0,
        5,
        HybridWeights::default(),
        0.2,
    );
    assert!(after.verification.is_none());
    assert_eq!(after.decision, AbstentionDecision::Answer);
}

#[test]
fn gap_hyperbolic_index_lost_on_reopen() {
    // GAP: `HyperbolicIndex` coordinates and abstraction radii are not persisted in
    // `CognitiveRecord` and are not rebuilt on `open_with_backend`.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 34u32;
    let emb = one_hot(16, 2);

    db.put_memory_cognitive_hyperbolic(
        agent,
        "Root concept",
        &emb,
        Some(0.4),
        &[],
        1e-9,
        1.0,
        100.0,
        None,
        Bitemporal::point(100.0),
    )
    .unwrap();
    assert_eq!(
        db.search_cognitive_hyperbolic(agent, &emb, None, None, None, 5, 16)
            .len(),
        1
    );

    db.sync_all().unwrap();
    drop(db);

    let reopened = open_sim(backend);
    assert!(
        reopened
            .search_cognitive_hyperbolic(agent, &emb, None, None, None, 5, 16)
            .is_empty()
    );
}

#[test]
fn corrupt_cognitive_record_rejected_on_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 35u32;
    let emb = one_hot(16, 3);

    let (valid_id, _) = db
        .put_memory_cognitive(
            agent,
            "Valid surviving fact",
            &emb,
            &[],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();
    let bad_key = CognitiveRecord::wal_key(agent, MemoryId(0xDEAD_BEEF));
    assert_eq!(
        db.put_key(0, &bad_key, b"KCG2truncated")
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
    db.wal()
        .put(0, b"kv:", &bad_key, b"KCG2truncated", None, None)
        .unwrap();
    db.sync_all().unwrap();
    assert!(db.get_id(valid_id).unwrap().is_some());
    drop(db);
    assert_invalid_reopen(backend);
}

// ============================================================================
// 4. Retrieval with near duplicates
// ============================================================================

#[test]
fn near_duplicate_exact_ties_not_collapsed_without_fact_key() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 40u32;
    let emb = one_hot(16, 0);

    let mut ids = Vec::new();
    for i in 0..5 {
        let (id, _) = db
            .put_memory_cognitive(
                agent,
                "Duplicate status note",
                &emb,
                &["Status"],
                1e-9,
                1.0,
                100.0 + i as f64,
                None,
            )
            .unwrap();
        ids.push(id);
    }

    let w = HybridWeights {
        semantic: 0.5,
        lexical: 0.5,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };
    let hits = db.search_cognitive(agent, "Duplicate status note", &emb, 200.0, 10, w);
    assert_eq!(hits.len(), 5);
    assert!(hits.iter().all(|h| !h.superseded));
    // Verify tie-breaking by ascending `memory_id.0` when all scores match.
    for pair in hits.windows(2) {
        if (pair[0].score - pair[1].score).abs() < 1e-7 {
            assert!(pair[0].memory_id.0 < pair[1].memory_id.0);
        }
    }
}

#[test]
fn gap_near_duplicate_f16_rerank_collapses_sub_ulp_ordering() {
    // GAP: `AgentCognitiveIndex` stores rerank copies in `f16` (10-bit mantissa, ~4.9e-4 relative
    // precision). Two distinct `f32` near-duplicate embeddings differing by ~1e-4 collapse to the
    // exact same `f16` representation, losing true `f32` similarity ordering.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 41u32;
    let d = 16;

    let q = one_hot(d, 0);
    // Insert worse vector first (smaller MemoryId) so tie-breaking favors the worse vector.
    let mut v_worse = vec![0.0f32; d];
    v_worse[0] = 1.0;
    v_worse[1] = 0.015;
    normalize(&mut v_worse);

    let mut v_better = vec![0.0f32; d];
    v_better[0] = 1.0;
    v_better[1] = 0.005;
    normalize(&mut v_better);

    assert!(cosine(&q, &v_better) > cosine(&q, &v_worse));
    assert!(cosine(&q, &v_better) - cosine(&q, &v_worse) > 5e-5);

    let (id_worse, _) = db
        .put_memory_cognitive(agent, "", &v_worse, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();
    let (id_better, _) = db
        .put_memory_cognitive(agent, "", &v_better, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();

    let sem_only = HybridWeights {
        semantic: 1.0,
        lexical: 0.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };
    let hits = db.search_cognitive(agent, "", &q, 100.0, 2, sem_only);
    assert_eq!(hits.len(), 2);
    // Observed gap: both round to 1.0 in f16 along dim 0, so scores tie and `id_worse` wins on MemoryId.
    assert_eq!(hits[0].semantic_score, 1.0);
    assert_eq!(hits[0].memory_id, id_worse);
    assert_eq!(hits[1].memory_id, id_better);
}

#[test]
fn gap_near_duplicate_spam_crowds_out_diverse_hit_without_mmr() {
    // GAP: `search_cognitive` has no diversity / near-duplicate deduplication (e.g., MMR).
    // 10 near-duplicate memories completely occupy top-5, pushing out a distinct relevant document.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 42u32;
    let d = 16;

    let q = one_hot(d, 0);
    let mut dup_ids = HashSet::new();
    for i in 0..10 {
        let mut emb = q.clone();
        emb[1 + (i % 4)] = 0.02 + (i as f32) * 0.002;
        normalize(&mut emb);
        let (id, _) = db
            .put_memory_cognitive(
                agent,
                &format!("Quarterly latency spike report copy {i}"),
                &emb,
                &["Latency"],
                1e-9,
                1.0,
                100.0 + i as f64,
                None,
            )
            .unwrap();
        dup_ids.insert(id);
    }

    let mut diverse_emb = vec![0.0f32; d];
    diverse_emb[0] = 0.85;
    diverse_emb[5] = 0.52;
    normalize(&mut diverse_emb);
    let (diverse_id, _) = db
        .put_memory_cognitive(
            agent,
            "Root cause analysis for tail latency mitigation",
            &diverse_emb,
            &["Latency"],
            1e-9,
            1.0,
            200.0,
            None,
        )
        .unwrap();

    let hits = db.search_cognitive(agent, "latency", &q, 200.0, 5, HybridWeights::default());
    assert_eq!(hits.len(), 5);
    assert!(hits.iter().all(|h| dup_ids.contains(&h.memory_id)));
    assert!(!hits.iter().any(|h| h.memory_id == diverse_id));
}

#[test]
fn near_duplicate_recenter_boundary_64_preserves_recall_before_and_after_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 43u32;
    let d = 32;
    let mut state = 0x1234_5678_9ABC_DEF0u64;

    let mean: Vec<f32> = (0..d).map(|_| xorshift_f32(&mut state)).collect();
    let mut all_vecs = Vec::new();
    let mut all_ids = Vec::new();

    // Insert 72 anisotropic vectors (crosses RECENTER_FIRST = 64) grouped in near-duplicate pairs.
    for i in 0..36 {
        let mut base: Vec<f32> = mean
            .iter()
            .map(|&m| m + 0.4 * xorshift_f32(&mut state))
            .collect();
        normalize(&mut base);
        for j in 0..2 {
            let mut v = base.clone();
            v[j] += 0.01 * xorshift_f32(&mut state);
            normalize(&mut v);
            let (id, _) = db
                .put_memory_cognitive(
                    agent,
                    &format!("doc {i}_{j}"),
                    &v,
                    &[],
                    1e-9,
                    1.0,
                    100.0 + i as f64,
                    None,
                )
                .unwrap();
            all_vecs.push(v);
            all_ids.push(id);
        }
    }
    db.sync_all().unwrap();

    let sem_only = HybridWeights {
        semantic: 1.0,
        lexical: 0.0,
        graph: 0.0,
        temporal: 0.0,
        ..Default::default()
    };

    let check_recall = |engine: &KibanOmega<SimBackend>| {
        let mut hits_ok = 0usize;
        let mut total = 0usize;
        for q_idx in (0..all_vecs.len()).step_by(6) {
            let q = &all_vecs[q_idx];
            let mut exact: Vec<(usize, f32)> = all_vecs
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.iter().zip(q).map(|(a, b)| a * b).sum()))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: HashSet<MemoryId> = exact[..5].iter().map(|&(i, _)| all_ids[i]).collect();
            let got = engine.search_cognitive(agent, "", q, 200.0, 5, sem_only);
            hits_ok += got.iter().filter(|h| truth.contains(&h.memory_id)).count();
            total += 5;
        }
        let recall = hits_ok as f64 / total as f64;
        assert!(
            recall >= 0.90,
            "Rec@5 across recenter boundary = {recall:.3}"
        );
    };

    check_recall(&db);
    drop(db);
    let reopened = open_sim(backend);
    check_recall(&reopened);
}

#[test]
fn near_duplicate_feedback_with_identical_cited_and_ignored_stays_finite() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(backend);
    let agent = 44u32;
    let emb = one_hot(16, 4);

    let (id1, _) = db
        .put_memory_cognitive(agent, "same a", &emb, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();
    let (id2, _) = db
        .put_memory_cognitive(agent, "same b", &emb, &[], 1e-9, 1.0, 100.0, None)
        .unwrap();

    // Calling with identical vectors must never panic or poison subsequent queries with NaN.
    let _recorded = db.record_cognitive_feedback(agent, 1, &emb, &[id1], &[id2]);
    let hits = db.search_cognitive(agent, "same", &emb, 100.0, 5, HybridWeights::default());
    assert_eq!(hits.len(), 2);
    for h in hits {
        assert!(h.score.is_finite());
        assert!(h.semantic_score.is_finite());
    }
}

// ============================================================================
// 5. Deletion where supported (lower-level public APIs + facade gap)
// ============================================================================

#[test]
fn low_level_turboquant_delete_and_reupsert() {
    let mut idx = TurboQuantIndex::new(TurboQuantConfig::new(16, 2, true));
    let v0 = one_hot(16, 0);
    let v1 = one_hot(16, 1);
    idx.upsert(1, &v0);
    idx.upsert(2, &v1);
    assert_eq!(idx.len(), 2);

    assert!(idx.delete(1));
    assert!(!idx.delete(1));
    assert!(!idx.delete(999));
    assert_eq!(idx.len(), 1);

    let hits = idx.search(&v0, 5, 16);
    assert!(hits.iter().all(|h| h.id != 1));

    let pq = idx.prepare_query(&v0);
    assert!(idx.estimate_inner_product(1, &pq).is_none());

    // Re-upsert revives deleted ID cleanly.
    idx.upsert(1, &v0);
    assert_eq!(idx.len(), 2);
    let hits_after = idx.search(&v0, 5, 16);
    assert!(hits_after.iter().any(|h| h.id == 1));
    assert!(idx.estimate_inner_product(1, &pq).is_some());
}

#[test]
fn low_level_hyperbolic_delete_and_reupsert() {
    let mut idx = HyperbolicIndex::new(HyperbolicConfig::new(16));
    let v0 = one_hot(16, 0);
    let v1 = one_hot(16, 1);
    idx.insert_tangent(10, &v0, Some(0.5));
    idx.insert_tangent(20, &v1, Some(0.5));

    assert!(idx.delete(10));
    assert!(!idx.delete(10));
    assert!(!idx.delete(999));

    let q0 = 1.0f32 / idx.curvature().sqrt();
    let qs = vec![0.0f32; 16];
    let nn = idx.search_lorentz(q0, &qs, 5, 16);
    assert!(nn.iter().all(|h| h.id != 10));
    let band = idx.search_by_abstraction(q0, &qs, 0.0, 2.0, 5);
    assert!(band.iter().all(|h| h.id != 10));

    idx.insert_tangent(10, &v0, Some(0.5));
    let nn_revived = idx.search_lorentz(q0, &qs, 5, 16);
    assert!(nn_revived.iter().any(|h| h.id == 10));
}

#[test]
fn low_level_seismic_delete_seal_and_exact_equivalence() {
    let mut idx = SeismicIndex::new();
    for i in 0..140u64 {
        let text = if i % 2 == 0 {
            "distributed storage compaction engine delta"
        } else {
            "distributed storage snapshot engine alpha"
        };
        idx.insert(i, text);
    }

    // Delete all even docs (including top matches for "delta") and verify idempotency.
    for i in (0..140u64).step_by(2) {
        assert!(idx.delete(i));
        assert!(!idx.delete(i));
    }
    assert!(!idx.delete(9999));
    idx.seal();

    let (exact_hits, _) = idx.search("distributed storage delta", 15, true);
    let (approx_hits, _) = idx.search("distributed storage delta", 15, false);
    let baseline = idx.search_exact_bm25("distributed storage delta", 15);

    assert!(exact_hits.iter().all(|h| h.id % 2 == 1));
    assert!(approx_hits.iter().all(|h| h.id % 2 == 1));
    assert!(baseline.iter().all(|h| h.id % 2 == 1));
    assert_eq!(exact_hits.len(), baseline.len());
    for (a, b) in exact_hits.iter().zip(&baseline) {
        assert_eq!(a.id, b.id);
        assert!((a.score - b.score).abs() < 1e-5);
    }

    // Re-inserting a deleted ID revives it with updated text.
    idx.insert(2, "unique revived phoenix token");
    idx.seal();
    let (revived, _) = idx.search("phoenix", 5, true);
    assert_eq!(revived.len(), 1);
    assert_eq!(revived[0].id, 2);
}

#[test]
fn low_level_hipporag_delete_blocks_ppr_bridge_and_reupsert_restores() {
    let mut g = HippoRagGraph::new();
    g.upsert_memory(1, "Alpha hub Bridge", &["Alpha", "Bridge"]);
    g.upsert_memory(2, "Bridge connects Gamma", &["Bridge", "Gamma"]);
    g.upsert_memory(3, "Gamma isolated target", &["Gamma"]);

    let before = g.ppr_with_visibility(&["Alpha"], 10, |_| true);
    assert!(before.iter().any(|h| h.memory_id == 3 && h.score > 0.0));
    assert!(g.contains_visible_entity("Bridge", |id| id == 2));

    assert!(g.delete_memory(2));
    assert!(!g.delete_memory(2));
    assert!(!g.delete_memory(999));
    assert!(!g.contains_visible_entity("Bridge", |id| id == 2));

    let after_del = g.ppr_with_visibility(&["Alpha"], 10, |_| true);
    assert!(after_del.iter().all(|h| h.memory_id != 2));
    assert!(after_del.iter().all(|h| h.memory_id != 3));

    // Re-upsert revives the bridge.
    g.upsert_memory(2, "Bridge connects Gamma", &["Bridge", "Gamma"]);
    let after_revive = g.ppr_with_visibility(&["Alpha"], 10, |_| true);
    assert!(
        after_revive
            .iter()
            .any(|h| h.memory_id == 3 && h.score > 0.0)
    );
}

#[test]
fn gap_wal_delete_of_cog_sidecar_leaves_live_index_stale_and_reopen_drops_it() {
    // GAP: `KibanOmega` and `AgentCognitiveIndex` expose NO public delete API. The only reachable
    // delete method is the low-level `db.wal().delete(...)`. Deleting a `\x00cog:` key via WAL
    // does NOT remove it from the live in-memory cognitive index; it only disappears on reopen.
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 50u32;
    let emb = one_hot(16, 0);

    let (mem_id, _) = db
        .put_memory_cognitive(
            agent,
            "Forgettable private note",
            &emb,
            &["Forget"],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();
    let wal_key = CognitiveRecord::wal_key(agent, mem_id);
    let lane = (agent as usize) % 2;
    db.wal()
        .delete(lane as u16, b"kv:", &wal_key, mem_id, None)
        .unwrap();
    db.sync_all().unwrap();

    // Live in-memory cognitive index is NOT notified.
    let live_hits = db.search_cognitive(
        agent,
        "Forgettable",
        &emb,
        200.0,
        5,
        HybridWeights::default(),
    );
    assert_eq!(live_hits.len(), 1);
    assert_eq!(live_hits[0].memory_id, mem_id);

    // After reopen, the tombstoned `\x00cog:` record is not replayed.
    drop(db);
    let reopened = open_sim(backend);
    assert!(
        reopened
            .search_cognitive(
                agent,
                "Forgettable",
                &emb,
                200.0,
                5,
                HybridWeights::default()
            )
            .is_empty()
    );
}

#[test]
fn orphan_sidecar_rejected_on_reopen() {
    let backend = Arc::new(SimBackend::new(2));
    let db = open_sim(Arc::clone(&backend));
    let agent = 51u32;
    let emb = one_hot(16, 9);

    let (mem_id, _) = db
        .put_memory_cognitive(
            agent,
            "Secret orphaned payload",
            &emb,
            &["OrphanTag"],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();
    let lane = (mem_id.arena_id() as usize) % 2;
    db.wal()
        .delete(
            lane as u16,
            b"ag:000051:",
            b"ag:000051:m_unused",
            mem_id,
            None,
        )
        .unwrap();
    db.sync_all().unwrap();

    drop(db);
    assert_invalid_reopen(backend);
}

fn assert_invalid_reopen(backend: Arc<SimBackend>) {
    assert!(
        matches!(KibanOmega::open_with_backend(backend, test_opts()), Err(e) if e.kind() == std::io::ErrorKind::InvalidData)
    );
}

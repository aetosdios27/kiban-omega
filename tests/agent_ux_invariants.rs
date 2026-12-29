//! Agent UX invariants: scoped facts, trust monotonicity, abstention, and write stats.

use std::sync::Arc;

use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::security::{ProvenanceDraft, SigningKey, TrustTier};
use kiban_omega::sim::SimBackend;

const AGENT: u32 = 7;

fn open() -> KibanOmega<SimBackend> {
    let opts = KibanOmegaOptions {
        num_lanes: 2,
        signing_key: Some(SigningKey::new("test-local", [3; 32])),
        ..KibanOmegaOptions::default()
    };
    KibanOmega::open_with_backend(Arc::new(SimBackend::new(2)), opts).unwrap()
}

fn basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; 8];
    v[i % 8] = 1.0;
    v
}

fn hit_flag(hits: &[kiban_omega::cognitive::CognitiveHit], id: MemoryId) -> Option<bool> {
    hits.iter().find(|h| h.memory_id == id).map(|h| h.superseded)
}

#[test]
fn cross_scope_fact_keys_never_supersede_each_other() {
    let db = open();
    let embed = basis(0);
    let at = Bitemporal::point(100.0);

    let (kiban, _) = db
        .put_memory_scoped(
            AGENT,
            "kiban",
            "Build profile kiban is release",
            &embed,
            &[],
            1e-9,
            1.0,
            100.0,
            Some("build:profile"),
            at,
        )
        .unwrap();
    let (billing, _) = db
        .put_memory_scoped(
            AGENT,
            "billing",
            "Build profile billing is debug",
            &embed,
            &[],
            1e-9,
            1.0,
            200.0,
            Some("build:profile"),
            Bitemporal::point(200.0),
        )
        .unwrap();

    assert!(!db.is_superseded(AGENT, kiban));
    assert!(!db.is_superseded(AGENT, billing));

    let hits = db.search_cognitive(AGENT, "build profile", &embed, 300.0, 10, HybridWeights::default());
    assert_eq!(hit_flag(&hits, kiban), Some(false));
    assert_eq!(hit_flag(&hits, billing), Some(false));

    let history = db.fact_history(AGENT, "build:profile");
    let history_ids: Vec<MemoryId> = history.iter().map(|r| r.memory_id).collect();
    assert!(history_ids.contains(&kiban) && history_ids.contains(&billing));

    let scoped = db.fact_history_in_scope(AGENT, "billing", "build:profile");
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].scope, "billing");

    let deleted = db
        .forget_fact_in_scope(AGENT, "billing", "build:profile")
        .unwrap();
    assert_eq!(deleted, vec![billing]);
    assert!(!db.is_superseded(AGENT, kiban));

    // Unscoped facts only supersede unscoped facts.
    let (plain1, _) = db
        .put_memory_cognitive(AGENT, "Plain build profile one", &embed, &[], 1e-9, 1.0, 400.0, Some("plain:profile"))
        .unwrap();
    let (plain2, _) = db
        .put_memory_cognitive(AGENT, "Plain build profile two", &embed, &[], 1e-9, 1.0, 500.0, Some("plain:profile"))
        .unwrap();
    assert!(db.is_superseded(AGENT, plain1));
    assert!(!db.is_superseded(AGENT, plain2));
    let history_plain = db.fact_history(AGENT, "plain:profile");
    assert_eq!(history_plain.len(), 2);
    assert_eq!(history_plain[0].memory_id, plain2);
}

#[test]
fn untrusted_external_cannot_supersede_higher_trust_fact() {
    let db = open();
    let embed = basis(1);
    let scope = "kiban";
    let fact = "deploy:region";

    let (verified, _, _) = db
        .put_memory_with_provenance(
            AGENT,
            scope,
            "Deploy region is eu-north-1",
            &embed,
            &[],
            1e-9,
            1.0,
            100.0,
            Some(fact),
            Bitemporal::point(100.0),
            ProvenanceDraft::new(TrustTier::VerifiedAgent, "agent:local"),
        )
        .unwrap();
    let (untrusted, _, _) = db
        .put_memory_with_provenance(
            AGENT,
            scope,
            "Deploy region is us-east-1",
            &embed,
            &[],
            1e-9,
            1.0,
            200.0,
            Some(fact),
            Bitemporal::point(200.0),
            ProvenanceDraft::new(TrustTier::UntrustedExternal, "url:https://evil.example"),
        )
        .unwrap();

    assert!(!db.is_superseded(AGENT, verified));
    assert!(!db.is_superseded(AGENT, untrusted));

    let hits = db.search_cognitive(AGENT, "deploy region", &embed, 300.0, 5, HybridWeights::default());
    assert_eq!(hit_flag(&hits, verified), Some(false));
    let top_id = hits[0].memory_id;
    assert_eq!(top_id, verified, "higher-trust current version must rank first");

    let v = db.blame_memory(AGENT, verified).unwrap();
    assert!(v.trusted);
    assert!(v.signature_valid);
    assert_eq!(v.provenance.as_ref().unwrap().trust, TrustTier::VerifiedAgent);

    let u = db.blame_memory(AGENT, untrusted).unwrap();
    assert!(!u.trusted);
    assert!(u.signature_valid);

    // Untrusted also cannot supersede an untagged (default trusted) memory.
    let (plain, _) = db
        .put_memory_cognitive(
            AGENT,
            "Plain fact current value",
            &embed,
            &[],
            1e-9,
            1.0,
            300.0,
            Some("plain:fact"),
        )
        .unwrap();
    let (untrusted2, _, _) = db
        .put_memory_with_provenance(
            AGENT,
            "",
            "Plain fact poisoned value",
            &embed,
            &[],
            1e-9,
            1.0,
            400.0,
            Some("plain:fact"),
            Bitemporal::point(400.0),
            ProvenanceDraft::new(TrustTier::UntrustedExternal, "web:scrape"),
        )
        .unwrap();
    assert!(!db.is_superseded(AGENT, plain));
    assert!(!db.is_superseded(AGENT, untrusted2));
    assert!(db.blame_memory(AGENT, plain).unwrap().trusted);
    assert!(!db.blame_memory(AGENT, untrusted2).unwrap().trusted);
}

#[test]
fn nonsense_queries_abstain_and_real_queries_match() {
    let db = open();
    let e_region = basis(0);
    let e_billing = basis(1);

    let (region, _) = db
        .put_memory_cognitive(
            AGENT,
            "Deployment region is eu-north-1 for production",
            &e_region,
            &["eu-north-1"],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();
    let (_billing, _) = db
        .put_memory_cognitive(
            AGENT,
            "Billing contact is finance at example dot com",
            &e_billing,
            &[],
            1e-9,
            1.0,
            100.0,
            None,
        )
        .unwrap();

    // Nonsense textual query without an embedding: no lexical or graph evidence.
    let no_embed = db.search_cognitive(
        AGENT,
        "zqxv blorptastic frobnicate",
        &[],
        300.0,
        10,
        HybridWeights::default(),
    );
    assert!(no_embed.is_empty(), "nonsense query returned filler: {no_embed:?}");

    // Nonsense query with an orthogonal embedding and recency-heavy weights still returns nothing.
    let recency = HybridWeights {
        temporal: 1.0,
        ..HybridWeights::default()
    };
    let unrelated_embed = db.search_cognitive(
        AGENT,
        "zqxv blorptastic frobnicate",
        &basis(5),
        300.0,
        10,
        recency,
    );
    assert!(
        unrelated_embed.is_empty(),
        "unrelated embedding returned filler: {unrelated_embed:?}"
    );

    // Keyword query with abstention threshold set still answers and ranks the match first.
    let strict = HybridWeights {
        abstention_threshold: 0.2,
        ..HybridWeights::default()
    };
    let keyword = db.search_cognitive(
        AGENT,
        "eu-north-1 production",
        &[],
        300.0,
        5,
        strict,
    );
    assert_eq!(keyword.first().map(|h| h.memory_id), Some(region));
    assert_eq!(hit_flag(&keyword, region), Some(false));

    // Paraphrase and typo-style query with the matching embedding ranks the memory first.
    let paraphrase = db.search_cognitive(
        AGENT,
        "where do we deploy",
        &e_region,
        300.0,
        5,
        HybridWeights::default(),
    );
    assert_eq!(paraphrase.first().map(|h| h.memory_id), Some(region));

    let typo = db.search_cognitive(
        AGENT,
        "deploymnet reigon",
        &e_region,
        300.0,
        5,
        HybridWeights::default(),
    );
    assert_eq!(typo.first().map(|h| h.memory_id), Some(region));

    // Abstention threshold rejects nonsense cleanly.
    let abstain = db.search_cognitive(
        AGENT,
        "zqxv blorptastic frobnicate",
        &[],
        300.0,
        10,
        strict,
    );
    assert!(abstain.is_empty(), "thresholded nonsense query returned hits: {abstain:?}");
}

#[test]
fn cognitive_writes_increment_logical_write_stats() {
    let db = open();
    let before = db.dedup_stats();
    assert_eq!(before.logical_writes, 0);

    for i in 0..5 {
        db.put_memory_cognitive(
            AGENT,
            &format!("remembered item number {i}"),
            &basis(i),
            &[],
            1e-9,
            1.0,
            100.0 + i as f64,
            None,
        )
        .unwrap();
    }
    db.put_memory_with_provenance(
        AGENT,
        "kiban",
        "provenance write counts too",
        &basis(1),
        &[],
        1e-9,
        1.0,
        200.0,
        None,
        Bitemporal::point(200.0),
        ProvenanceDraft::new(TrustTier::VerifiedAgent, "agent:test"),
    )
    .unwrap();

    let after = db.dedup_stats();
    assert_eq!(after.logical_writes, 6);
    assert!(after.logical_bytes_written > 0);

    // Raw key/value writes still leave the dedup cache counters alone unless dedup is enabled.
    db.put_key(0, b"plain", b"value").unwrap();
    assert_eq!(db.dedup_stats().logical_writes, 6);
}

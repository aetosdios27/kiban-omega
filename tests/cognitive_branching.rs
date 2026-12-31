use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use kiban_omega::branch::{BranchId, BranchKind, BranchRecord, DiffKind, MAIN_BRANCH_ID, QuarantinedWrite};
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::security::{Provenance, ProvenanceDraft, SecretGuardMode, SigningKey, TrustTier};
use kiban_omega::wal::FileBackend;

type Db = KibanOmega<FileBackend>;
const AGENT: u32 = 17;
const BT: Bitemporal = Bitemporal {
    valid_from: 1.,
    valid_to: 30.,
    tx_time: 3.,
};
const STRIPE: &str = concat!("sk_", "live_", "51Nx9AbCdEfGhIjKlMnOpQrStUvWxYz0123456789");

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "kiban_branch_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn open(&self) -> Db {
        self.with_mode(SecretGuardMode::Redact)
    }

    fn with_mode(&self, secret_guard: SecretGuardMode) -> Db {
        Db::open(
            &self.0,
            KibanOmegaOptions {
                secret_guard,
                signing_key: Some(SigningKey::new("review", [9; 32])),
                num_lanes: 1,
                ..Default::default()
            },
        )
        .unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn main_hits(db: &Db, query: &str) -> Vec<MemoryId> {
    db.search_cognitive(AGENT, query, &[], 5., 32, HybridWeights::default())
        .into_iter()
        .map(|h| h.memory_id)
        .collect()
}

fn branch_hits(db: &Db, id: BranchId, query: &str) -> Vec<MemoryId> {
    db.search_memory_branch(id, query, &[], 5., 32, HybridWeights::default())
        .unwrap()
        .into_iter()
        .map(|h| h.memory_id)
        .collect()
}

fn put(db: &Db, branch: BranchId, text: &str, fact: Option<&str>) -> (MemoryId, Provenance) {
    db.put_memory_on_branch(
        branch,
        " atlas ",
        text,
        &[1., 0.],
        &["place"],
        0.,
        1.,
        3.,
        fact,
        BT,
        ProvenanceDraft::new(TrustTier::VerifiedAgent, "research"),
    )
    .unwrap()
}

fn base(db: &Db, text: &str, fact: Option<&str>) -> MemoryId {
    db.put_memory_cognitive(AGENT, text, &[1., 0.], &[], 0., 1., 0., fact)
        .unwrap()
        .0
}

#[test]
fn parallel_forks_only_publish_the_selected_discovery() {
    let dir = Dir::new();
    let db = dir.open();
    let first = base(&db, "baseline geography", None);
    for i in 0..64 {
        base(&db, &format!("background {i}"), None);
    }
    let branches: Vec<_> = (0..8)
        .map(|i| db.fork_memory_branch(AGENT, &format!("path{i}")))
        .collect();
    let infos = db.list_memory_branches(AGENT);
    assert_eq!(infos.len(), 8);
    assert!(
        infos
            .iter()
            .all(|b| b.delta_count == 0 && b.lthash_bytes == infos[0].lthash_bytes)
    );
    std::thread::scope(|s| {
        for (i, &branch) in branches.iter().enumerate() {
            let db = &db;
            s.spawn(move || {
                let text = if i == 7 {
                    "discovery oslo"
                } else {
                    "discovery hallucination"
                };
                let (id, prov) = put(db, branch, text, Some("city"));
                assert_eq!(prov.branch_id, branch);
                assert_eq!(branch_hits(db, branch, "discovery"), [id]);
                assert_eq!(branch_hits(db, branch, "baseline"), [first]);
                assert!(main_hits(db, "discovery").is_empty());
                assert!(db.blame_memory(AGENT, id).is_none());
            });
        }
    });
    assert_eq!(db.embedding_dims().len(), 65);
    for &branch in &branches[..7] {
        db.discard_memory_branch(branch).unwrap();
        assert_eq!(
            db.diff_memory_branch(branch).unwrap_err().kind(),
            ErrorKind::NotFound
        );
    }
    let result = db.merge_memory_branch(branches[7]).unwrap();
    assert_eq!(result.keys_applied, 1);
    let winner = result.merged_memory_ids[0];
    assert!(db.list_memory_branches(AGENT).is_empty());
    assert_eq!(main_hits(&db, "discovery"), [winner]);
    drop(db);
    let db = dir.open();
    assert_eq!(main_hits(&db, "discovery"), [winner]);
    assert!(main_hits(&db, "hallucination").is_empty());
    let report = db.blame_memory(AGENT, winner).unwrap();
    assert_eq!(report.scope, "atlas");
    assert_eq!(report.fact_key.as_deref(), Some("city"));
    assert_eq!(report.bitemporal, BT);
    assert_eq!(report.commitment_valid, Some(true));
    assert_eq!(report.provenance.unwrap().branch_id, branches[7]);
}

#[test]
fn overlay_masks_facts_and_tombstones_on_a_recovered_base() {
    let dir = Dir::new();
    let db = dir.open();
    let gone = base(&db, "erase obsolete", None);
    let old = db
        .put_memory_scoped(
            AGENT,
            "atlas",
            "capital london",
            &[1., 0.],
            &["place"],
            0.,
            1.,
            0.,
            Some("city"),
            BT,
        )
        .unwrap()
        .0;
    drop(db);
    let db = dir.open();
    let b = db.fork_memory_branch(AGENT, "revision");
    let (new, _) = put(&db, b, "capital oslo", Some(" CITY "));
    db.delete_memory_on_branch(b, gone).unwrap();
    assert_eq!(branch_hits(&db, b, "capital"), [new]);
    assert_eq!(main_hits(&db, "capital"), [old]);
    assert!(branch_hits(&db, b, "obsolete").is_empty());
    assert_eq!(main_hits(&db, "obsolete"), [gone]);
    let diff = db.diff_memory_branch(b).unwrap();
    assert_eq!(diff.entries.len(), 2);
    assert!(
        diff.entries
            .iter()
            .any(|e| e.kind == DiffKind::Removed && e.memory_id == gone)
    );
    assert!(
        diff.entries
            .iter()
            .any(|e| e.kind == DiffKind::Modified && e.memory_id == new)
    );
    let result = db.merge_memory_branch(b).unwrap();
    assert_eq!(result.tombstones_applied, 1);
    assert_eq!(main_hits(&db, "capital")[0], result.merged_memory_ids[0]);
    let hits = db.search_cognitive(AGENT, "capital", &[], 5., 32, HybridWeights::default());
    assert!(hits.iter().any(|h| h.memory_id == old && h.superseded));
    // By now both have ended.
    assert!(!db.is_superseded(AGENT, old));
    assert!(db.get_id(gone).unwrap().is_none());
    drop(db);
    let db = dir.open();
    assert!(main_hits(&db, "obsolete").is_empty());
    assert!(db.blame_memory(AGENT, gone).is_none());
}

#[test]
fn branch_guard_runs_before_indexing_or_sealing() {
    let dir = Dir::new();
    let db = dir.open();
    let b = db.fork_memory_branch(AGENT, "redact");
    let (id, p) = put(&db, b, &format!("billing {STRIPE}"), None);
    let diff = db.diff_memory_branch(b).unwrap();
    let preview = &diff.entries[0].text_preview;
    assert!(preview.contains("[REDACTED") && !preview.contains(STRIPE));
    assert!(p.verify(
        AGENT,
        id,
        preview.as_bytes(),
        Some(&SigningKey::new("review", [9; 32]))
    ));
    assert!(branch_hits(&db, b, STRIPE).is_empty());
    let persisted = db.merge_memory_branch(b).unwrap().merged_memory_ids[0];
    assert_eq!(db.get_id(persisted).unwrap().unwrap(), preview.as_bytes());
    drop(db);
    let db = dir.with_mode(SecretGuardMode::Reject);
    let b = db.fork_memory_branch(AGENT, "reject");
    let err = db
        .put_memory_on_branch(
            b,
            "",
            STRIPE,
            &[],
            &[],
            0.,
            1.,
            0.,
            None,
            BT,
            ProvenanceDraft::default(),
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    assert!(db.diff_memory_branch(b).unwrap().entries.is_empty());
}

#[test]
fn merge_order_conserves_lthash_and_durable_winners() {
    let run = |reverse| {
        let dir = Dir::new();
        let db = dir.open();
        let a = db.fork_memory_branch(AGENT, "a");
        let b = db.fork_memory_branch(AGENT, "b");
        put(&db, a, "shared older", Some("capital"));
        put(&db, a, "unique alpha", None);
        put(&db, b, "shared newer", Some("Capital"));
        put(&db, b, "unique beta", None);
        let [first, second] = if reverse { [b, a] } else { [a, b] };
        db.merge_memory_branch(first).unwrap();
        let result = db.merge_memory_branch(second).unwrap();
        assert_eq!(result.keys_superseded, usize::from(reverse));
        drop(db);
        let db = dir.open();
        let mut texts: Vec<_> = db
            .embedding_dims()
            .iter()
            .map(|&(_, id, _)| db.blame_memory(AGENT, id).unwrap().safe_text)
            .collect();
        texts.sort();
        assert_eq!(texts, ["shared newer", "unique alpha", "unique beta"]);
        result.post_merge_lthash
    };
    assert_eq!(run(false), run(true));
}

fn guarded(db: &Db, text: &str, trust: TrustTier) -> QuarantinedWrite {
    db.put_memory_quarantined(
        AGENT,
        "atlas",
        text,
        &[1., 0.],
        &[],
        0.,
        1.,
        3.,
        None,
        BT,
        ProvenanceDraft::new(trust, "external"),
    )
    .unwrap()
}

#[test]
fn quarantine_binds_approval_to_exact_review_and_reseals_the_wal() {
    let dir = Dir::new();
    let db = dir.open();
    let QuarantinedWrite::Quarantined {
        branch_id: b,
        memory_id: local,
        provenance: original,
    } = guarded(&db, "poisoned rule\x1b[31m", TrustTier::UntrustedExternal)
    else {
        panic!()
    };
    assert!(main_hits(&db, "poisoned").is_empty());
    assert!(db.recent_for_agent(AGENT, 10).is_empty());
    assert_eq!(branch_hits(&db, b, "poisoned"), [local]);
    assert!(matches!(
        db.list_memory_branches(AGENT)[0].kind,
        BranchKind::Tainted { .. }
    ));
    let err = db.merge_memory_branch(b).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    assert_eq!(
        err.to_string(),
        "tainted branch cannot merge into main without explicit promotion"
    );
    let reviewed = db.diff_memory_branch(b).unwrap();
    assert!(!reviewed.entries[0].text_preview.contains('\x1b'));
    let QuarantinedWrite::Quarantined {
        branch_id,
        provenance,
        ..
    } = guarded(&db, "later mutation", TrustTier::UntrustedExternal)
    else {
        panic!()
    };
    assert_eq!(branch_id, b);
    assert_eq!(provenance.parent_hash, original.commitment);
    let current = db.diff_memory_branch(b).unwrap();
    assert_ne!(current.diff_digest, reviewed.diff_digest);
    for (digest, tier) in [
        (reviewed.diff_digest, TrustTier::HumanSigned),
        (current.diff_digest, TrustTier::TaintedSession),
    ] {
        assert_eq!(
            db.promote_tainted_branch(b, digest, tier, "reviewer")
                .unwrap_err()
                .kind(),
            ErrorKind::PermissionDenied
        );
    }
    assert!(db.embedding_dims().is_empty());
    let result = db
        .promote_tainted_branch(b, current.diff_digest, TrustTier::HumanSigned, "reviewer")
        .unwrap();
    assert_eq!(result.merged_memory_ids.len(), 2);
    let id = main_hits(&db, "poisoned")[0];
    assert!(result.merged_memory_ids.contains(&id));
    assert_ne!(id, local);
    drop(db);
    let db = dir.open();
    assert_eq!(main_hits(&db, "poisoned"), [id]);
    let report = db.blame_memory(AGENT, id).unwrap();
    assert_eq!(report.commitment_valid, Some(true));
    let p = report.provenance.unwrap();
    assert_eq!(p.trust, TrustTier::HumanSigned);
    assert_eq!(p.branch_id, MAIN_BRANCH_ID);
    assert_eq!(p.parent_hash, original.commitment);
    assert!(p.source.contains("reviewer"));
    let QuarantinedWrite::Committed { memory_id, token, .. } =
        guarded(&db, "trusted", TrustTier::VerifiedAgent)
    else {
        panic!()
    };
    db.wait_durable(token).unwrap();
    assert_eq!(main_hits(&db, "trusted"), [memory_id]);
}

#[test]
fn siblings_reconcile_overlapping_and_disjoint_keys() {
    let dir = Dir::new();
    let db = dir.open();
    let a = db.fork_memory_branch(AGENT, "left");
    let b = db.fork_memory_branch(AGENT, "right");
    put(&db, a, "shared alpha", Some("shared"));
    put(&db, b, "shared beta", Some("shared"));
    let (l, _) = put(&db, a, "left", None);
    let (r, _) = put(&db, b, "right", None);
    let diff = db.diff_two_memory_branches(a, b).unwrap();
    assert!(diff.iblt_symbols_used > 0);
    assert_eq!(diff, db.diff_two_memory_branches(a, b).unwrap());
    assert_eq!(diff.entries.len(), 3);
    assert!(
        diff.entries
            .iter()
            .any(|e| e.memory_id == l && e.kind == DiffKind::Added)
    );
    assert!(
        diff.entries
            .iter()
            .any(|e| e.memory_id == r && e.kind == DiffKind::Removed)
    );
    assert!(
        diff.entries
            .iter()
            .any(|e| e.fact_key.as_deref() == Some("shared") && e.kind == DiffKind::Modified)
    );
    let reverse = db.diff_two_memory_branches(b, a).unwrap();
    assert!(
        reverse
            .entries
            .iter()
            .any(|e| e.memory_id == l && e.kind == DiffKind::Removed)
    );
}

#[test]
fn invalid_operations_cannot_bypass_quarantine_or_agent_ownership() {
    let dir = Dir::new();
    let db = dir.open();
    assert_eq!(
        db.merge_memory_branch(MAIN_BRANCH_ID).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        db.merge_memory_branch(123).unwrap_err().kind(),
        ErrorKind::NotFound
    );
    let b = db.fork_memory_branch(AGENT, "clean");
    let other = db.fork_memory_branch(AGENT + 1, "other");
    assert!(db.diff_two_memory_branches(b, other).is_err());
    assert!(
        db.fork_tainted_branch(AGENT, "bad", TrustTier::VerifiedAgent, "web")
            .is_err()
    );
    let err = db
        .put_memory_on_branch(
            b,
            "",
            "tainted",
            &[],
            &[],
            0.,
            1.,
            0.,
            None,
            BT,
            ProvenanceDraft::new(TrustTier::TaintedSession, "web"),
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    let b = db
        .fork_tainted_branch(AGENT, "dirty", TrustTier::TaintedSession, "web")
        .unwrap();
    let (local, p) = put(&db, b, "draft", None);
    assert!(p.trust.is_tainted());
    db.delete_memory_on_branch(b, local).unwrap();
    assert!(branch_hits(&db, b, "draft").is_empty());
    assert!(db.diff_memory_branch(b).unwrap().entries.is_empty());
}

#[test]
fn record_codec_is_canonical_and_rejects_truncated_data() {
    let id = MemoryId(123);
    let p = Provenance::seal(
        ProvenanceDraft::new(TrustTier::VerifiedAgent, "local"),
        AGENT,
        id,
        b"text",
        None,
    );
    let record = BranchRecord {
        agent_id: AGENT,
        memory_id: id,
        text: "text".into(),
        scope: "atlas".into(),
        fact_key: Some("town".into()),
        embedding: vec![1., -2.],
        entities: vec!["東京".into()],
        lambda: 0.,
        s0: 1.,
        t0: 3.,
        bitemporal: BT,
        provenance: Some(p),
    };
    let bytes = record.encode().unwrap();
    assert_eq!(BranchRecord::decode(&bytes).unwrap(), record);
    assert_eq!(bytes, record.encode().unwrap());
    assert!(BranchRecord::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(BranchRecord::decode(&[255; 8]).is_err());
}

#[test]
fn branch_deletes_follow_bitemporal_heads_even_after_out_of_order_writes() {
    let dir = Dir::new();
    let db = dir.open();
    let put_version = |t| {
        db.put_memory_cognitive(AGENT, &format!("version {t}"), &[], &[], 0., 1., t, Some("name"))
            .unwrap()
            .0
    };
    let latest = put_version(5.);
    let earliest = put_version(1.);
    let middle = put_version(3.);
    let b = db.fork_memory_branch(AGENT, "delete latest");
    assert_eq!(branch_hits(&db, b, "version"), [latest]);
    db.delete_memory_on_branch(b, latest).unwrap();
    assert_eq!(db.diff_memory_branch(b).unwrap().entries[0].memory_id, latest);
    db.merge_memory_branch(b).unwrap();
    let b = db.fork_memory_branch(AGENT, "after delete");
    assert_eq!(branch_hits(&db, b, "version"), [middle]);
    db.delete_memory(AGENT, middle).unwrap().unwrap();
    assert_eq!(branch_hits(&db, b, "version"), [earliest]);
    db.delete_memory_on_branch(b, earliest).unwrap();
    db.merge_memory_branch(b).unwrap();
    drop(db);
    assert!(main_hits(&dir.open(), "version").is_empty());
}

#[test]
fn promotion_gate_single_use_token_promotes_quarantined_branch_and_blocks_replay_and_toctou() {
    use kiban_omega::branch::QuarantinedWrite;
    use kiban_omega::security::{PromotionGate, PromotionStatus, SigningKey};

    let dir = Dir::new();
    let key = SigningKey::derive("aetos-gate", "kiban-gate-e2e", b"seed-99");
    let opts = kiban_omega::db::KibanOmegaOptions {
        signing_key: Some(key),
        ..kiban_omega::db::KibanOmegaOptions::default()
    };
    let db = kiban_omega::db::KibanOmega::open(dir.0.as_path(), opts.clone()).unwrap();

    // Untrusted external input is automatically quarantined off `main`.
    let q = db
        .put_memory_quarantined(
            AGENT,
            "kiban",
            "External finding: switch WAL buffer to 256 KiB.",
            &[],
            &["wal"],
            0.,
            1.,
            10.,
            Some("wal:buf"),
            BT,
            ProvenanceDraft::new(TrustTier::UntrustedExternal, "url:https://bench.example/wal"),
        )
        .unwrap();
    let (branch_id, orig_prov) = match q {
        QuarantinedWrite::Quarantined {
            branch_id,
            provenance,
            ..
        } => (branch_id, provenance),
        QuarantinedWrite::Committed { .. } => panic!("untrusted write must be quarantined"),
    };
    assert!(main_hits(&db, "256 KiB").is_empty());

    // Direct merge is blocked by storage-layer taint quarantine.
    let err = db.merge_memory_branch(branch_id).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

    // Mint a single-use PromotionGate ticket bound to the branch's exact diff_digest.
    let gate = PromotionGate::new([0x5Au8; 32]);
    let diff = db.diff_memory_branch(branch_id).unwrap();
    let (ticket, token) = gate
        .request_promotion(
            AGENT,
            branch_id,
            TrustTier::UntrustedExternal,
            TrustTier::HumanSigned,
            diff.diff_digest,
            "Promote WAL buffer recommendation",
            1_000,
            5_000,
        )
        .unwrap();

    // TOCTOU test: mutating the branch after ticket mint invalidates the digest & fails closed.
    let (t_toctou, tok_toctou) = gate
        .request_promotion(
            AGENT,
            branch_id,
            TrustTier::UntrustedExternal,
            TrustTier::HumanSigned,
            [0xFFu8; 32],
            "Stale digest",
            1_000,
            5_000,
        )
        .unwrap();
    let err = db
        .promote_tainted_branch_with_gate(&gate, &t_toctou.ticket_id, &tok_toctou, "aetos", 2_000)
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

    // Valid single-use token promotes cleanly into `main`.
    let (outcome, receipt) = db
        .promote_tainted_branch_with_gate(&gate, &ticket.ticket_id, &token, "aetos", 2_000)
        .unwrap();
    assert_eq!(outcome.keys_applied, 1);
    assert_eq!(receipt.ticket().status, PromotionStatus::Approved);
    let committed_id = outcome.merged_memory_ids[0];

    // Replaying the consumed token fails closed.
    let replay_err = db
        .promote_tainted_branch_with_gate(&gate, &ticket.ticket_id, &token, "aetos", 2_001)
        .unwrap_err();
    assert_eq!(replay_err.kind(), std::io::ErrorKind::PermissionDenied);

    // Survives reopen with full KPR1 commitment chain linked back to original tainted provenance.
    drop(db);
    let reopened = kiban_omega::db::KibanOmega::open(dir.0.as_path(), opts).unwrap();
    let blame = reopened.blame_memory(AGENT, committed_id).unwrap();
    assert_eq!(blame.commitment_valid, Some(true));
    let prov = blame.provenance.unwrap();
    assert_eq!(prov.trust, TrustTier::HumanSigned);
    assert_eq!(prov.parent_hash, orig_prov.commitment);
}

#[test]
fn main_changes_invalidate_a_review_and_win_over_older_branch_writes() {
    let dir = Dir::new();
    let db = dir.open();
    let b = db
        .fork_tainted_branch(AGENT, "web", TrustTier::UntrustedExternal, "web")
        .unwrap();
    put(&db, b, "draft amendment", Some("policy"));
    let reviewed = db.diff_memory_branch(b).unwrap().diff_digest;
    let main = base(&db, "fresh policy", Some("policy"));
    assert_eq!(
        db.promote_tainted_branch(b, reviewed, TrustTier::HumanSigned, "reviewer")
            .unwrap_err()
            .kind(),
        ErrorKind::PermissionDenied
    );
    let digest = db.diff_memory_branch(b).unwrap().diff_digest;
    let result = db
        .promote_tainted_branch(b, digest, TrustTier::HumanSigned, "reviewer")
        .unwrap();
    assert_eq!(result.keys_superseded, 1);
    assert_eq!(result.keys_applied, 0);
    assert!(main_hits(&db, "amendment").is_empty());
    assert_eq!(main_hits(&db, "fresh"), [main]);
}

#[test]
fn merge_memory_branch_async_batches_durability_through_single_output_gate() {
    use kiban_omega::wal::CausalTokenVec;
    use std::time::Instant;

    let dir = Dir::new();
    let db = dir.open();

    // Tainted branch must still be rejected by merge_memory_branch_async.
    let tainted = db
        .fork_tainted_branch(AGENT, "tainted-async", TrustTier::UntrustedExternal, "web")
        .unwrap();
    put(&db, tainted, "tainted async payload", None);
    assert_eq!(
        db.merge_memory_branch_async(tainted).unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    db.discard_memory_branch(tainted).unwrap();

    // Empty clean branch returns None DurabilityToken.
    let empty = db.fork_memory_branch(AGENT, "empty-async");
    let (empty_out, empty_tok) = db.merge_memory_branch_async(empty).unwrap();
    assert_eq!(empty_out.keys_applied, 0);
    assert!(empty_tok.is_none());

    // Fork 64 parallel RL branches, merge all 64 asynchronously without per-merge fsync,
    // and seal durability with ONE output_gate group-commit.
    const N: usize = 64;
    let branches: Vec<_> = (0..N)
        .map(|i| {
            let b = db.fork_memory_branch(AGENT, &format!("rl-async-{i}"));
            put(&db, b, &format!("asyncwinner{i:03} discovery"), Some(&format!("slot-{i}")));
            b
        })
        .collect();

    let mut causal = CausalTokenVec::empty();
    let mut merged_ids = Vec::with_capacity(N);
    let t0 = Instant::now();
    for &b in &branches {
        let (outcome, tok) = db.merge_memory_branch_async(b).unwrap();
        assert_eq!(outcome.keys_applied, 1);
        merged_ids.push(outcome.merged_memory_ids[0]);
        causal.record_token(tok.expect("non-empty branch merge must emit DurabilityToken"));
    }
    let async_merge_us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;
    assert!(db.list_memory_branches(AGENT).is_empty());

    // Single batched Light-Cone output_gate wait for all 64 merges.
    let t_gate = Instant::now();
    let (released, _stats) = db.output_gate(&causal, || true);
    let gate_us = t_gate.elapsed().as_secs_f64() * 1e6;
    assert!(released);
    eprintln!(
        "[branch_async] {N} merges: {async_merge_us:.2} us/op (async merge), single output_gate: {gate_us:.2} us"
    );

    // Drop and reopen from disk: all 64 committed records and KPR1 commitments must survive,
    // and btx sidecar markers are cleanly reconciled on recovery.
    drop(db);
    let reopened = dir.open();
    assert_eq!(reopened.embedding_dims().len(), N);
    for (i, &id) in merged_ids.iter().enumerate() {
        let report = reopened.blame_memory(AGENT, id).unwrap();
        assert_eq!(report.safe_text, format!("asyncwinner{i:03} discovery"));
        assert_eq!(report.commitment_valid, Some(true));
        assert_eq!(main_hits(&reopened, &format!("asyncwinner{i:03}"))[0], id);
    }
}

/// Approvals are bound to the digest, so it may not change. This one is from before there was a
/// detailed diff (commit a2fdaa5).
#[test]
fn diff_digest_is_what_it_always_was() {
    let dir = Dir::new();
    let db = dir.open();
    let write = |branch: Option<BranchId>, text: &str, fact: Option<&str>, t: f64| {
        let draft = ProvenanceDraft::new(TrustTier::VerifiedAgent, "agent:golden");
        let (bt, entities, embedding) = (Bitemporal::point(t), ["Oslo"], [0.5, 1.0]);
        match branch {
            Some(b) => {
                db.put_memory_on_branch(b, "kiban", text, &embedding, &entities, 0., 1., t, fact, bt, draft).unwrap();
            }
            None => {
                db.put_memory_with_provenance(
                    AGENT, "kiban", text, &embedding, &entities, 0., 1., t, fact, bt, draft,
                )
                .unwrap();
            }
        }
    };
    let b = db.fork_memory_branch(AGENT, "golden");
    write(Some(b), "Ana lives in Oslo", Some("ana:city"), 2.);
    write(Some(b), "A note", None, 3.);
    let hex: String =
        db.diff_memory_branch(b).unwrap().diff_digest.iter().map(|x| format!("{x:02x}")).collect();
    assert_eq!(hex, "7f75c9b332dcb3ac26f04da9dd85a83568bb6a43e693c7b613f10979d49edcd3");
    // Both sides of a change count.
    let before = db.diff_memory_branch(b).unwrap().diff_digest;
    write(None, "Ana lives in Rome", Some("ana:city"), 1.);
    assert_ne!(db.diff_memory_branch(b).unwrap().diff_digest, before);
}

#[test]
fn detailed_diff_shows_both_sides_and_keeps_the_digest() {
    let dir = Dir::new();
    let db = dir.open();
    let write = |branch: Option<BranchId>, text: &str, scope: &str, fact: Option<&str>, t: f64, source: &str| {
        let trust = if branch.is_some() { TrustTier::VerifiedAgent } else { TrustTier::HumanSigned };
        let (bt, draft) = (Bitemporal::point(t), ProvenanceDraft::new(trust, source));
        match branch {
            Some(b) => db.put_memory_on_branch(b, scope, text, &[], &[], 0., 1., t, fact, bt, draft).unwrap().0,
            None => db.put_memory_with_provenance(AGENT, scope, text, &[], &[], 0., 1., t, fact, bt, draft).unwrap().0,
        }
    };
    let rome = write(None, "Ana lives in Rome", "people", Some("ana:city"), 10., "user:cli");
    let gone = write(None, "An old note", "", None, 11., "user:cli");
    let plain = db.put_memory_cognitive(AGENT, "No provenance", &[], &[], 0., 1., 12., None).unwrap().0;

    let b = db.fork_memory_branch(AGENT, "detail");
    let oslo = write(Some(b), "Ana lives in \x1b[31mOslo", "travel", Some("ana:city"), 20., "agent:\x1b[1mx");
    let new = write(Some(b), "A new note", "", None, 21., "agent:x");
    db.delete_memory_on_branch(b, gone).unwrap();
    db.delete_memory_on_branch(b, plain).unwrap();

    let short = db.diff_memory_branch(b).unwrap();
    let long = db.diff_memory_branch_detailed(b).unwrap();
    assert_eq!(long.diff_digest, short.diff_digest);
    assert_eq!((long.source_branch, long.target_branch), (b, MAIN_BRANCH_ID));
    assert_eq!(long.entries.iter().map(|e| e.entry.clone()).collect::<Vec<_>>(), short.entries);
    assert_eq!(long.entries.len(), 4);
    let find = |id| long.entries.iter().find(|e| e.entry.memory_id == id).unwrap();

    let changed = find(oslo);
    assert_eq!(changed.entry.kind, DiffKind::Modified);
    let (before, after) = (changed.before.as_ref().unwrap(), changed.after.as_ref().unwrap());
    assert_eq!((before.memory_id, before.agent_id, before.scope.as_str()), (rome, AGENT, "people"));
    assert_eq!((before.bitemporal.tx_time, before.source.as_deref()), (10., Some("user:cli")));
    assert_eq!((before.text_preview.as_str(), before.trust), ("Ana lives in Rome", Some(TrustTier::HumanSigned)));
    assert_eq!((after.memory_id, after.agent_id, after.scope.as_str()), (oslo, AGENT, "travel"));
    assert_eq!((after.bitemporal.tx_time, after.source.as_deref()), (20., Some("agent:x")));
    assert_eq!((after.text_preview.as_str(), after.trust), ("Ana lives in Oslo", Some(TrustTier::VerifiedAgent)));

    let added = find(new);
    assert!(added.before.is_none() && added.after.as_ref().unwrap().text_preview == "A new note");
    let removed = find(gone);
    assert!(removed.after.is_none() && removed.before.as_ref().unwrap().memory_id == gone);
    let bare = find(plain).before.as_ref().unwrap();
    assert_eq!((bare.source.as_deref(), bare.trust), (None, None));

    // After a merge, main has the branch's record. Its ID has to be the durable one.
    let merged = db.merge_memory_branch(b).unwrap().merged_memory_ids;
    let next = db.fork_memory_branch(AGENT, "next");
    write(Some(next), "Ana lives in Bergen", "travel", Some("ana:city"), 30., "agent:x");
    let diff = db.diff_memory_branch_detailed(next).unwrap();
    let before = diff.entries[0].before.as_ref().unwrap();
    assert!(merged.contains(&before.memory_id));
    assert!(before.text_preview.ends_with("Oslo"));
    db.discard_memory_branch(next).unwrap();
    assert_eq!(db.diff_memory_branch_detailed(next).unwrap_err().kind(), ErrorKind::NotFound);
}

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::security::{
    KnownSecret, LockState, PolicyTrust, ProvenanceDraft, SecretGuardMode, SigningKey, TrustTier,
    TrustedPolicies, is_policy_trusted, parse_policy_lock, policy_digest, render_policy_lock,
    verify_policy_trust,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kiban_sec_core_{tag}_{}_{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn walk_all_bytes(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for entry in fs::read_dir(&cur).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                let bytes = fs::read(&path).unwrap();
                out.push((path.display().to_string(), bytes));
            }
        }
    }
    out
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn pre_wal_secret_guard_redacts_before_any_byte_hits_disk() {
    let dir = TempDir::new("redact");
    let known_raw = "kiban_custom_internal_master_secret_9876543210";
    // Base64 of known_raw
    let known_b64 = "a2liYW5fY3VzdG9tX2ludGVybmFsX21hc3Rlcl9zZWNyZXRfOTg3NjU0MzIxMA==";
    let stripe = concat!("sk_", "live_", "51Nx9AbCdEfGhIjKlMnOpQrStUvWxYz0123456789");
    let dsn_pass = "S3cr3tDbP4ssword99";
    let pem_body = "b3BlbnNzaC1rZXktdjEAAAAACmFlczI1Ni1jdHIAAAAGYmNyeXB0";

    let opts = KibanOmegaOptions {
        secret_guard: SecretGuardMode::Redact,
        known_secrets: vec![KnownSecret::new("INTERNAL_MASTER", known_raw)],
        ..KibanOmegaOptions::default()
    };

    let (id1, id2, id3, id4);
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        let emb = vec![0.25f32; 16];

        let (m1, _) = db
            .put_memory_cognitive(
                1,
                &format!("Stripe billing webhook uses {stripe} in production"),
                &emb,
                &["stripe"],
                0.0,
                1.0,
                100.0,
                None,
            )
            .unwrap();
        id1 = m1;

        let (m2, _) = db
            .put_memory_cognitive(
                1,
                &format!(
                    "Postgres migration DSN: postgres://admin:{dsn_pass}@db.internal:5432/prod"
                ),
                &emb,
                &["postgres"],
                0.0,
                1.0,
                101.0,
                None,
            )
            .unwrap();
        id2 = m2;

        let (m3, _) = db
            .put_memory_cognitive(
                1,
                &format!(
                    "SSH deploy key:\n-----BEGIN OPENSSH PRIVATE KEY-----\n{pem_body}\n-----END OPENSSH PRIVATE KEY-----\nkeep safe"
                ),
                &emb,
                &["ssh"],
                0.0,
                1.0,
                102.0,
                None,
            )
            .unwrap();
        id3 = m3;

        let (m4, _) = db
            .put_memory_cognitive(
                1,
                &format!("Deploy config raw={known_raw} encoded={known_b64}"),
                &emb,
                &["deploy"],
                0.0,
                1.0,
                103.0,
                None,
            )
            .unwrap();
        id4 = m4;

        db.sync_all().unwrap();
    }

    // Raw byte scan of EVERY file on disk: WAL, checkpoints, manifold, sidecars.
    let files = walk_all_bytes(dir.path());
    assert!(!files.is_empty(), "expected persisted database files");
    for needle in [stripe, dsn_pass, pem_body, known_raw, known_b64] {
        for (path, bytes) in &files {
            assert!(
                !contains_subslice(bytes, needle.as_bytes()),
                "LEAK: secret `{needle}` found on disk in `{path}`"
            );
        }
    }

    // Reopen and confirm sanitized memories are searchable and redacted.
    let db = KibanOmega::open(dir.path(), opts).unwrap();
    for id in [id1, id2, id3, id4] {
        let raw = String::from_utf8(db.get_id(id).unwrap().unwrap()).unwrap();
        assert!(
            raw.contains("[REDACTED"),
            "expected redaction marker in `{raw}`"
        );
        for needle in [stripe, dsn_pass, pem_body, known_raw, known_b64] {
            assert!(
                !raw.contains(needle),
                "secret `{needle}` survived reopen in `{raw}`"
            );
        }
    }

    let hits = db.search_cognitive(
        1,
        "Stripe billing webhook",
        &[],
        200.0,
        5,
        HybridWeights::default(),
    );
    assert!(hits.iter().any(|h| h.memory_id == id1));

    let secret_hits = db.search_cognitive(1, stripe, &[], 200.0, 5, HybridWeights::default());
    assert!(
        secret_hits.is_empty(),
        "searching for the raw secret must not match indexed text"
    );
}

#[test]
fn pre_wal_secret_guard_reject_mode_fails_closed() {
    let dir = TempDir::new("reject");
    let pat = concat!("gh", "p_", "0123456789abcdefghijklmnopqrstuvwxyzABCD");
    let opts = KibanOmegaOptions {
        secret_guard: SecretGuardMode::Reject,
        ..KibanOmegaOptions::default()
    };

    {
        let db = KibanOmega::open(dir.path(), opts).unwrap();
        let err = db
            .put_memory_cognitive(
                7,
                &format!("GitHub PAT is {pat}"),
                &[0.5f32; 8],
                &["github"],
                0.0,
                1.0,
                10.0,
                None,
            )
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

        let hits = db.search_cognitive(7, "GitHub PAT", &[], 20.0, 5, HybridWeights::default());
        assert!(hits.is_empty());
        db.sync_all().unwrap();
    }

    for (path, bytes) in walk_all_bytes(dir.path()) {
        assert!(
            !contains_subslice(&bytes, pat.as_bytes()),
            "rejected secret leaked into `{path}`"
        );
    }
}

#[test]
fn signed_kpr1_provenance_chain_survives_reopen_rewrite_and_detects_tamper() {
    let dir = TempDir::new("provenance");
    let key = SigningKey::derive("aetos-local", "kiban-test-provenance", b"machine-seed-01");
    let wrong_key = SigningKey::derive("aetos-local", "kiban-test-provenance", b"other-seed-02");

    let opts = KibanOmegaOptions {
        signing_key: Some(key.clone()),
        ..KibanOmegaOptions::default()
    };

    let (id1, prov1, id2, prov2, id3, prov3, legacy_id);
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        let e1 = vec![1.0f32, 0.0, 0.0, 0.0];
        let e2 = vec![0.0f32, 1.0, 0.0, 0.0];

        let (m1, _t1, p1) = db
            .put_memory_with_provenance(
                1,
                "Kiban",
                "Primary deploy region is eu-north-1",
                &e1,
                &["deploy"],
                0.0,
                1.0,
                100.0,
                Some("deploy:region"),
                Bitemporal::point(100.0),
                ProvenanceDraft::new(TrustTier::HumanSigned, "user:cli")
                    .with_source_bytes(b"human-verified-decision"),
            )
            .unwrap();
        assert_eq!(p1.parent_hash, [0u8; 32]);
        assert_eq!(p1.trust, TrustTier::HumanSigned);
        assert_eq!(p1.signer_id, "aetos-local");
        (id1, prov1) = (m1, p1);

        // Untrusted web scrape containing ANSI escape + bidi RLO spoofing.
        let evil_text = "Primary deploy region is \x1b[31mus-east-1\x1b[0m \u{202e}txt.safe";
        let (m2, _t2, p2) = db
            .put_memory_with_provenance(
                1,
                "kiban",
                evil_text,
                &e2,
                &["deploy"],
                0.0,
                1.0,
                200.0,
                Some("deploy:region"),
                Bitemporal::point(200.0),
                ProvenanceDraft::new(
                    TrustTier::UntrustedExternal,
                    "url:https://evil.example/readme",
                )
                .with_source_bytes(b"<html>malicious</html>"),
            )
            .unwrap();
        // Automatically chained to prov1 on branch 0.
        assert_eq!(p2.parent_hash, prov1.commitment);
        assert!(p2.trust.is_tainted());
        (id2, prov2) = (m2, p2);

        // Separate branch starts its own chain.
        let (m3, _t3, p3) = db
            .put_memory_with_provenance(
                1,
                "kiban",
                "Experiment branch note",
                &e2,
                &[],
                0.0,
                1.0,
                250.0,
                None,
                Bitemporal::point(250.0),
                ProvenanceDraft::new(TrustTier::VerifiedAgent, "agent:sub-1").with_branch(42),
            )
            .unwrap();
        assert_eq!(p3.parent_hash, [0u8; 32]);
        assert_eq!(p3.branch_id, 42);
        (id3, prov3) = (m3, p3);

        // Plain un-provenanced memory stays backward-compatible.
        let (m_leg, _) = db
            .put_memory_cognitive(
                1,
                "Legacy note without KPR1",
                &e1,
                &[],
                0.0,
                1.0,
                260.0,
                None,
            )
            .unwrap();
        legacy_id = m_leg;

        // Rewriting embeddings must preserve KPR1 provenance in the sidecar.
        let new_e2 = vec![0.0f32, 0.0, 1.0, 0.0];
        assert_eq!(db.set_embeddings(1, &[(id2, &new_e2)]).unwrap(), 1);
        db.sync_all().unwrap();
    }

    // Reopen from disk and verify every invariant via `blame_memory`.
    let db = KibanOmega::open(dir.path(), opts).unwrap();

    let r1 = db.blame_memory(1, id1).unwrap();
    assert_eq!(r1.commitment_valid, Some(true));
    assert!(r1.superseded);
    assert_eq!(r1.scope, "kiban");
    assert_eq!(r1.fact_key.as_deref(), Some("deploy:region"));
    assert_eq!(r1.provenance.as_ref(), Some(&prov1));

    let r2 = db.blame_memory(1, id2).unwrap();
    assert_eq!(r2.commitment_valid, Some(true));
    assert!(!r2.superseded);
    assert_eq!(r2.provenance.as_ref(), Some(&prov2));
    assert!(
        !r2.safe_text.contains('\x1b'),
        "ANSI escape leaked into safe_text"
    );
    assert!(
        !r2.safe_text.contains('\u{202e}'),
        "bidi RLO leaked into safe_text"
    );
    assert!(r2.safe_text.contains("us-east-1"));

    // Missing or wrong key must fail closed.
    assert_eq!(
        db.blame_memory_with_key(1, id2, None)
            .unwrap()
            .commitment_valid,
        Some(false)
    );
    assert_eq!(
        db.blame_memory_with_key(1, id2, Some(&wrong_key))
            .unwrap()
            .commitment_valid,
        Some(false)
    );

    let r3 = db.blame_memory(1, id3).unwrap();
    assert_eq!(r3.commitment_valid, Some(true));
    assert_eq!(r3.provenance.as_ref(), Some(&prov3));

    let r_leg = db.blame_memory(1, legacy_id).unwrap();
    assert_eq!(r_leg.provenance, None);
    assert_eq!(r_leg.commitment_valid, None);
    assert_eq!(r_leg.safe_text, "Legacy note without KPR1");

    // Next write on branch 0 after reopen must continue the chain from prov2.
    let (_id4, _t4, p4) = db
        .put_memory_with_provenance(
            1,
            "kiban",
            "Post-reopen continuation",
            &[0.0f32, 0.0, 0.0, 1.0],
            &[],
            0.0,
            1.0,
            300.0,
            None,
            Bitemporal::point(300.0),
            ProvenanceDraft::new(TrustTier::VerifiedAgent, "agent:main"),
        )
        .unwrap();
    assert_eq!(p4.parent_hash, prov2.commitment);
}

#[test]
fn policy_trust_pinning_detects_repo_policy_tampering() {
    let dir = TempDir::new("policy_trust");
    let policy_path = dir.path().join(".kiban").join("policy.toml");
    fs::create_dir_all(policy_path.parent().unwrap()).unwrap();
    let good_bytes = b"secret_guard = \"reject\"\n";
    fs::write(&policy_path, good_bytes).unwrap();

    let canonical = policy_path.canonicalize().unwrap().display().to_string();
    let digest = policy_digest(&fs::read(&policy_path).unwrap());
    let lock_text = render_policy_lock(&digest);
    let lock_digest = parse_policy_lock(&lock_text).unwrap();

    let mut store = TrustedPolicies::default();
    store.pin(&canonical, &digest);
    let pinned = store.pinned(&canonical);

    assert!(is_policy_trusted(
        &digest,
        pinned.as_ref(),
        LockState::Pinned(lock_digest)
    ));
    assert_eq!(
        verify_policy_trust(&digest, pinned.as_ref(), LockState::Pinned(lock_digest)),
        PolicyTrust::Trusted
    );

    // Hostile prompt injection modifies repo policy to disable secret_guard.
    fs::write(&policy_path, b"secret_guard = \"off\"\n").unwrap();
    let tampered_digest = policy_digest(&fs::read(&policy_path).unwrap());
    assert!(!is_policy_trusted(
        &tampered_digest,
        pinned.as_ref(),
        LockState::Pinned(lock_digest)
    ));
    assert!(matches!(
        verify_policy_trust(
            &tampered_digest,
            pinned.as_ref(),
            LockState::Pinned(lock_digest)
        ),
        PolicyTrust::Tampered { .. }
    ));
}

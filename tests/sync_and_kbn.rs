use std::io::ErrorKind;
use std::sync::Arc;

use kiban_omega::branch::BranchKind;
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::security::{KnownSecret, ProvenanceDraft, SecretGuardMode, SigningKey, TrustTier};
use kiban_omega::sim::SimBackend;
use kiban_omega::sync::{
    ImportMode, KBN_MAGIC, KBN_VERSION, KbnArchive, agent_lthash, export_kbn, import_kbn,
    sync_agents_iblt, sync_key_of, verify_kbn,
};

type Db = KibanOmega<SimBackend>;
const AGENT: u32 = 19;
const KNOWN: &str = "canary-observatory";
const TEXT: &str = "Larkspur observatory opens in September";
const EMB: [f32; 4] = [0.5, -0.25, 0.75, 0.125];
const BT: Bitemporal = Bitemporal {
    valid_from: 10.,
    valid_to: 40.,
    tx_time: 12.,
};

fn open(disk: &Arc<SimBackend>, secret_guard: SecretGuardMode) -> Db {
    Db::open_with_backend(
        disk.clone(),
        KibanOmegaOptions {
            num_lanes: 1,
            arena_capacity: 512 * 1024,
            signing_key: Some(SigningKey::new("store", [9; 32])),
            secret_guard,
            known_secrets: vec![KnownSecret::new("canary", KNOWN)],
            ..Default::default()
        },
    )
    .unwrap()
}

fn db() -> Db {
    open(&Arc::new(SimBackend::new(1)), SecretGuardMode::Redact)
}

fn signer() -> SigningKey {
    SigningKey::new("export", [7; 32])
}

fn write(db: &Db, text: &str, fact: Option<&str>) {
    db.put_memory_with_provenance(
        AGENT,
        "astronomy",
        text,
        &EMB,
        &["Larkspur", "September"],
        0.01,
        0.9,
        12.,
        fact,
        BT,
        ProvenanceDraft::new(TrustTier::HumanSigned, "user:alice")
            .with_source_bytes(b"opening schedule"),
    )
    .unwrap();
}

fn snapshot(db: &Db, agent: u32) -> KbnArchive {
    verify_kbn(&export_kbn(db, agent, None).unwrap(), None).unwrap()
}

#[test]
fn signed_round_trip_is_reproducible_searchable_and_idempotent() {
    let from = db();
    write(&from, TEXT, Some("opening"));
    write(&from, "Sundial installation", None);
    let key = signer();
    let bytes = export_kbn(&from, AGENT, Some(&key)).unwrap();
    assert_eq!(bytes, export_kbn(&from, AGENT, Some(&key)).unwrap());
    assert_eq!(&bytes[..4], KBN_MAGIC);
    assert!(bytes.windows(4).any(|w| w == b"KPR1"));
    let archive = verify_kbn(&bytes, Some(&key)).unwrap();
    assert_eq!(archive.header.version, KBN_VERSION);
    assert_eq!(archive.header.agent_id, AGENT);
    assert_eq!(archive.header.signer_id, key.id());
    assert_eq!(archive.header.record_count, 2);
    assert!(archive.records.iter().map(sync_key_of).is_sorted());
    let mut mac = blake3::Hasher::new_keyed(&[7; 32]);
    mac.update(b"kiban:kbn:v1\0");
    mac.update(&bytes[..bytes.len() - 32]);
    assert_eq!(mac.finalize().as_bytes(), &archive.signature);

    let disk = Arc::new(SimBackend::new(1));
    let target = AGENT + 1;
    let to = open(&disk, SecretGuardMode::Redact);
    let imported = import_kbn(&to, target, &bytes, Some(&key), ImportMode::MergeTrusted).unwrap();
    assert!(imported.verified_signature);
    assert_eq!(imported.records_imported, 2);
    assert_eq!(imported.records_skipped_duplicate, 0);
    assert_eq!(imported.quarantined_branch, None);
    to.sync_all().unwrap();
    drop(to);

    let to = open(&disk, SecretGuardMode::Redact);
    let hits = to.search_cognitive(target, "Larkspur", &EMB, 20., 2, HybridWeights::default());
    let id = hits[0].memory_id;
    assert_eq!(to.get_id(id).unwrap().unwrap(), TEXT.as_bytes());
    let blame = to.blame_memory(target, id).unwrap();
    assert_eq!(blame.commitment_valid, Some(true));
    assert_eq!(blame.scope, "astronomy");
    assert_eq!(blame.bitemporal, BT);
    assert_eq!(blame.fact_key.as_deref(), Some("opening"));
    let prov = blame.provenance.unwrap();
    assert_eq!(prov.trust, TrustTier::HumanSigned);
    assert_eq!(prov.source, "user:alice");
    assert_eq!(
        prov.source_hash,
        *blake3::hash(b"opening schedule").as_bytes()
    );
    assert_eq!(prov.signer_id, "store");
    let restored = snapshot(&to, target);
    let rec = restored.records.iter().find(|r| r.memory_id == id).unwrap();
    assert_eq!(rec.embedding, EMB);
    assert_eq!(rec.entities, ["Larkspur", "September"]);
    assert_eq!((rec.lambda, rec.s0, rec.t0), (0.01, 0.9, 12.));
    let again = import_kbn(&to, target, &bytes, Some(&key), ImportMode::MergeTrusted).unwrap();
    assert_eq!(
        (again.records_imported, again.records_skipped_duplicate),
        (0, 2)
    );
    assert_eq!(snapshot(&to, target), restored);
    assert!(snapshot(&to, AGENT).records.is_empty());
}

#[test]
fn tampering_or_missing_credentials_cannot_write_anything() {
    let from = db();
    let to = db();
    write(&from, TEXT, None);
    write(&from, "second entry", None);
    let key = signer();
    let mut bytes = export_kbn(&from, AGENT, Some(&key)).unwrap();
    let attempt = |data: &[u8], signer: Option<&SigningKey>| {
        import_kbn(&to, AGENT, data, signer, ImportMode::MergeTrusted)
            .unwrap_err()
            .kind()
    };
    for bad in [
        None,
        Some(SigningKey::new("other", [7; 32])),
        Some(SigningKey::new("export", [8; 32])),
    ] {
        assert_eq!(attempt(&bytes, bad.as_ref()), ErrorKind::PermissionDenied);
    }
    for offset in 0..bytes.len() {
        for bit in 0..8 {
            bytes[offset] ^= 1 << bit;
            attempt(&bytes, Some(&key));
            bytes[offset] ^= 1 << bit;
        }
    }
    for end in 0..bytes.len() {
        assert_eq!(attempt(&bytes[..end], Some(&key)), ErrorKind::InvalidData);
    }
    bytes.push(0);
    assert_eq!(attempt(&bytes, Some(&key)), ErrorKind::InvalidData);
    assert!(snapshot(&to, AGENT).records.is_empty());
    assert!(to.list_memory_branches(AGENT).is_empty());
}

#[test]
fn unsigned_integrity_and_independent_lthash_check() {
    let from = db();
    write(&from, TEXT, None);
    let mut data = export_kbn(&from, AGENT, None).unwrap();
    assert_eq!(
        verify_kbn(&data, Some(&signer())).unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    let to = db();
    let report = import_kbn(&to, AGENT, &data, None, ImportMode::MergeTrusted).unwrap();
    assert!(!report.verified_signature);
    assert_eq!(report.records_imported, 1);
    let end = data.len() - 32;
    data[13] ^= 1; // First digest byte, directly after magic, version, agent and count.
    assert_eq!(
        verify_kbn(&data, None).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    let mut checksum = blake3::Hasher::new();
    checksum.update(b"kiban:kbn:v1\0").update(&data[..end]);
    data[end..].copy_from_slice(checksum.finalize().as_bytes());
    assert_eq!(
        verify_kbn(&data, None).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
}

#[test]
fn export_guards_legacy_writes_and_reseals_redacted_provenance() {
    let disk = Arc::new(SimBackend::new(1));
    let stripe = concat!("sk_", "live_", "51Nx9AbCdEfGhIjKlMnOpQrStUvWxYz0123456789");
    let legacy = open(&disk, SecretGuardMode::Off);
    write(
        &legacy,
        &format!("observations {KNOWN} and {stripe}"),
        Some(KNOWN),
    );
    legacy.sync_all().unwrap();
    drop(legacy);

    let reject = open(&disk, SecretGuardMode::Reject);
    assert_eq!(
        export_kbn(&reject, AGENT, None).unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    drop(reject);

    let redact = open(&disk, SecretGuardMode::Redact);
    let bad_id = SigningKey::new(KNOWN, [7; 32]);
    assert_eq!(
        export_kbn(&redact, AGENT, Some(&bad_id))
            .unwrap_err()
            .kind(),
        ErrorKind::PermissionDenied
    );
    let bytes = export_kbn(&redact, AGENT, Some(&signer())).unwrap();
    for secret in [stripe, KNOWN] {
        assert!(!bytes.windows(secret.len()).any(|w| w == secret.as_bytes()));
    }
    let archive = verify_kbn(&bytes, Some(&signer())).unwrap();
    let rec = &archive.records[0];
    assert!(rec.text.contains("[REDACTED"));
    assert!(rec.provenance.as_ref().unwrap().verify(
        AGENT,
        rec.memory_id,
        rec.text.as_bytes(),
        Some(&SigningKey::new("store", [9; 32]))
    ));
}

#[test]
fn sync_keys_bind_logical_fields_but_ignore_storage_history() {
    let from = db();
    write(&from, TEXT, Some("opening"));
    let original = snapshot(&from, AGENT).records.remove(0);
    let key = sync_key_of(&original);
    let mut resealed = original.clone();
    resealed.memory_id.0 ^= 1;
    let p = resealed.provenance.as_mut().unwrap();
    p.parent_hash[0] ^= 1;
    p.commitment[0] ^= 1;
    p.signer_id = "another store".into();
    p.branch_id = 5;
    assert_eq!(sync_key_of(&resealed), key);

    let check = |change: fn(&mut kiban_omega::branch::BranchRecord)| {
        let mut changed = original.clone();
        change(&mut changed);
        assert_ne!(sync_key_of(&changed), key);
    };
    check(|r| r.agent_id += 1);
    check(|r| r.scope.clear());
    check(|r| r.fact_key = None);
    check(|r| r.bitemporal.valid_from += 1.);
    check(|r| r.bitemporal.valid_to += 1.);
    check(|r| r.bitemporal.tx_time += 1.);
    check(|r| r.text.push('!'));
    check(|r| r.entities = vec![r.entities.join("")]);
    check(|r| r.embedding[1] = -0.);
    check(|r| r.provenance.as_mut().unwrap().trust = TrustTier::VerifiedAgent);
    check(|r| r.provenance.as_mut().unwrap().source.clear());
    check(|r| r.provenance.as_mut().unwrap().source_hash[0] ^= 1);
}

#[test]
fn third_party_records_stay_quarantined() {
    let from = db();
    let to = db();
    write(&from, TEXT, Some("opening"));
    write(&from, "Larkspur closed Mondays", None);
    let bytes = export_kbn(&from, AGENT, Some(&signer())).unwrap();
    let mode = || ImportMode::QuarantineAsTainted {
        branch_name: "review".into(),
        source: "third party".into(),
    };
    assert!(import_kbn(&to, AGENT, &bytes, None, mode()).is_err());
    assert!(to.list_memory_branches(AGENT).is_empty());
    let report = import_kbn(&to, AGENT, &bytes, Some(&signer()), mode()).unwrap();
    let branch = report.quarantined_branch.unwrap();
    assert_eq!(report.records_imported, 2);
    let info = &to.list_memory_branches(AGENT)[0];
    assert_eq!(info.branch_id, branch);
    assert_eq!(info.name, "review");
    assert_eq!(info.delta_count, 2);
    assert_eq!(
        info.kind,
        BranchKind::Tainted {
            trust: TrustTier::UntrustedExternal,
            source: "third party".into()
        }
    );
    assert_eq!(
        to.search_memory_branch(branch, "Larkspur", &[], 20., 10, HybridWeights::default())
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        to.merge_memory_branch(branch).unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    assert!(
        to.search_cognitive(AGENT, "Larkspur", &[], 20., 10, HybridWeights::default())
            .is_empty()
    );
    assert!(snapshot(&to, AGENT).records.is_empty());
}

#[test]
fn rateless_sync_exchanges_only_seven_deltas_then_nothing() {
    let a = db();
    let b = db();
    let key = signer();
    for i in 0..200 {
        write(&a, &format!("shared observation {i}"), None);
        write(&b, &format!("shared observation {}", 199 - i), None);
    }
    let before_a = snapshot(&a, AGENT);
    let before_b = snapshot(&b, AGENT);
    assert_ne!(before_a.records[0].memory_id, before_b.records[0].memory_id);
    assert_eq!(before_a.header.lthash_digest, before_b.header.lthash_digest);
    assert_eq!(
        agent_lthash(&before_a.records),
        agent_lthash(&before_b.records)
    );
    let mut expected_bytes = 0;
    for (store, side, count) in [(&a, "local", 3), (&b, "remote", 4)] {
        let only_delta = db();
        for i in 0..count {
            let text = format!("{side} discovery {i}");
            write(store, &text, None);
            write(&only_delta, &text, None);
        }
        expected_bytes += export_kbn(&only_delta, AGENT, Some(&key)).unwrap().len();
    }
    let report = sync_agents_iblt(&a, &b, AGENT, Some(&key)).unwrap();
    eprintln!("first sync {report:?}");
    assert!(!report.already_in_sync);
    assert!((1..50).contains(&report.iblt_symbols_exchanged));
    assert_eq!((report.sent_to_remote, report.received_from_remote), (3, 4));
    assert_eq!(report.delta_bytes_transferred, expected_bytes);
    assert!(report.post_sync_lthash_match);
    let after_a = snapshot(&a, AGENT);
    let after_b = snapshot(&b, AGENT);
    assert_eq!(after_a.records.len(), 207);
    assert_eq!(after_b.records.len(), 207);
    assert!(
        after_a
            .records
            .iter()
            .map(sync_key_of)
            .eq(after_b.records.iter().map(sync_key_of))
    );
    let again = sync_agents_iblt(&a, &b, AGENT, Some(&key)).unwrap();
    eprintln!("second sync {again:?}");
    assert!(again.already_in_sync && again.post_sync_lthash_match);
    assert_eq!((again.sent_to_remote, again.received_from_remote), (0, 0));
    assert_eq!(
        (again.iblt_symbols_exchanged, again.delta_bytes_transferred),
        (0, 0)
    );
}

#[test]
fn repeated_legacy_content_syncs_once_without_a_reverse_archive() {
    let a = db();
    let b = db();
    for _ in 0..2 {
        a.put_memory_cognitive(AGENT, TEXT, &EMB, &[], 0., 1., 0., None)
            .unwrap();
    }
    let first = sync_agents_iblt(&a, &b, AGENT, None).unwrap();
    assert_eq!((first.sent_to_remote, first.received_from_remote), (1, 0));
    assert!(first.post_sync_lthash_match);
    assert!(
        sync_agents_iblt(&a, &b, AGENT, None)
            .unwrap()
            .already_in_sync
    );
}

#[test]
fn unsigned_kbn_cannot_launder_human_signed_trust() {
    let from = db();
    let to_unsigned = db();
    let to_signed = db();
    let key = signer();
    let draft = ProvenanceDraft::new(TrustTier::HumanSigned, "operator:aetos");
    from.put_memory_with_provenance(
        AGENT,
        "ops",
        "Always run crash tests before cutting a release",
        &EMB,
        &["release"],
        0.,
        1.,
        1.,
        Some("release.policy"),
        Bitemporal::point(1.),
        draft,
    )
    .unwrap();

    // Unsigned export -> import must downgrade HumanSigned to VerifiedAgent.
    let unsigned_bytes = export_kbn(&from, AGENT, None).unwrap();
    import_kbn(
        &to_unsigned,
        AGENT,
        &unsigned_bytes,
        None,
        ImportMode::MergeTrusted,
    )
    .unwrap();
    let imported_unsigned = snapshot(&to_unsigned, AGENT);
    assert_eq!(imported_unsigned.records.len(), 1);
    assert_eq!(
        imported_unsigned.records[0].provenance.as_ref().unwrap().trust,
        TrustTier::VerifiedAgent
    );

    // Signed export -> verified import preserves HumanSigned.
    let signed_bytes = export_kbn(&from, AGENT, Some(&key)).unwrap();
    import_kbn(
        &to_signed,
        AGENT,
        &signed_bytes,
        Some(&key),
        ImportMode::MergeTrusted,
    )
    .unwrap();
    let imported_signed = snapshot(&to_signed, AGENT);
    assert_eq!(
        imported_signed.records[0].provenance.as_ref().unwrap().trust,
        TrustTier::HumanSigned
    );
}

#[test]
fn verify_kbn_rejects_invalid_bitemporal_window() {
    let from = db();
    write(&from, TEXT, None);
    let mut bytes = export_kbn(&from, AGENT, None).unwrap();
    // Corrupt valid_from > valid_to inside the encoded record so verify_kbn must reject it.
    // Find the first occurrence of valid_from = 10.0f64.to_le_bytes() and flip it to 999.0.
    let needle = 10.0f64.to_le_bytes();
    let pos = bytes
        .windows(8)
        .position(|w| w == needle)
        .expect("valid_from bytes present in archive");
    bytes[pos..pos + 8].copy_from_slice(&999.0f64.to_le_bytes());
    // Recompute the archive's trailing unkeyed integrity hash (last 32 bytes = BLAKE3(body)).
    let body_len = bytes.len() - 32;
    let body_hash = blake3::hash(&bytes[..body_len]);
    bytes[body_len..].copy_from_slice(body_hash.as_bytes());
    let err = verify_kbn(&bytes, None).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
}

#[test]
fn set_embeddings_does_not_drift_sync_index_after_off_to_redact_reopen() {
    let sim = Arc::new(SimBackend::new(1));
    let mut off_opts = KibanOmegaOptions {
        num_lanes: 1,
        ..Default::default()
    };
    off_opts.secret_guard = SecretGuardMode::Off;
    let legacy = KibanOmega::open_with_backend(Arc::clone(&sim), off_opts).unwrap();
    let raw_secret = concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz");
    let (id, _) = legacy
        .put_memory_cognitive(
            AGENT,
            &format!("legacy token {raw_secret}"),
            &[1., 0., 0., 0.],
            &[],
            0.,
            1.,
            1.,
            None,
        )
        .unwrap();
    legacy.sync_all().unwrap();
    drop(legacy);

    // Reopen under default SecretGuardMode::Redact, prime sync index, then mutate embeddings.
    let mut redact_opts = KibanOmegaOptions {
        num_lanes: 1,
        ..Default::default()
    };
    redact_opts.secret_guard = SecretGuardMode::Redact;
    let local = KibanOmega::open_with_backend(sim, redact_opts).unwrap();
    let remote = db();

    let first = sync_agents_iblt(&local, &remote, AGENT, None).unwrap();
    assert!(first.post_sync_lthash_match);
    assert_eq!(first.sent_to_remote, 1);

    // Updating embeddings must guard the cached sync record identically to exported().
    local.set_embeddings(AGENT, &[(id, &[0., 1., 0., 0.])]).unwrap();
    let second = sync_agents_iblt(&local, &remote, AGENT, None).unwrap();
    assert!(second.post_sync_lthash_match);
    for rec in &snapshot(&remote, AGENT).records {
        assert!(!rec.text.contains(raw_secret));
    }
}

#![forbid(unsafe_code)]
//! Portable KBN1 archives and bidirectional, additive reconciliation of live memories.
//!
//! Integers and IEEE-754 fields are little-endian. KBN1 stores magic, version, agent,
//! record count, LtHash digest, a u16-length UTF-8 signer ID, u32-length branch
//! records, then a 32-byte tag. A keyed tag authenticates the archive with a shared
//! secret. An unsigned archive only detects corruption.

use std::collections::{HashMap, HashSet};
use std::io::{self, ErrorKind};

use crate::branch::{BranchId, BranchRecord};
use crate::db::KibanOmega;
use crate::integrity::{LtHash, RatelessIbltDecoder, RatelessIbltEncoder};
use crate::manifold::MemoryId;
use crate::security::{
    Provenance, ProvenanceDraft, SecretGuardMode, SigningKey, TrustTier, scrub_text_with_known,
};
use crate::wal::StorageBackend;

pub const KBN_MAGIC: &[u8; 4] = b"KBN1";
pub const KBN_VERSION: u8 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KbnHeader {
    pub version: u8,
    pub agent_id: u32,
    pub record_count: u32,
    pub lthash_digest: [u8; 32],
    pub signer_id: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KbnArchive {
    pub header: KbnHeader,
    pub records: Vec<BranchRecord>,
    pub signature: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportMode {
    MergeTrusted,
    QuarantineAsTainted { branch_name: String, source: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportReport {
    pub records_imported: usize,
    pub records_skipped_duplicate: usize,
    pub quarantined_branch: Option<BranchId>,
    pub verified_signature: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    pub already_in_sync: bool,
    pub iblt_symbols_exchanged: usize,
    pub delta_bytes_transferred: usize,
    pub sent_to_remote: usize,
    pub received_from_remote: usize,
    pub post_sync_lthash_match: bool,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason)
}

fn denied(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::PermissionDenied, reason)
}

// Legacy records get the same defaults here and when first sealed on import.
// Parent commitments and branch IDs describe a particular store's history.
fn draft_of(rec: &BranchRecord) -> ProvenanceDraft {
    rec.provenance
        .as_ref()
        .map_or_else(ProvenanceDraft::default, |p| ProvenanceDraft {
            trust: p.trust,
            source: p.source.clone(),
            source_hash: p.source_hash,
            ..Default::default()
        })
}

fn canonical_payload(rec: &BranchRecord) -> Vec<u8> {
    fn field(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    let mut out = Vec::new();
    out.extend_from_slice(&rec.agent_id.to_le_bytes());
    field(&mut out, &rec.scope);
    out.push(u8::from(rec.fact_key.is_some()));
    if let Some(key) = &rec.fact_key {
        field(&mut out, key);
    }
    let bt = rec.bitemporal;
    for t in [bt.valid_from, bt.valid_to, bt.tx_time] {
        out.extend_from_slice(&t.to_le_bytes());
    }
    field(&mut out, &rec.text);
    out.extend_from_slice(&(rec.entities.len() as u64).to_le_bytes());
    for entity in &rec.entities {
        field(&mut out, entity);
    }
    out.extend_from_slice(&(rec.embedding.len() as u64).to_le_bytes());
    for value in &rec.embedding {
        out.extend_from_slice(&value.to_le_bytes());
    }
    let draft = draft_of(rec);
    out.push(draft.trust as u8);
    field(&mut out, &draft.source);
    out.extend_from_slice(&draft.source_hash);
    out
}

/// Incremental per-agent canonical sync state maintained in RAM (`O(1)` per write/delete)
/// so `sync_agents_iblt` checks `already_in_sync` in ~50 ns with zero disk reads and fetches
/// ONLY the `Δ` missing sidecars on divergence.
#[derive(Clone, Debug, Default)]
pub(crate) struct AgentSyncIndex {
    lthash: LtHash,
    by_key: HashMap<[u8; 32], (LtHash, Vec<MemoryId>)>,
    by_short: HashMap<u64, [u8; 32]>,
    by_id: HashMap<MemoryId, [u8; 32]>,
    has_short_collision: bool,
}

impl AgentSyncIndex {
    pub(crate) fn from_records(records: &[BranchRecord]) -> Self {
        let mut idx = Self::default();
        for rec in records {
            idx.record_insert(rec);
        }
        idx
    }

    pub(crate) fn record_insert(&mut self, rec: &BranchRecord) {
        if self.by_id.contains_key(&rec.memory_id) {
            self.record_delete(rec.memory_id);
        }
        let payload = canonical_payload(rec);
        let key = *blake3::hash(&payload).as_bytes();
        let short = u64::from_le_bytes(*key.first_chunk().unwrap());
        self.by_id.insert(rec.memory_id, key);
        match self.by_key.get_mut(&key) {
            Some((_, ids)) => ids.push(rec.memory_id),
            None => {
                let mut delta = LtHash::zero();
                delta.insert_kv(&key, &payload);
                self.lthash.add_assign(&delta);
                self.by_key.insert(key, (delta, vec![rec.memory_id]));
                if let Some(prev) = self.by_short.insert(short, key)
                    && prev != key
                {
                    self.has_short_collision = true;
                }
            }
        }
    }

    pub(crate) fn record_delete(&mut self, id: MemoryId) {
        let Some(key) = self.by_id.remove(&id) else {
            return;
        };
        let remove_entry = if let Some((_, ids)) = self.by_key.get_mut(&key) {
            if let Some(pos) = ids.iter().position(|&x| x == id) {
                ids.swap_remove(pos);
            }
            ids.is_empty()
        } else {
            false
        };
        if remove_entry && let Some((delta, _)) = self.by_key.remove(&key) {
            self.lthash.sub_assign(&delta);
            let short = u64::from_le_bytes(*key.first_chunk().unwrap());
            if self.by_short.get(&short) == Some(&key) {
                self.by_short.remove(&short);
            }
        }
    }

    pub(crate) fn lthash(&self) -> &LtHash {
        &self.lthash
    }

    pub(crate) fn representative_id_for_short(&self, short: u64) -> Option<MemoryId> {
        let full = self.by_short.get(&short)?;
        self.by_key.get(full)?.1.first().copied()
    }

    pub(crate) fn contains_sync_key(&self, key: &[u8; 32]) -> bool {
        self.by_key.contains_key(key)
    }
}

/// Stable content identity independent of allocation, signing key and chain order.
pub fn sync_key_of(rec: &BranchRecord) -> [u8; 32] {
    *blake3::hash(&canonical_payload(rec)).as_bytes()
}

/// Hash the logical set, counting repeated writes of the same content only once.
pub fn agent_lthash(records: &[BranchRecord]) -> LtHash {
    let mut hash = LtHash::zero();
    let mut seen = HashSet::with_capacity(records.len());
    for rec in records {
        let payload = canonical_payload(rec);
        let key = *blake3::hash(&payload).as_bytes();
        if seen.insert(key) {
            hash.insert_kv(&key, &payload);
        }
    }
    hash
}

fn digest(records: &[BranchRecord]) -> [u8; 32] {
    let mut bytes = [0; 2048];
    for (pair, lane) in bytes
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(agent_lthash(records).lanes)
    {
        pair.copy_from_slice(&lane.to_le_bytes());
    }
    *blake3::hash(&bytes).as_bytes()
}

// A signer ID is public wire metadata. Redacting an ID would change the
// identity used for verification, so fail closed if the configured guard flags it.
fn guard_signer_id<B: StorageBackend>(db: &KibanOmega<B>, id: &str) -> io::Result<()> {
    if !id.is_empty()
        && db.secret_guard_mode() != SecretGuardMode::Off
        && scrub_text_with_known(id, db.known_secrets()).had_secrets()
    {
        return Err(denied("secret guard rejected KBN1 signer ID"));
    }
    Ok(())
}

pub(crate) fn guard_record<B: StorageBackend>(
    db: &KibanOmega<B>,
    rec: &mut BranchRecord,
) -> io::Result<()> {
    let mode = db.secret_guard_mode();
    if mode == SecretGuardMode::Off {
        return Ok(());
    }
    let scrub = |s: &mut String| -> io::Result<bool> {
        let result = scrub_text_with_known(s, db.known_secrets());
        if !result.had_secrets() {
            return Ok(false);
        }
        if mode == SecretGuardMode::Reject {
            return Err(denied("secret guard rejected KBN1 record"));
        }
        *s = result.text;
        Ok(true)
    };
    let mut reseal = scrub(&mut rec.text)?;
    scrub(&mut rec.scope)?;
    for field in rec.fact_key.iter_mut().chain(&mut rec.entities) {
        scrub(field)?;
    }
    if let Some(prov) = &mut rec.provenance {
        reseal |= scrub(&mut prov.source)?;
        if reseal {
            // The original commitment no longer describes these redacted bytes.
            *prov = Provenance::seal(
                ProvenanceDraft {
                    trust: prov.trust,
                    source: prov.source.clone(),
                    source_hash: prov.source_hash,
                    branch_id: prov.branch_id,
                    parent_hash: prov.parent_hash,
                },
                rec.agent_id,
                rec.memory_id,
                rec.text.as_bytes(),
                db.signing_key(),
            );
        }
        guard_signer_id(db, &prov.signer_id)?;
    }
    Ok(())
}

fn exported<B: StorageBackend>(db: &KibanOmega<B>, agent_id: u32) -> io::Result<Vec<BranchRecord>> {
    let mut records = db.export_agent_records(agent_id)?;
    for rec in &mut records {
        guard_record(db, rec)?;
    }
    Ok(records)
}

fn tag(body: &[u8], signer: Option<&SigningKey>) -> blake3::Hash {
    let mut h = signer.map_or_else(blake3::Hasher::new, SigningKey::keyed_hasher);
    h.update(b"kiban:kbn:v1\0");
    h.update(body);
    h.finalize()
}

fn pack(
    agent_id: u32,
    mut records: Vec<BranchRecord>,
    signer: Option<&SigningKey>,
) -> io::Result<Vec<u8>> {
    let id = signer.map_or("", SigningKey::id);
    if signer.is_some() && id.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "empty KBN1 signer ID",
        ));
    }
    let too_large = |_| io::Error::new(ErrorKind::InvalidInput, "KBN1 field exceeds wire limit");
    let signer_len = u16::try_from(id.len()).map_err(too_large)?;
    let count = u32::try_from(records.len()).map_err(too_large)?;
    records.sort_by_cached_key(sync_key_of);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(KBN_MAGIC);
    bytes.push(KBN_VERSION);
    bytes.extend_from_slice(&agent_id.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes.extend_from_slice(&digest(&records));
    bytes.extend_from_slice(&signer_len.to_le_bytes());
    bytes.extend_from_slice(id.as_bytes());
    for rec in records {
        let encoded = rec.encode()?;
        let len = u32::try_from(encoded.len()).map_err(too_large)?;
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(&encoded);
    }
    let signature = tag(&bytes, signer);
    bytes.extend_from_slice(signature.as_bytes());
    Ok(bytes)
}

/// Export the guarded, deterministic snapshot. Pass a key to authenticate it.
pub fn export_kbn<B: StorageBackend>(
    db: &KibanOmega<B>,
    agent_id: u32,
    signer: Option<&SigningKey>,
) -> io::Result<Vec<u8>> {
    guard_signer_id(db, signer.map_or("", SigningKey::id))?;
    pack(agent_id, exported(db, agent_id)?, signer)
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> io::Result<&'a [u8]> {
    bytes
        .split_off(..len)
        .ok_or_else(|| invalid("truncated KBN1 field"))
}

fn fixed<const N: usize>(bytes: &mut &[u8]) -> io::Result<[u8; N]> {
    let (field, rest) = bytes
        .split_first_chunk()
        .ok_or_else(|| invalid("truncated KBN1 field"))?;
    *bytes = rest;
    Ok(*field)
}

fn entry<'a>(bytes: &mut &'a [u8]) -> io::Result<&'a [u8]> {
    let len = u32::from_le_bytes(fixed(bytes)?);
    take(bytes, len as usize)
}

/// Check framing, authentication and content before returning any records.
/// Supplying an expected signer also rejects a downgrade to an unsigned archive.
pub fn verify_kbn(bytes: &[u8], expected_signer: Option<&SigningKey>) -> io::Result<KbnArchive> {
    let (body, &signature) = bytes
        .split_last_chunk::<32>()
        .ok_or_else(|| invalid("missing KBN1 tag"))?;
    let mut input = body;
    if take(&mut input, 4)? != KBN_MAGIC {
        return Err(invalid("bad KBN1 magic"));
    }
    let [version] = fixed(&mut input)?;
    if version != KBN_VERSION {
        return Err(invalid("unsupported KBN1 version"));
    }
    let agent_id = u32::from_le_bytes(fixed(&mut input)?);
    let record_count = u32::from_le_bytes(fixed(&mut input)?);
    let lthash_digest = fixed(&mut input)?;
    let signer_len = u16::from_le_bytes(fixed(&mut input)?);
    let signer_id = std::str::from_utf8(take(&mut input, signer_len as usize)?)
        .map_err(|_| invalid("invalid KBN1 signer ID"))?;

    // Validate framing without allocating from untrusted counts or decoding payloads.
    let mut frames = input;
    for _ in 0..record_count {
        entry(&mut frames)?;
    }
    if !frames.is_empty() {
        return Err(invalid("unexpected KBN1 trailing data"));
    }

    // blake3::Hash equality compares all 32 bytes in constant time.
    let actual = blake3::Hash::from_bytes(signature);
    if signer_id.is_empty() {
        if tag(body, None) != actual {
            return Err(invalid("invalid KBN1 checksum"));
        }
        if expected_signer.is_some() {
            return Err(denied("expected a signed KBN1 archive"));
        }
    } else {
        let key = expected_signer
            .filter(|k| k.id() == signer_id)
            .ok_or_else(|| denied("missing or incorrect KBN1 signer"))?;
        if tag(body, Some(key)) != actual {
            return Err(denied("invalid KBN1 signature"));
        }
    }

    let mut records = Vec::new();
    for _ in 0..record_count {
        let raw = entry(&mut input)?;
        let rec = BranchRecord::decode(raw)?;
        if rec.agent_id != agent_id || rec.encode()? != raw {
            return Err(invalid("noncanonical or foreign KBN1 record"));
        }
        let bt = rec.bitemporal;
        if bt.valid_from.is_nan()
            || bt.valid_to.is_nan()
            || bt.tx_time.is_nan()
            || bt.valid_from > bt.valid_to
        {
            return Err(invalid("invalid KBN1 bitemporal interval"));
        }
        records.push(rec);
    }
    if digest(&records) != lthash_digest {
        return Err(invalid("KBN1 LtHash mismatch"));
    }
    Ok(KbnArchive {
        header: KbnHeader {
            version,
            agent_id,
            record_count,
            lthash_digest,
            signer_id: signer_id.to_owned(),
        },
        records,
        signature,
    })
}

/// Authenticate the entire archive before writing. The target assigns its own IDs
/// and seals a new provenance chain. Quarantined writes never enter the main WAL.
pub fn import_kbn<B: StorageBackend>(
    db: &KibanOmega<B>,
    target_agent_id: u32,
    bytes: &[u8],
    expected_signer: Option<&SigningKey>,
    mode: ImportMode,
) -> io::Result<ImportReport> {
    let mut archive = verify_kbn(bytes, expected_signer)?;
    let existing = db.sync_index_snapshot(target_agent_id, || exported(db, target_agent_id))?;
    let mut batch_seen: HashSet<[u8; 32]> = HashSet::with_capacity(archive.records.len());
    for rec in &mut archive.records {
        rec.agent_id = target_agent_id;
        guard_record(db, rec)?;
    }
    archive.records.retain(|rec| {
        let key = sync_key_of(rec);
        !existing.contains_sync_key(&key) && batch_seen.insert(key)
    });
    let branch = match mode {
        ImportMode::MergeTrusted => None,
        ImportMode::QuarantineAsTainted {
            branch_name,
            source,
        } => Some(db.fork_tainted_branch(
            target_agent_id,
            &branch_name,
            TrustTier::UntrustedExternal,
            &source,
        )?),
    };
    let verified_signature = !archive.header.signer_id.is_empty();
    for rec in &archive.records {
        let entities: Vec<_> = rec.entities.iter().map(String::as_str).collect();
        let mut draft = draft_of(rec);
        // Unsigned KBN1 archives cannot launder TrustTier::HumanSigned into a target store.
        if !verified_signature && draft.trust == TrustTier::HumanSigned {
            draft.trust = TrustTier::VerifiedAgent;
        }
        if let Some(id) = branch {
            if let Err(err) = db.put_memory_on_branch(
                id,
                &rec.scope,
                &rec.text,
                &rec.embedding,
                &entities,
                rec.lambda,
                rec.s0,
                rec.t0,
                rec.fact_key.as_deref(),
                rec.bitemporal,
                draft,
            ) {
                let _ = db.discard_memory_branch(id);
                return Err(err);
            }
        } else {
            db.put_memory_with_provenance(
                target_agent_id,
                &rec.scope,
                &rec.text,
                &rec.embedding,
                &entities,
                rec.lambda,
                rec.s0,
                rec.t0,
                rec.fact_key.as_deref(),
                rec.bitemporal,
                draft,
            )?;
        }
    }
    Ok(ImportReport {
        records_imported: archive.records.len(),
        records_skipped_duplicate: archive.header.record_count as usize - archive.records.len(),
        quarantined_branch: branch,
        verified_signature: !archive.header.signer_id.is_empty(),
    })
}

// The encoder accepts u64. Keep full identities to reject prefix collisions
// within a peer and check the recovered delta against both full LtHashes below.
fn index(records: Vec<BranchRecord>) -> io::Result<HashMap<u64, BranchRecord>> {
    let mut by_key = HashMap::with_capacity(records.len());
    for rec in records {
        let key = sync_key_of(&rec);
        let short = u64::from_le_bytes(*key.first_chunk().unwrap());
        if let Some(previous) = by_key.insert(short, rec)
            && sync_key_of(&previous) != key
        {
            return Err(invalid("ambiguous IBLT key"));
        }
    }
    Ok(by_key)
}

fn delta(
    records: &mut HashMap<u64, BranchRecord>,
    keys: Vec<u64>,
) -> io::Result<Vec<BranchRecord>> {
    keys.into_iter()
        .map(|key| {
            records
                .remove(&key)
                .ok_or_else(|| invalid("unknown IBLT key"))
        })
        .collect()
}

fn transfer<B: StorageBackend>(
    db: &KibanOmega<B>,
    agent_id: u32,
    records: Vec<BranchRecord>,
    signer: Option<&SigningKey>,
) -> io::Result<(usize, usize)> {
    if records.is_empty() {
        return Ok((0, 0));
    }
    let bytes = pack(agent_id, records, signer)?;
    let report = import_kbn(db, agent_id, &bytes, signer, ImportMode::MergeTrusted)?;
    Ok((report.records_imported, bytes.len()))
}

/// Reconcile the union of two agents using incremental `O(1)` canonical `LtHash` equality
/// and `O(Δ)` `Rateless IBLT` peeling — fetching ONLY the missing `Δ` sidecars from disk
/// instead of scanning the full corpus.
/// Deletes are not propagated. Callers should quiesce writes during sync.
pub fn sync_agents_iblt<B1: StorageBackend, B2: StorageBackend>(
    local: &KibanOmega<B1>,
    remote: &KibanOmega<B2>,
    agent_id: u32,
    signer: Option<&SigningKey>,
) -> io::Result<SyncReport> {
    // Fast O(1) LtHash check with zero map cloning and zero disk reads once primed.
    let local_lt = local.sync_lthash_fast(agent_id, || exported(local, agent_id))?;
    let remote_lt = remote.sync_lthash_fast(agent_id, || exported(remote, agent_id))?;
    if local_lt == remote_lt {
        return Ok(SyncReport {
            already_in_sync: true,
            post_sync_lthash_match: true,
            ..Default::default()
        });
    }

    let local_snap = local.sync_index_snapshot(agent_id, || exported(local, agent_id))?;
    let remote_snap = remote.sync_index_snapshot(agent_id, || exported(remote, agent_id))?;

    if let Some(key) = signer {
        guard_signer_id(local, key.id())?;
        guard_signer_id(remote, key.id())?;
    }

    // Fast O(Δ)-disk path when no 64-bit short-key prefix collision exists in either peer.
    if !local_snap.has_short_collision && !remote_snap.has_short_collision {
        let mut left = RatelessIbltEncoder::new(local_snap.by_short.keys().copied().collect::<Vec<_>>());
        let mut right = RatelessIbltEncoder::new(remote_snap.by_short.keys().copied().collect::<Vec<_>>());
        let mut decoder = RatelessIbltDecoder::new();
        let limit = local_snap
            .by_short
            .len()
            .saturating_add(remote_snap.by_short.len())
            .saturating_mul(8)
            .saturating_add(128);
        while !decoder.is_decoded() {
            if decoder.symbols_received() >= limit {
                return Err(invalid("IBLT symbol limit exceeded"));
            }
            for _ in 0..8 {
                let mut symbol = left.next_symbol();
                symbol.sub_assign(&right.next_symbol());
                decoder.add_diff_symbol(decoder.symbols_received() as u64, symbol);
            }
        }
        let iblt_symbols_exchanged = decoder.symbols_received();
        let (left_keys, right_keys) = decoder.into_results();

        fn fetch_delta<B: StorageBackend>(
            db: &KibanOmega<B>,
            agent_id: u32,
            snap: &AgentSyncIndex,
            keys: Vec<u64>,
        ) -> io::Result<Vec<BranchRecord>> {
            let mut out = Vec::with_capacity(keys.len());
            for k in keys {
                let id = snap
                    .representative_id_for_short(k)
                    .ok_or_else(|| invalid("unknown IBLT key"))?;
                let mut rec = db
                    .export_agent_record(agent_id, id)?
                    .ok_or_else(|| invalid("missing cognitive record for IBLT delta"))?;
                guard_record(db, &mut rec)?;
                out.push(rec);
            }
            Ok(out)
        }

        let to_remote = fetch_delta(local, agent_id, &local_snap, left_keys)?;
        let to_local = fetch_delta(remote, agent_id, &remote_snap, right_keys)?;
        let union = local_lt.add(&agent_lthash(&to_local));
        if union != remote_lt.add(&agent_lthash(&to_remote)) {
            return Err(invalid("IBLT difference failed full LtHash verification"));
        }

        let (sent_to_remote, sent_bytes) = transfer(remote, agent_id, to_remote, signer)?;
        let (received_from_remote, received_bytes) = transfer(local, agent_id, to_local, signer)?;
        let post_local = local.sync_index_snapshot(agent_id, || exported(local, agent_id))?;
        let post_remote = remote.sync_index_snapshot(agent_id, || exported(remote, agent_id))?;
        let post_sync_lthash_match =
            *post_local.lthash() == union && *post_remote.lthash() == union;
        return Ok(SyncReport {
            already_in_sync: false,
            iblt_symbols_exchanged,
            delta_bytes_transferred: sent_bytes + received_bytes,
            sent_to_remote,
            received_from_remote,
            post_sync_lthash_match,
        });
    }

    // Fallback path if a 64-bit short-key prefix collision was detected.
    let a = exported(local, agent_id)?;
    let b = exported(remote, agent_id)?;
    let mut a = index(a)?;
    let mut b = index(b)?;
    let mut left = RatelessIbltEncoder::new(a.keys().copied().collect::<Vec<_>>());
    let mut right = RatelessIbltEncoder::new(b.keys().copied().collect::<Vec<_>>());
    let mut decoder = RatelessIbltDecoder::new();
    let limit = a
        .len()
        .saturating_add(b.len())
        .saturating_mul(8)
        .saturating_add(128);
    while !decoder.is_decoded() {
        if decoder.symbols_received() >= limit {
            return Err(invalid("IBLT symbol limit exceeded"));
        }
        for _ in 0..8 {
            let mut symbol = left.next_symbol();
            symbol.sub_assign(&right.next_symbol());
            decoder.add_diff_symbol(decoder.symbols_received() as u64, symbol);
        }
    }
    let iblt_symbols_exchanged = decoder.symbols_received();
    let (left_keys, right_keys) = decoder.into_results();
    let to_remote = delta(&mut a, left_keys)?;
    let to_local = delta(&mut b, right_keys)?;
    let union = local_lt.add(&agent_lthash(&to_local));
    if union != remote_lt.add(&agent_lthash(&to_remote)) {
        return Err(invalid("IBLT difference failed full LtHash verification"));
    }

    let (sent_to_remote, sent_bytes) = transfer(remote, agent_id, to_remote, signer)?;
    let (received_from_remote, received_bytes) = transfer(local, agent_id, to_local, signer)?;
    let post_sync_lthash_match = agent_lthash(&exported(local, agent_id)?) == union
        && agent_lthash(&exported(remote, agent_id)?) == union;
    Ok(SyncReport {
        already_in_sync: false,
        iblt_symbols_exchanged,
        delta_bytes_transferred: sent_bytes + received_bytes,
        sent_to_remote,
        received_from_remote,
        post_sync_lthash_match,
    })
}

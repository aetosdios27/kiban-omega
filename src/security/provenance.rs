//! Trust tiers, tamper-evident provenance chains, and `kiban blame` verification.
//!
//! Serializes into the forward-compatible `KPR1` trailer inside [`crate::cognitive::Extras`] so
//! existing v0.2/v0.3 records decode cleanly with `provenance: None`.

use crate::cognitive::Bitemporal;
use crate::manifold::MemoryId;

/// Wire tag inside `CognitiveRecord`'s `Extras` trailer.
pub(crate) const PROVENANCE_TAG: &[u8; 4] = b"KPR1";
const PROVENANCE_FORMAT_VERSION: u8 = 1;

/// Trust hierarchy enforced on cognitive memory writes and branch promotions.
///
/// Strictly ordered: `UntrustedExternal < TaintedSession < VerifiedAgent < HumanSigned`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TrustTier {
    /// Content scraped or ingested directly from an untrusted external source (web, email, PR).
    UntrustedExternal = 0,
    /// Memory written during a session that has already consumed untrusted external input.
    TaintedSession = 1,
    /// Memory written by an authenticated local agent on a clean session.
    #[default]
    VerifiedAgent = 2,
    /// Memory explicitly authored or promoted out-of-band by a human signer.
    HumanSigned = 3,
}

impl TrustTier {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::UntrustedExternal),
            1 => Some(Self::TaintedSession),
            2 => Some(Self::VerifiedAgent),
            3 => Some(Self::HumanSigned),
            _ => None,
        }
    }

    /// True if this memory must be quarantined from trusted `main` memory until promoted.
    #[must_use]
    pub const fn is_tainted(self) -> bool {
        (self as u8) < (Self::VerifiedAgent as u8)
    }
}

/// 32-byte symmetric signing key for BLAKE3-keyed provenance commitments (`kiban blame`).
///
/// Zeroized on drop.
#[derive(Clone)]
pub struct SigningKey {
    id: String,
    key: [u8; 32],
}

impl SigningKey {
    #[must_use]
    pub fn new(id: impl Into<String>, key: [u8; 32]) -> Self {
        Self { id: id.into(), key }
    }

    /// Derives a deterministic 32-byte signing key from caller key material (e.g. an Ed25519
    /// private seed or local machine keyfile).
    #[must_use]
    pub fn derive(id: impl Into<String>, context: &str, seed: &[u8]) -> Self {
        Self {
            id: id.into(),
            key: blake3::derive_key(context, seed),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub(crate) fn keyed_hasher(&self) -> blake3::Hasher {
        blake3::Hasher::new_keyed(&self.key)
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        self.key.fill(0);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl std::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SigningKey({}: [REDACTED])", self.id)
    }
}

/// Caller-supplied provenance intent passed into a cognitive memory write.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceDraft {
    pub trust: TrustTier,
    /// Origin descriptor (e.g. `"user:cli"`, `"url:https://example.com"`, `"git:feat/auth"`).
    pub source: String,
    /// Optional raw bytes of the source artifact whose BLAKE3 digest is bound into provenance.
    pub source_hash: [u8; 32],
    /// Branch identifier (`0` = `main`, non-zero = forked or tainted branch).
    pub branch_id: u64,
    /// Optional previous provenance commitment in the same agent/branch chain.
    pub parent_hash: [u8; 32],
}

impl ProvenanceDraft {
    #[must_use]
    pub fn new(trust: TrustTier, source: impl Into<String>) -> Self {
        let source = source.into();
        let source_hash = *blake3::hash(source.as_bytes()).as_bytes();
        Self {
            trust,
            source,
            source_hash,
            branch_id: 0,
            parent_hash: [0u8; 32],
        }
    }

    #[must_use]
    pub fn with_source_bytes(mut self, bytes: &[u8]) -> Self {
        self.source_hash = *blake3::hash(bytes).as_bytes();
        self
    }

    #[must_use]
    pub fn with_branch(mut self, branch_id: u64) -> Self {
        self.branch_id = branch_id;
        self
    }

    #[must_use]
    pub fn with_parent(mut self, parent_hash: [u8; 32]) -> Self {
        self.parent_hash = parent_hash;
        self
    }
}

/// Persisted cryptographic provenance attached to a single cognitive memory (`KPR1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub trust: TrustTier,
    pub branch_id: u64,
    pub source: String,
    pub source_hash: [u8; 32],
    pub parent_hash: [u8; 32],
    /// Empty for an unkeyed integrity commitment; non-empty when MACed with a [`SigningKey`].
    pub signer_id: String,
    /// Canonical BLAKE3 commitment (unkeyed if `signer_id` is empty, keyed MAC otherwise).
    pub commitment: [u8; 32],
}

impl Provenance {
    /// Builds and seals a [`Provenance`] record bound to the exact persisted memory bytes.
    #[must_use]
    pub fn seal(
        draft: ProvenanceDraft,
        agent_id: u32,
        memory_id: MemoryId,
        persisted_text: &[u8],
        signer: Option<&SigningKey>,
    ) -> Self {
        let signer_id = signer.map_or_else(String::new, |k| k.id.clone());
        let mut prov = Self {
            trust: draft.trust,
            branch_id: draft.branch_id,
            source: draft.source,
            source_hash: draft.source_hash,
            parent_hash: draft.parent_hash,
            signer_id,
            commitment: [0u8; 32],
        };
        prov.commitment = prov.compute_commitment(agent_id, memory_id, persisted_text, signer);
        prov
    }

    fn compute_commitment(
        &self,
        agent_id: u32,
        memory_id: MemoryId,
        persisted_text: &[u8],
        signer: Option<&SigningKey>,
    ) -> [u8; 32] {
        let mut hasher = match signer {
            Some(sk) => blake3::Hasher::new_keyed(&sk.key),
            None => blake3::Hasher::new(),
        };
        hasher.update(b"kiban:provenance:v1\0");
        hasher.update(&agent_id.to_le_bytes());
        hasher.update(&memory_id.0.to_le_bytes());
        hasher.update(&[self.trust as u8]);
        hasher.update(&self.branch_id.to_le_bytes());
        hasher.update(&(self.source.len() as u32).to_le_bytes());
        hasher.update(self.source.as_bytes());
        hasher.update(&self.source_hash);
        hasher.update(&self.parent_hash);
        hasher.update(&(self.signer_id.len() as u32).to_le_bytes());
        hasher.update(self.signer_id.as_bytes());
        hasher.update(blake3::hash(persisted_text).as_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Verifies the stored commitment against the persisted text bytes.
    ///
    /// For signed records (`!signer_id.is_empty()`), a matching [`SigningKey`] is required;
    /// passing `None` fails closed (`false`).
    #[must_use]
    pub fn verify(
        &self,
        agent_id: u32,
        memory_id: MemoryId,
        persisted_text: &[u8],
        signer: Option<&SigningKey>,
    ) -> bool {
        if !self.signer_id.is_empty() {
            let Some(sk) = signer else {
                return false;
            };
            if sk.id != self.signer_id {
                return false;
            }
            let expected = self.compute_commitment(agent_id, memory_id, persisted_text, Some(sk));
            ct_eq_32(&self.commitment, &expected)
        } else {
            let expected = self.compute_commitment(agent_id, memory_id, persisted_text, None);
            ct_eq_32(&self.commitment, &expected)
        }
    }

    /// Encoded payload length (excluding the 4-byte `KPR1` tag).
    #[must_use]
    pub(crate) fn encoded_body_len(&self) -> usize {
        // version(1) + trust(1) + branch_id(8) + source_len(2) + source + source_hash(32)
        // + parent_hash(32) + signer_len(2) + signer + commitment(32)
        1 + 1 + 8 + 2 + self.source.len() + 32 + 32 + 2 + self.signer_id.len() + 32
    }

    /// Total wire length including `KPR1` tag.
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        PROVENANCE_TAG.len() + self.encoded_body_len()
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(PROVENANCE_TAG);
        out.push(PROVENANCE_FORMAT_VERSION);
        out.push(self.trust as u8);
        out.extend_from_slice(&self.branch_id.to_le_bytes());
        out.extend_from_slice(&(self.source.len() as u16).to_le_bytes());
        out.extend_from_slice(self.source.as_bytes());
        out.extend_from_slice(&self.source_hash);
        out.extend_from_slice(&self.parent_hash);
        out.extend_from_slice(&(self.signer_id.len() as u16).to_le_bytes());
        out.extend_from_slice(self.signer_id.as_bytes());
        out.extend_from_slice(&self.commitment);
    }

    pub(crate) fn decode_body(data: &[u8]) -> Option<(Self, &[u8])> {
        if data.len() < 1 + 1 + 8 + 2 {
            return None;
        }
        if data[0] != PROVENANCE_FORMAT_VERSION {
            return None;
        }
        let trust = TrustTier::from_u8(data[1])?;
        let branch_id = u64::from_le_bytes(data[2..10].try_into().ok()?);
        let src_len = u16::from_le_bytes(data[10..12].try_into().ok()?) as usize;
        let mut off = 12usize;
        if off + src_len + 32 + 32 + 2 > data.len() {
            return None;
        }
        let source = String::from_utf8(data[off..off + src_len].to_vec()).ok()?;
        off += src_len;
        let source_hash: [u8; 32] = data[off..off + 32].try_into().ok()?;
        off += 32;
        let parent_hash: [u8; 32] = data[off..off + 32].try_into().ok()?;
        off += 32;
        let signer_len = u16::from_le_bytes(data[off..off + 2].try_into().ok()?) as usize;
        off += 2;
        if off + signer_len + 32 > data.len() {
            return None;
        }
        let signer_id = String::from_utf8(data[off..off + signer_len].to_vec()).ok()?;
        off += signer_len;
        let commitment: [u8; 32] = data[off..off + 32].try_into().ok()?;
        off += 32;
        Some((
            Self {
                trust,
                branch_id,
                source,
                source_hash,
                parent_hash,
                signer_id,
                commitment,
            },
            &data[off..],
        ))
    }
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Output of `kiban why` / [`crate::db::KibanOmega::blame_memory`]: full provenance, trust tier,
/// terminal-sanitized text preview, and cryptographic commitment verification.
#[derive(Clone, Debug, PartialEq)]
pub struct BlameReport {
    pub agent_id: u32,
    pub memory_id: MemoryId,
    /// Text stripped of ANSI/control/bidi escapes when the memory is tainted (or always clean
    /// for terminal display).
    pub safe_text: String,
    pub scope: String,
    pub fact_key: Option<String>,
    pub bitemporal: Bitemporal,
    pub superseded: bool,
    pub provenance: Option<Provenance>,
    /// `Some(true)` if provenance commitment verifies against persisted text; `Some(false)` on
    /// tamper or missing/mismatched signing key; `None` if the record predates `KPR1`.
    pub commitment_valid: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_round_trips_and_detects_tamper() {
        let key = SigningKey::derive("aetos-ssh", "kiban test key", b"seed-material");
        let draft = ProvenanceDraft::new(TrustTier::HumanSigned, "user:cli")
            .with_source_bytes(b"raw input doc")
            .with_branch(7);
        let id = MemoryId(42);
        let prov = Provenance::seal(draft, 1, id, b"Ana moved to Oslo", Some(&key));

        let mut buf = Vec::new();
        prov.encode_into(&mut buf);
        assert_eq!(buf.len(), prov.wire_len());
        let body = buf.strip_prefix(PROVENANCE_TAG).unwrap();
        let (back, rem) = Provenance::decode_body(body).unwrap();
        assert!(rem.is_empty());
        assert_eq!(back, prov);

        assert!(back.verify(1, id, b"Ana moved to Oslo", Some(&key)));
        assert!(!back.verify(1, id, b"Ana moved to Paris", Some(&key)));
        assert!(!back.verify(1, id, b"Ana moved to Oslo", None));
        let wrong = SigningKey::derive("aetos-ssh", "kiban test key", b"other-seed");
        assert!(!back.verify(1, id, b"Ana moved to Oslo", Some(&wrong)));
    }
}

//! Scoped, revocable bearer credentials for memory operations.
//!
//! The store retains only token digests. Authenticate against the live store on each
//! operation, since a previously returned lease snapshot cannot reflect revocations.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io;
use std::sync::atomic::{Ordering, compiler_fence};

pub const LEASE_ID_PREFIX: &str = "kbn_lid_";
pub const LEASE_TOKEN_PREFIX: &str = "kbn_lease_";
pub const MAX_SUBJECT_LEN: usize = 128;
pub const MAX_SCOPES_PER_LEASE: usize = 64;
pub const MAX_SCOPE_NAME_LEN: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryCapabilityScope {
    ReadMain,
    WriteBranch,
    ForkBranch,
    PromoteToMain,
    PurgeMemory,
    SyncPeer,
    ReadScope(String),
    WriteScope(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOp {
    Read,
    Write,
    Fork,
    Promote,
    Purge,
    Sync,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAction<'a> {
    pub op: MemoryOp,
    pub agent_id: u32,
    /// Zero denotes main.
    pub branch_id: u64,
    pub scope: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseStatus {
    Active,
    Expired,
    Revoked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseDenyReason {
    Revoked,
    Expired,
    EmptyScopes,
    ScopeMismatch,
    AgentMismatch,
    UnknownToken,
    MalformedToken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseDecision {
    Allow,
    Deny { reason: LeaseDenyReason },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseError {
    EmptySubject,
    SubjectTooLong,
    InvalidSubjectCharacters,
    EmptyScopes,
    TooManyScopes,
    InvalidScope,
    InvalidTtl,
    TimestampOverflow,
    RandomnessUnavailable,
}

impl fmt::Display for LeaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot mint memory lease ({self:?})")
    }
}

impl std::error::Error for LeaseError {}

/// Fill the entire buffer or fail closed. Never fall back to a clock or process ID.
pub(super) fn random_bytes<const N: usize>() -> io::Result<[u8; N]> {
    #[cfg(unix)]
    {
        use io::Read;
        let mut bytes = [0; N];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    #[cfg(not(unix))]
    {
        Err(io::ErrorKind::Unsupported.into())
    }
}

pub(super) fn random_id(prefix: &str) -> io::Result<String> {
    use fmt::Write;
    let mut id = String::with_capacity(prefix.len() + 32);
    id.push_str(prefix);
    for byte in random_bytes::<16>()? {
        write!(id, "{byte:02x}").expect("writing to String");
    }
    Ok(id)
}

/// Returned only at mint time. Keep the exposed string out of logs.
pub struct RawLeaseToken(Vec<u8>);

impl RawLeaseToken {
    fn generate() -> io::Result<Self> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut bytes = random_bytes::<32>()?;
        let mut token = Vec::with_capacity(LEASE_TOKEN_PREFIX.len() + 64);
        token.extend_from_slice(LEASE_TOKEN_PREFIX.as_bytes());
        for &byte in &bytes {
            token.push(HEX[usize::from(byte >> 4)]);
            token.push(HEX[usize::from(byte & 15)]);
        }
        bytes.fill(0);
        compiler_fence(Ordering::SeqCst);
        Ok(Self(token))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).expect("lease tokens are ASCII")
    }
}

impl fmt::Debug for RawLeaseToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RawLeaseToken([REDACTED])")
    }
}

impl Drop for RawLeaseToken {
    fn drop(&mut self) {
        self.0.fill(0);
        compiler_fence(Ordering::SeqCst);
    }
}

fn token_digest(token: &str) -> Option<blake3::Hash> {
    let hex = token.strip_prefix(LEASE_TOKEN_PREFIX)?;
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    Some(
        blake3::Hasher::new()
            .update(b"kiban:lease:token:v1\0")
            .update(token.as_bytes())
            .finalize(),
    )
}

// Match retrieval::scope::Scopes::set, including Unicode case conversion.
fn normalized_scope(name: &str) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > MAX_SCOPE_NAME_LEN
        || trimmed.chars().any(char::is_control)
    {
        return None;
    }
    let normalized = trimmed.to_lowercase();
    (normalized.chars().count() <= MAX_SCOPE_NAME_LEN).then_some(normalized)
}

impl MemoryCapabilityScope {
    fn allows(&self, action: &MemoryAction<'_>, project: Option<&str>) -> bool {
        use MemoryOp::*;
        let branch = action.branch_id != 0;
        match self {
            Self::ReadMain => action.op == Read,
            Self::WriteBranch => action.op == Fork || (branch && matches!(action.op, Read | Write)),
            Self::ForkBranch => action.op == Fork || (branch && action.op == Read),
            Self::PromoteToMain => action.op == Promote || (!branch && action.op == Write),
            Self::PurgeMemory => action.op == Purge,
            Self::SyncPeer => action.op == Sync,
            Self::ReadScope(s) => action.op == Read && project == Some(s.as_str()),
            Self::WriteScope(s) => matches!(action.op, Read | Write) && project == Some(s.as_str()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryLease {
    pub id: String,
    pub subject: String,
    pub agent_id: Option<u32>,
    pub scopes: Vec<MemoryCapabilityScope>,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub revoked_at_ms: Option<u64>,
    pub token_hash: [u8; 32],
}

impl MemoryLease {
    #[must_use]
    pub const fn status_at(&self, now_ms: u64) -> LeaseStatus {
        if self.revoked_at_ms.is_some() {
            LeaseStatus::Revoked
        } else if now_ms >= self.expires_at_ms {
            LeaseStatus::Expired
        } else {
            LeaseStatus::Active
        }
    }

    #[must_use]
    pub fn verify_token(&self, raw_token: &str) -> bool {
        // Keep Hash on the left for BLAKE3's constant-time PartialEq.
        token_digest(raw_token).is_some_and(|hash| hash == self.token_hash)
    }

    /// Authorization only. Use this after authenticating the bearer.
    #[must_use]
    pub fn evaluate(&self, action: &MemoryAction<'_>, now_ms: u64) -> LeaseDecision {
        let reason = match self.status_at(now_ms) {
            LeaseStatus::Revoked => LeaseDenyReason::Revoked,
            LeaseStatus::Expired => LeaseDenyReason::Expired,
            LeaseStatus::Active if self.scopes.is_empty() => LeaseDenyReason::EmptyScopes,
            LeaseStatus::Active if self.agent_id.is_some_and(|id| id != action.agent_id) => {
                LeaseDenyReason::AgentMismatch
            }
            LeaseStatus::Active => {
                let project = normalized_scope(action.scope);
                if self
                    .scopes
                    .iter()
                    .any(|s| s.allows(action, project.as_deref()))
                {
                    return LeaseDecision::Allow;
                }
                LeaseDenyReason::ScopeMismatch
            }
        };
        LeaseDecision::Deny { reason }
    }
}

/// Index by both public lease ID and constant-time comparable bearer digest.
#[derive(Default)]
pub struct LeaseStore {
    leases: BTreeMap<String, MemoryLease>,
    by_digest: HashMap<blake3::Hash, String>,
}

impl LeaseStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mint a lease for `ttl_ms` starting at `now_ms`. The returned lease is a snapshot.
    pub fn mint(
        &mut self,
        subject: &str,
        agent_id: Option<u32>,
        mut scopes: Vec<MemoryCapabilityScope>,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<(MemoryLease, RawLeaseToken), LeaseError> {
        let subject = subject.trim();
        if subject.is_empty() {
            return Err(LeaseError::EmptySubject);
        }
        if subject.chars().count() > MAX_SUBJECT_LEN {
            return Err(LeaseError::SubjectTooLong);
        }
        if subject.chars().any(char::is_control) {
            return Err(LeaseError::InvalidSubjectCharacters);
        }
        if scopes.is_empty() {
            return Err(LeaseError::EmptyScopes);
        }
        if scopes.len() > MAX_SCOPES_PER_LEASE {
            return Err(LeaseError::TooManyScopes);
        }
        for scope in &mut scopes {
            if let MemoryCapabilityScope::ReadScope(s) | MemoryCapabilityScope::WriteScope(s) =
                scope
            {
                *s = normalized_scope(s).ok_or(LeaseError::InvalidScope)?;
            }
        }
        if ttl_ms == 0 {
            return Err(LeaseError::InvalidTtl);
        }
        let expires_at_ms = now_ms
            .checked_add(ttl_ms)
            .ok_or(LeaseError::TimestampOverflow)?;
        let id = random_id(LEASE_ID_PREFIX).map_err(|_| LeaseError::RandomnessUnavailable)?;
        let token = RawLeaseToken::generate().map_err(|_| LeaseError::RandomnessUnavailable)?;
        let digest = token_digest(token.as_str()).expect("generated canonical token");
        if self.leases.contains_key(&id) || self.by_digest.contains_key(&digest) {
            return Err(LeaseError::RandomnessUnavailable);
        }
        let lease = MemoryLease {
            id: id.clone(),
            subject: subject.to_owned(),
            agent_id,
            scopes,
            created_at_ms: now_ms,
            expires_at_ms,
            revoked_at_ms: None,
            token_hash: *digest.as_bytes(),
        };
        self.leases.insert(id.clone(), lease.clone());
        self.by_digest.insert(digest, id);
        Ok((lease, token))
    }

    #[must_use]
    pub fn authenticate_and_evaluate(
        &self,
        token: &str,
        action: &MemoryAction<'_>,
        now_ms: u64,
    ) -> LeaseDecision {
        let Some(digest) = token_digest(token) else {
            return LeaseDecision::Deny {
                reason: LeaseDenyReason::MalformedToken,
            };
        };
        match self.by_digest.get(&digest).and_then(|id| self.get(id)) {
            Some(lease) => lease.evaluate(action, now_ms),
            None => LeaseDecision::Deny {
                reason: LeaseDenyReason::UnknownToken,
            },
        }
    }

    /// Returns true only for the first revocation, preserving its timestamp.
    pub fn revoke(&mut self, id: &str, now_ms: u64) -> bool {
        let Some(lease) = self.leases.get_mut(id) else {
            return false;
        };
        if lease.revoked_at_ms.is_some() {
            return false;
        }
        lease.revoked_at_ms = Some(now_ms);
        true
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&MemoryLease> {
        self.leases.get(id)
    }

    #[must_use]
    pub fn list_active(&self, now_ms: u64) -> Vec<&MemoryLease> {
        self.leases
            .values()
            .filter(|l| l.status_at(now_ms) == LeaseStatus::Active)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use MemoryCapabilityScope::*;

    #[test]
    fn mint_rejects_invalid_inputs_without_registering_a_lease() {
        let mut store = LeaseStore::new();
        for (subject, scopes, ttl, now, error) in [
            (" ", vec![ReadMain], 1, 0, LeaseError::EmptySubject),
            (
                "a\nb",
                vec![ReadMain],
                1,
                0,
                LeaseError::InvalidSubjectCharacters,
            ),
            (
                &"a".repeat(MAX_SUBJECT_LEN + 1),
                vec![ReadMain],
                1,
                0,
                LeaseError::SubjectTooLong,
            ),
            ("a", vec![], 1, 0, LeaseError::EmptyScopes),
            (
                "a",
                vec![ReadMain; MAX_SCOPES_PER_LEASE + 1],
                1,
                0,
                LeaseError::TooManyScopes,
            ),
            (
                "a",
                vec![ReadScope(" ".into())],
                1,
                0,
                LeaseError::InvalidScope,
            ),
            (
                "a",
                vec![WriteScope("a".repeat(MAX_SCOPE_NAME_LEN + 1))],
                1,
                0,
                LeaseError::InvalidScope,
            ),
            ("a", vec![ReadMain], 0, 0, LeaseError::InvalidTtl),
            (
                "a",
                vec![ReadMain],
                1,
                u64::MAX,
                LeaseError::TimestampOverflow,
            ),
        ] {
            assert_eq!(
                store.mint(subject, None, scopes, ttl, now).unwrap_err(),
                error
            );
        }
        assert!(store.leases.is_empty() && store.by_digest.is_empty());
    }

    #[test]
    fn scope_matrix_for_main_and_branch() {
        use MemoryOp::*;
        // Each row lists the entire grant on main followed by the grant on a fork.
        let rows: &[(MemoryCapabilityScope, &[MemoryOp], &[MemoryOp])] = &[
            (ReadMain, &[Read], &[Read]),
            (WriteBranch, &[Fork], &[Read, Write, Fork]),
            (ForkBranch, &[Fork], &[Read, Fork]),
            (PromoteToMain, &[Write, Promote], &[Promote]),
            (PurgeMemory, &[Purge], &[Purge]),
            (SyncPeer, &[Sync], &[Sync]),
            (ReadScope("x".into()), &[Read], &[Read]),
            (WriteScope("x".into()), &[Read, Write], &[Read, Write]),
        ];
        for (grant, main, branch) in rows {
            for (branch_id, allowed) in [(0, main), (1, branch)] {
                for op in [Read, Write, Fork, Promote, Purge, Sync] {
                    let action = MemoryAction {
                        op,
                        agent_id: 1,
                        branch_id,
                        scope: "x",
                    };
                    assert_eq!(
                        grant.allows(&action, Some("x")),
                        allowed.contains(&op),
                        "{grant:?} on {action:?}"
                    );
                }
            }
        }
    }
}

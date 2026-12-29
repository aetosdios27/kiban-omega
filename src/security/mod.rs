#![forbid(unsafe_code)]
#![allow(
    unexpected_cfgs,
    reason = "Kani supplies cfg(kani) only during proof builds"
)]
//! Security primitives for Kiban cognitive memory (`#![forbid(unsafe_code)]`).
//!
//! Wired into the engine write/read/branch paths:
//! - [`secret_scrub`]: pre-WAL multi-encoding secret & credential detection/redaction (paired with
//!   the single-pass AVX2 candidate scanner in `crate::simd::secret_scan`). Not encryption at rest.
//! - [`provenance`]: trust tiers, symmetric keyed-BLAKE3 tamper-evident chains (`KPR1`), and
//!   `kiban why` / `blame_memory` verification.
//! - [`untrusted`]: ANSI/CSI/OSC/DCS/C1 and Unicode bidi/zero-width sanitization for untrusted text.
//! - [`promotion`]: single-use HMAC-bound approval gate (`PromotionGate`) used by
//!   `promote_tainted_branch_with_gate`.
//!
//! Standalone building blocks (available to callers, not enforced automatically by `KibanOmega`):
//! - [`lease`]: scoped, expiring bearer credentials (`LeaseStore`, `MemoryLease`).
//! - [`policy_trust`]: BLAKE3-pinned anti-tamper verification for repo-local `.kiban/policy.toml`.

#[cfg(kani)]
mod kani_proofs;

pub mod lease;
pub mod policy_trust;
pub mod promotion;
pub mod provenance;
pub mod secret_scrub;
pub mod untrusted;

pub use lease::{
    LEASE_ID_PREFIX, LEASE_TOKEN_PREFIX, LeaseDecision, LeaseDenyReason, LeaseError, LeaseStatus,
    LeaseStore, MAX_SCOPE_NAME_LEN, MAX_SCOPES_PER_LEASE, MAX_SUBJECT_LEN, MemoryAction,
    MemoryCapabilityScope, MemoryLease, MemoryOp, RawLeaseToken,
};
pub use policy_trust::{
    LockState, PolicyTrust, TrustedPolicies, digest_hex, is_policy_trusted, parse_digest_hex,
    parse_policy_lock, policy_digest, render_policy_lock, verify_policy_trust,
};
pub use promotion::{
    CapabilityTokenService, PromotionError, PromotionGate, PromotionReceipt, PromotionStatus,
    PromotionTicket, TokenError, VerifiedToken,
};
pub use provenance::{
    BlameReport, COMMITTED_FIELDS, Provenance, ProvenanceDraft, SigningKey, TrustTier, UNVERIFIED_FIELDS,
    Verification,
};
pub use secret_scrub::{
    GuardAction, GuardedText, KnownSecret, MarkerKey, ScrubFinding, ScrubOutcome, SecretGuardMode,
    SecretRegistry, SecretSignal,
    contains_secret_with_known, scrub_text, scrub_text_with_known,
};
pub use untrusted::{
    MAX_AGENT_CONTEXT_CHARS, UNTRUSTED_AGENT_CONTEXT_LABEL, escape_for_display,
    label_untrusted_agent_text, sanitize_untrusted_line, strip_terminal_escapes,
};

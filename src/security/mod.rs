#![forbid(unsafe_code)]
#![allow(
    unexpected_cfgs,
    reason = "Kani supplies cfg(kani) only during proof builds"
)]
//! Zero-trust security core for Kiban cognitive memory (ported from Hyperion's
//! `#![forbid(unsafe_code)]` core).
//!
//! Enforces engine-level invariants before bytes reach the Light-Cone WAL or leave the
//! store for an operator or another agent:
//! - [`lease`]: scoped, expiring bearer credentials for memory actions.
//! - [`promotion`]: single-use approval for a reviewed branch diff.
//! - [`secret_scrub`]: pre-WAL multi-encoding secret & credential detection/redaction.
//! - [`provenance`]: trust tiers, tamper-evident provenance chains, and `kiban blame` verification.
//! - [`untrusted`]: ANSI/CSI/OSC/DCS/C1 and Unicode bidi/zero-width sanitization for untrusted text.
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
pub use provenance::{BlameReport, Provenance, ProvenanceDraft, SigningKey, TrustTier};
pub use secret_scrub::{
    KnownSecret, ScrubFinding, ScrubOutcome, SecretGuardMode, SecretSignal,
    contains_secret_with_known, scrub_text, scrub_text_with_known,
};
pub use untrusted::{
    MAX_AGENT_CONTEXT_CHARS, UNTRUSTED_AGENT_CONTEXT_LABEL, escape_for_display,
    label_untrusted_agent_text, sanitize_untrusted_line, strip_terminal_escapes,
};

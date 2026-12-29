//! Bounded state-machine proofs. Run with cargo kani --lib --harness security::kani_proofs.
//! Project text and bearer encoding are exercised separately by integration tests.

use super::*;

#[kani::proof]
fn proof_promotion_status_terminal_partition() {
    use PromotionStatus::*;
    let status = match kani::any::<u8>() % 6 {
        0 => Pending,
        1 => Approved,
        2 => EditedAndApproved,
        3 => Denied,
        4 => TimedOut,
        _ => Cancelled,
    };
    assert_eq!(status.is_terminal(), status != Pending);
}

fn lease(scopes: Vec<MemoryCapabilityScope>) -> MemoryLease {
    MemoryLease {
        id: String::new(),
        subject: String::new(),
        agent_id: kani::any(),
        scopes,
        created_at_ms: kani::any(),
        expires_at_ms: kani::any(),
        revoked_at_ms: kani::any(),
        token_hash: [0; 32],
    }
}

fn action() -> MemoryAction<'static> {
    use MemoryOp::*;
    MemoryAction {
        op: match kani::any::<u8>() % 6 {
            0 => Read,
            1 => Write,
            2 => Fork,
            3 => Promote,
            4 => Purge,
            _ => Sync,
        },
        agent_id: kani::any(),
        branch_id: kani::any(),
        scope: "x",
    }
}

#[kani::proof]
fn proof_lease_status_precedence_and_boundary() {
    let lease = lease(Vec::new());
    let now: u64 = kani::any();
    let expected = if lease.revoked_at_ms.is_some() {
        LeaseStatus::Revoked
    } else if now >= lease.expires_at_ms {
        LeaseStatus::Expired
    } else {
        LeaseStatus::Active
    };
    assert_eq!(lease.status_at(now), expected);
    assert_ne!(lease.status_at(lease.expires_at_ms), LeaseStatus::Active);
}

#[kani::proof]
#[kani::unwind(5)]
fn proof_lease_revoked_and_expired_always_fail_closed() {
    use MemoryCapabilityScope::*;
    let scope = match kani::any::<u8>() % 8 {
        0 => ReadMain,
        1 => WriteBranch,
        2 => ForkBranch,
        3 => PromoteToMain,
        4 => PurgeMemory,
        5 => SyncPeer,
        6 => ReadScope("x".into()),
        _ => WriteScope("x".into()),
    };
    let lease = lease(vec![scope]);
    let now: u64 = kani::any();
    kani::assume(lease.revoked_at_ms.is_some() || now >= lease.expires_at_ms);
    let reason = if lease.revoked_at_ms.is_some() {
        LeaseDenyReason::Revoked
    } else {
        LeaseDenyReason::Expired
    };
    assert_eq!(
        lease.evaluate(&action(), now),
        LeaseDecision::Deny { reason }
    );
}

#[kani::proof]
#[kani::unwind(5)]
fn proof_lease_empty_scopes_always_fail_closed() {
    let lease = lease(Vec::new());
    let now: u64 = kani::any();
    let reason = if lease.revoked_at_ms.is_some() {
        LeaseDenyReason::Revoked
    } else if now >= lease.expires_at_ms {
        LeaseDenyReason::Expired
    } else {
        LeaseDenyReason::EmptyScopes
    };
    assert_eq!(
        lease.evaluate(&action(), now),
        LeaseDecision::Deny { reason }
    );
}

#[kani::proof]
#[kani::unwind(5)]
fn proof_read_only_lease_never_allows_write_promote_or_purge() {
    use MemoryCapabilityScope::*;
    let mut lease = lease(vec![ReadMain, ReadScope("x".into())]);
    lease.revoked_at_ms = None;
    lease.agent_id = None;
    lease.expires_at_ms = u64::MAX;
    let action = action();
    kani::assume(action.op != MemoryOp::Read);
    assert_eq!(
        lease.evaluate(&action, 0),
        LeaseDecision::Deny {
            reason: LeaseDenyReason::ScopeMismatch
        }
    );
}

#[kani::proof]
#[kani::unwind(34)]
fn proof_policy_trust_never_accepts_mismatched_digest() {
    let actual: [u8; 32] = kani::any();
    let pin: Option<[u8; 32]> = kani::any();
    let lock = match kani::any::<u8>() % 3 {
        0 => LockState::Absent,
        1 => LockState::Pinned(kani::any()),
        _ => LockState::Malformed,
    };
    if is_policy_trusted(&actual, pin.as_ref(), lock) {
        assert_eq!(pin, Some(actual));
        assert!(lock == LockState::Absent || lock == LockState::Pinned(actual));
    }
}

#[kani::proof]
fn proof_trust_tier_taint_partition() {
    use TrustTier::*;
    let tier = match kani::any::<u8>() % 4 {
        0 => UntrustedExternal,
        1 => TaintedSession,
        2 => VerifiedAgent,
        _ => HumanSigned,
    };
    assert_eq!(
        tier.is_tainted(),
        matches!(tier, UntrustedExternal | TaintedSession)
    );
}

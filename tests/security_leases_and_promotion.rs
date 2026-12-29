//! Public API checks for lease authorization and out-of-band promotion.
#[cfg(unix)]
use kiban_omega::security::{
    CapabilityTokenService, LEASE_ID_PREFIX, LEASE_TOKEN_PREFIX, LeaseStore, PromotionError,
    PromotionGate, PromotionStatus, PromotionTicket, TokenError, TrustTier,
};
use kiban_omega::security::{
    LeaseDecision, LeaseDenyReason, LeaseStatus, MemoryAction, MemoryCapabilityScope as Scope,
    MemoryLease, MemoryOp,
};
use proptest::prelude::*;

fn deny(reason: LeaseDenyReason) -> LeaseDecision {
    LeaseDecision::Deny { reason }
}

fn action(op: MemoryOp, branch_id: u64, scope: &str) -> MemoryAction<'_> {
    MemoryAction {
        op,
        agent_id: 7,
        branch_id,
        scope,
    }
}

fn lease(scopes: Vec<Scope>) -> MemoryLease {
    MemoryLease {
        id: String::new(),
        subject: "worker".into(),
        agent_id: None,
        scopes,
        created_at_ms: 0,
        expires_at_ms: 10,
        revoked_at_ms: None,
        token_hash: [0; 32],
    }
}

#[test]
fn exact_lease_boundary_and_denial_precedence() {
    use LeaseDenyReason::*;
    let mut lease = lease(vec![Scope::ReadMain]);
    let read = action(MemoryOp::Read, 0, "");
    assert_eq!(lease.evaluate(&read, 9), LeaseDecision::Allow);
    lease.agent_id = Some(8);
    assert_eq!(lease.evaluate(&read, 9), deny(AgentMismatch));
    lease.scopes.clear();
    assert_eq!(lease.evaluate(&read, 9), deny(EmptyScopes));
    assert_eq!(lease.status_at(10), LeaseStatus::Expired);
    assert_eq!(lease.evaluate(&read, 10), deny(Expired));
    lease.revoked_at_ms = Some(1);
    assert_eq!(lease.status_at(10), LeaseStatus::Revoked);
    assert_eq!(lease.evaluate(&read, 10), deny(Revoked));
}

#[test]
#[cfg(unix)]
fn bearer_format_domain_separation_and_live_revocation() {
    let mut store = LeaseStore::new();
    let (lease, token) = store
        .mint(" worker ", Some(7), vec![Scope::WriteBranch], 10, 100)
        .unwrap();
    assert!(lease.id.starts_with(LEASE_ID_PREFIX));
    assert_eq!(lease.subject, "worker");
    assert_eq!(format!("{token:?}"), "RawLeaseToken([REDACTED])");
    let raw = token.as_str();
    assert_eq!(raw.strip_prefix(LEASE_TOKEN_PREFIX).unwrap().len(), 64);
    assert_eq!(
        lease.token_hash,
        *blake3::hash(format!("kiban:lease:token:v1\0{raw}").as_bytes()).as_bytes()
    );
    assert!(lease.verify_token(raw));
    let write = action(MemoryOp::Write, 3, "app");
    for malformed in [
        "",
        &raw[1..],
        &raw[..raw.len() - 1],
        &format!("{raw}0"),
        &format!("{LEASE_TOKEN_PREFIX}{}", "z".repeat(64)),
    ] {
        assert!(!lease.verify_token(malformed));
        assert_eq!(
            store.authenticate_and_evaluate(malformed, &write, 100),
            deny(LeaseDenyReason::MalformedToken)
        );
    }
    for i in LEASE_TOKEN_PREFIX.len()..raw.len() {
        let mut other = raw.to_owned();
        let replacement = if raw.as_bytes()[i] == b'0' { "1" } else { "0" };
        other.replace_range(i..=i, replacement);
        assert!(!lease.verify_token(&other));
        assert_eq!(
            store.authenticate_and_evaluate(&other, &write, 100),
            deny(LeaseDenyReason::UnknownToken)
        );
    }
    assert_eq!(store.list_active(109), vec![&lease]);
    assert!(store.list_active(110).is_empty());
    assert_eq!(
        store.authenticate_and_evaluate(raw, &write, 109),
        LeaseDecision::Allow
    );
    assert_eq!(
        store.authenticate_and_evaluate(raw, &write, 110),
        deny(LeaseDenyReason::Expired)
    );
    assert!(store.revoke(&lease.id, 109));
    assert!(!store.revoke(&lease.id, 111));
    assert_eq!(store.get(&lease.id).unwrap().revoked_at_ms, Some(109));
    assert!(store.list_active(109).is_empty());
    assert_eq!(
        store.authenticate_and_evaluate(raw, &write, 110),
        deny(LeaseDenyReason::Revoked)
    );
}

#[test]
#[cfg(unix)]
fn project_grants_match_kiban_normalization_without_crossing_scopes_or_agents() {
    let mut store = LeaseStore::new();
    let (_, token) = store
        .mint(
            "agent",
            Some(7),
            vec![
                Scope::ReadScope("Docs".into()),
                Scope::WriteScope("  Ömega  ".into()),
            ],
            100,
            0,
        )
        .unwrap();
    let check = |a| store.authenticate_and_evaluate(token.as_str(), &a, 9);
    for branch in [0, 1] {
        assert_eq!(
            check(action(MemoryOp::Read, branch, " docs ")),
            LeaseDecision::Allow
        );
        assert_eq!(
            check(action(MemoryOp::Write, branch, "DOCS")),
            deny(LeaseDenyReason::ScopeMismatch)
        );
        for op in [MemoryOp::Read, MemoryOp::Write] {
            let matching = action(op, branch, " öMEGA ");
            assert_eq!(check(matching), LeaseDecision::Allow);
            assert_eq!(
                check(MemoryAction {
                    agent_id: 9,
                    ..matching
                }),
                deny(LeaseDenyReason::AgentMismatch)
            );
            for scope in ["", " ", "other", "ömega/sub"] {
                assert_eq!(
                    check(action(op, branch, scope)),
                    deny(LeaseDenyReason::ScopeMismatch)
                );
            }
        }
    }
}

#[cfg(unix)]
fn request(gate: &PromotionGate, digest: [u8; 32]) -> (PromotionTicket, String) {
    gate.request_promotion(
        7,
        3,
        TrustTier::TaintedSession,
        TrustTier::VerifiedAgent,
        digest,
        "\x1b[31mfix\x1b[0m\x1b]0;hidden\x07\u{202e}\nreview",
        10,
        20,
    )
    .unwrap()
}

#[test]
#[cfg(unix)]
fn approval_binds_ticket_expiry_and_diff_and_cannot_be_reused() {
    let gate = PromotionGate::new([3; 32]);
    let (ticket, token) = request(&gate, [0; 32]);
    let (other, _) = request(&gate, [0; 32]);
    let id = &ticket.ticket_id;
    assert_eq!(ticket.status, PromotionStatus::Pending);
    assert_eq!(ticket.target_branch_id, 0);
    assert_eq!(ticket.summary_safe, "fix\nreview");
    assert_eq!(
        gate.approve_with_token(&other.ticket_id, &token, [0; 32], "alice", 11),
        Err(PromotionError::Token(TokenError::TicketMismatch))
    );
    assert_eq!(
        gate.approve_with_token(id, &token, [1; 32], "alice", 11),
        Err(PromotionError::DiffMismatch)
    );
    assert_eq!(gate.get_ticket(id).unwrap().as_ref(), Some(&ticket));
    let receipt = gate
        .approve_with_token(id, &token, [0; 32], "alice", 19)
        .unwrap();
    assert_eq!(receipt.approved_at_ms(), 19);
    assert_eq!(receipt.ticket().status, PromotionStatus::Approved);
    assert_eq!(receipt.ticket().decided_by.as_deref(), Some("alice"));
    assert_eq!(receipt.ticket().diff_digest, [0; 32]);
    assert_eq!(
        gate.approve_with_token(id, &token, [0; 32], "alice", 19),
        Err(PromotionError::NotPending)
    );
    assert_eq!(gate.expire_stale(20), Ok(1));
    assert_eq!(gate.expire_stale(20), Ok(0));
    assert_eq!(
        gate.get_ticket(id).unwrap().as_ref(),
        Some(receipt.ticket())
    );
}

#[test]
#[cfg(unix)]
fn invalid_requests_and_terminal_decisions_are_closed() {
    use TrustTier::*;
    let gate = PromotionGate::new([4; 32]);
    for (branch, target, expiry) in [
        (0, HumanSigned, 2),
        (1, TaintedSession, 2),
        (1, UntrustedExternal, 2),
        (1, HumanSigned, 1),
    ] {
        assert_eq!(
            gate.request_promotion(1, branch, UntrustedExternal, target, [0; 32], "", 1, expiry),
            Err(TokenError::Malformed)
        );
    }
    for state in [
        PromotionStatus::Denied,
        PromotionStatus::Cancelled,
        PromotionStatus::TimedOut,
    ] {
        let (ticket, token) = request(&gate, [1; 32]);
        let id = &ticket.ticket_id;
        let approve = |now| gate.approve_with_token(id, &token, [1; 32], "alice", now);
        match state {
            PromotionStatus::Denied => gate.deny(id, "alice", 12).unwrap(),
            PromotionStatus::Cancelled => gate.cancel(id, "worker", 12).unwrap(),
            _ => assert_eq!(approve(20), Err(PromotionError::Expired)),
        }
        assert!(approve(21).is_err());
        assert!(gate.cancel(id, "worker", 21).is_err());
        assert_eq!(gate.get_ticket(id).unwrap().unwrap().status, state);
    }
}

#[test]
#[cfg(unix)]
fn replay_cache_never_evicts_a_live_nonce() {
    let service = CapabilityTokenService::with_max_cache([7; 32], 1);
    let a = service.mint("a", 10).unwrap();
    let b = service.mint("b", 20).unwrap();
    let view = service.verify_view(&a, "a", 1).unwrap();
    assert_eq!(service.verify_view(&a, "a", 1), Ok(view.clone()));
    assert_eq!(service.verify_and_consume(&a, "a", 1), Ok(view));
    assert_eq!(
        service.verify_and_consume(&b, "b", 9),
        Err(TokenError::ReplayCacheFull)
    );
    assert_eq!(
        service.verify_and_consume(&a, "a", 9),
        Err(TokenError::Replayed)
    );
    assert_eq!(
        service.verify_and_consume(&a, "a", 10),
        Err(TokenError::Expired)
    );
    assert!(service.verify_and_consume(&b, "b", 10).is_ok());
}

#[test]
#[cfg(unix)]
fn stale_verifier_cannot_reuse_a_pruned_nonce() {
    let service = CapabilityTokenService::new([4; 32]);
    let first = service.mint("first", 10).unwrap();
    let second = service.mint("second", 20).unwrap();
    service.verify_and_consume(&first, "first", 8).unwrap();
    service.verify_and_consume(&second, "second", 11).unwrap();
    assert_eq!(
        service.verify_and_consume(&first, "first", 9),
        Err(TokenError::Expired)
    );
}

#[test]
#[cfg(unix)]
fn concurrent_approval_has_exactly_one_winner() {
    let gate = PromotionGate::new([1; 32]);
    let (ticket, token) = request(&gate, [0; 32]);
    let barrier = std::sync::Barrier::new(2);
    let approve = || {
        barrier.wait();
        gate.approve_with_token(&ticket.ticket_id, &token, [0; 32], "alice", 11)
    };
    std::thread::scope(|scope| {
        let other = scope.spawn(approve);
        let one = approve();
        let two = other.join().unwrap();
        assert!(matches!(
            (one, two),
            (Ok(_), Err(PromotionError::NotPending)) | (Err(PromotionError::NotPending), Ok(_))
        ));
    });
}

proptest! {
    #[test]
    fn lease_precedence_for_arbitrary_times(now: u64, expiry: u64, revoked: Option<u64>) {
        let mut lease = lease(vec![]);
        lease.expires_at_ms = expiry;
        lease.revoked_at_ms = revoked;
        let (status, reason) = if revoked.is_some() {
            (LeaseStatus::Revoked, LeaseDenyReason::Revoked)
        } else if now >= expiry {
            (LeaseStatus::Expired, LeaseDenyReason::Expired)
        } else {
            (LeaseStatus::Active, LeaseDenyReason::EmptyScopes)
        };
        prop_assert_eq!(lease.status_at(now), status);
        prop_assert_eq!(lease.evaluate(&action(MemoryOp::Read, 0, ""), now), deny(reason));
    }

    #[test]
    fn read_only_cannot_escalate_and_branch_write_cannot_touch_main(
        project in ".{0,72}", branch_id: u64, agent_id: u32,
    ) {
        let read = lease(vec![Scope::ReadMain, Scope::ReadScope(project.trim().to_lowercase())]);
        for op in [MemoryOp::Write, MemoryOp::Promote, MemoryOp::Purge, MemoryOp::Fork, MemoryOp::Sync] {
            let a = MemoryAction { op, agent_id, branch_id, scope: &project };
            prop_assert_eq!(read.evaluate(&a, 0), deny(LeaseDenyReason::ScopeMismatch));
        }
        let write_main = action(MemoryOp::Write, 0, &project);
        prop_assert_eq!(lease(vec![Scope::WriteBranch]).evaluate(&write_main, 0),
                        deny(LeaseDenyReason::ScopeMismatch));
    }

    #[test]
    #[cfg(unix)]
    fn token_round_trip_and_single_use(id in ".{1,80}", expiry in 1..=u64::MAX) {
        let service = CapabilityTokenService::new([9; 32]);
        let token = service.mint(&id, expiry).unwrap();
        let view = service.verify_view(&token, &id, expiry - 1).unwrap();
        prop_assert_eq!(view.ticket_id.as_str(), id.as_str());
        prop_assert_eq!(view.expires_at_ms, expiry);
        prop_assert_eq!(service.verify_and_consume(&token, &id, expiry - 1), Ok(view));
        prop_assert_eq!(service.verify_and_consume(&token, &id, expiry - 1), Err(TokenError::Replayed));
        prop_assert_eq!(service.verify_view(&token, &id, expiry), Err(TokenError::Expired));
    }

    #[test]
    #[cfg(unix)]
    fn changing_any_reviewed_digest_bit_blocks_promotion(digest: [u8; 32], bit in 0usize..256) {
        let gate = PromotionGate::new([1; 32]);
        let (ticket, token) = request(&gate, digest);
        let mut changed = digest;
        changed[bit / 8] ^= 1 << (bit % 8);
        prop_assert_eq!(gate.approve_with_token(&ticket.ticket_id, &token, changed, "reviewer", 12),
                        Err(PromotionError::DiffMismatch));
        prop_assert!(gate.approve_with_token(&ticket.ticket_id, &token, digest, "reviewer", 12).is_ok());
    }
}

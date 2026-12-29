//! Out-of-band approval for promotion into trusted memory.
//!
//! Deliver the bearer token only to the reviewer. The caller must compute the
//! expected digest from the exact diff it will merge and keep it stable through
//! the merge. Tickets and replay protection are local to this gate's lifetime.

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering, compiler_fence};

use super::lease::{random_bytes, random_id};
use super::{TrustTier, strip_terminal_escapes};

const DEFAULT_MAX_CONSUMED_CACHE: usize = 16_384;
const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenError {
    Malformed,
    InvalidSignature,
    TicketMismatch,
    Expired,
    Replayed,
    ReplayCacheFull,
    LockPoisoned,
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "capability token error ({self:?})")
    }
}

impl std::error::Error for TokenError {}

// Unpadded base64url. Only the low 'bits' of the accumulator are pending.
fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() * 8).div_ceil(6));
    let mut acc = 0u16;
    let mut bits = 0;
    for &byte in bytes {
        acc = (acc << 8) | u16::from(byte);
        bits += 8;
        while bits >= 6 {
            bits -= 6;
            out.push(char::from(BASE64[usize::from((acc >> bits) & 63)]));
        }
    }
    if bits != 0 {
        out.push(char::from(BASE64[usize::from((acc << (6 - bits)) & 63)]));
    }
    out
}

fn decode(text: &str) -> Result<Vec<u8>, TokenError> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    let mut acc = 0u16;
    let mut bits = 0;
    for byte in text.bytes() {
        let digit = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return Err(TokenError::Malformed),
        };
        acc = (acc << 6) | u16::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits).to_le_bytes()[0]);
        }
    }
    // Reject both impossible lengths and nonzero unused bits (encoding aliases).
    if bits == 6 || acc & ((1 << bits) - 1) != 0 {
        return Err(TokenError::Malformed);
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedToken {
    pub ticket_id: String,
    pub expires_at_ms: u64,
    pub nonce: [u8; 16],
}

/// Use a dedicated key per service lifetime. Replay state is in memory and
/// callers must supply trusted timestamps. Consumption never rolls back time.
pub struct CapabilityTokenService {
    key: [u8; 32],
    consumed_nonces: Mutex<HashMap<[u8; 16], u64>>,
    pruned_through_ms: AtomicU64,
    max_consumed_cache: usize,
}

impl fmt::Debug for CapabilityTokenService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapabilityTokenService")
            .field("key", &"[REDACTED]")
            .field("max_consumed_cache", &self.max_consumed_cache)
            .finish()
    }
}

impl Drop for CapabilityTokenService {
    fn drop(&mut self) {
        self.key.fill(0);
        compiler_fence(Ordering::SeqCst);
    }
}

impl CapabilityTokenService {
    #[must_use]
    pub fn new(key: [u8; 32]) -> Self {
        Self::with_max_cache(key, DEFAULT_MAX_CONSUMED_CACHE)
    }

    #[must_use]
    pub fn with_max_cache(key: [u8; 32], max_consumed_cache: usize) -> Self {
        Self {
            key,
            consumed_nonces: Mutex::new(HashMap::new()),
            pruned_through_ms: AtomicU64::new(0),
            max_consumed_cache,
        }
    }

    fn mac(&self, payload: &[u8]) -> blake3::Hash {
        blake3::Hasher::new_keyed(&self.key)
            .update(b"kiban:promotion:token:v1\0")
            .update(payload)
            .finalize()
    }

    /// Binary payload layout is expiry (8 bytes, big endian), random nonce
    /// (16 bytes), and the entire remaining UTF-8 ticket ID.
    pub fn mint(&self, ticket_id: &str, expires_at_ms: u64) -> Result<String, TokenError> {
        if ticket_id.is_empty() {
            return Err(TokenError::Malformed);
        }
        let nonce = random_bytes::<16>().map_err(|_| TokenError::Malformed)?;
        let mut payload = Vec::with_capacity(24 + ticket_id.len());
        payload.extend_from_slice(&expires_at_ms.to_be_bytes());
        payload.extend_from_slice(&nonce);
        payload.extend_from_slice(ticket_id.as_bytes());
        Ok(format!(
            "{}.{}",
            encode(&payload),
            encode(self.mac(&payload).as_bytes())
        ))
    }

    /// Check authenticity, binding and expiry without granting or consuming approval.
    pub fn verify_view(
        &self,
        token: &str,
        expected_ticket_id: &str,
        now_ms: u64,
    ) -> Result<VerifiedToken, TokenError> {
        let (body, tag) = token.split_once('.').ok_or(TokenError::Malformed)?;
        if body.is_empty() || tag.len() != 43 {
            return Err(TokenError::Malformed);
        }
        let provided: [u8; 32] = decode(tag)?.try_into().map_err(|_| TokenError::Malformed)?;
        let payload = decode(body)?;
        // blake3::Hash implements constant-time equality against a 32-byte array.
        if self.mac(&payload) != provided {
            return Err(TokenError::InvalidSignature);
        }
        let (expiry, rest) = payload
            .split_first_chunk::<8>()
            .ok_or(TokenError::Malformed)?;
        let (nonce, id) = rest
            .split_first_chunk::<16>()
            .ok_or(TokenError::Malformed)?;
        let ticket_id = std::str::from_utf8(id).map_err(|_| TokenError::Malformed)?;
        if ticket_id.is_empty() {
            return Err(TokenError::Malformed);
        }
        if ticket_id != expected_ticket_id {
            return Err(TokenError::TicketMismatch);
        }
        let expires_at_ms = u64::from_be_bytes(*expiry);
        if now_ms >= expires_at_ms {
            return Err(TokenError::Expired);
        }
        Ok(VerifiedToken {
            ticket_id: ticket_id.to_owned(),
            expires_at_ms,
            nonce: *nonce,
        })
    }

    pub fn verify_and_consume(
        &self,
        token: &str,
        expected_ticket_id: &str,
        now_ms: u64,
    ) -> Result<VerifiedToken, TokenError> {
        let verified = self.verify_view(token, expected_ticket_id, now_ms)?;
        self.consume(&verified, now_ms)?;
        Ok(verified)
    }

    fn consume(&self, verified: &VerifiedToken, now_ms: u64) -> Result<(), TokenError> {
        let mut cache = self
            .consumed_nonces
            .lock()
            .map_err(|_| TokenError::LockPoisoned)?;
        // A delayed verifier can reach this lock after a newer call has pruned
        // its nonce. Never accept a token whose replay record could be gone.
        let previous = self.pruned_through_ms.fetch_max(now_ms, Ordering::Relaxed);
        if verified.expires_at_ms <= previous {
            return Err(TokenError::Expired);
        }
        cache.retain(|_, expires| *expires > now_ms);
        if cache.contains_key(&verified.nonce) {
            return Err(TokenError::Replayed);
        }
        if cache.len() >= self.max_consumed_cache {
            return Err(TokenError::ReplayCacheFull);
        }
        cache.insert(verified.nonce, verified.expires_at_ms);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionStatus {
    Pending,
    Approved,
    EditedAndApproved,
    Denied,
    TimedOut,
    Cancelled,
}

impl PromotionStatus {
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        !matches!(self, Self::Pending)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromotionTicket {
    pub ticket_id: String,
    pub agent_id: u32,
    pub source_branch_id: u64,
    pub target_branch_id: u64,
    pub source_trust: TrustTier,
    pub target_trust: TrustTier,
    pub diff_digest: [u8; 32],
    pub summary_safe: String,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub status: PromotionStatus,
    pub decided_by: Option<String>,
}

impl PromotionTicket {
    fn expire(&mut self, now_ms: u64) -> bool {
        if self.status == PromotionStatus::Pending && now_ms >= self.expires_at_ms {
            self.status = PromotionStatus::TimedOut;
            return true;
        }
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionError {
    UnknownTicket,
    NotPending,
    Expired,
    DiffMismatch,
    InvalidDecider,
    Token(TokenError),
}

impl From<TokenError> for PromotionError {
    fn from(error: TokenError) -> Self {
        Self::Token(error)
    }
}

impl fmt::Display for PromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "promotion failed ({self:?})")
    }
}

impl std::error::Error for PromotionError {}

/// An immutable snapshot of the approved ticket, constructible only by the gate.
#[derive(Debug, PartialEq, Eq)]
pub struct PromotionReceipt {
    ticket: PromotionTicket,
    approved_at_ms: u64,
}

impl PromotionReceipt {
    #[must_use]
    pub fn ticket(&self) -> &PromotionTicket {
        &self.ticket
    }

    #[must_use]
    pub fn approved_at_ms(&self) -> u64 {
        self.approved_at_ms
    }
}

pub struct PromotionGate {
    tokens: CapabilityTokenService,
    tickets: Mutex<HashMap<String, PromotionTicket>>,
}

impl PromotionGate {
    #[must_use]
    pub fn new(key: [u8; 32]) -> Self {
        Self {
            tokens: CapabilityTokenService::new(key),
            tickets: Mutex::new(HashMap::new()),
        }
    }

    /// Request review of a non-main branch for promotion to trusted main.
    /// Both timestamps are absolute milliseconds. A zero digest is valid.
    #[allow(clippy::too_many_arguments)]
    pub fn request_promotion(
        &self,
        agent_id: u32,
        source_branch_id: u64,
        source_trust: TrustTier,
        target_trust: TrustTier,
        diff_digest: [u8; 32],
        summary: &str,
        created_at_ms: u64,
        expires_at_ms: u64,
    ) -> Result<(PromotionTicket, String), TokenError> {
        if source_branch_id == 0 || target_trust.is_tainted() || expires_at_ms <= created_at_ms {
            return Err(TokenError::Malformed);
        }
        let ticket_id = random_id("kbn_promo_").map_err(|_| TokenError::Malformed)?;
        let token = self.tokens.mint(&ticket_id, expires_at_ms)?;
        let ticket = PromotionTicket {
            ticket_id,
            agent_id,
            source_branch_id,
            target_branch_id: 0,
            source_trust,
            target_trust,
            diff_digest,
            summary_safe: strip_terminal_escapes(summary),
            created_at_ms,
            expires_at_ms,
            status: PromotionStatus::Pending,
            decided_by: None,
        };
        let mut tickets = self.tickets.lock().map_err(|_| TokenError::LockPoisoned)?;
        if tickets.contains_key(&ticket.ticket_id) {
            return Err(TokenError::Malformed);
        }
        tickets.insert(ticket.ticket_id.clone(), ticket.clone());
        Ok((ticket, token))
    }

    pub fn approve_with_token(
        &self,
        ticket_id: &str,
        token: &str,
        expected_diff_digest: [u8; 32],
        approver: &str,
        now_ms: u64,
    ) -> Result<PromotionReceipt, PromotionError> {
        let ticket = self.decide(
            ticket_id,
            approver,
            now_ms,
            PromotionStatus::Approved,
            |ticket| {
                if ticket.diff_digest != expected_diff_digest {
                    return Err(PromotionError::DiffMismatch);
                }
                let verified = self.tokens.verify_view(token, ticket_id, now_ms)?;
                if verified.expires_at_ms != ticket.expires_at_ms {
                    return Err(TokenError::TicketMismatch.into());
                }
                self.tokens.consume(&verified, now_ms)?;
                Ok(())
            },
        )?;
        Ok(PromotionReceipt {
            ticket,
            approved_at_ms: now_ms,
        })
    }

    pub fn deny(&self, ticket_id: &str, reviewer: &str, now_ms: u64) -> Result<(), PromotionError> {
        self.decide(ticket_id, reviewer, now_ms, PromotionStatus::Denied, |_| {
            Ok(())
        })?;
        Ok(())
    }

    pub fn cancel(&self, ticket_id: &str, actor: &str, now_ms: u64) -> Result<(), PromotionError> {
        self.decide(ticket_id, actor, now_ms, PromotionStatus::Cancelled, |_| {
            Ok(())
        })?;
        Ok(())
    }

    // Serialize validation, token consumption and the final state change with
    // every other decision, including cancellation and timeout.
    fn decide(
        &self,
        ticket_id: &str,
        actor: &str,
        now_ms: u64,
        status: PromotionStatus,
        validate: impl FnOnce(&PromotionTicket) -> Result<(), PromotionError>,
    ) -> Result<PromotionTicket, PromotionError> {
        let mut tickets = self.tickets.lock().map_err(|_| TokenError::LockPoisoned)?;
        let ticket = tickets
            .get_mut(ticket_id)
            .ok_or(PromotionError::UnknownTicket)?;
        if ticket.expire(now_ms) || ticket.status == PromotionStatus::TimedOut {
            return Err(PromotionError::Expired);
        }
        if ticket.status.is_terminal() {
            return Err(PromotionError::NotPending);
        }
        let actor = actor.trim();
        if actor.is_empty() || actor.chars().any(char::is_control) {
            return Err(PromotionError::InvalidDecider);
        }
        validate(ticket)?;
        ticket.status = status;
        ticket.decided_by = Some(actor.to_owned());
        Ok(ticket.clone())
    }

    pub fn expire_stale(&self, now_ms: u64) -> Result<usize, TokenError> {
        let mut tickets = self.tickets.lock().map_err(|_| TokenError::LockPoisoned)?;
        Ok(tickets
            .values_mut()
            .map(|ticket| usize::from(ticket.expire(now_ms)))
            .sum())
    }

    pub fn get_ticket(&self, ticket_id: &str) -> Result<Option<PromotionTicket>, TokenError> {
        let tickets = self.tickets.lock().map_err(|_| TokenError::LockPoisoned)?;
        Ok(tickets.get(ticket_id).cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64url_is_unpadded_and_canonical() {
        for (bytes, text) in [
            (b"".as_slice(), ""),
            (b"f", "Zg"),
            (b"fo", "Zm8"),
            (b"foo", "Zm9v"),
            (&[0xfb, 0xff, 0xff], "-___"),
        ] {
            assert_eq!(encode(bytes), text);
            assert_eq!(decode(text).unwrap(), bytes);
        }
        for bad in ["Z", "Zh", "Zm9", "Zg==", "a+", "/w", "a b"] {
            assert_eq!(decode(bad), Err(TokenError::Malformed));
        }
    }

    #[test]
    #[cfg(unix)]
    fn malformed_and_tampered_tokens_fail_closed() {
        let service = CapabilityTokenService::new([42; 32]);
        assert!(format!("{service:?}").contains("[REDACTED]"));
        assert_eq!(service.mint("", 10), Err(TokenError::Malformed));
        for bad in ["", ".", "a.b.c", "foo", "x."] {
            assert_eq!(service.verify_view(bad, "a", 1), Err(TokenError::Malformed));
        }
        let token = service.mint("a", 10).unwrap();
        let (body, tag) = token.split_once('.').unwrap();
        let mut payload = decode(body).unwrap();
        let mut mac = decode(tag).unwrap();
        payload[0] ^= 1;
        mac[31] ^= 1;
        for bad in [
            format!("{}.{tag}", encode(&payload)),
            format!("{body}.{}", encode(&mac)),
        ] {
            assert_eq!(
                service.verify_view(&bad, "a", 1),
                Err(TokenError::InvalidSignature)
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn poisoned_nonce_cache_denies_consumption() {
        let service = CapabilityTokenService::new([1; 32]);
        let token = service.mint("a", 10).unwrap();
        let _ = std::panic::catch_unwind(|| {
            let _guard = service.consumed_nonces.lock().unwrap();
            panic!("simulate failed cache mutation");
        });
        assert_eq!(
            service.verify_and_consume(&token, "a", 1),
            Err(TokenError::LockPoisoned)
        );
    }

    #[test]
    #[cfg(unix)]
    fn gate_binds_expiry_and_keeps_pending_ticket_on_cache_failure() {
        let gate = PromotionGate {
            tokens: CapabilityTokenService::with_max_cache([42; 32], 0),
            tickets: Mutex::default(),
        };
        let (ticket, token) = gate
            .request_promotion(
                1,
                2,
                TrustTier::TaintedSession,
                TrustTier::VerifiedAgent,
                [0; 32],
                "",
                0,
                10,
            )
            .unwrap();
        let id = &ticket.ticket_id;
        let other = gate.tokens.mint(id, 11).unwrap();
        for (token, reason) in [
            (other, TokenError::TicketMismatch),
            (token, TokenError::ReplayCacheFull),
        ] {
            assert_eq!(
                gate.approve_with_token(id, &token, [0; 32], "alice", 1),
                Err(PromotionError::Token(reason))
            );
            assert_eq!(gate.get_ticket(id).unwrap().as_ref(), Some(&ticket));
        }
    }
}

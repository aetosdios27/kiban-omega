//! Policy anti-tamper pinning (ported from Hyperion's `hyperion-core/src/policy_trust.rs`).
//!
//! A repo-local `.kiban/policy.toml` is only honoured when its BLAKE3 digest is pinned in the
//! user-owned trust store (`~/.kiban/trusted-policies.json`) and, when a `.kiban/policy.lock`
//! sits next to it, the lock agrees too. A prompt-injected coding agent with workspace write
//! access cannot make the user-owned trust store vouch for a weakened policy.

use std::collections::BTreeMap;

/// File name of the user-owned trust store inside `~/.kiban/`.
pub const TRUSTED_POLICIES_FILENAME: &str = "trusted-policies.json";
/// File name of the optional repo-committed digest pin next to `policy.toml`.
pub const POLICY_LOCK_FILENAME: &str = "policy.lock";
/// Upper bound for policy, lock and trust-store reads.
pub const MAX_POLICY_TRUST_FILE_BYTES: u64 = 1024 * 1024;

const LOCK_PREFIX: &str = "blake3:";

/// BLAKE3 digest of a policy file's exact bytes.
#[must_use]
pub fn policy_digest(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Lowercase hex encoding of a 32-byte digest.
#[must_use]
pub fn digest_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0'));
        out.push(char::from_digit(u32::from(byte & 0x0f), 16).unwrap_or('0'));
    }
    out
}

/// Parses exactly 64 hex characters (either case) into a 32-byte digest.
#[must_use]
pub fn parse_digest_hex(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = char::from(pair[0]).to_digit(16)?;
        let lo = char::from(pair[1]).to_digit(16)?;
        out[i] = u8::try_from(hi * 16 + lo).ok()?;
    }
    Some(out)
}

/// Contents of `policy.lock`: a single `blake3:<hex>` line.
#[must_use]
pub fn render_policy_lock(digest: &[u8; 32]) -> String {
    format!("{LOCK_PREFIX}{}\n", digest_hex(digest))
}

/// Parses `policy.lock`. Anything other than one `blake3:<64 hex>` line returns `None`,
/// which callers must treat as a tampered lock (fail closed).
#[must_use]
pub fn parse_policy_lock(raw: &str) -> Option<[u8; 32]> {
    parse_digest_hex(raw.trim().strip_prefix(LOCK_PREFIX)?)
}

/// User-owned map of canonical policy path -> pinned BLAKE3 hex.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrustedPolicies {
    pub version: u32,
    pub policies: BTreeMap<String, String>,
}

impl TrustedPolicies {
    /// Returns the pinned digest for `canonical_path`, if well-formed.
    #[must_use]
    pub fn pinned(&self, canonical_path: &str) -> Option<[u8; 32]> {
        self.policies
            .get(canonical_path)
            .and_then(|hex| parse_digest_hex(hex))
    }

    /// Pins `digest` for `canonical_path`, replacing any earlier pin.
    pub fn pin(&mut self, canonical_path: &str, digest: &[u8; 32]) {
        self.version = 1;
        self.policies
            .insert(canonical_path.to_owned(), digest_hex(digest));
    }

    /// Encodes as a deterministic line-oriented trust file (`v1\n<hex>\t<path>\n...`).
    #[must_use]
    pub fn encode_text(&self) -> String {
        let mut out = String::from("v1\n");
        for (path, hex) in &self.policies {
            if !path.contains(['\n', '\r', '\t']) && parse_digest_hex(hex).is_some() {
                out.push_str(hex);
                out.push('\t');
                out.push_str(path);
                out.push('\n');
            }
        }
        out
    }

    /// Decodes a file written by [`Self::encode_text`]. Returns `None` on malformed header/lines
    /// so callers fail closed.
    #[must_use]
    pub fn decode_text(raw: &str) -> Option<Self> {
        let mut lines = raw.lines();
        if lines.next()? != "v1" {
            return None;
        }
        let mut policies = BTreeMap::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (hex, path) = line.split_once('\t')?;
            let digest = parse_digest_hex(hex)?;
            if path.is_empty() {
                return None;
            }
            policies.insert(path.to_owned(), digest_hex(&digest));
        }
        Some(Self { version: 1, policies })
    }
}

/// What the repo-local lock file said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockState {
    Absent,
    Pinned([u8; 32]),
    Malformed,
}

/// Verdict for a repo-local policy file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyTrust {
    Trusted,
    Untrusted,
    Tampered {
        pinned_hex: String,
        actual_hex: String,
    },
}

/// Pure trust predicate (true only when the user pin equals `actual` AND any lock agrees).
#[must_use]
pub fn is_policy_trusted(actual: &[u8; 32], pinned: Option<&[u8; 32]>, lock: LockState) -> bool {
    let lock_ok = match lock {
        LockState::Absent => true,
        LockState::Pinned(locked) => locked == *actual,
        LockState::Malformed => false,
    };
    matches!(pinned, Some(pin) if pin == actual) && lock_ok
}

/// Decides whether a repo-local policy with digest `actual` may be loaded.
#[must_use]
pub fn verify_policy_trust(
    actual: &[u8; 32],
    pinned: Option<&[u8; 32]>,
    lock: LockState,
) -> PolicyTrust {
    match pinned {
        None => PolicyTrust::Untrusted,
        Some(_) if is_policy_trusted(actual, pinned, lock) => PolicyTrust::Trusted,
        Some(pin) => PolicyTrust::Tampered {
            pinned_hex: digest_hex(pin),
            actual_hex: digest_hex(actual),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_exact_pin_with_agreeing_lock_is_trusted() {
        let good = policy_digest(b"version = 1\n");
        let edited = policy_digest(b"version = 1\n# weakened\n");
        assert_eq!(
            verify_policy_trust(&good, Some(&good), LockState::Absent),
            PolicyTrust::Trusted
        );
        assert_eq!(
            verify_policy_trust(&good, Some(&good), LockState::Pinned(good)),
            PolicyTrust::Trusted
        );
        assert_eq!(
            verify_policy_trust(&good, None, LockState::Pinned(good)),
            PolicyTrust::Untrusted
        );
        assert!(matches!(
            verify_policy_trust(&edited, Some(&good), LockState::Pinned(edited)),
            PolicyTrust::Tampered { .. }
        ));
        assert!(matches!(
            verify_policy_trust(&good, Some(&good), LockState::Malformed),
            PolicyTrust::Tampered { .. }
        ));
    }

    #[test]
    fn trust_store_round_trips_and_rejects_corruption() {
        let mut store = TrustedPolicies::default();
        let d = policy_digest(b"strict = true\n");
        store.pin("/repo/.kiban/policy.toml", &d);
        let text = store.encode_text();
        let back = TrustedPolicies::decode_text(&text).unwrap();
        assert_eq!(back.pinned("/repo/.kiban/policy.toml"), Some(d));
        assert!(TrustedPolicies::decode_text("garbage").is_none());
        assert_eq!(parse_policy_lock(&render_policy_lock(&d)), Some(d));
        assert!(parse_policy_lock("blake3:nothex").is_none());
    }
}

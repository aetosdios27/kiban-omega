//! Pre-WAL secret & credential scrubber (ported from Hyperion's `env_cmd.rs` + `ghost.rs`).
//!
//! Enforces the Zero-Secret Law before any cognitive memory touches the Light-Cone WAL,
//! vector/BM25/graph indices, or exported `.kbn` files:
//! - 25+ known provider prefixes (`sk_live_`, `ghp_`, `AKIA`, `hf_`, `npm_`, `pypi-`, `whsec_`, …)
//! - `sk-...` OpenAI/Anthropic keys (requires 16+ token chars after `sk-` to skip locales like `sk-SK`)
//! - PEM private-key blocks (`-----BEGIN ... PRIVATE KEY----- ... -----END ...-----`)
//! - URLs carrying embedded credentials (`postgres://user:pass@host/db`)
//! - `.env`-style `KEY=VALUE` assignments matching credential key names (`_KEY`, `_SECRET`,
//!   `_TOKEN`, `PASSWORD`, `_DSN`, …) with `_CLIENT_ID` exemption
//! - High-entropy random tokens (UUID- and version-exempt Shannon entropy `>= 4.0` + class switches)
//! - Optional known-secret multi-encoding scrubbing (raw, URL-encoded, JSON-escaped, Base64,
//!   and masked fingerprints like `sk-...1234`)

use std::borrow::Cow;

/// How Kiban reacts when a secret or credential is detected on a cognitive write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecretGuardMode {
    /// Disable secret scanning (explicit opt-out for synthetic/legacy callers).
    Off,
    /// Replace detected secrets with deterministic `[REDACTED:kbn:<rule>:<hash8>]` markers
    /// before writing to the WAL or indices.
    #[default]
    Redact,
    /// Fail closed with `PermissionDenied` if any secret is detected.
    Reject,
}

/// Which rule family caught a secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecretSignal {
    ProviderPrefix,
    PemPrivateKey,
    UrlCredentials,
    EnvKeyName,
    HighEntropy,
    KnownSecret,
}

impl SecretSignal {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::ProviderPrefix => "prefix",
            Self::PemPrivateKey => "pem",
            Self::UrlCredentials => "url",
            Self::EnvKeyName => "env",
            Self::HighEntropy => "entropy",
            Self::KnownSecret => "known",
        }
    }
}

/// One detected secret finding (never stores the raw secret itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrubFinding {
    pub signal: SecretSignal,
    pub fingerprint: String,
}

/// Result of scrubbing one text payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrubOutcome {
    pub text: String,
    pub findings: Vec<ScrubFinding>,
}

impl ScrubOutcome {
    #[must_use]
    pub fn had_secrets(&self) -> bool {
        !self.findings.is_empty()
    }
}

/// A caller-registered raw secret value whose exact, URL-encoded, JSON-escaped, Base64, and
/// masked (`prefix...tail`) forms must never enter memory.
#[derive(Clone)]
pub struct KnownSecret {
    name: String,
    needles: Vec<Needle>,
    first_bytes: u64,
    first_exact: [u8; 4],
    first_exact_len: u8,
    common_bytes: u64,
    base64_bytes: u64,
    min_len: usize,
}

#[derive(Clone)]
struct Needle {
    text: String,
    required: u64,
}

fn byte_bit(byte: u8) -> u64 {
    1u64.wrapping_shl(u32::from(byte))
}

fn wipe(mut bytes: Vec<u8>) {
    bytes.fill(0);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl Drop for Needle {
    fn drop(&mut self) {
        wipe(std::mem::take(&mut self.text).into_bytes());
    }
}

impl KnownSecret {
    #[must_use]
    pub fn new(name: impl Into<String>, raw: impl Into<Vec<u8>>) -> Self {
        let mut secret = Self {
            name: name.into(),
            needles: Vec::new(),
            first_bytes: 0,
            first_exact: [0; 4],
            first_exact_len: 0,
            common_bytes: u64::MAX,
            base64_bytes: u64::MAX,
            min_len: usize::MAX,
        };
        let raw = match String::from_utf8(raw.into()) {
            Ok(raw) if raw.len() >= 6 => raw,
            Ok(short) => {
                wipe(short.into_bytes());
                return secret;
            }
            Err(err) => {
                wipe(err.into_bytes());
                return secret;
            }
        };

        // Raw comes first, both for replacement priority and for fingerprinting every form.
        secret.needles.reserve(8);
        secret.add_needle(raw, false);
        let raw = &secret.needles[0].text;
        let url = percent_encode(raw.as_bytes());
        let json = json_escape_minimal(raw);
        let base64 = base64_encode(raw.as_bytes());
        secret.add_needle(url, false);
        secret.add_needle(json, false);
        secret.add_needle(base64, true);

        if secret.needles[0].text.len() >= 12 {
            for mask in ["...", "****", "***", "••••"] {
                let raw = &secret.needles[0].text;
                // Keep each end within four bytes without slicing a UTF-8 code point.
                let prefix = (0..=4).rev().find_map(|i| raw.get(..i)).unwrap();
                let suffix = (0..=4)
                    .rev()
                    .find_map(|i| raw.get(raw.len() - i..))
                    .unwrap();
                secret.add_needle(format!("{prefix}{mask}{suffix}"), false);
            }
        }
        secret
    }

    fn add_needle(&mut self, text: String, base64: bool) {
        if text.len() < 6 {
            wipe(text.into_bytes());
            return;
        }
        let first = text.as_bytes()[0];
        self.first_bytes |= byte_bit(first);
        if self.first_exact_len != u8::MAX {
            let n = usize::from(self.first_exact_len);
            if !self.first_exact[..n].contains(&first) {
                if n < self.first_exact.len() {
                    self.first_exact[n] = first;
                    self.first_exact_len += 1;
                } else {
                    self.first_exact_len = u8::MAX;
                }
            }
        }
        self.min_len = self.min_len.min(text.len());
        let required = text.bytes().fold(0, |bits, b| bits | byte_bit(b));
        // Most variants share bytes from the prefix and suffix. Base64 changes the
        // alphabet, so keep its mask separate to avoid losing this cheap rejection.
        if base64 {
            self.base64_bytes = required;
        } else {
            self.common_bytes &= required;
        }
        self.needles.push(Needle { text, required });
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    fn may_match(&self, len: usize, seen: u64) -> bool {
        len >= self.min_len
            && seen & self.first_bytes != 0
            && (self.common_bytes & !seen == 0 || self.base64_bytes & !seen == 0)
    }
}

impl std::fmt::Debug for KnownSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KnownSecret({}: [REDACTED])", self.name)
    }
}

const ENV_KEY_EXACT: &[&str] = &["SECRET", "TOKEN", "PASSWORD", "AUTH", "DSN"];
const ENV_KEY_CONTAINS: &[&str] = &[
    "_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASS",
    "PASSWORD",
    "PASSWD",
    "PGPASS",
    "MYSQL_PWD",
    "_AUTH",
    "_CREDENTIAL",
    "_DSN",
    "_WEBHOOK",
    "APIKEY",
];

const RANDOM_MIN_LEN: usize = 24;
const RANDOM_MIN_BITS_PER_CHAR: f64 = 4.0;
const RANDOM_CHARS_PER_SWITCH: usize = 5;

fn short_fp(raw: &[u8]) -> String {
    let h = blake3::hash(raw);
    let b = h.as_bytes();
    format!("{:02x}{:02x}{:02x}{:02x}", b[0], b[1], b[2], b[3])
}

fn redaction_marker(signal: SecretSignal, raw: &[u8]) -> (String, ScrubFinding) {
    let fp = short_fp(raw);
    let marker = format!("[REDACTED:kbn:{}:{fp}]", signal.tag());
    (
        marker,
        ScrubFinding {
            signal,
            fingerprint: fp,
        },
    )
}

/// Fast AVX2 first-byte screen across all registered [`KnownSecret`]s that fit inside `bytes`.
///
/// Returns `false` only when it is mathematically impossible for any secret in `known` to match.
#[inline]
fn known_may_match_first_bytes(bytes: &[u8], known: &[KnownSecret]) -> bool {
    let mut unique = [0u8; 8];
    let mut count = 0usize;
    let mut any_eligible = false;
    for secret in known {
        if bytes.len() < secret.min_len {
            continue;
        }
        any_eligible = true;
        if secret.first_exact_len == u8::MAX {
            return true;
        }
        for &b in &secret.first_exact[..usize::from(secret.first_exact_len)] {
            if !unique[..count].contains(&b) {
                if count == unique.len() {
                    return true;
                }
                unique[count] = b;
                count += 1;
            }
        }
    }
    any_eligible && crate::simd::secret_scan::avx2_contains_any_byte(bytes, &unique[..count])
}

#[inline]
fn compute_seen_mask(bytes: &[u8]) -> u64 {
    let mut seen = 0u64;
    for &b in bytes {
        seen |= byte_bit(b);
    }
    seen
}

/// Scrubs free text using all heuristic & format detectors.
#[must_use]
pub fn scrub_text(input: &str) -> ScrubOutcome {
    scrub_text_with_known(input, &[])
}

/// Scrubs free text against both caller-supplied [`KnownSecret`] values and built-in detectors,
/// returning `Cow::Borrowed(input)` with zero heap allocation when no secret is present.
#[must_use]
pub(crate) fn scrub_text_cow_with_known<'a>(input: &'a str, known: &[KnownSecret]) -> Cow<'a, str> {
    scrub_text_inner(input, known).0
}

/// Scrubs free text against both caller-supplied [`KnownSecret`] values (including URL, JSON,
/// Base64, and masked forms) and all built-in secret detectors.
#[must_use]
pub fn scrub_text_with_known(input: &str, known: &[KnownSecret]) -> ScrubOutcome {
    let (text, findings) = scrub_text_inner(input, known);
    ScrubOutcome {
        text: text.into_owned(),
        findings,
    }
}

#[inline]
fn zeroize_string(s: String) {
    let mut bytes = s.into_bytes();
    bytes.fill(0);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[inline]
fn replace_cow_owned<'a>(slot: &mut Cow<'a, str>, next: String) {
    if let Cow::Owned(prev) = std::mem::replace(slot, Cow::Owned(next)) {
        zeroize_string(prev);
    }
}

fn scrub_text_inner<'a>(input: &'a str, known: &[KnownSecret]) -> (Cow<'a, str>, Vec<ScrubFinding>) {
    let bytes = input.as_bytes();
    // Ultra-fast AVX2 prefilter: proves zero built-in rules can match (0.000% false negatives).
    if crate::simd::secret_scan::scan_quick_clean_builtin(bytes) {
        if known.is_empty() {
            return (Cow::Borrowed(input), Vec::new());
        }
        if (bytes.len() >= 128 || known.len() <= 8) && !known_may_match_first_bytes(bytes, known) {
            return (Cow::Borrowed(input), Vec::new());
        }
        let mut seen = compute_seen_mask(bytes);
        let mut findings = Vec::new();
        let mut text = Cow::Borrowed(input);
        for secret in known {
            if !secret.may_match(text.len(), seen) {
                continue;
            }
            for needle in &secret.needles {
                if needle.matches(&text, seen) {
                    let raw = secret.needles[0].text.as_bytes();
                    let (marker, finding) = redaction_marker(SecretSignal::KnownSecret, raw);
                    seen = marker.bytes().fold(seen, |bits, b| bits | byte_bit(b));
                    let replaced = text.replace(&needle.text, &marker);
                    replace_cow_owned(&mut text, replaced);
                    findings.push(finding);
                }
            }
        }
        // `[REDACTED:kbn:known:xxxxxxxx]` is bracket-delimited and cannot introduce any built-in
        // secret rule on a `scan_quick_clean_builtin` input.
        return (text, findings);
    }

    let check_known = !known.is_empty()
        && (!(bytes.len() >= 128 || known.len() <= 8) || known_may_match_first_bytes(bytes, known));
    let scan = scan_text(input, false, check_known);
    let mut findings = Vec::new();
    let mut text = Cow::Borrowed(input);
    let mut seen = scan.seen;
    if check_known {
        for secret in known {
            if !secret.may_match(text.len(), seen) {
                continue;
            }
            for needle in &secret.needles {
                if needle.matches(&text, seen) {
                    let raw = secret.needles[0].text.as_bytes();
                    let (marker, finding) = redaction_marker(SecretSignal::KnownSecret, raw);
                    // Later needles see earlier replacements. Stale bits only cause extra checks.
                    seen = marker.bytes().fold(seen, |bits, b| bits | byte_bit(b));
                    let replaced = text.replace(&needle.text, &marker);
                    replace_cow_owned(&mut text, replaced);
                    findings.push(finding);
                }
            }
        }
    }

    // Rewrites can change line and token boundaries. Reuse the first scan only while
    // it still describes the current input, preserving known -> PEM -> env -> token order.
    if scan.pem
        && let Some(out) = scrub_pem_blocks(&text, &mut findings)
    {
        replace_cow_owned(&mut text, out);
    }
    if scan.equals
        && let Some(out) = scrub_env_assignments(&text, &mut findings)
    {
        replace_cow_owned(&mut text, out);
    }
    let mut next = if findings.is_empty() {
        scan.first
    } else {
        scan_text(&text, true, false).first
    };
    if next.is_some() {
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_ref();
        while let Some((range, signal)) = next {
            out.push_str(&rest[..range.start]);
            let (marker, finding) = redaction_marker(signal, rest[range.clone()].as_bytes());
            out.push_str(&marker);
            findings.push(finding);
            rest = &rest[range.end..];
            next = scan_text(rest, true, false).first;
        }
        out.push_str(rest);
        replace_cow_owned(&mut text, out);
    }
    (text, findings)
}

/// Returns whether scrubbing would produce any findings, without allocating or hashing.
#[must_use]
pub fn contains_secret_with_known(input: &str, known: &[KnownSecret]) -> bool {
    let bytes = input.as_bytes();
    if crate::simd::secret_scan::scan_quick_clean_builtin(bytes) {
        if known.is_empty() {
            return false;
        }
        if (bytes.len() >= 128 || known.len() <= 8) && !known_may_match_first_bytes(bytes, known) {
            return false;
        }
        let seen = compute_seen_mask(bytes);
        return known.iter().any(|secret| {
            secret.may_match(input.len(), seen)
                && secret.needles.iter().any(|n| n.matches(input, seen))
        });
    }

    // Check built-in rules first without computing `seen` or touching `known` so provider/PEM/URL
    // rejects exit immediately with zero extra passes over registered secrets.
    let scan = scan_text(input, true, false);
    if scan.first.is_some()
        || scan.pem_confirmed
        || (scan.pem && next_pem_block(input).is_some())
        || (scan.equals && input.split('\n').any(|line| env_assignment(line).is_some()))
    {
        return true;
    }
    if known.is_empty() {
        return false;
    }
    if (bytes.len() >= 128 || known.len() <= 8) && !known_may_match_first_bytes(bytes, known) {
        return false;
    }
    let seen = compute_seen_mask(bytes);
    known.iter().any(|secret| {
        secret.may_match(input.len(), seen)
            && secret.needles.iter().any(|n| n.matches(input, seen))
    })
}

impl Needle {
    fn matches(&self, text: &str, seen: u64) -> bool {
        self.required & !seen == 0 && text.contains(&self.text)
    }
}

fn next_pem_block(input: &str) -> Option<std::ops::Range<usize>> {
    let mut rest = input;
    while let Some(start) = rest.find("-----BEGIN ") {
        let after_begin = &rest[start..];
        let h_end = 11 + after_begin[11..].find("-----")? + 5;
        let header = &after_begin[..h_end];
        let is_private = header.contains("PRIVATE KEY")
            || header.contains("RSA PRIVATE")
            || header.contains("EC PRIVATE")
            || header.contains("OPENSSH PRIVATE")
            || header.contains("PGP PRIVATE");
        if !is_private {
            // Advance only past "-----BEGIN " (not past the closing "-----") so overlapping
            // headers like "-----BEGIN X-----BEGIN PRIVATE KEY-----" cannot swallow the real header.
            rest = &after_begin[11..];
            continue;
        }
        let end_idx = after_begin[h_end..]
            .find("-----END ")
            .and_then(|e| {
                let tail = &after_begin[h_end + e..];
                tail[9..].find("-----").map(|k| h_end + e + 9 + k + 5)
            })
            .unwrap_or(after_begin.len());
        let offset = input.len() - after_begin.len();
        return Some(offset..offset + end_idx);
    }
    None
}

fn scrub_pem_blocks(input: &str, findings: &mut Vec<ScrubFinding>) -> Option<String> {
    let mut rest = input;
    let mut range = next_pem_block(rest)?;
    let mut out = String::with_capacity(input.len());
    loop {
        out.push_str(&rest[..range.start]);
        let (marker, finding) =
            redaction_marker(SecretSignal::PemPrivateKey, rest[range.clone()].as_bytes());
        out.push_str(&marker);
        findings.push(finding);
        rest = &rest[range.end..];
        let Some(next) = next_pem_block(rest) else {
            break;
        };
        range = next;
    }
    out.push_str(rest);
    Some(out)
}

fn scrub_env_assignments(input: &str, findings: &mut Vec<ScrubFinding>) -> Option<String> {
    let mut out = String::new();
    let mut copied = 0;
    let mut start = 0;
    for line in input.split('\n') {
        let end = start + line.len();
        if let Some((lead, raw_key, value)) = env_assignment(line) {
            let (marker, finding) = redaction_marker(SecretSignal::EnvKeyName, value.as_bytes());
            out.push_str(&input[copied..start]);
            out.push_str(lead);
            out.push_str(raw_key);
            out.push('=');
            out.push_str(&marker);
            findings.push(finding);
            copied = end;
        }
        start = end + 1;
    }
    if copied == 0 {
        return None;
    }
    out.push_str(&input[copied..]);
    Some(out)
}

fn env_assignment(line: &str) -> Option<(&str, &str, &str)> {
    let trimmed = line.trim_start();
    let lead_len = line.len() - trimmed.len();
    let (export_len, body) = match trimmed.strip_prefix("export") {
        Some(after) if after.starts_with([' ', '\t']) => {
            let body = after.trim_start_matches([' ', '\t']);
            (trimmed.len() - body.len(), body)
        }
        _ => (0, trimmed),
    };
    let (raw_key, raw_val) = body.split_once('=')?;
    let key = raw_key.trim();
    if key.is_empty()
        || !key
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        || !key.bytes().any(|b| b.is_ascii_uppercase())
    {
        return None;
    }
    let val_trimmed = raw_val.trim();
    let unquoted = val_trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            val_trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(val_trimmed);
    if unquoted.is_empty()
        || unquoted.starts_with("[REDACTED:kbn:")
        || unquoted.starts_with("HYP_GHOST_")
        || unquoted.starts_with('$')
        || is_placeholder_value(unquoted)
    {
        return None;
    }
    if key.ends_with("_CLIENT_ID") && !matches_provider_prefix(unquoted) {
        return None;
    }
    let is_secret_key =
        ENV_KEY_EXACT.contains(&key) || ENV_KEY_CONTAINS.iter().any(|needle| key.contains(needle));
    if !is_secret_key {
        return None;
    }
    Some((&line[..lead_len + export_len], raw_key, unquoted))
}

fn is_placeholder_value(val: &str) -> bool {
    [
        "true",
        "false",
        "null",
        "none",
        "changeme",
        "example",
        "placeholder",
        "xxx",
        "redacted",
    ]
    .iter()
    .any(|s| val.eq_ignore_ascii_case(s))
        || ["your_", "<your", "replace_"].iter().any(|prefix| {
            val.get(..prefix.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
        })
}

const LOWER: u8 = 1;
const UPPER: u8 = 2;
const DIGIT: u8 = 4;
const DELIM: u8 = 8;
const COLON: u8 = 16;
const EQUALS: u8 = 32;
const DASH: u8 = 64;
const QUERY_AMP: u8 = 128;
const BYTE_CLASS: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = match i as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => DIGIT,
            b':' => COLON,
            b'=' => EQUALS,
            b'-' => DASH,
            b'?' | b'&' => QUERY_AMP,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'(' | b')' | b','
            | b';' => DELIM,
            b if b.is_ascii_whitespace() => DELIM,
            _ => 0,
        };
        i += 1;
    }
    table
};

#[derive(Default)]
struct Scan {
    seen: u64,
    pem: bool,
    pem_confirmed: bool,
    equals: bool,
    first: Option<(std::ops::Range<usize>, SecretSignal)>,
}

// Only ASCII bytes delimit tokens, so start and end are always UTF-8 boundaries.
// Include delimiters in the byte mask since registered secrets can span tokens.
fn scan_text(input: &str, stop_at_first: bool, need_seen: bool) -> Scan {
    let mut scan = Scan::default();
    let bytes = input.as_bytes();
    let mut start = 0;
    let mut pem_checked = false;
    while start < bytes.len() {
        let mut end = start;
        let mut flags = 0;
        while let Some(&b) = bytes.get(end) {
            if need_seen {
                scan.seen |= byte_bit(b);
            }
            let class = BYTE_CLASS[usize::from(b)];
            if class == DELIM {
                break;
            }
            flags |= class;
            end += 1;
        }
        scan.equals |= flags & EQUALS != 0;
        if flags & DASH != 0 && end - start >= 10 && bytes[start..end].ends_with(b"-----BEGIN") {
            if stop_at_first && !pem_checked {
                pem_checked = true;
                if next_pem_block(&input[start..]).is_some() {
                    scan.pem_confirmed = true;
                    break;
                }
            } else if !stop_at_first {
                scan.pem = true;
            }
        }
        // Shortest provider prefix is three bytes plus an eight-byte tail.
        if scan.first.is_none() && (end - start >= 11 || flags & COLON != 0) {
            let core = input[start..end].trim_end_matches(['.', '!', '?']);
            if let Some((rel, signal)) = classify_token_range(core, flags) {
                scan.first = Some((start + rel.start..start + rel.end, signal));
                if stop_at_first {
                    break;
                }
            }
        }
        start = end + 1;
    }
    scan
}

fn is_valid_ghost_token(token: &str) -> bool {
    token.strip_prefix("HYP_GHOST_").is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    })
}

fn classify_token_range(token: &str, flags: u8) -> Option<(std::ops::Range<usize>, SecretSignal)> {
    if is_valid_ghost_token(token) {
        return None;
    }
    if flags & COLON != 0 && url_has_password(token) {
        return Some((0..token.len(), SecretSignal::UrlCredentials));
    }
    if matches_provider_prefix(token) {
        return Some((0..token.len(), SecretSignal::ProviderPrefix));
    }
    // Check sub-tokens separated by `=`, `?`, `&`, or `:` (e.g. `STRIPE=sk_live_...`,
    // `Authorization:sk_live_...`, `https://api.example.com?key=sk_live_...&foo=1`), plus `/`
    // segments for unambiguous provider prefixes (`https://host/path/sk_live_...`).
    let bytes = token.as_bytes();
    if flags & (EQUALS | QUERY_AMP | COLON) != 0 {
        let mut seg_start = 0usize;
        while seg_start < bytes.len() {
            let mut seg_end = seg_start;
            while seg_end < bytes.len() && !matches!(bytes[seg_end], b'=' | b'?' | b'&' | b':') {
                seg_end += 1;
            }
            if seg_end - seg_start >= 11 {
                let seg = &token[seg_start..seg_end];
                if !is_valid_ghost_token(seg) && matches_provider_prefix(seg) {
                    return Some((seg_start..seg_end, SecretSignal::ProviderPrefix));
                }
            }
            seg_start = seg_end + 1;
        }
    }
    if bytes.contains(&b'/') {
        let mut seg_start = 0usize;
        while seg_start < bytes.len() {
            let mut seg_end = seg_start;
            while seg_end < bytes.len()
                && !matches!(bytes[seg_end], b'/' | b'=' | b'?' | b'&' | b':')
            {
                seg_end += 1;
            }
            if seg_end - seg_start >= 11 {
                let seg = &token[seg_start..seg_end];
                if !is_valid_ghost_token(seg) && matches_unambiguous_provider_prefix(seg) {
                    return Some((seg_start..seg_end, SecretSignal::ProviderPrefix));
                }
            }
            seg_start = seg_end + 1;
        }
    }
    let classes = flags & (LOWER | UPPER | DIGIT);
    if token.len() >= RANDOM_MIN_LEN && classes.count_ones() >= 2 && looks_random(token) {
        return Some((0..token.len(), SecretSignal::HighEntropy));
    }
    None
}

/// Unambiguous provider prefixes safe to match inside `/`-separated URL paths without false
/// positives on ordinary path slugs such as `/re_architecture` or `/hf_checkpoint`.
fn matches_unambiguous_provider_prefix(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() < 11 {
        return false;
    }
    if matches!(&bytes[..2], b"re" | b"hf") {
        return false;
    }
    matches_provider_prefix(token)
}

fn matches_provider_prefix(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() < 11 {
        return false;
    }
    // Dispatch on the first two bytes, leaving just the suffix and tail length to check.
    let rest = &bytes[2..];
    let matches = |suffix: &[u8]| rest.len() >= suffix.len() + 8 && rest.starts_with(suffix);
    match &bytes[..2] {
        b"sk" if rest[0] == b'-' => {
            rest.len() >= 17
                && rest[1..]
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        }
        b"sk" | b"rk" => matches(b"_live_") || matches(b"_test_"),
        b"pk" => matches(b"_live_"),
        b"gh" => rest.len() >= 10 && matches!(rest, [b'p' | b'o' | b's' | b'u', b'_', ..]),
        b"gi" => matches(b"thub_pat_"),
        b"xo" => rest.len() >= 11 && matches!(rest, [b'x', b'b' | b'p' | b'a', b'-', ..]),
        b"re" | b"hf" => matches(b"_"),
        b"AK" | b"AS" => matches(b"IA"),
        b"AI" => matches(b"za"),
        b"gl" => matches(b"pat-"),
        b"np" => matches(b"m_"),
        b"py" => matches(b"pi-"),
        b"sb" => matches(b"p_"),
        b"wh" => matches(b"sec_"),
        b"hy" => matches(b"p_lease_"),
        b"kb" => matches(b"n_lease_"),
        _ => false,
    }
}

fn url_has_password(value: &str) -> bool {
    let Some((_, rest)) = value.split_once("://") else {
        return false;
    };
    let authority = rest.find(['/', '?', '#']).map_or(rest, |end| &rest[..end]);
    let Some((userinfo, host)) = authority.rsplit_once('@') else {
        return false;
    };
    if userinfo.is_empty() || host.is_empty() {
        return false;
    }
    match userinfo.split_once(':') {
        Some((_, password)) => !password.is_empty(),
        None => true,
    }
}

/// Ported directly from Hyperion's `looks_random`: UUID- and version-exempt Shannon entropy +
/// character-class transition check.
fn looks_random(value: &str) -> bool {
    let bytes = value.as_bytes();
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || b"_-+/=.".contains(b))
        || is_canonical_uuid(bytes)
        || is_version_like(bytes)
    {
        return false;
    }
    let (switches, alnum) = class_switches(bytes);
    alnum > 0
        && switches * RANDOM_CHARS_PER_SWITCH >= alnum
        && shannon_entropy(bytes) >= RANDOM_MIN_BITS_PER_CHAR
}

fn shannon_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in bytes {
        counts[usize::from(b)] += 1;
    }
    let len = bytes.len() as f64;
    counts
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| {
            let p = count as f64 / len;
            -p * p.log2()
        })
        .sum()
}

fn is_canonical_uuid(bytes: &[u8]) -> bool {
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => *b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

fn is_version_like(bytes: &[u8]) -> bool {
    let rest = bytes
        .strip_prefix(b"v")
        .or_else(|| bytes.strip_prefix(b"V"))
        .unwrap_or(bytes);
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    digits > 0
        && rest.get(digits) == Some(&b'.')
        && rest.get(digits + 1).is_some_and(u8::is_ascii_digit)
}

fn class_switches(bytes: &[u8]) -> (usize, usize) {
    let mut prev = 0;
    let mut switches = 0;
    let mut alnum = 0;
    for &b in bytes {
        let cur = BYTE_CLASS[usize::from(b)] & (UPPER | LOWER | DIGIT);
        if cur != 0 {
            alnum += 1;
            if prev != 0 && prev != cur && !(prev == UPPER && cur == LOWER) {
                switches += 1;
            }
        }
        prev = cur;
    }
    (switches, alnum)
}

fn percent_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(bytes.len() * 3);
    for &b in bytes {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0f)]));
        }
    }
    out
}

fn json_escape_minimal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '/' => out.push_str("\\/"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((n >> 18) & 63) as usize]));
        out.push(char::from(TABLE[((n >> 12) & 63) as usize]));
        out.push(if chunk.len() > 1 {
            char::from(TABLE[((n >> 6) & 63) as usize])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(TABLE[(n & 63) as usize])
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALUE_PREFIXES: &[&str] = &[
        "sk_live_",
        "sk_test_",
        "rk_live_",
        "rk_test_",
        "pk_live_",
        "ghp_",
        "gho_",
        "ghs_",
        "ghu_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "re_",
        "AKIA",
        "ASIA",
        "AIza",
        "glpat-",
        "npm_",
        "pypi-",
        "hf_",
        "sbp_",
        "whsec_",
        "hyp_lease_",
        "kbn_lease_",
    ];

    #[test]
    fn provider_dispatch_preserves_lengths_and_token_boundaries() {
        for prefix in VALUE_PREFIXES {
            let token = format!("{prefix}12345678");
            let input = format!("π ('{token}?!') 東京");
            let result = scrub_text(&input);
            assert_eq!(result.findings.len(), 1, "{prefix}");
            assert_eq!(result.findings[0].signal, SecretSignal::ProviderPrefix);
            assert!(result.text.ends_with("?!') 東京"));
            assert!(contains_secret_with_known(&input, &[]));
            for benign in [format!("{prefix}1234567."), format!("x{token}")] {
                assert!(!contains_secret_with_known(&benign, &[]), "{benign}");
                assert_eq!(scrub_text(&benign).text, benign);
            }
        }
        assert!(contains_secret_with_known("sk-0123456789ab-_cd", &[]));
        assert!(!contains_secret_with_known("sk-0123456789ab-_c", &[]));
        assert!(!contains_secret_with_known("sk-0123456789ab+/cd", &[]));
    }

    #[test]
    fn detection_matches_rewrites_and_exemptions() {
        for (input, signal) in [
            ("://a@b", SecretSignal::UrlCredentials),
            (
                "x-----BEGIN EC PRIVATE KEY-----\nbody",
                SecretSignal::PemPrivateKey,
            ),
            (
                "  export   DB_TOKEN = 'quiet value'\r\n",
                SecretSignal::EnvKeyName,
            ),
            ("a1B2c3D4e5F6g7H8i9J0kLmN", SecretSignal::HighEntropy),
        ] {
            assert!(contains_secret_with_known(input, &[]), "{input}");
            assert_eq!(scrub_text(input).findings[0].signal, signal);
        }
        for input in [
            "postgres://user:@host/db",
            "https://host/abc@site",
            "-----BEGIN CERTIFICATE-----\nbody\n-----END CERTIFICATE-----",
            "TOKEN=YoUr_VALUE\nPASSWORD=ChangeMe\nAPI_KEY=$HOME\nSECRET=HYP_GHOST_demo",
            "TEAM_KEY_CLIENT_ID=example-client",
            "550e8400-e29b-41d4-a716-446655440000",
            "v1.2-a1B2c3D4e5F6g7H8i9J0kLmN",
            "a1B2c3D4e5F6g7H8i9J0kLm",
            "abcdefghijklmnopqrstuvwxyz",
            "HYP_GHOST_a1B2c3D4e5F6g7H8i9J0kLmN",
        ] {
            assert!(!contains_secret_with_known(input, &[]), "{input}");
            assert!(!scrub_text(input).had_secrets(), "{input}");
        }
    }

    #[test]
    fn every_known_form_uses_the_raw_fingerprint() {
        let raw = "(abc/x=\"a b\"\nxyz)";
        let known = [KnownSecret::new("demo", raw.as_bytes())];
        let fp = short_fp(raw.as_bytes());
        for form in [
            raw.to_owned(),
            percent_encode(raw.as_bytes()),
            json_escape_minimal(raw),
            base64_encode(raw.as_bytes()),
            "(abc...xyz)".into(),
            "(abc****xyz)".into(),
            "(abc***xyz)".into(),
            "(abc••••xyz)".into(),
        ] {
            assert!(contains_secret_with_known(&form, &known));
            let out = scrub_text_with_known(&form, &known);
            assert_eq!(out.text, format!("[REDACTED:kbn:known:{fp}]"));
            assert_eq!(out.findings.len(), 1);
        }
        let unicode = "abc🗝private🔐xyz";
        let known = [KnownSecret::new("unicode", unicode.as_bytes())];
        assert!(contains_secret_with_known(unicode, &known));
        assert!(scrub_text_with_known(unicode, &known).had_secrets());
        let ignored = [
            KnownSecret::new("short", b"short"),
            KnownSecret::new("binary", [0xff; 12]),
        ];
        assert!(!contains_secret_with_known("short", &ignored));
    }

    #[test]
    fn earlier_replacements_preserve_finding_order_and_subsequent_token_boundaries() {
        let input = "TOKEN=private\n-----BEGIN PRIVATE KEY-----\nvalue\n-----END PRIVATE KEY-----\nregisteredAKIA12345678, hf_12345678.";
        let out = scrub_text_with_known(input, &[KnownSecret::new("demo", b"registered")]);
        let signals: Vec<_> = out.findings.iter().map(|f| f.signal).collect();
        assert_eq!(
            signals,
            [
                SecretSignal::KnownSecret,
                SecretSignal::PemPrivateKey,
                SecretSignal::EnvKeyName,
                SecretSignal::ProviderPrefix,
                SecretSignal::ProviderPrefix
            ]
        );
        assert!(out.text.ends_with("]."));
    }

    #[test]
    #[ignore = "manual latency check, run optimized with --ignored --nocapture"]
    fn scrub_latency() {
        use std::{hint::black_box, time::Instant};

        // Same registered-secret count and shape as kiban-chaos.
        let known: Vec<_> = (0..83)
            .map(|i| KnownSecret::new("demo", format!("internal:{i:012}")))
            .collect();
        let benign = "Remember to deploy using the staging database and locale sk-SK on port 5432.";
        let secret = "Diagnostic 42\ninternal:000000000042\n";
        for (label, text) in [("benign", benign), ("secret", secret)] {
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(scrub_text_with_known(black_box(text), black_box(&known)));
            }
            eprintln!(
                "{label} scrub: {:.3} us/op",
                start.elapsed().as_secs_f64() * 100.
            );
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(contains_secret_with_known(
                    black_box(text),
                    black_box(&known),
                ));
            }
            eprintln!(
                "{label} detect: {:.3} us/op",
                start.elapsed().as_secs_f64() * 100.
            );
        }
    }

    #[test]
    fn redacts_provider_keys_and_keeps_benign_prose() {
        let secret = concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz");
        let input = format!("Remember to deploy using {secret} and locale sk-SK on port 5432.");
        let res = scrub_text(&input);
        assert!(res.had_secrets());
        assert!(!res.text.contains(secret));
        assert!(res.text.contains("sk-SK"));
        assert!(res.text.contains("port 5432"));
        assert_eq!(res.findings[0].signal, SecretSignal::ProviderPrefix);
    }

    #[test]
    fn redacts_postgres_dsn_and_env_lines_but_preserves_client_id_and_uuid() {
        let input = concat!(
            "DATABASE_URL=postgres://admin:supersecret99@db.prod.internal:5432/app\n",
            "GOOGLE_CLIENT_ID=1234567890-abcdefg.apps.googleusercontent.com\n",
            "STRIPE_SECRET_KEY=my_custom_internal_value\n",
            "Request id 550e8400-e29b-41d4-a716-446655440000 on v1.27.3-gke.100+build.4f9c2e1\n",
        );
        let res = scrub_text(input);
        assert!(!res.text.contains("supersecret99"));
        assert!(!res.text.contains("my_custom_internal_value"));
        assert!(
            res.text
                .contains("1234567890-abcdefg.apps.googleusercontent.com")
        );
        assert!(res.text.contains("550e8400-e29b-41d4-a716-446655440000"));
        assert!(res.text.contains("v1.27.3-gke.100+build.4f9c2e1"));
    }

    #[test]
    fn redacts_pem_private_key_blocks() {
        let input = "key:\n-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----\ndone";
        let res = scrub_text(input);
        assert!(res.had_secrets());
        assert!(!res.text.contains("b3BlbnNzaC1rZXktdjEAAAAA"));
        assert!(res.text.contains("done"));
        assert_eq!(res.findings[0].signal, SecretSignal::PemPrivateKey);
    }

    #[test]
    fn scrubs_known_secrets_across_raw_base64_percent_and_masked_forms() {
        let raw = "my-secret/token+42=xyz";
        let known = [KnownSecret::new("demo", raw.as_bytes())];
        let b64 = base64_encode(raw.as_bytes());
        let pct = percent_encode(raw.as_bytes());
        let masked = "my-s...=xyz";
        let input = format!("raw={raw} b64={b64} pct={pct} masked={masked}");
        let res = scrub_text_with_known(&input, &known);
        assert!(!res.text.contains(raw));
        assert!(!res.text.contains(&b64));
        assert!(!res.text.contains(&pct));
        assert!(!res.text.contains(masked));
        assert_eq!(res.findings.len(), 4);
    }

    #[test]
    fn catches_overlapping_pem_headers_subtoken_prefixes_and_tab_export() {
        // 1. Overlapping PEM header bypass: non-private header sharing closing dashes with private header.
        let pem = "-----BEGIN X-----BEGIN PRIVATE KEY-----\nQUJDREVGR0hJSktMTU5PUA==\n-----END PRIVATE KEY-----";
        assert!(contains_secret_with_known(pem, &[]));
        let pem_res = scrub_text(pem);
        assert!(pem_res.had_secrets());
        assert!(!pem_res.text.contains("QUJDREVGR0hJSktMTU5PUA=="));
        assert!(pem_res.text.contains("[REDACTED:kbn:pem:"));

        // 2. Non-secret env key prefixing a provider key (zero entropy class switches).
        let stripe = concat!("sk_", "live_", "aaaaaaaaaaaaaaaaaaaaaaaa");
        let assign = format!("STRIPE={stripe}");
        assert!(contains_secret_with_known(&assign, &[]));
        let assign_res = scrub_text(&assign);
        assert!(assign_res.had_secrets());
        assert!(!assign_res.text.contains(stripe));
        assert!(assign_res.text.starts_with("STRIPE=[REDACTED:kbn:prefix:"));

        // 3. Query string with multiple provider keys separated by `?`, `=`, `&`.
        let ghp = concat!("gh", "p_", "bbbbbbbbbbbbbbbbbbbbbbbb");
        let query = format!("https://api.example.com/v1?key={stripe}&backup={ghp}&ok=1");
        assert!(contains_secret_with_known(&query, &[]));
        let query_res = scrub_text(&query);
        assert!(query_res.had_secrets());
        assert!(!query_res.text.contains(stripe));
        assert!(!query_res.text.contains(ghp));
        assert!(query_res.text.ends_with("&ok=1"));

        // 4. Unpunctuated AWS key after `?`.
        let aws = concat!("AK", "IA", "IOSFODNN7EXAMPLE");
        let aws_query = format!("https://api.example.com/v1?{aws}");
        assert!(contains_secret_with_known(&aws_query, &[]));
        let aws_res = scrub_text(&aws_query);
        assert!(!aws_res.text.contains(aws));

        // 5. Tab-separated export env assignment.
        let tab_env = "export\tDB_PASSWORD=supersecretvalue";
        assert!(contains_secret_with_known(tab_env, &[]));
        let tab_res = scrub_text(tab_env);
        assert!(tab_res.had_secrets());
        assert!(!tab_res.text.contains("supersecretvalue"));
        assert!(tab_res.text.starts_with("export\tDB_PASSWORD=[REDACTED:kbn:env:"));

        // 6. Colon-delimited and URL-path provider keys.
        let colon_auth = format!("Authorization:{stripe}");
        assert!(contains_secret_with_known(&colon_auth, &[]));
        let colon_res = scrub_text(&colon_auth);
        assert!(!colon_res.text.contains(stripe));
        assert!(colon_res.text.starts_with("Authorization:[REDACTED:kbn:prefix:"));

        let url_path = format!("https://api.example.com/v1/tokens/{stripe}");
        assert!(contains_secret_with_known(&url_path, &[]));
        assert!(!scrub_text(&url_path).text.contains(stripe));
        assert!(!contains_secret_with_known(
            "https://docs.example.com/re_architecture_notes",
            &[]
        ));

        // 7. Arbitrary HYP_GHOST_ prefix cannot smuggle URL credentials or provider keys.
        let ghost_url = "HYP_GHOST_https://user:pass@db.internal/app";
        assert!(contains_secret_with_known(ghost_url, &[]));
        assert!(!scrub_text(ghost_url).text.contains("user:pass"));

        let ghost_key = format!("HYP_GHOST_x={stripe}");
        assert!(contains_secret_with_known(&ghost_key, &[]));
        assert!(!scrub_text(&ghost_key).text.contains(stripe));

        // Legitimate ghost placeholders remain exempted.
        assert!(!contains_secret_with_known("HYP_GHOST_a1b2c3d4e5f6g7h8i9j0", &[]));
    }
}

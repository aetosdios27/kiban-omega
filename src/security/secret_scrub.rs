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
    raw: Vec<u8>,
}

impl KnownSecret {
    #[must_use]
    pub fn new(name: impl Into<String>, raw: impl Into<Vec<u8>>) -> Self {
        Self { name: name.into(), raw: raw.into() }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for KnownSecret {
    fn drop(&mut self) {
        self.raw.fill(0);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl std::fmt::Debug for KnownSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KnownSecret({}: [REDACTED])", self.name)
    }
}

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
    (marker, ScrubFinding { signal, fingerprint: fp })
}

/// Scrubs free text using all heuristic & format detectors.
#[must_use]
pub fn scrub_text(input: &str) -> ScrubOutcome {
    scrub_text_with_known(input, &[])
}

/// Scrubs free text against both caller-supplied [`KnownSecret`] values (including URL, JSON,
/// Base64, and masked forms) and all built-in secret detectors.
#[must_use]
pub fn scrub_text_with_known(input: &str, known: &[KnownSecret]) -> ScrubOutcome {
    let mut text = input.to_owned();
    let mut findings = Vec::new();

    // 1. Caller-registered known secrets in multiple wire encodings.
    if !known.is_empty() {
        text = scrub_known_variants(&text, known, &mut findings);
    }

    // 2. Full PEM private-key blocks (multi-line).
    if text.contains("-----BEGIN ") {
        text = scrub_pem_blocks(&text, &mut findings);
    }

    // 3. `.env`-style KEY=VALUE lines (checked line-by-line before token scanning).
    if text.contains('=') {
        text = scrub_env_assignments(&text, &mut findings);
    }

    // 4. Token-level scan for provider prefixes, `sk-` keys, URL credentials, and high-entropy
    //    random tokens inside prose/code/JSON.
    text = scrub_tokens(&text, &mut findings);

    ScrubOutcome { text, findings }
}

fn scrub_known_variants(
    input: &str,
    known: &[KnownSecret],
    findings: &mut Vec<ScrubFinding>,
) -> String {
    let mut out = input.to_owned();
    for secret in known {
        if secret.raw.len() < 6 {
            continue;
        }
        let Ok(raw_str) = std::str::from_utf8(&secret.raw) else {
            continue;
        };
        let mut variants = Vec::with_capacity(5);
        variants.push(raw_str.to_owned());
        variants.push(percent_encode(&secret.raw));
        variants.push(json_escape_minimal(raw_str));
        variants.push(base64_encode(&secret.raw));
        if raw_str.len() >= 12 {
            // Catch common masked forms like `sk-...1234` or `sk_l****1234`.
            let prefix = &raw_str[..4];
            let suffix = &raw_str[raw_str.len() - 4..];
            for mask in ["...", "****", "***", "••••"] {
                variants.push(format!("{prefix}{mask}{suffix}"));
            }
        }
        for needle in variants {
            if needle.len() >= 6 && out.contains(&needle) {
                let (marker, finding) = redaction_marker(SecretSignal::KnownSecret, &secret.raw);
                out = out.replace(&needle, &marker);
                findings.push(finding);
            }
        }
    }
    out
}

fn scrub_pem_blocks(input: &str, findings: &mut Vec<ScrubFinding>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("-----BEGIN ") {
        let after_begin = &rest[start..];
        let header_end = after_begin
            .get(11..)
            .and_then(|tail| tail.find("-----").map(|e| 11 + e + 5));
        let Some(h_end) = header_end else {
            out.push_str(&rest[..start + 11]);
            rest = &rest[start + 11..];
            continue;
        };
        let header = &after_begin[..h_end];
        let is_private = header.contains("PRIVATE KEY")
            || header.contains("RSA PRIVATE")
            || header.contains("EC PRIVATE")
            || header.contains("OPENSSH PRIVATE")
            || header.contains("PGP PRIVATE");
        if !is_private {
            out.push_str(&rest[..start + h_end]);
            rest = &rest[start + h_end..];
            continue;
        }
        out.push_str(&rest[..start]);
        let end_idx = after_begin[h_end..]
            .find("-----END ")
            .and_then(|e| {
                let tail = &after_begin[h_end + e..];
                tail[9..].find("-----").map(|k| h_end + e + 9 + k + 5)
            })
            .unwrap_or(after_begin.len());
        let block = &after_begin[..end_idx];
        let (marker, finding) = redaction_marker(SecretSignal::PemPrivateKey, block.as_bytes());
        out.push_str(&marker);
        findings.push(finding);
        rest = &after_begin[end_idx..];
    }
    out.push_str(rest);
    out
}

fn scrub_env_assignments(input: &str, findings: &mut Vec<ScrubFinding>) -> String {
    let mut out = String::with_capacity(input.len());
    for chunk in input.split_inclusive('\n') {
        let (line, nl) = match chunk.strip_suffix('\n') {
            Some(l) => (l, "\n"),
            None => (chunk, ""),
        };
        if let Some(rewritten) = try_scrub_env_line(line, findings) {
            out.push_str(&rewritten);
        } else {
            out.push_str(line);
        }
        out.push_str(nl);
    }
    out
}

fn try_scrub_env_line(line: &str, findings: &mut Vec<ScrubFinding>) -> Option<String> {
    let trimmed = line.trim_start();
    let lead_len = line.len() - trimmed.len();
    let (export_prefix, body) = match trimmed.strip_prefix("export ") {
        Some(b) => ("export ", b.trim_start()),
        None => ("", trimmed),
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
        .or_else(|| val_trimmed.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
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
    let is_secret_key = ENV_KEY_EXACT.contains(&key)
        || ENV_KEY_CONTAINS.iter().any(|needle| key.contains(needle));
    if !is_secret_key {
        return None;
    }
    let (marker, finding) = redaction_marker(SecretSignal::EnvKeyName, unquoted.as_bytes());
    findings.push(finding);
    Some(format!("{}{export_prefix}{raw_key}={marker}", &line[..lead_len]))
}

fn is_placeholder_value(val: &str) -> bool {
    let lower = val.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "true" | "false" | "null" | "none" | "changeme" | "example" | "placeholder" | "xxx" | "redacted"
    ) || lower.starts_with("your_")
        || lower.starts_with("<your")
        || lower.starts_with("replace_")
}

fn scrub_tokens(input: &str, findings: &mut Vec<ScrubFinding>) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if is_token_delim(bytes[i]) {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        while i < bytes.len() && !is_token_delim(bytes[i]) {
            i += 1;
        }
        let token = &input[start..i];
        // Preserve leading/trailing punctuation such as quotes, parens, commas, trailing periods.
        let (lead, core, trail) = split_wrapping_punct(token);
        if core.is_empty() || core.starts_with("[REDACTED:kbn:") || core.starts_with("HYP_GHOST_") {
            out.push_str(token);
            continue;
        }
        if let Some(signal) = classify_token(core) {
            let (marker, finding) = redaction_marker(signal, core.as_bytes());
            out.push_str(lead);
            out.push_str(&marker);
            out.push_str(trail);
            findings.push(finding);
        } else {
            out.push_str(token);
        }
    }
    out
}

fn is_token_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'`' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'(' | b')' | b',' | b';')
}

fn split_wrapping_punct(s: &str) -> (&str, &str, &str) {
    let lead_end = s
        .find(|c: char| !matches!(c, '"' | '\'' | '(' | '[' | '{' | '<' | '`'))
        .unwrap_or(s.len());
    let rest = &s[lead_end..];
    let trail_start = rest
        .rfind(|c: char| !matches!(c, '"' | '\'' | ')' | ']' | '}' | '>' | '`' | ',' | ';' | '.' | '!' | '?'))
        .map_or(0, |idx| idx + rest[idx..].chars().next().unwrap().len_utf8());
    (&s[..lead_end], &rest[..trail_start], &rest[trail_start..])
}

fn classify_token(token: &str) -> Option<SecretSignal> {
    // Allow inline `key=value` or `Bearer <tok>` where only the value is scanned cleanly.
    if url_has_password(token) {
        return Some(SecretSignal::UrlCredentials);
    }
    if matches_provider_prefix(token) {
        return Some(SecretSignal::ProviderPrefix);
    }
    if looks_random(token) {
        return Some(SecretSignal::HighEntropy);
    }
    None
}

fn matches_provider_prefix(token: &str) -> bool {
    if VALUE_PREFIXES
        .iter()
        .any(|p| token.starts_with(p) && token.len() >= p.len() + 8)
    {
        return true;
    }
    if let Some(tail) = token.strip_prefix("sk-")
        && tail.len() >= 16
        && tail
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return true;
    }
    false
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
    if bytes.len() < RANDOM_MIN_LEN
        || !bytes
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
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Class {
        Upper,
        Lower,
        Digit,
    }
    let mut prev: Option<Class> = None;
    let mut switches = 0usize;
    let mut alnum = 0usize;
    for &b in bytes {
        let cur = if b.is_ascii_uppercase() {
            Some(Class::Upper)
        } else if b.is_ascii_lowercase() {
            Some(Class::Lower)
        } else if b.is_ascii_digit() {
            Some(Class::Digit)
        } else {
            None
        };
        if let Some(c) = cur {
            alnum += 1;
            if let Some(p) = prev
                && p != c
                && !(p == Class::Upper && c == Class::Lower)
            {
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
        assert!(res.text.contains("1234567890-abcdefg.apps.googleusercontent.com"));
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
}

//! The secret scrubber as it was before the vector scan (commit a1acc71), one byte at a time and
//! without its AVX2 shortcuts. The differential tests in `src/security/secret_scrub.rs` compare
//! against it, so leave it alone unless a rule is meant to change.
//!
//! Two were: markers have a keyed hash now, and assignments in the middle of a line count. For the
//! second this asks the scanner's own rule about every `=`, so what it checks is that no `=` gets
//! lost and that finding and replacing agree. The rule itself has tests of its own.

#![allow(clippy::pedantic)]

use std::borrow::Cow;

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

/// A caller-registered raw secret value whose exact, URL-encoded, JSON-escaped, Base64, and
/// masked (`prefix...tail`) forms must never enter memory.
#[derive(Clone)]
pub struct KnownSecret {
    needles: Vec<Needle>,
    first_bytes: u64,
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
    pub fn new(raw: impl Into<Vec<u8>>) -> Self {
        let mut secret = Self {
            needles: Vec::new(),
            first_bytes: 0,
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

    fn may_match(&self, len: usize, seen: u64) -> bool {
        len >= self.min_len
            && seen & self.first_bytes != 0
            && (self.common_bytes & !seen == 0 || self.base64_bytes & !seen == 0)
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
    let h = blake3::keyed_hash(&super::TEST_KEY, raw);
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

#[inline]
fn compute_seen_mask(bytes: &[u8]) -> u64 {
    let mut seen = 0u64;
    for &b in bytes {
        seen |= byte_bit(b);
    }
    seen
}

/// Scrubs free text against both caller-supplied [`KnownSecret`] values (including URL, JSON,
/// Base64, and masked forms) and all built-in secret detectors.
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

fn scrub_text_inner<'a>(
    input: &'a str,
    known: &[KnownSecret],
) -> (Cow<'a, str>, Vec<ScrubFinding>) {
    let check_known = !known.is_empty();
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
        // Not just up to a PEM block: a rewrite can make one appear that nobody will replace.
        scan_text(&text, false, false).first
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
            next = scan_text(rest, false, false).first;
        }
        out.push_str(rest);
        replace_cow_owned(&mut text, out);
    }
    (text, findings)
}

/// Returns whether scrubbing would produce any findings, without allocating or hashing.
pub fn contains_secret_with_known(input: &str, known: &[KnownSecret]) -> bool {
    let bytes = input.as_bytes();
    // Check built-in rules first without computing `seen` or touching `known` so provider/PEM/URL
    // rejects exit immediately with zero extra passes over registered secrets.
    let scan = scan_text(input, true, false);
    if scan.first.is_some()
        || scan.pem_confirmed
        || (scan.pem && next_pem_block(input).is_some())
        || (scan.equals && input.split('\n').any(|line| {
            env_assignment(line).is_some()
                || line.match_indices('=').any(|(at, _)| super::inline_assignment(line, at).is_some())
        }))
    {
        return true;
    }
    if known.is_empty() {
        return false;
    }
    let seen = compute_seen_mask(bytes);
    known.iter().any(|secret| {
        secret.may_match(input.len(), seen) && secret.needles.iter().any(|n| n.matches(input, seen))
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
        } else {
            for (at, _) in line.match_indices('=') {
                if start + at >= copied
                    && let Some(value) = super::inline_assignment(line, at)
                {
                    let raw = line[value.clone()].as_bytes();
                    let (marker, finding) = redaction_marker(SecretSignal::EnvKeyName, raw);
                    out.push_str(&input[copied..start + value.start]);
                    out.push_str(&marker);
                    findings.push(finding);
                    copied = start + value.end;
                }
            }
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

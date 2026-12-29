//! Hardware-dispatched AVX2 prefilter for pre-WAL secret scanning (`src/security/secret_scrub.rs`).
//!
//! Provides a 100% sound, zero-false-negative fast path that rejects benign memory payloads in
//! tens of picoseconds per byte before the full tokenizing/regex-free scrubber ever runs:
//! - [`scan_quick_clean_builtin`]: 64-byte/iter (`2x32B`) AVX2 `vpshufb` nibble classifier +
//!   constant-time `u64` 24-byte non-delimiter run detector + `'A'` (`AKIA`/`ASIA`/`AIza`) guard.
//! - [`avx2_contains_any_byte`]: AVX2 `vpcmpeqb` + `vpmovmskb` multi-byte membership prefilter
//!   for caller-registered `KnownSecret` first-byte screening.
//!
//! ## Mathematical Soundness Proof (0.000% False Negatives)
//!
//! `scan_quick_clean_builtin(bytes)` returns `true` **only** when ALL THREE invariants hold:
//! 1. **Zero structural trigger bytes**: no `b'_'`, `b'-'`, `b':'`, or `b'='` anywhere in `bytes`.
//!    - Eliminates `PemPrivateKey` (`-----BEGIN` requires `'-'`).
//!    - Eliminates `EnvKeyName` (`KEY=VAL` requires `'='`).
//!    - Eliminates `UrlCredentials` (`://` requires `':'`).
//!    - Eliminates all 22 punctuated `ProviderPrefix` rules (`sk-`, `sk_live_`, `ghp_`, `xoxb-`,
//!      `hf_`, `npm_`, `pypi-`, `whsec_`, `kbn_lease_`, etc., every one containing `'_'` or `'-'`).
//! 2. **Zero unpunctuated provider prefixes**: no 4-byte sequence `b"AKIA"`, `b"ASIA"`, or `b"AIza"`.
//!    - Eliminates the remaining 3 `ProviderPrefix` rules (`AKIA`, `ASIA`, `AIza`).
//! 3. **No un-delimited run of length `>= 24`**: every contiguous slice free of the 17 ASCII
//!    delimiters `{\t, \n, \x0C, \r, ' ', ", ', (, ), ',', ';', <, >, [, ], {, }}` (a strict
//!    subset of `secret_scrub::BYTE_CLASS == DELIM`) has length `<= 23`.
//!    - Eliminates `HighEntropy` (`looks_random` requires `token.len() >= RANDOM_MIN_LEN == 24`,
//!      and `trim_end_matches(['.', '!', '?'])` can only shrink tokens further).
//!
//! Therefore, `scan_quick_clean_builtin(s.as_bytes()) == true` mathematically implies
//! `scrub_text(s).had_secrets() == false` on **every** UTF-8 string `s`, while still accepting
//! ordinary English prose containing capital letters, digits, punctuation, UTF-8, and words up
//! to 23 bytes long (`"authentication"`, `"configuration"`, `"implementation"`, etc.).

/// Minimum token length required by `secret_scrub::looks_random` (`RANDOM_MIN_LEN`).
pub const MIN_UNPUNCTUATED_ENTROPY_LEN: usize = 24;

/// Shortest unpunctuated built-in provider prefix rule (`AKIA`/`ASIA`/`AIza` + 8-byte tail).
pub const MIN_UNPUNCTUATED_RULE_LEN: usize = 12;

// Bit assignments in the 2-nibble classification byte (`LO_LUT[b & 0x0F] & HI_LUT[b >> 4]`):
// - Bits 0..=2 (`TRIG_MASK`): structural triggers `_`, `-`, `=`, `:`.
// - Bits 3..=7 (`DELIM_MASK`): 17 proven `secret_scrub::DELIM` ASCII bytes.
// - Non-ASCII bytes (`b >= 128`): `HI_LUT[8..=15] == 0`, so `cls == 0` (non-trigger, non-delim).
const TRIG_UNDER: u8 = 0x01; // '_' (0x5F)
const TRIG_DASH_EQ: u8 = 0x02; // '-' (0x2D), '=' (0x3D)
const TRIG_COLON: u8 = 0x04; // ':' (0x3A)
const TRIG_MASK: u8 = TRIG_UNDER | TRIG_DASH_EQ | TRIG_COLON;

const DELIM_WS_CTRL: u8 = 0x08; // \t (0x09), \n (0x0A), \x0C (0x0C), \r (0x0D)
const DELIM_PUNCT2: u8 = 0x10; // ' ' (0x20), '"' (0x22), '\'' (0x27), '(' (0x28), ')' (0x29), ',' (0x2C)
const DELIM_PUNCT3: u8 = 0x20; // ';' (0x3B), '<' (0x3C), '>' (0x3E)
const DELIM_BRACK5: u8 = 0x40; // '[' (0x5B), ']' (0x5D)
const DELIM_BRACE7: u8 = 0x80; // '{' (0x7B), '}' (0x7D)
const DELIM_MASK: u8 = DELIM_WS_CTRL | DELIM_PUNCT2 | DELIM_PUNCT3 | DELIM_BRACK5 | DELIM_BRACE7;

const HI_LUT: [u8; 16] = [
    DELIM_WS_CTRL,                            // 0x0_
    0,                                        // 0x1_
    TRIG_DASH_EQ | DELIM_PUNCT2,              // 0x2_
    TRIG_DASH_EQ | TRIG_COLON | DELIM_PUNCT3, // 0x3_
    0,                                        // 0x4_
    TRIG_UNDER | DELIM_BRACK5,                // 0x5_
    0,                                        // 0x6_
    DELIM_BRACE7,                             // 0x7_
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0, // 0x80..=0xFF: non-ASCII UTF-8 bytes
];

const LO_LUT: [u8; 16] = [
    DELIM_PUNCT2,                                          // _0: ' '
    0,                                                     // _1
    DELIM_PUNCT2,                                          // _2: '"'
    0,                                                     // _3
    0,                                                     // _4
    0,                                                     // _5
    0,                                                     // _6
    DELIM_PUNCT2,                                          // _7: '\''
    DELIM_PUNCT2,                                          // _8: '('
    DELIM_WS_CTRL | DELIM_PUNCT2,                          // _9: '\t', ')'
    TRIG_COLON | DELIM_WS_CTRL,                            // _A: ':', '\n'
    DELIM_PUNCT3 | DELIM_BRACK5 | DELIM_BRACE7,            // _B: ';', '[', '{'
    DELIM_WS_CTRL | DELIM_PUNCT2 | DELIM_PUNCT3,           // _C: '\x0C', ',', '<'
    TRIG_DASH_EQ | DELIM_WS_CTRL | DELIM_BRACK5 | DELIM_BRACE7, // _D: '-', '=', '\r', ']', '}'
    DELIM_PUNCT3,                                          // _E: '>'
    TRIG_UNDER,                                            // _F: '_'
];

const SCALAR_CLASS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = LO_LUT[i & 0x0F] & HI_LUT[i >> 4];
        i += 1;
    }
    table
};

#[inline]
fn is_unpunctuated_provider_prefix(tail: &[u8]) -> bool {
    matches!(tail.get(..4), Some(b"AKIA" | b"ASIA" | b"AIza"))
}

#[inline]
fn scan_quick_clean_tail(bytes: &[u8], start: usize, mut run: usize) -> bool {
    let mut i = start;
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        let cls = SCALAR_CLASS[usize::from(b)];
        if cls & TRIG_MASK != 0 {
            return false;
        }
        if b == b'A' && is_unpunctuated_provider_prefix(&bytes[i..]) {
            return false;
        }
        if cls & DELIM_MASK != 0 {
            run = 0;
        } else {
            run += 1;
            if run >= MIN_UNPUNCTUATED_ENTROPY_LEN {
                return false;
            }
        }
        i += 1;
    }
    true
}

/// Portable scalar reference for [`scan_quick_clean_builtin`].
///
/// Bit-identical to the AVX2 implementation on all inputs.
#[inline]
#[must_use]
pub fn scan_quick_clean_builtin_scalar(bytes: &[u8]) -> bool {
    scan_quick_clean_tail(bytes, 0, 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_quick_clean_builtin_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
        _mm256_testz_si256,
    };

    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let mut carry = 0u32;

    // SAFETY: HI_LUT and LO_LUT are 16-byte arrays, valid for unaligned 128-bit loads.
    let lo_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(LO_LUT.as_ptr() as *const __m128i)) };
    let hi_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(HI_LUT.as_ptr() as *const __m128i)) };
    let v_0x0f = _mm256_set1_epi8(0x0F);
    let v_trig = _mm256_set1_epi8(TRIG_MASK as i8);
    let v_zero = _mm256_setzero_si256();
    let v_cap_a = _mm256_set1_epi8(b'A' as i8);

    // 2x unrolled 64-byte/iteration main loop:
    // - 1 combined `vptest` for structural triggers (`_`, `-`, `:`, `=`)
    // - 1 combined `vptest` for `'A'` (`AKIA`/`ASIA`/`AIza`)
    // - 1 branchless `u64` bit-twiddle for 24-byte non-delimiter runs across all 64 bytes
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees both 32-byte loads are in bounds.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) };

        let lo0 = _mm256_and_si256(v0, v_0x0f);
        let hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), v_0x0f);
        let cls0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_lut, lo0),
            _mm256_shuffle_epi8(hi_lut, hi0),
        );

        let lo1 = _mm256_and_si256(v1, v_0x0f);
        let hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), v_0x0f);
        let cls1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_lut, lo1),
            _mm256_shuffle_epi8(hi_lut, hi1),
        );

        let cls_or = _mm256_or_si256(cls0, cls1);
        if _mm256_testz_si256(cls_or, v_trig) == 0 {
            return false;
        }

        // Since `(cls0 | cls1) & TRIG_MASK == 0`, bits 0..=2 are proven zero in both vectors,
        // so `cls == 0` is exact for non-delimiters without masking by `DELIM_MASK`.
        let nd0 = _mm256_cmpeq_epi8(cls0, v_zero);
        let nd1 = _mm256_cmpeq_epi8(cls1, v_zero);
        let n0 = _mm256_movemask_epi8(nd0) as u32;
        let n1 = _mm256_movemask_epi8(nd1) as u32;
        let n64 = u64::from(n0) | (u64::from(n1) << 32);

        if carry + n64.trailing_ones() >= MIN_UNPUNCTUATED_ENTROPY_LEN as u32 {
            return false;
        }
        let r2 = n64 & (n64 >> 1);
        let r4 = r2 & (r2 >> 2);
        let r8 = r4 & (r4 >> 4);
        let r16 = r8 & (r8 >> 8);
        let r24 = r16 & (r8 >> 16);
        if r24 != 0 {
            return false;
        }
        carry = n64.leading_ones();

        let a0 = _mm256_cmpeq_epi8(v0, v_cap_a);
        let a1 = _mm256_cmpeq_epi8(v1, v_cap_a);
        let a_or = _mm256_or_si256(a0, a1);
        if _mm256_testz_si256(a_or, a_or) == 0 {
            let mut bits = u64::from(_mm256_movemask_epi8(a0) as u32)
                | (u64::from(_mm256_movemask_epi8(a1) as u32) << 32);
            while bits != 0 {
                let pos = bits.trailing_zeros() as usize;
                if is_unpunctuated_provider_prefix(&bytes[i + pos..]) {
                    return false;
                }
                bits &= bits - 1;
            }
        }

        i += 64;
    }

    // Optional single 32-byte chunk.
    if i + 32 <= len {
        // SAFETY: `i + 32 <= len` guarantees the 32-byte load is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let lo = _mm256_and_si256(v, v_0x0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_0x0f);
        let cls = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_lut, lo),
            _mm256_shuffle_epi8(hi_lut, hi),
        );
        if _mm256_testz_si256(cls, v_trig) == 0 {
            return false;
        }
        let nd = _mm256_cmpeq_epi8(cls, v_zero);
        let n = _mm256_movemask_epi8(nd) as u32;
        if carry + n.trailing_ones() >= MIN_UNPUNCTUATED_ENTROPY_LEN as u32 {
            return false;
        }
        let r2 = n & (n >> 1);
        let r4 = r2 & (r2 >> 2);
        let r8 = r4 & (r4 >> 4);
        let r16 = r8 & (r8 >> 8);
        let r24 = r16 & (r8 >> 16);
        if r24 != 0 {
            return false;
        }
        carry = n.leading_ones();

        let eq_a = _mm256_cmpeq_epi8(v, v_cap_a);
        let mut bits = _mm256_movemask_epi8(eq_a) as u32;
        while bits != 0 {
            let pos = bits.trailing_zeros() as usize;
            if is_unpunctuated_provider_prefix(&bytes[i + pos..]) {
                return false;
            }
            bits &= bits - 1;
        }

        i += 32;
    }

    scan_quick_clean_tail(bytes, i, carry as usize)
}

/// Hardware-dispatched prefilter returning `true` **only** when NO built-in secret rule in
/// `crate::security::secret_scrub` can possibly match `bytes` (0.000% false negatives).
///
/// Dispatches to 64-byte/iter AVX2 `vpshufb` on x86-64 CPUs with AVX2, and falls back to the
/// bit-identical scalar reference on other architectures or payloads shorter than 32 bytes.
#[inline]
#[must_use]
pub fn scan_quick_clean_builtin(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime.
            return unsafe { scan_quick_clean_builtin_avx2(bytes) };
        }
    }
    scan_quick_clean_builtin_scalar(bytes)
}

/// Portable scalar reference for [`avx2_contains_any_byte`].
#[inline]
#[must_use]
pub fn contains_any_byte_scalar(bytes: &[u8], needle_first_bytes: &[u8]) -> bool {
    if bytes.is_empty() || needle_first_bytes.is_empty() {
        return false;
    }
    if needle_first_bytes.len() <= 4 {
        return bytes.iter().any(|b| needle_first_bytes.contains(b));
    }
    let mut table = [0u64; 4];
    for &b in needle_first_bytes {
        table[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    bytes
        .iter()
        .any(|&b| (table[usize::from(b >> 6)] >> (b & 63)) & 1 != 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn contains_any_byte_avx2_1(bytes: &[u8], n0: u8) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_testz_si256,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let c0 = _mm256_set1_epi8(n0 as i8);
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) };
        let m = _mm256_or_si256(_mm256_cmpeq_epi8(v0, c0), _mm256_cmpeq_epi8(v1, c0));
        if _mm256_testz_si256(m, m) == 0 {
            return true;
        }
        i += 64;
    }
    if i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let m = _mm256_cmpeq_epi8(v, c0);
        if _mm256_testz_si256(m, m) == 0 {
            return true;
        }
        i += 32;
    }
    bytes[i..].contains(&n0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn contains_any_byte_avx2_2(bytes: &[u8], n0: u8, n1: u8) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_testz_si256,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let c0 = _mm256_set1_epi8(n0 as i8);
    let c1 = _mm256_set1_epi8(n1 as i8);
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) };
        let m0 = _mm256_or_si256(_mm256_cmpeq_epi8(v0, c0), _mm256_cmpeq_epi8(v0, c1));
        let m1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, c0), _mm256_cmpeq_epi8(v1, c1));
        let m = _mm256_or_si256(m0, m1);
        if _mm256_testz_si256(m, m) == 0 {
            return true;
        }
        i += 64;
    }
    if i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let m = _mm256_or_si256(_mm256_cmpeq_epi8(v, c0), _mm256_cmpeq_epi8(v, c1));
        if _mm256_testz_si256(m, m) == 0 {
            return true;
        }
        i += 32;
    }
    bytes[i..].iter().any(|&b| b == n0 || b == n1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn contains_any_byte_avx2_small(bytes: &[u8], needles: &[u8]) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_testz_si256,
    };
    debug_assert!((3..=8).contains(&needles.len()));
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let mut vecs = [_mm256_setzero_si256(); 8];
    let k = needles.len();
    for (dst, &b) in vecs.iter_mut().zip(needles.iter()) {
        *dst = _mm256_set1_epi8(b as i8);
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mut m = _mm256_or_si256(_mm256_cmpeq_epi8(v, vecs[0]), _mm256_cmpeq_epi8(v, vecs[1]));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, vecs[2]));
        let mut j = 3;
        while j < k {
            m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, vecs[j]));
            j += 1;
        }
        if _mm256_testz_si256(m, m) == 0 {
            return true;
        }
        i += 32;
    }
    bytes[i..].iter().any(|b| needles.contains(b))
}

/// Fast AVX2 `memchr`-style multi-byte membership prefilter for `KnownSecret` scanning.
///
/// Returns `true` if `bytes` contains ANY byte present in `needle_first_bytes`.
#[inline]
#[must_use]
pub fn avx2_contains_any_byte(bytes: &[u8], needle_first_bytes: &[u8]) -> bool {
    if bytes.is_empty() || needle_first_bytes.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let mut unique = [0u8; 8];
            let mut k = 0usize;
            for &b in needle_first_bytes {
                if !unique[..k].contains(&b) {
                    if k == unique.len() {
                        return contains_any_byte_scalar(bytes, needle_first_bytes);
                    }
                    unique[k] = b;
                    k += 1;
                }
            }
            // SAFETY: AVX2 support verified at runtime; `k` is in `1..=8`.
            return unsafe {
                match k {
                    1 => contains_any_byte_avx2_1(bytes, unique[0]),
                    2 => contains_any_byte_avx2_2(bytes, unique[0], unique[1]),
                    _ => contains_any_byte_avx2_small(bytes, &unique[..k]),
                }
            };
        }
    }
    contains_any_byte_scalar(bytes, needle_first_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::security::secret_scrub::{contains_secret_with_known, scrub_text};

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, bound: usize) -> usize {
            (self.next() as usize) % bound
        }
    }

    #[test]
    fn nibble_lut_classifies_every_byte_exactly() {
        let expected_trigs = b"_-:=";
        let expected_delims = b"\t\n\x0C\r \"'(),;<>[ ]{}";
        for b in 0u8..=255 {
            let cls = SCALAR_CLASS[usize::from(b)];
            let is_trig = cls & TRIG_MASK != 0;
            let is_delim = cls & DELIM_MASK != 0;
            assert_eq!(is_trig, expected_trigs.contains(&b), "trig mismatch for {b:#04x}");
            let want_delim = expected_delims.contains(&b) && b != b' ' || b == b' ';
            // Exact 17-delimiter set check.
            let want_delim = matches!(
                b,
                b'\t'
                    | b'\n'
                    | b'\x0C'
                    | b'\r'
                    | b' '
                    | b'"'
                    | b'\''
                    | b'('
                    | b')'
                    | b','
                    | b';'
                    | b'<'
                    | b'>'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
            ) && want_delim;
            assert_eq!(is_delim, want_delim, "delim mismatch for {b:#04x}");
            assert!(!(is_trig && is_delim), "overlap for {b:#04x}");
        }
    }

    #[test]
    fn differential_avx2_vs_scalar_and_zero_false_negatives_100k() {
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64);

        // 1. Exhaustive adversarial templates across every built-in rule and all alignments 0..=72.
        let secrets = [
            concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz"),
            concat!("sk_", "test_", "12345678"),
            concat!("rk_", "live_", "12345678"),
            concat!("rk_", "test_", "12345678"),
            concat!("pk_", "live_", "12345678"),
            concat!("sk-", "0123456789ab-_cd"),
            concat!("gh", "p_", "12345678"),
            concat!("gh", "o_", "12345678"),
            concat!("gh", "s_", "12345678"),
            concat!("gh", "u_", "12345678"),
            concat!("github_", "pat_", "12345678"),
            concat!("xox", "b-", "12345678"),
            concat!("xox", "p-", "12345678"),
            concat!("xox", "a-", "12345678"),
            "re_12345678",
            "hf_12345678",
            "AKIA12345678",
            "ASIA12345678",
            "AIza12345678",
            "AKIA1234\x005678",
            "glpat-12345678",
            "npm_12345678",
            "pypi-12345678",
            "sbp_12345678",
            "whsec_12345678",
            "hyp_lease_12345678",
            "kbn_lease_12345678",
            "://a@b",
            "postgres://admin:pass@host/db",
            "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
            "x-----BEGIN EC PRIVATE KEY-----\nbody",
            "TOKEN=supersecretvalue",
            "export API_KEY='quiet value'",
            "a1B2c3D4e5F6g7H8i9J0kLmN",
            "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6",
        ];

        for secret in secrets {
            assert!(scrub_text(secret).had_secrets(), "fixture must be secret: {secret}");
            for pad_len in 0..=72 {
                let prefix = "hello world ".repeat((pad_len / 12) + 1);
                let pad = &prefix[..pad_len];
                // Place secret right after a space or directly at every byte offset across 32/64B boundaries.
                for sep in [" ", "", "\n", "(", "π "] {
                    let s = format!("{pad}{sep}{secret} tail text");
                    let b = s.as_bytes();
                    let fast = scan_quick_clean_builtin(b);
                    let scalar = scan_quick_clean_builtin_scalar(b);
                    assert_eq!(fast, scalar, "SIMD/scalar mismatch on len={}", b.len());
                    if scrub_text(&s).had_secrets() {
                        assert!(!fast, "FALSE NEGATIVE on {s:?}");
                    }
                }
            }
        }

        // 2. Boundary lengths 0..=256 of clean English prose & unaligned slices.
        let prose = "Alice lives in Oslo and uses Rust for deterministic architecture and configuration in 2026. 東京 π! ";
        let long_prose = prose.repeat(5);
        for start in 0..33 {
            for len in 0..=256 {
                if let Some(sub) = long_prose.get(start..start + len) {
                    let fast = scan_quick_clean_builtin(sub.as_bytes());
                    let scalar = scan_quick_clean_builtin_scalar(sub.as_bytes());
                    assert_eq!(fast, scalar);
                    assert!(fast, "Expected clean English prose to hit fast path: {sub:?}");
                    assert!(!scrub_text(sub).had_secrets());
                }
            }
        }

        // 3. 100,000 randomized + adversarial UTF-8 & ASCII differential fuzz cases!
        const ALPHABET_MIXED: &[u8] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-:=./!?()[]{}'\"\t\n\x00";
        const ALPHABET_PROSE: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .!?,()";
        let utf8_pieces = ["hello", "world", "AK", "IA", "za", "AI", "AS", "π", "東京", "café", "123", "A", " ", "\n"];

        let mut fast_clean_hits = 0usize;
        for case in 0..100_000usize {
            let mut s = String::new();
            match case % 4 {
                0 => {
                    // Random ASCII from full mixed alphabet (lengths 0..=160).
                    let len = rng.range(161);
                    for _ in 0..len {
                        let c = ALPHABET_MIXED[rng.range(ALPHABET_MIXED.len())] as char;
                        s.push(c);
                    }
                }
                1 => {
                    // Random prose-like strings (high fast-path hit rate, testing boundary runs around 23/24).
                    let len = rng.range(192);
                    for _ in 0..len {
                        let c = ALPHABET_PROSE[rng.range(ALPHABET_PROSE.len())] as char;
                        s.push(c);
                    }
                }
                2 => {
                    // Random UTF-8 + provider prefix fragments.
                    let pieces = rng.range(24);
                    for _ in 0..pieces {
                        s.push_str(utf8_pieces[rng.range(utf8_pieces.len())]);
                    }
                }
                _ => {
                    // Random high-entropy / boundary-straddling 20..=30 char tokens embedded in prose.
                    let pad = rng.range(70);
                    for _ in 0..pad {
                        s.push(if rng.range(5) == 0 { ' ' } else { 'a' });
                    }
                    let tok_len = 10 + rng.range(22);
                    const TOK_CHARS: &[u8] =
                        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
                    for _ in 0..tok_len {
                        s.push(TOK_CHARS[rng.range(TOK_CHARS.len())] as char);
                    }
                    s.push_str(" end");
                }
            }

            let b = s.as_bytes();
            let fast = scan_quick_clean_builtin(b);
            let scalar = scan_quick_clean_builtin_scalar(b);
            assert_eq!(fast, scalar, "AVX2 vs scalar mismatch at case {case}: {s:?}");
            if fast {
                fast_clean_hits += 1;
                assert!(
                    !contains_secret_with_known(&s, &[]),
                    "FALSE NEGATIVE in contains_secret at case {case}: {s:?}"
                );
                assert!(
                    !scrub_text(&s).had_secrets(),
                    "FALSE NEGATIVE in scrub_text at case {case}: {s:?}"
                );
            }
        }
        assert!(fast_clean_hits > 10_000, "sanity check: fast path actually hit ({fast_clean_hits})");
    }

    #[test]
    fn differential_contains_any_byte_avx2_vs_scalar() {
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0u64);
        let mut buf = vec![0u8; 257];
        for case in 0..5_000 {
            let len = rng.range(257);
            for b in &mut buf[..len] {
                *b = (rng.next() & 0x7F) as u8;
            }
            let needle_len = rng.range(12);
            let mut needles = Vec::with_capacity(needle_len);
            for _ in 0..needle_len {
                needles.push((rng.next() & 0xFF) as u8);
            }
            let fast = avx2_contains_any_byte(&buf[..len], &needles);
            let scalar = contains_any_byte_scalar(&buf[..len], &needles);
            assert_eq!(fast, scalar, "contains_any_byte mismatch at case {case}");
        }
    }

    #[test]
    fn microbenchmark_secret_scan_ps_per_byte() {
        use std::hint::black_box;
        use std::time::Instant;

        let base_english = "Alice lives in Oslo and builds deterministic distributed memory architectures in Rust with strict verification in 2026. ";
        let make_prose = |target: usize| -> String {
            let mut out = String::with_capacity(target + base_english.len());
            while out.len() < target {
                out.push_str(base_english);
            }
            out.truncate(target);
            out
        };

        let p128 = make_prose(128);
        let p512 = make_prose(512);
        let p4096 = make_prose(4096);
        let secret_msg = concat!(
            "Diagnostic 42\n",
            "sk_",
            "live_",
            "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz0123456789\n",
        );

        let iters = 200_000u64;
        for (label, text) in [
            ("benign_128B", p128.as_str()),
            ("benign_512B", p512.as_str()),
            ("benign_4096B", p4096.as_str()),
        ] {
            let bytes = text.as_bytes();
            assert!(scan_quick_clean_builtin(bytes));

            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters {
                acc += usize::from(scan_quick_clean_builtin(black_box(bytes)));
            }
            let dt = t0.elapsed();
            black_box(acc);
            let ns_op = dt.as_nanos() as f64 / iters as f64;
            let ps_byte = (ns_op * 1000.0) / bytes.len() as f64;
            let gb_s = (bytes.len() as f64 * iters as f64) / dt.as_secs_f64() / 1e9;

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..iters {
                acc2 += usize::from(contains_secret_with_known(black_box(text), &[]));
            }
            let dt2 = t1.elapsed();
            black_box(acc2);
            let full_ns_op = dt2.as_nanos() as f64 / iters as f64;
            let full_ps_byte = (full_ns_op * 1000.0) / bytes.len() as f64;

            eprintln!(
                "[secret_scan] {label:13} | prefilter: {ns_op:6.2} ns/op ({ps_byte:6.1} ps/byte, {gb_s:5.2} GB/s) | contains_secret: {full_ns_op:6.2} ns/op ({full_ps_byte:6.1} ps/byte)"
            );
        }

        let t_sec = Instant::now();
        let mut hits = 0usize;
        for _ in 0..iters {
            hits += usize::from(contains_secret_with_known(black_box(secret_msg), &[]));
        }
        let dt_sec = t_sec.elapsed();
        assert_eq!(hits, iters as usize);
        let sec_ns_op = dt_sec.as_nanos() as f64 / iters as f64;
        eprintln!(
            "[secret_scan] rejected_64B  | contains_secret: {sec_ns_op:6.2} ns/op"
        );
    }

    #[test]
    fn prefilter_rejects_audit_bypass_vectors() {
        let vectors = [
            "-----BEGIN X-----BEGIN PRIVATE KEY-----\nQUJDREVGR0hJSktMTU5PUA==\n-----END PRIVATE KEY-----"
                .to_string(),
            format!("STRIPE={}", concat!("sk_", "live_", "aaaaaaaaaaaaaaaaaaaaaaaa")),
            format!(
                "https://api.example.com/v1?key={}",
                concat!("sk_", "live_", "aaaaaaaaaaaaaaaaaaaaaaaa")
            ),
            format!("https://api.example.com/v1?{}", concat!("AK", "IA", "IOSFODNN7EXAMPLE")),
            "export\tDB_PASSWORD=supersecretvalue".to_string(),
        ];
        for v in &vectors {
            assert!(
                !scan_quick_clean_builtin(v.as_bytes()),
                "AVX2 prefilter must not mark exploit vector clean: {v:?}"
            );
            assert!(
                !scan_quick_clean_builtin_scalar(v.as_bytes()),
                "scalar prefilter must not mark exploit vector clean: {v:?}"
            );
            assert!(contains_secret_with_known(v, &[]));
        }
    }
}

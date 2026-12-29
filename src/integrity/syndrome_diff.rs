//! Layer F — `GF(2^64)` Power-Sum Syndrome Diffing (Berlekamp-Massey + Cantor-Zassenhaus).
//!
//! Maintains `2 * MAX_DIFF` power-sum syndromes `S_k(A) = Σ_{x ∈ A} x^k` over
//! `GF(2^64)` (irreducible polynomial `x^64 + x^4 + x^3 + x + 1`).
//! Because addition in `GF(2^64)` is `XOR`, `S(A) ⊕ S(B) = S(A Δ B)`!
//! Decoding `A Δ B` takes `O(diff^2)` time completely independent of snapshot size `N`.

/// Low 64 bits of irreducible polynomial `x^64 + x^4 + x^3 + x + 1`.
const GF64_POLY: u64 = 0x1B;

/// Multiplication in `GF(2^64)` modulo `x^64 + x^4 + x^3 + x + 1`.
#[inline]
pub fn gf64_mul(mut a: u64, mut b: u64) -> u64 {
    let mut acc = 0u64;
    while b != 0 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let hi = (a >> 63) != 0;
        a <<= 1;
        if hi {
            a ^= GF64_POLY;
        }
        b >>= 1;
    }
    acc
}

// Four interleaved power streams avoid a single 128-multiply dependency chain.
// The high half is folded twice because the reduction polynomial has degree four.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq")]
unsafe fn toggle_pclmul(words: &mut [u64], x: u64) {
    use std::arch::x86_64::*;
    let poly = _mm_cvtsi64_si128(GF64_POLY as i64);
    let mul = |a, b| {
        let product = _mm_clmulepi64_si128::<0>(a, b);
        let fold = _mm_clmulepi64_si128::<1>(product, poly);
        let carry = _mm_clmulepi64_si128::<1>(fold, poly);
        _mm_xor_si128(product, _mm_xor_si128(fold, carry))
    };
    let first = _mm_cvtsi64_si128(x as i64);
    let second = mul(first, first);
    let stride = mul(second, second);
    let mut powers = [first, second, mul(first, second), stride];
    for chunk in words.chunks_mut(4) {
        for (word, power) in chunk.iter_mut().zip(&mut powers) {
            *word ^= _mm_cvtsi128_si64(*power) as u64;
            *power = mul(*power, stride);
        }
    }
}

// One carryless multiply reduced modulo `x^64 + x^4 + x^3 + x + 1`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn gf64_mul_pmull(a: u64, b: u64) -> u64 {
    use std::arch::aarch64::vmull_p64;
    let product = vmull_p64(a, b);
    let fold = vmull_p64((product >> 64) as u64, GF64_POLY);
    let carry = vmull_p64((fold >> 64) as u64, GF64_POLY);
    (product as u64) ^ (fold as u64) ^ (carry as u64)
}

// Four interleaved power streams avoid a single 128-multiply dependency chain.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn toggle_pmull(words: &mut [u64], x: u64) {
    let first = x;
    // SAFETY: the caller has verified the `aes` feature is present.
    let second = unsafe { gf64_mul_pmull(first, first) };
    // SAFETY: the caller has verified the `aes` feature is present.
    let stride = unsafe { gf64_mul_pmull(second, second) };
    // SAFETY: the caller has verified the `aes` feature is present.
    let mut powers = [first, second, unsafe { gf64_mul_pmull(first, second) }, stride];
    for chunk in words.chunks_mut(4) {
        for (word, power) in chunk.iter_mut().zip(&mut powers) {
            *word ^= *power;
            // SAFETY: the enclosing function requires the `aes` feature.
            *power = unsafe { gf64_mul_pmull(*power, stride) };
        }
    }
}

/// Squaring in `GF(2^64)`.
#[inline]
pub fn gf64_sq(a: u64) -> u64 {
    gf64_mul(a, a)
}

/// Exponentiation `base^exp` in `GF(2^64)`.
pub fn gf64_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp != 0 {
        if (exp & 1) != 0 {
            acc = gf64_mul(acc, base);
        }
        base = gf64_sq(base);
        exp >>= 1;
    }
    acc
}

/// Multiplicative inverse in `GF(2^64)` (`a^(2^64 - 2)`).
#[inline]
pub fn gf64_inv(a: u64) -> u64 {
    debug_assert_ne!(a, 0);
    gf64_pow(a, u64::MAX - 1)
}

// ---------------------------------------------------------------------------
// Polynomial arithmetic over GF(2^64)[z] (coefficients stored low-degree first)
// ---------------------------------------------------------------------------

fn poly_trim(p: &mut Vec<u64>) {
    while p.len() > 1 && *p.last().unwrap() == 0 {
        p.pop();
    }
    if p.is_empty() {
        p.push(0);
    }
}

fn poly_deg(p: &[u64]) -> usize {
    let mut d = p.len().saturating_sub(1);
    while d > 0 && p[d] == 0 {
        d -= 1;
    }
    d
}

fn poly_is_zero(p: &[u64]) -> bool {
    p.iter().all(|&c| c == 0)
}

fn poly_monic(p: &mut Vec<u64>) {
    poly_trim(p);
    let d = poly_deg(p);
    let lc = p[d];
    if lc != 0 && lc != 1 {
        let inv = gf64_inv(lc);
        for c in p.iter_mut() {
            *c = gf64_mul(*c, inv);
        }
    }
}

fn poly_add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = vec![0u64; n];
    for (i, &c) in a.iter().enumerate() {
        out[i] ^= c;
    }
    for (i, &c) in b.iter().enumerate() {
        out[i] ^= c;
    }
    poly_trim(&mut out);
    out
}

fn poly_mul_mod(a: &[u64], b: &[u64], modulus: &[u64]) -> Vec<u64> {
    let mut prod = vec![0u64; a.len() + b.len()];
    for (i, &ca) in a.iter().enumerate() {
        if ca == 0 {
            continue;
        }
        for (j, &cb) in b.iter().enumerate() {
            if cb != 0 {
                prod[i + j] ^= gf64_mul(ca, cb);
            }
        }
    }
    poly_rem(&prod, modulus)
}

fn poly_rem(a: &[u64], modulus: &[u64]) -> Vec<u64> {
    let mut r = a.to_vec();
    poly_trim(&mut r);
    let md = poly_deg(modulus);
    let mlc_inv = gf64_inv(modulus[md]);
    while !poly_is_zero(&r) && poly_deg(&r) >= md {
        let rd = poly_deg(&r);
        let factor = gf64_mul(r[rd], mlc_inv);
        let shift = rd - md;
        for i in 0..=md {
            r[i + shift] ^= gf64_mul(modulus[i], factor);
        }
        poly_trim(&mut r);
    }
    r
}

fn poly_div_exact(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut r = a.to_vec();
    poly_trim(&mut r);
    let bd = poly_deg(b);
    let blc_inv = gf64_inv(b[bd]);
    let mut q = vec![0u64; r.len().saturating_sub(bd) + 1];
    while !poly_is_zero(&r) && poly_deg(&r) >= bd {
        let rd = poly_deg(&r);
        let factor = gf64_mul(r[rd], blc_inv);
        let shift = rd - bd;
        q[shift] ^= factor;
        for i in 0..=bd {
            r[i + shift] ^= gf64_mul(b[i], factor);
        }
        poly_trim(&mut r);
    }
    poly_trim(&mut q);
    q
}

fn poly_gcd(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut x = a.to_vec();
    let mut y = b.to_vec();
    poly_trim(&mut x);
    poly_trim(&mut y);
    while !poly_is_zero(&y) {
        let r = poly_rem(&x, &y);
        x = y;
        y = r;
    }
    poly_monic(&mut x);
    x
}

/// Berlekamp-Massey over `GF(2^64)`: recovers the minimal error-locator
/// polynomial `Λ(z) = 1 + λ_1 z + ... + λ_L z^L` from syndromes `s[0..2d]`.
fn berlekamp_massey(s: &[u64]) -> Vec<u64> {
    let mut c = vec![1u64]; // current connection polynomial
    let mut b = vec![1u64]; // previous connection polynomial
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_disc = 1u64;

    for n in 0..s.len() {
        let mut d = s[n];
        for i in 1..=l {
            if i < c.len() && c[i] != 0 && s[n - i] != 0 {
                d ^= gf64_mul(c[i], s[n - i]);
            }
        }
        if d == 0 {
            m += 1;
        } else {
            let t = c.clone();
            let coeff = gf64_mul(d, gf64_inv(b_disc));
            let needed = b.len() + m;
            if c.len() < needed {
                c.resize(needed, 0);
            }
            for (i, &bi) in b.iter().enumerate() {
                if bi != 0 {
                    c[i + m] ^= gf64_mul(coeff, bi);
                }
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = t;
                b_disc = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    poly_trim(&mut c);
    c
}

/// Cantor-Zassenhaus root finder over `GF(2^64)` for a monic square-free
/// polynomial `f(z) = Π (z - r_i)` whose roots all lie in `GF(2^64)`.
fn cantor_zassenhaus_roots(mut f: Vec<u64>, out_roots: &mut Vec<u64>, rng: &mut u64) {
    poly_monic(&mut f);
    let d = poly_deg(&f);
    if d == 0 {
        return;
    }
    if d == 1 {
        // f(z) = z + r_0 => root is r_0 (in char 2, -r_0 == r_0).
        out_roots.push(f[0]);
        return;
    }

    loop {
        *rng ^= *rng >> 12;
        *rng ^= *rng << 25;
        *rng ^= *rng >> 27;
        let c = rng.wrapping_mul(0x2545_F491_4F6C_DD1D).max(1);

        // Compute Tr(c * z) mod f(z) = Σ_{k=0}^{63} (c * z)^{2^k} mod f(z).
        let mut cur = vec![0u64, c]; // c * z
        let mut tr = cur.clone();
        for _ in 1..64 {
            cur = poly_mul_mod(&cur, &cur, &f);
            tr = poly_add(&tr, &cur);
        }

        let g = poly_gcd(&f, &tr);
        let gd = poly_deg(&g);
        if gd > 0 && gd < d {
            let q = poly_div_exact(&f, &g);
            cantor_zassenhaus_roots(g, out_roots, rng);
            cantor_zassenhaus_roots(q, out_roots, rng);
            return;
        }
    }
}

/// Power-sum syndrome sketch over `GF(2^64)` supporting exact `O(diff^2)`
/// symmetric difference `A Δ B` recovery for up to `MAX_DIFF` differing elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyndromeSketch<const MAX_DIFF: usize> {
    /// `syndromes[k]` stores `Σ_{x ∈ S} x^{k + 1}` for `k = 0..(2 * MAX_DIFF)`.
    syndromes: Vec<u64>,
}

impl<const MAX_DIFF: usize> Default for SyndromeSketch<MAX_DIFF> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_DIFF: usize> SyndromeSketch<MAX_DIFF> {
    pub fn new() -> Self {
        Self {
            syndromes: vec![0u64; 2 * MAX_DIFF],
        }
    }

    /// Inserts or removes a non-zero 64-bit element `x` (self-inverse via `XOR`!).
    #[inline]
    pub fn toggle(&mut self, x: u64) {
        if x == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("pclmulqdq") {
            // SAFETY: the CPU feature is checked above. Only low halves feed each product.
            unsafe { toggle_pclmul(&mut self.syndromes, x) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: the CPU feature is checked above, and `aes` covers 64-bit PMULL.
            unsafe { toggle_pmull(&mut self.syndromes, x) };
            return;
        }
        let mut pow = x;
        for s in &mut self.syndromes {
            *s ^= pow;
            pow = gf64_mul(pow, x);
        }
    }

    /// Raw power-sum syndrome words (`2 * MAX_DIFF` elements).
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.syndromes
    }

    /// Reconstructs a sketch from `2 * MAX_DIFF` raw syndrome words.
    pub fn from_words(words: &[u64]) -> Option<Self> {
        if words.len() != 2 * MAX_DIFF {
            return None;
        }
        Some(Self {
            syndromes: words.to_vec(),
        })
    }

    /// Computes the difference sketch `S(A) ⊕ S(B) = S(A Δ B)` in `O(MAX_DIFF)`.
    pub fn diff_sketch(&self, other: &Self) -> Self {
        let syndromes = self
            .syndromes
            .iter()
            .zip(other.syndromes.iter())
            .map(|(&a, &b)| a ^ b)
            .collect();
        Self { syndromes }
    }

    /// Decodes the exact symmetric difference `A Δ B` in `O(diff^2)`.
    /// Returns `Some(sorted_diff_elements)` if `|A Δ B| <= MAX_DIFF`, or `None` if overflowed.
    pub fn decode_diff(&self, other: &Self) -> Option<Vec<u64>> {
        let diff = self.diff_sketch(other);
        if diff.syndromes.iter().all(|&s| s == 0) {
            return Some(Vec::new());
        }

        // Berlekamp-Massey finds Λ(z) = Π_{x ∈ Δ} (1 + x*z) = 1 + λ_1 z + ... + λ_t z^t.
        let lambda = berlekamp_massey(&diff.syndromes);
        let t = poly_deg(&lambda);
        if t == 0 || t > MAX_DIFF {
            return None;
        }

        // Reversed polynomial P(z) = z^t * Λ(1/z) = Π_{x ∈ Δ} (z + x) has the elements `x` directly as roots!
        let mut rev = vec![0u64; t + 1];
        for i in 0..=t {
            rev[t - i] = lambda[i];
        }

        let mut roots = Vec::with_capacity(t);
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        cantor_zassenhaus_roots(rev, &mut roots, &mut rng);
        if roots.len() != t {
            return None;
        }

        // Verify exact syndrome match to rule out > MAX_DIFF false decodes!
        let mut check = Self::new();
        for &r in &roots {
            check.toggle(r);
        }
        if check.syndromes != diff.syndromes {
            return None;
        }

        roots.sort_unstable();
        Some(roots)
    }
}

#[cfg(test)]
mod tests {
    use super::SyndromeSketch;

    const EDGE_XS: [u64; 9] = [
        1,
        2,
        3,
        u64::MAX,
        1 << 63,
        (1 << 63) | 1,
        0x1B,
        0xF000_0000_0000_0000,
        0x8000_0000_0000_001B,
    ];

    fn check_platform_toggle_matches_scalar<const N: usize>() {
        let mut rng = 0x243F_6A88_85A3_08D3u64;
        let mut xs: Vec<u64> = EDGE_XS.to_vec();
        for _ in 0..2048 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            xs.push(rng.wrapping_mul(0x2545_F491_4F6C_DD1D));
        }
        let mut sketch = SyndromeSketch::<N>::new();
        let mut expected = vec![0u64; 2 * N];
        for x in xs {
            sketch.toggle(x);
            let mut pow = x;
            for word in &mut expected {
                *word ^= pow;
                pow = super::gf64_mul(pow, x);
            }
            assert_eq!(sketch.syndromes, expected);
        }
    }

    #[test]
    fn platform_toggle_matches_scalar_for_edge_and_random_values() {
        check_platform_toggle_matches_scalar::<1>();
        check_platform_toggle_matches_scalar::<2>();
        check_platform_toggle_matches_scalar::<3>();
        check_platform_toggle_matches_scalar::<16>();
    }

    #[test]
    fn toggle_zero_changes_nothing_and_toggle_twice_cancels() {
        let mut sketch = SyndromeSketch::<8>::new();
        let before = sketch.syndromes.clone();
        sketch.toggle(0);
        assert_eq!(sketch.syndromes, before);

        let extra: Vec<u64> = (1..=64u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1))
            .collect();
        for &x in EDGE_XS.iter().chain(extra.iter()) {
            sketch.toggle(x);
        }
        assert!(sketch.syndromes.iter().any(|&w| w != 0));
        for &x in EDGE_XS.iter().chain(extra.iter()) {
            sketch.toggle(x);
        }
        assert_eq!(sketch.syndromes, vec![0u64; 16]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn hardware_pmull_multiply_matches_scalar() {
        if !std::arch::is_aarch64_feature_detected!("aes") {
            return;
        }
        let mut pairs: Vec<(u64, u64)> = Vec::new();
        for &a in &EDGE_XS {
            for &b in &EDGE_XS {
                pairs.push((a, b));
            }
        }
        let mut rng = 0xA5A5_5A5A_1234_4321u64;
        for _ in 0..1000 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let a = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let b = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            pairs.push((a, b));
        }
        for (a, b) in pairs {
            // SAFETY: `aes` verified above, which covers 64-bit PMULL.
            let hw = unsafe { super::gf64_mul_pmull(a, b) };
            assert_eq!(hw, super::gf64_mul(a, b), "a={a:#x} b={b:#x}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn hardware_pclmul_multiply_matches_scalar() {
        if !std::is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        let mut sketch = SyndromeSketch::<4>::new();
        for &x in &EDGE_XS {
            sketch.toggle(x);
        }
        let mut expected = vec![0u64; 8];
        for &x in &EDGE_XS {
            let mut pow = x;
            for word in &mut expected {
                *word ^= pow;
                pow = super::gf64_mul(pow, x);
            }
        }
        assert_eq!(sketch.syndromes, expected);
    }

    #[test]
    fn powers_match_scalar_including_partial_chunks() {
        fn check<const N: usize>() {
            let mut sketch = SyndromeSketch::<N>::new();
            let mut expected = vec![0; 2 * N];
            for x in [0, 1, u64::MAX, 1 << 63]
                .into_iter()
                .chain((1..=256u64).map(|i| i.wrapping_mul(0x9E3779B97F4A7C15)))
            {
                sketch.toggle(x);
                let mut power = x;
                for word in &mut expected {
                    *word ^= power;
                    power = super::gf64_mul(power, x);
                }
                assert_eq!(sketch.syndromes, expected);
            }
        }
        check::<3>();
        check::<64>();
    }

    #[test]
    fn property_gf64_syndrome_diff_exact_recovery() {
        let mut a = SyndromeSketch::<64>::new();
        let mut b = SyndromeSketch::<64>::new();

        // Populate 10,000 common keys.
        for i in 1..=10_000u64 {
            let k = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
            a.toggle(k);
            b.toggle(k);
        }
        assert_eq!(a.decode_diff(&b), Some(Vec::new()));

        // Inject 5, 20, and 50 symmetric differences (additions in A and additions in B).
        let mut expected = Vec::new();
        for d in 1..=50u64 {
            let k = (0xDEAD_0000_0000_0000u64) ^ d.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            if d % 2 == 0 {
                a.toggle(k);
            } else {
                b.toggle(k);
            }
            expected.push(k);

            if matches!(d, 1 | 5 | 20 | 50) {
                let mut exp_sorted = expected.clone();
                exp_sorted.sort_unstable();
                let decoded = a.decode_diff(&b).expect("decode should succeed for <= 50 diffs");
                assert_eq!(decoded, exp_sorted, "syndrome diff mismatch at d={d}");
            }
        }
    }
}

//! Key hashing. Keys of up to 8 bytes go through a bijection, so a pocket can drop
//! the bits its address already implies and still name the key exactly. Longer keys
//! get a seeded 64-bit hash and are always confirmed byte for byte.

const C1: u64 = 0xbf58_476d_1ce4_e5b9;
const C2: u64 = 0x94d0_49bb_1331_11eb;

/// Inverse of an odd number modulo 2^64 (Newton; each step doubles the valid bits).
const fn inv(a: u64) -> u64 {
    let mut x = a;
    let mut i = 0;
    while i < 6 {
        x = x.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(x)));
        i += 1;
    }
    x
}
const I1: u64 = inv(C1);
const I2: u64 = inv(C2);

#[inline(always)]
pub const fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(C1);
    x = (x ^ (x >> 27)).wrapping_mul(C2);
    x ^ (x >> 31)
}

#[inline(always)]
pub const fn unmix(mut x: u64) -> u64 {
    x = (x ^ (x >> 31) ^ (x >> 62)).wrapping_mul(I2);
    x = (x ^ (x >> 27) ^ (x >> 54)).wrapping_mul(I1);
    x ^ (x >> 30) ^ (x >> 60)
}

/// Four lanes of [`mix`]. AVX2 has no 64-bit multiply, so each one costs three
/// 32-bit multiplies.
///
/// # Safety
/// Needs AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn mix4(keys: &[u64; 4]) -> [u64; 4] {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul(a: __m256i, b: __m256i) -> __m256i {
        let cross = _mm256_mullo_epi32(a, _mm256_shuffle_epi32::<0xB1>(b));
        let hi = _mm256_add_epi32(cross, _mm256_srli_epi64::<32>(cross));
        _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64::<32>(hi))
    }
    let mut x = _mm256_loadu_si256(keys.as_ptr().cast());
    x = mul(_mm256_xor_si256(x, _mm256_srli_epi64::<30>(x)), _mm256_set1_epi64x(C1 as i64));
    x = mul(_mm256_xor_si256(x, _mm256_srli_epi64::<27>(x)), _mm256_set1_epi64x(C2 as i64));
    x = _mm256_xor_si256(x, _mm256_srli_epi64::<31>(x));
    let mut out = [0; 4];
    _mm256_storeu_si256(out.as_mut_ptr().cast(), x);
    out
}

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let r = a as u128 * b as u128;
    r as u64 ^ (r >> 64) as u64
}

/// Hash of a key longer than 8 bytes.
#[inline]
pub fn hash_long(b: &[u8], seed: u64) -> u64 {
    debug_assert!(b.len() > 8);
    let w = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let n = b.len();
    let mut h = fold(seed ^ C1, n as u64 ^ C2);
    let mut i = 0;
    while i + 16 < n {
        h = fold(w(i) ^ C2, w(i + 8) ^ h);
        i += 16;
    }
    // The last 16 bytes (or both overlapping halves of a shorter key).
    mix(fold(w(n.max(16) - 16) ^ C1, w(n - 8) ^ h) ^ n as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bijective_and_vector_matches_scalar() {
        let mut k = 1u64;
        for i in 0..100_000u64 {
            k = k.wrapping_mul(6364136223846793005).wrapping_add(i);
            for x in [i, k, !i, 1 << (i % 64)] {
                assert_eq!(unmix(mix(x)), x);
            }
            let q = [i, k, !k, k.rotate_left(17)];
            if is_x86_feature_detected!("avx2") {
                // SAFETY: just checked.
                assert_eq!(unsafe { mix4(&q) }, q.map(mix));
            }
        }
    }
    /// Every byte and the length matter, at every length that takes another path.
    #[test]
    fn long_hash_uses_every_byte() {
        for n in 9..80 {
            let base = vec![0u8; n];
            let mut seen = std::collections::HashSet::from([hash_long(&base, 7)]);
            for i in 0..n * 8 {
                let mut b = base.clone();
                b[i / 8] ^= 1 << (i % 8);
                assert!(seen.insert(hash_long(&b, 7)), "len {n} bit {i}");
            }
            assert!(seen.insert(hash_long(&vec![0; n + 1], 7)) && seen.insert(hash_long(&base, 8)));
        }
    }
}

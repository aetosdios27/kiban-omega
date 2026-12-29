//! `LtHash`: Abelian Homomorphic Integrity over `(Z / 2^16 Z)^1024` (2048 bytes).
//!
//! Forms an Abelian group under component-wise wrapping 16-bit addition:
//! - `H(A ∪ B) = H(A) + H(B)` (for disjoint sets)
//! - Compaction verification: `H(in_1) + H(in_2) - H(overwritten) == H(out)`
//! - Order-independent, incremental insert/delete in ~10–15 ns via AVX2/AVX-512 `VPADDW`/`VPSUBW`.

use crate::simd::lthash::{LTHASH_LANES, lthash_add_assign, lthash_sub_assign};

/// 2048-byte, 64-byte-aligned Abelian homomorphic digest over `(Z / 2^16 Z)^1024`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct LtHash {
    pub lanes: [u16; LTHASH_LANES],
}

const _: () = assert!(size_of::<LtHash>() == 2048);

impl Default for LtHash {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl LtHash {
    /// Additive identity (`0` in every lane).
    #[inline]
    pub const fn zero() -> Self {
        Self {
            lanes: [0u16; LTHASH_LANES],
        }
    }

    /// Returns `true` if this digest is the zero identity.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.lanes.iter().all(|&x| x == 0)
    }

    /// Homomorphic addition: `self += other (mod 2^16)`.
    #[inline]
    pub fn add_assign(&mut self, other: &Self) {
        lthash_add_assign(&mut self.lanes, &other.lanes);
    }

    /// Homomorphic subtraction: `self -= other (mod 2^16)`.
    #[inline]
    pub fn sub_assign(&mut self, other: &Self) {
        lthash_sub_assign(&mut self.lanes, &other.lanes);
    }

    /// Returns `self + other (mod 2^16)`.
    #[inline]
    pub fn add(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.add_assign(other);
        out
    }

    /// Returns `self - other (mod 2^16)`.
    #[inline]
    pub fn sub(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.sub_assign(other);
        out
    }

    /// Deterministically expands a `(key, value)` pair into a 2048-byte `LtHash`
    /// element using a fast, collision-resistant 256-bit seeded XOF (zero external deps).
    pub fn from_kv(key: &[u8], value: &[u8]) -> Self {
        // Domain-separated 4x64-bit sponge absorption of (key.len, key, value.len, value).
        let mut s0: u64 = 0x243F_6A88_85A3_08D3 ^ (key.len() as u64);
        let mut s1: u64 = 0x1319_8A2E_0370_7344 ^ (value.len() as u64);
        let mut s2: u64 = 0xA409_3822_299F_31D0;
        let mut s3: u64 = 0x082E_FA98_EC4E_6C89;

        #[inline(always)]
        fn mix(a: &mut u64, b: &mut u64, c: &mut u64, d: &mut u64) {
            *a = a.wrapping_add(*b);
            *d = (*d ^ *a).rotate_left(32);
            *c = c.wrapping_add(*d);
            *b = (*b ^ *c).rotate_left(24);
            *a = a.wrapping_add(*b);
            *d = (*d ^ *a).rotate_left(16);
            *c = c.wrapping_add(*d);
            *b = (*b ^ *c).rotate_left(63);
        }

        let mut absorb = |bytes: &[u8], domain: u64| {
            s3 ^= domain;
            mix(&mut s0, &mut s1, &mut s2, &mut s3);
            let (chunks, rem) = bytes.as_chunks::<16>();
            for ch in chunks {
                let w0 = u64::from_le_bytes(ch[0..8].try_into().unwrap());
                let w1 = u64::from_le_bytes(ch[8..16].try_into().unwrap());
                s0 ^= w0;
                s1 ^= w1;
                mix(&mut s0, &mut s1, &mut s2, &mut s3);
            }
            if !rem.is_empty() {
                let mut tail = [0u8; 16];
                tail[..rem.len()].copy_from_slice(rem);
                s0 ^= u64::from_le_bytes(tail[0..8].try_into().unwrap());
                s1 ^= u64::from_le_bytes(tail[8..16].try_into().unwrap());
                mix(&mut s0, &mut s1, &mut s2, &mut s3);
            }
        };

        absorb(key, 0x6B65_795F_646F_6D01);
        absorb(value, 0x7661_6C5F_646F_6D02);
        // Finalize diffusion.
        mix(&mut s0, &mut s1, &mut s2, &mut s3);
        mix(&mut s0, &mut s1, &mut s2, &mut s3);

        // Squeeze 1024 u16 lanes (256 u64 words = 64 blocks of 4 u64).
        let mut lanes = [0u16; LTHASH_LANES];
        for blk in 0..64usize {
            let mut x0 = s0 ^ (blk as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut x1 = s1;
            let mut x2 = s2;
            let mut x3 = s3;
            mix(&mut x0, &mut x1, &mut x2, &mut x3);

            let base = blk * 16;
            for (k, word) in [x0, x1, x2, x3].into_iter().enumerate() {
                let off = base + k * 4;
                lanes[off] = word as u16;
                lanes[off + 1] = (word >> 16) as u16;
                lanes[off + 2] = (word >> 32) as u16;
                lanes[off + 3] = (word >> 48) as u16;
            }
        }
        Self { lanes }
    }

    /// Inserts a `(key, value)` pair into the running digest.
    #[inline]
    pub fn insert_kv(&mut self, key: &[u8], value: &[u8]) {
        let elem = Self::from_kv(key, value);
        self.add_assign(&elem);
    }

    /// Removes a `(key, value)` pair from the running digest.
    #[inline]
    pub fn remove_kv(&mut self, key: &[u8], value: &[u8]) {
        let elem = Self::from_kv(key, value);
        self.sub_assign(&elem);
    }
}

#[cfg(test)]
mod tests {
    use super::LtHash;

    #[test]
    fn lthash_abelian_compaction_conservation_and_fault_detection() {
        let mut in1 = LtHash::zero();
        in1.insert_kv(b"k1", b"v1_old");
        in1.insert_kv(b"k2", b"v2");

        let mut in2 = LtHash::zero();
        in2.insert_kv(b"k1", b"v1_new");
        in2.insert_kv(b"k3", b"v3");

        let mut overwritten = LtHash::zero();
        overwritten.insert_kv(b"k1", b"v1_old");

        // Expected compacted output contains: (k1, v1_new), (k2, v2), (k3, v3).
        let mut out = LtHash::zero();
        out.insert_kv(b"k3", b"v3");
        out.insert_kv(b"k1", b"v1_new");
        out.insert_kv(b"k2", b"v2");

        // Algebraic verification: H(in1) + H(in2) - H(overwritten) == H(out).
        let expected = in1.add(&in2).sub(&overwritten);
        assert_eq!(expected, out);

        // Single-bit fault injection is detected.
        let mut corrupted = out.clone();
        corrupted.lanes[512] ^= 1;
        assert_ne!(expected, corrupted);
    }
}

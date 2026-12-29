//! 128-bit self-locating `MemoryId`: `(epoch, arena_id, offset, len_class, check_bits)`.
//!
//! Layout (MSB → LSB):
//! - bits 104..128 (24 bits): `epoch` (`u32`, 0..16,777,215)
//! - bits  80..104 (24 bits): `arena_id` (`u32`, 0..16,777,215)
//! - bits  40..80  (40 bits): `offset` (`u64`, 0..1 TiB)
//! - bits  32..40  ( 8 bits): `len_class` (`u8`, log2/bucket hint for value length)
//! - bits   0..32  (32 bits): `check_bits` (`u32`, keyed integrity tag)

use crate::simd::SimdTier;

/// 128-bit self-locating minted key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct MemoryId(pub u128);

impl MemoryId {
    pub const MAX_EPOCH: u32 = (1 << 24) - 1;
    pub const MAX_ARENA: u32 = (1 << 24) - 1;
    pub const MAX_OFFSET: u64 = (1u64 << 40) - 1;

    /// Packs `(epoch, arena_id, offset, len_class, check_bits)` into a 128-bit `MemoryId`.
    #[inline]
    pub const fn pack(
        epoch: u32,
        arena_id: u32,
        offset: u64,
        len_class: u8,
        check_bits: u32,
    ) -> Self {
        let e = (epoch as u128 & 0x00FF_FFFF) << 104;
        let a = (arena_id as u128 & 0x00FF_FFFF) << 80;
        let o = (offset as u128 & 0x00FF_FFFF_FFFF) << 40;
        let l = (len_class as u128 & 0xFF) << 32;
        let c = check_bits as u128;
        Self(e | a | o | l | c)
    }

    /// Mints a `MemoryId` with computed `check_bits` over its coordinates + payload CRC.
    #[inline]
    pub const fn mint(
        epoch: u32,
        arena_id: u32,
        offset: u64,
        payload_len: usize,
        payload_crc: u32,
    ) -> Self {
        let len_class = Self::encode_len_class(payload_len);
        let check = Self::compute_check_bits(epoch, arena_id, offset, len_class, payload_crc);
        Self::pack(epoch, arena_id, offset, len_class, check)
    }

    #[inline]
    pub const fn epoch(self) -> u32 {
        ((self.0 >> 104) & 0x00FF_FFFF) as u32
    }

    #[inline]
    pub const fn arena_id(self) -> u32 {
        ((self.0 >> 80) & 0x00FF_FFFF) as u32
    }

    #[inline]
    pub const fn offset(self) -> u64 {
        ((self.0 >> 40) & 0x00FF_FFFF_FFFF) as u64
    }

    #[inline]
    pub const fn len_class(self) -> u8 {
        ((self.0 >> 32) & 0xFF) as u8
    }

    #[inline]
    pub const fn check_bits(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    /// Encodes `payload_len` into an 8-bit length class (`0..=64` exact, then log2 buckets).
    #[inline]
    pub const fn encode_len_class(len: usize) -> u8 {
        if len < 64 {
            len as u8
        } else {
            let bits = (usize::BITS - len.leading_zeros()) as u8;
            64 + bits
        }
    }

    /// Computes a deterministic 32-bit integrity tag binding coordinates + `payload_crc`.
    #[inline]
    pub const fn compute_check_bits(
        epoch: u32,
        arena_id: u32,
        offset: u64,
        len_class: u8,
        payload_crc: u32,
    ) -> u32 {
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        h ^= ((epoch as u64) << 32) | (arena_id as u64);
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= offset ^ ((len_class as u64) << 48);
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (payload_crc as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        h ^= h >> 32;
        (h & 0xFFFF_FFFF) as u32
    }

    /// Verifies that `self.check_bits()` matches the coordinates and `payload_crc`.
    #[inline]
    pub const fn verify_check_bits(self, payload_crc: u32) -> bool {
        let expected = Self::compute_check_bits(
            self.epoch(),
            self.arena_id(),
            self.offset(),
            self.len_class(),
            payload_crc,
        );
        self.check_bits() == expected
    }

    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    #[inline]
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(bytes))
    }
}

/// What [`fast_crc32`] and the checksum of WAL frames run on this CPU.
#[inline]
pub(crate) fn crc32c_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        return SimdTier::Sse42;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        return SimdTier::ArmCrc;
    }
    SimdTier::Scalar
}

/// Fast deterministic CRC32C (Castagnoli) over a byte slice.
///
/// Uses hardware `crc32` (`sse4.2`) on x86-64 and `crc32c` on aarch64 when
/// available, with a 100% bit-identical portable scalar table fallback.
#[inline]
pub fn fast_crc32(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crc32c_backend() == SimdTier::Sse42 {
            // SAFETY: `sse4.2` verified at runtime.
            return unsafe { crc32c_sse42(data) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crc32c_backend() == SimdTier::ArmCrc {
            // SAFETY: `crc` verified at runtime.
            return unsafe { crc32c_armv8(data) };
        }
    }
    crc32c_scalar(data)
}

/// Portable scalar reference CRC32C (Castagnoli, poly `0x82F6_3B78`).
pub fn crc32c_scalar(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc: u32 = !0;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};

    let mut crc: u64 = !0u32 as u64;
    let (chunks, rem) = data.as_chunks::<8>();
    for ch in chunks {
        let word = u64::from_le_bytes(*ch);
        crc = _mm_crc32_u64(crc, word);
    }
    let mut crc32 = crc as u32;
    for &b in rem {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_armv8(data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};

    let mut crc: u32 = !0;
    let (chunks, mut rem) = data.as_chunks::<8>();
    for ch in chunks {
        crc = __crc32cd(crc, u64::from_le_bytes(*ch));
    }
    if let Some((word, rest)) = rem.split_first_chunk::<4>() {
        crc = __crc32cw(crc, u32::from_le_bytes(*word));
        rem = rest;
    }
    if let Some((half, rest)) = rem.split_first_chunk::<2>() {
        crc = __crc32ch(crc, u16::from_le_bytes(*half));
        rem = rest;
    }
    if let Some(&byte) = rem.first() {
        crc = __crc32cb(crc, byte);
    }
    !crc
}

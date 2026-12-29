//! `GF(2^8)` Locally Decodable / Repairable Parity kernels over the AES/Rijndael
//! irreducible polynomial `x^8 + x^4 + x^3 + x + 1` (`0x11B`).
//!
//! Tiers:
//! - `AVX-512 + GFNI` (`_mm512_gf2p8mul_epi8` / `VGF2P8MULB`)
//! - `AVX2 + GFNI` (`_mm256_gf2p8mul_epi8` / `VGF2P8MULB` + `_mm256_gf2p8affine_epi64_epi8` / `VGF2P8AFFINEQB`)
//! - `AVX2` (`_mm256_shuffle_epi8` 4-bit nibble lookup tables)
//! - `Scalar` (portable reference)

use crate::simd::SimdTier;

/// Irreducible polynomial `x^8 + x^4 + x^3 + x + 1` (low 8 bits = `0x1B`).
pub const GF256_POLY: u8 = 0x1B;

/// Exact scalar multiplication in `GF(2^8)` modulo `x^8 + x^4 + x^3 + x + 1` (`0x11B`).
#[inline]
pub const fn gf256_mul_scalar_byte(mut a: u8, mut b: u8) -> u8 {
    let mut acc = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= GF256_POLY;
        }
        b >>= 1;
        i += 1;
    }
    acc
}

/// Multiplicative inverse in `GF(2^8)` (`a^254` via square-and-multiply).
/// Panics if `a == 0`.
#[inline]
pub const fn gf256_inv(a: u8) -> u8 {
    assert!(a != 0, "0 has no multiplicative inverse in GF(2^8)");
    // a^254 = a^(2 + 4 + 8 + 16 + 32 + 64 + 128)
    let mut base = gf256_mul_scalar_byte(a, a); // a^2
    let mut acc = base;
    let mut i = 0;
    while i < 6 {
        base = gf256_mul_scalar_byte(base, base);
        acc = gf256_mul_scalar_byte(acc, base);
        i += 1;
    }
    acc
}

/// Builds the 8×8 bit-matrix (packed as `u64`) for `VGF2P8AFFINEQB` that
/// computes `x -> gf256_mul(x, coeff)` in `GF(2^8)` mod `0x11B`.
///
/// Intel's `VGF2P8AFFINEQB` computes output bit `i` (`0..8`) as the parity of
/// `matrix_row[7 - i] & x`, where `matrix_row[r]` is byte `r` of the `u64`.
#[inline]
pub const fn gf256_affine_matrix(coeff: u8) -> u64 {
    // Basis vectors: e_j = 1 << j maps to col_j = gf256_mul(1 << j, coeff).
    let mut cols = [0u8; 8];
    let mut j = 0;
    while j < 8 {
        cols[j] = gf256_mul_scalar_byte(1u8 << j, coeff);
        j += 1;
    }
    // Output bit `bit` (`0..8`) gets bit `bit` of `col_j` placed in bit `j` of row `(7 - bit)`.
    let mut mat = 0u64;
    let mut out_bit = 0;
    while out_bit < 8 {
        let mut row = 0u8;
        let mut in_bit = 0;
        while in_bit < 8 {
            if ((cols[in_bit] >> out_bit) & 1) != 0 {
                row |= 1u8 << in_bit;
            }
            in_bit += 1;
        }
        let byte_idx = 7 - out_bit;
        mat |= (row as u64) << (byte_idx * 8);
        out_bit += 1;
    }
    mat
}

/// Builds the two 16-byte nibble lookup tables `(lo_tbl, hi_tbl)` for AVX2 `pshufb`.
#[inline]
pub const fn gf256_nibble_tables(coeff: u8) -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        lo[i] = gf256_mul_scalar_byte(i as u8, coeff);
        hi[i] = gf256_mul_scalar_byte((i as u8) << 4, coeff);
        i += 1;
    }
    (lo, hi)
}

// ---------------------------------------------------------------------------
// Scalar reference kernels
// ---------------------------------------------------------------------------

/// Scalar reference: `dst[i] ^= src[i]`.
#[inline]
pub fn xor_assign_scalar(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

/// Scalar reference: `dst[i] ^= gf256_mul(src[i], coeff)`.
#[inline]
pub fn gf256_mul_acc_scalar(dst: &mut [u8], src: &[u8], coeff: u8) {
    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        xor_assign_scalar(dst, src);
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= gf256_mul_scalar_byte(s, coeff);
    }
}

/// Scalar reference: `dst[i] = gf256_mul(src[i], coeff)`.
#[inline]
pub fn gf256_mul_slice_scalar(dst: &mut [u8], src: &[u8], coeff: u8) {
    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        dst.copy_from_slice(src);
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = gf256_mul_scalar_byte(s, coeff);
    }
}

// ---------------------------------------------------------------------------
// AVX2 kernels (XOR + pshufb nibble multiplication)
// ---------------------------------------------------------------------------

/// AVX2 `VPXORD` (`_mm256_xor_si256`), 4× unrolled (128 bytes/iter).
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn xor_assign_avx2(dst: &mut [u8], src: &[u8]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};

    assert_eq!(dst.len(), src.len());
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();

    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len` guarantees 128 readable/writable bytes.
        unsafe {
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(d_ptr.add(i + 32) as *const __m256i);
            let s1 = _mm256_loadu_si256(s_ptr.add(i + 32) as *const __m256i);
            let d2 = _mm256_loadu_si256(d_ptr.add(i + 64) as *const __m256i);
            let s2 = _mm256_loadu_si256(s_ptr.add(i + 64) as *const __m256i);
            let d3 = _mm256_loadu_si256(d_ptr.add(i + 96) as *const __m256i);
            let s3 = _mm256_loadu_si256(s_ptr.add(i + 96) as *const __m256i);

            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, s0));
            _mm256_storeu_si256(d_ptr.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, s1));
            _mm256_storeu_si256(d_ptr.add(i + 64) as *mut __m256i, _mm256_xor_si256(d2, s2));
            _mm256_storeu_si256(d_ptr.add(i + 96) as *mut __m256i, _mm256_xor_si256(d3, s3));
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, s0));
        }
        i += 32;
    }
    if i < len {
        xor_assign_scalar(&mut dst[i..], &src[i..]);
    }
}

/// AVX2 `pshufb` nibble-split `GF(2^8)` multiply-accumulate: `dst ^= coeff * src`.
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn gf256_mul_acc_avx2(dst: &mut [u8], src: &[u8], coeff: u8) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_loadu_si256, _mm256_set1_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        // SAFETY: `avx2` is enabled in this function.
        unsafe { xor_assign_avx2(dst, src) };
        return;
    }

    let (lo_arr, hi_arr) = gf256_nibble_tables(coeff);
    // SAFETY: `lo_arr` and `hi_arr` are 16-byte arrays.
    let (lo_tbl, hi_tbl) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(lo_arr.as_ptr() as *const __m128i)),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(hi_arr.as_ptr() as *const __m128i)),
        )
    };
    let mask_0f = _mm256_set1_epi8(0x0F);

    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let lo0 = _mm256_and_si256(s0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask_0f);
            let p0 = _mm256_xor_si256(
                _mm256_shuffle_epi8(lo_tbl, lo0),
                _mm256_shuffle_epi8(hi_tbl, hi0),
            );
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, p0));

            let s1 = _mm256_loadu_si256(s_ptr.add(i + 32) as *const __m256i);
            let d1 = _mm256_loadu_si256(d_ptr.add(i + 32) as *const __m256i);
            let lo1 = _mm256_and_si256(s1, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(s1, 4), mask_0f);
            let p1 = _mm256_xor_si256(
                _mm256_shuffle_epi8(lo_tbl, lo1),
                _mm256_shuffle_epi8(hi_tbl, hi1),
            );
            _mm256_storeu_si256(d_ptr.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, p1));
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let lo0 = _mm256_and_si256(s0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask_0f);
            let p0 = _mm256_xor_si256(
                _mm256_shuffle_epi8(lo_tbl, lo0),
                _mm256_shuffle_epi8(hi_tbl, hi0),
            );
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, p0));
        }
        i += 32;
    }
    if i < len {
        gf256_mul_acc_scalar(&mut dst[i..], &src[i..], coeff);
    }
}

// ---------------------------------------------------------------------------
// AVX2 + GFNI kernels (`VGF2P8AFFINEQB` / `VGF2P8MULB`)
// ---------------------------------------------------------------------------

/// AVX2 + GFNI (`VGF2P8AFFINEQB`) `GF(2^8)` multiply-accumulate: `dst ^= coeff * src`.
///
/// Uses `_mm256_gf2p8affine_epi64_epi8` (1 instruction per 32 bytes, 4× unrolled).
///
/// # Safety
/// Caller must ensure `avx2` and `gfni` are supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
pub unsafe fn gf256_mul_acc_avx2_gfni(dst: &mut [u8], src: &[u8], coeff: u8) {
    use std::arch::x86_64::{
        __m256i, _mm256_gf2p8affine_epi64_epi8, _mm256_loadu_si256, _mm256_set1_epi64x,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        // SAFETY: `avx2` is enabled.
        unsafe { xor_assign_avx2(dst, src) };
        return;
    }

    let mat = _mm256_set1_epi64x(gf256_affine_matrix(coeff) as i64);
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();

    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(s_ptr.add(i + 32) as *const __m256i);
            let d1 = _mm256_loadu_si256(d_ptr.add(i + 32) as *const __m256i);
            let s2 = _mm256_loadu_si256(s_ptr.add(i + 64) as *const __m256i);
            let d2 = _mm256_loadu_si256(d_ptr.add(i + 64) as *const __m256i);
            let s3 = _mm256_loadu_si256(s_ptr.add(i + 96) as *const __m256i);
            let d3 = _mm256_loadu_si256(d_ptr.add(i + 96) as *const __m256i);

            let p0 = _mm256_gf2p8affine_epi64_epi8::<0>(s0, mat);
            let p1 = _mm256_gf2p8affine_epi64_epi8::<0>(s1, mat);
            let p2 = _mm256_gf2p8affine_epi64_epi8::<0>(s2, mat);
            let p3 = _mm256_gf2p8affine_epi64_epi8::<0>(s3, mat);

            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, p0));
            _mm256_storeu_si256(d_ptr.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, p1));
            _mm256_storeu_si256(d_ptr.add(i + 64) as *mut __m256i, _mm256_xor_si256(d2, p2));
            _mm256_storeu_si256(d_ptr.add(i + 96) as *mut __m256i, _mm256_xor_si256(d3, p3));
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let p0 = _mm256_gf2p8affine_epi64_epi8::<0>(s0, mat);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_xor_si256(d0, p0));
        }
        i += 32;
    }
    if i < len {
        gf256_mul_acc_scalar(&mut dst[i..], &src[i..], coeff);
    }
}

/// AVX2 + GFNI (`VGF2P8AFFINEQB`) `GF(2^8)` slice scale: `dst = coeff * src`.
///
/// # Safety
/// Caller must ensure `avx2` and `gfni` are supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
pub unsafe fn gf256_mul_slice_avx2_gfni(dst: &mut [u8], src: &[u8], coeff: u8) {
    use std::arch::x86_64::{
        __m256i, _mm256_gf2p8affine_epi64_epi8, _mm256_loadu_si256, _mm256_set1_epi64x,
        _mm256_storeu_si256,
    };

    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        dst.fill(0);
        return;
    }
    if coeff == 1 {
        dst.copy_from_slice(src);
        return;
    }

    let mat = _mm256_set1_epi64x(gf256_affine_matrix(coeff) as i64);
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();

    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(s_ptr.add(i + 32) as *const __m256i);
            let s2 = _mm256_loadu_si256(s_ptr.add(i + 64) as *const __m256i);
            let s3 = _mm256_loadu_si256(s_ptr.add(i + 96) as *const __m256i);

            _mm256_storeu_si256(
                d_ptr.add(i) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(s0, mat),
            );
            _mm256_storeu_si256(
                d_ptr.add(i + 32) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(s1, mat),
            );
            _mm256_storeu_si256(
                d_ptr.add(i + 64) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(s2, mat),
            );
            _mm256_storeu_si256(
                d_ptr.add(i + 96) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(s3, mat),
            );
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let s0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(
                d_ptr.add(i) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(s0, mat),
            );
        }
        i += 32;
    }
    if i < len {
        gf256_mul_slice_scalar(&mut dst[i..], &src[i..], coeff);
    }
}

/// AVX-512 + GFNI (`VGF2P8AFFINEQB`) `GF(2^8)` multiply-accumulate: `dst ^= coeff * src`.
///
/// # Safety
/// Caller must ensure `avx512f` and `gfni` are supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,gfni")]
pub unsafe fn gf256_mul_acc_avx512_gfni(dst: &mut [u8], src: &[u8], coeff: u8) {
    use std::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_set1_epi64,
        _mm512_storeu_si512, _mm512_xor_si512,
    };

    assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        return;
    }

    let mat = _mm512_set1_epi64(gf256_affine_matrix(coeff) as i64);
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();

    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        unsafe {
            let s0 = _mm512_loadu_si512(s_ptr.add(i) as *const __m512i);
            let d0 = _mm512_loadu_si512(d_ptr.add(i) as *const __m512i);
            let p0 = _mm512_gf2p8affine_epi64_epi8::<0>(s0, mat);
            _mm512_storeu_si512(d_ptr.add(i) as *mut __m512i, _mm512_xor_si512(d0, p0));
        }
        i += 64;
    }
    if i < len {
        gf256_mul_acc_scalar(&mut dst[i..], &src[i..], coeff);
    }
}

// ---------------------------------------------------------------------------
// Runtime-dispatched public entrypoints
// ---------------------------------------------------------------------------

/// Runtime-dispatched byte-slice XOR: `dst[i] ^= src[i]`.
#[inline]
pub fn xor_assign(dst: &mut [u8], src: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` verified at runtime.
            unsafe { xor_assign_avx2(dst, src) };
            return;
        }
    }
    xor_assign_scalar(dst, src);
}

/// What [`gf256_mul_acc`] runs on this CPU.
#[inline]
pub(crate) fn gf256_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        let gfni = std::arch::is_x86_feature_detected!("gfni");
        if gfni && std::arch::is_x86_feature_detected!("avx512f") {
            return SimdTier::Avx512Gfni;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return if gfni { SimdTier::Avx2Gfni } else { SimdTier::Avx2 };
        }
    }
    SimdTier::Scalar
}

/// Runtime-dispatched `GF(2^8)` multiply-accumulate: `dst[i] ^= gf256_mul(src[i], coeff)`.
#[inline]
pub fn gf256_mul_acc(dst: &mut [u8], src: &[u8], coeff: u8) {
    // SAFETY: `gf256_backend` only names a tier whose features it detected.
    #[cfg(target_arch = "x86_64")]
    match gf256_backend() {
        SimdTier::Avx512Gfni => return unsafe { gf256_mul_acc_avx512_gfni(dst, src, coeff) },
        SimdTier::Avx2Gfni => return unsafe { gf256_mul_acc_avx2_gfni(dst, src, coeff) },
        SimdTier::Avx2 => return unsafe { gf256_mul_acc_avx2(dst, src, coeff) },
        _ => {}
    }
    gf256_mul_acc_scalar(dst, src, coeff);
}

/// Runtime-dispatched `GF(2^8)` slice scale: `dst[i] = gf256_mul(src[i], coeff)`.
#[inline]
pub fn gf256_mul_slice(dst: &mut [u8], src: &[u8], coeff: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("gfni")
        {
            // SAFETY: `avx2` + `gfni` verified at runtime.
            unsafe { gf256_mul_slice_avx2_gfni(dst, src, coeff) };
            return;
        }
    }
    dst.fill(0);
    gf256_mul_acc(dst, src, coeff);
}

// ---------------------------------------------------------------------------
// High-level GF(2^8) LDC Parity Encoder & Single-Stripe Reconstructor
// ---------------------------------------------------------------------------

/// Encodes `k` equal-length data stripes into a weighted `GF(2^8)` parity stripe:
/// `parity = sum_{i=0..k} coeff_i * data[i]`, where `coeff_i = (i + 1) as u8`.
///
/// Using non-trivial coefficients `1, 2, ..., k` exercises full `GF(2^8)` arithmetic
/// (and allows extending to multi-parity Vandermonde/Cauchy codes cleanly).
pub fn ldc_encode_parity(data: &[&[u8]], parity_out: &mut [u8]) {
    assert!(!data.is_empty() && data.len() <= 255);
    let stripe_len = parity_out.len();
    parity_out.fill(0);
    for (i, stripe) in data.iter().enumerate() {
        assert_eq!(stripe.len(), stripe_len);
        let coeff = (i + 1) as u8;
        gf256_mul_acc(parity_out, stripe, coeff);
    }
}

/// Algebraically reconstructs a missing data stripe `missing_idx` (`0..k`) from
/// the `k - 1` surviving data stripes and the weighted `GF(2^8)` parity stripe.
///
/// `surviving` contains `(stripe_idx, stripe_bytes)` for every `idx != missing_idx`.
pub fn ldc_reconstruct_stripe(
    missing_idx: usize,
    surviving: &[(usize, &[u8])],
    parity: &[u8],
    reconstructed_out: &mut [u8],
) {
    assert!(missing_idx < 255);
    let stripe_len = parity.len();
    assert_eq!(reconstructed_out.len(), stripe_len);

    // Start with parity, XOR out all surviving weighted contributions:
    //   acc = P ^ sum_{i != missing} coeff_i * D_i = coeff_missing * D_missing
    reconstructed_out.copy_from_slice(parity);
    for &(idx, stripe) in surviving {
        debug_assert_ne!(idx, missing_idx);
        assert_eq!(stripe.len(), stripe_len);
        let coeff = (idx + 1) as u8;
        gf256_mul_acc(reconstructed_out, stripe, coeff);
    }

    // Divide by coeff_missing in GF(2^8) (multiply by coeff_missing^{-1}).
    let missing_coeff = (missing_idx + 1) as u8;
    if missing_coeff != 1 {
        let inv = gf256_inv(missing_coeff);
        // Multiply in-place via gf256_mul_slice (safe to alias via temp? No,
        // `gf256_mul_slice` takes `&mut [u8]` and `&[u8]`, so let's scale in-place!).
        gf256_scale_in_place(reconstructed_out, inv);
    }
}

/// Scales `buf[i] = gf256_mul(buf[i], coeff)` in-place using the highest SIMD tier.
#[inline]
pub fn gf256_scale_in_place(buf: &mut [u8], coeff: u8) {
    if coeff == 1 {
        return;
    }
    if coeff == 0 {
        buf.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("gfni")
        {
            // SAFETY: `avx2` + `gfni` verified at runtime.
            unsafe { gf256_scale_in_place_avx2_gfni(buf, coeff) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` verified at runtime.
            unsafe { gf256_scale_in_place_avx2(buf, coeff) };
            return;
        }
    }
    for b in buf.iter_mut() {
        *b = gf256_mul_scalar_byte(*b, coeff);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
unsafe fn gf256_scale_in_place_avx2_gfni(buf: &mut [u8], coeff: u8) {
    use std::arch::x86_64::{
        __m256i, _mm256_gf2p8affine_epi64_epi8, _mm256_loadu_si256, _mm256_set1_epi64x,
        _mm256_storeu_si256,
    };

    let mat = _mm256_set1_epi64x(gf256_affine_matrix(coeff) as i64);
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;

    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);

            _mm256_storeu_si256(
                ptr.add(i) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(v0, mat),
            );
            _mm256_storeu_si256(
                ptr.add(i + 32) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(v1, mat),
            );
            _mm256_storeu_si256(
                ptr.add(i + 64) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(v2, mat),
            );
            _mm256_storeu_si256(
                ptr.add(i + 96) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(v3, mat),
            );
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(
                ptr.add(i) as *mut __m256i,
                _mm256_gf2p8affine_epi64_epi8::<0>(v0, mat),
            );
        }
        i += 32;
    }
    for b in &mut buf[i..] {
        *b = gf256_mul_scalar_byte(*b, coeff);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gf256_scale_in_place_avx2(buf: &mut [u8], coeff: u8) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_loadu_si256, _mm256_set1_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    let (lo_arr, hi_arr) = gf256_nibble_tables(coeff);
    // SAFETY: 16-byte arrays.
    let (lo_tbl, hi_tbl) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(lo_arr.as_ptr() as *const __m128i)),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(hi_arr.as_ptr() as *const __m128i)),
        )
    };
    let mask_0f = _mm256_set1_epi8(0x0F);

    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let lo = _mm256_and_si256(v, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let p = _mm256_xor_si256(
                _mm256_shuffle_epi8(lo_tbl, lo),
                _mm256_shuffle_epi8(hi_tbl, hi),
            );
            _mm256_storeu_si256(ptr.add(i) as *mut __m256i, p);
        }
        i += 32;
    }
    for b in &mut buf[i..] {
        *b = gf256_mul_scalar_byte(*b, coeff);
    }
}

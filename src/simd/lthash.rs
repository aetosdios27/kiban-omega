//! SIMD kernels for `LtHash` over `(Z / 2^16 Z)^1024` (2048 bytes, 64-byte aligned).

use crate::simd::SimdTier;

/// Number of `u16` lanes in an `LtHash` digest (`1024 × 2 bytes = 2048 bytes`).
pub const LTHASH_LANES: usize = 1024;

/// Portable scalar reference: `dst[i] = dst[i].wrapping_add(src[i])`.
#[inline]
pub fn lthash_add_assign_scalar(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    for i in 0..LTHASH_LANES {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

/// Portable scalar reference: `dst[i] = dst[i].wrapping_sub(src[i])`.
#[inline]
pub fn lthash_sub_assign_scalar(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    for i in 0..LTHASH_LANES {
        dst[i] = dst[i].wrapping_sub(src[i]);
    }
}

/// AVX2 implementation: 64 × `VPADDW` (`_mm256_add_epi16`), 4× unrolled.
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn lthash_add_assign_avx2(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    use std::arch::x86_64::{__m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256};

    let d_ptr = dst.as_mut_ptr() as *mut __m256i;
    let s_ptr = src.as_ptr() as *const __m256i;

    // 1024 u16 = 64 __m256i vectors; unroll 4 vectors (128 bytes) per iteration.
    let mut i = 0usize;
    while i < 64 {
        // SAFETY: `d_ptr` and `s_ptr` point to 2048-byte arrays; `i + 3 < 64` so all
        // offsets stay strictly within `[0, 64)` vectors (`[0, 2048)` bytes).
        unsafe {
            let d0 = _mm256_loadu_si256(d_ptr.add(i));
            let s0 = _mm256_loadu_si256(s_ptr.add(i));
            let d1 = _mm256_loadu_si256(d_ptr.add(i + 1));
            let s1 = _mm256_loadu_si256(s_ptr.add(i + 1));
            let d2 = _mm256_loadu_si256(d_ptr.add(i + 2));
            let s2 = _mm256_loadu_si256(s_ptr.add(i + 2));
            let d3 = _mm256_loadu_si256(d_ptr.add(i + 3));
            let s3 = _mm256_loadu_si256(s_ptr.add(i + 3));

            _mm256_storeu_si256(d_ptr.add(i), _mm256_add_epi16(d0, s0));
            _mm256_storeu_si256(d_ptr.add(i + 1), _mm256_add_epi16(d1, s1));
            _mm256_storeu_si256(d_ptr.add(i + 2), _mm256_add_epi16(d2, s2));
            _mm256_storeu_si256(d_ptr.add(i + 3), _mm256_add_epi16(d3, s3));
        }
        i += 4;
    }
}

/// AVX2 implementation: 64 × `VPSUBW` (`_mm256_sub_epi16`), 4× unrolled.
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn lthash_sub_assign_avx2(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16};

    let d_ptr = dst.as_mut_ptr() as *mut __m256i;
    let s_ptr = src.as_ptr() as *const __m256i;

    let mut i = 0usize;
    while i < 64 {
        // SAFETY: `i + 3 < 64` keeps all vector accesses within 2048 bytes.
        unsafe {
            let d0 = _mm256_loadu_si256(d_ptr.add(i));
            let s0 = _mm256_loadu_si256(s_ptr.add(i));
            let d1 = _mm256_loadu_si256(d_ptr.add(i + 1));
            let s1 = _mm256_loadu_si256(s_ptr.add(i + 1));
            let d2 = _mm256_loadu_si256(d_ptr.add(i + 2));
            let s2 = _mm256_loadu_si256(s_ptr.add(i + 2));
            let d3 = _mm256_loadu_si256(d_ptr.add(i + 3));
            let s3 = _mm256_loadu_si256(s_ptr.add(i + 3));

            _mm256_storeu_si256(d_ptr.add(i), _mm256_sub_epi16(d0, s0));
            _mm256_storeu_si256(d_ptr.add(i + 1), _mm256_sub_epi16(d1, s1));
            _mm256_storeu_si256(d_ptr.add(i + 2), _mm256_sub_epi16(d2, s2));
            _mm256_storeu_si256(d_ptr.add(i + 3), _mm256_sub_epi16(d3, s3));
        }
        i += 4;
    }
}

/// AVX-512BW implementation: 32 × `VPADDW` (`_mm512_add_epi16`), 4× unrolled.
///
/// # Safety
/// Caller must ensure `avx512f` and `avx512bw` are supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn lthash_add_assign_avx512(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    use std::arch::x86_64::{__m512i, _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512};

    let d_ptr = dst.as_mut_ptr() as *mut __m512i;
    let s_ptr = src.as_ptr() as *const __m512i;

    let mut i = 0usize;
    while i < 32 {
        // SAFETY: `i + 3 < 32` keeps all 64-byte vector accesses within 2048 bytes.
        unsafe {
            let d0 = _mm512_loadu_si512(d_ptr.add(i));
            let s0 = _mm512_loadu_si512(s_ptr.add(i));
            let d1 = _mm512_loadu_si512(d_ptr.add(i + 1));
            let s1 = _mm512_loadu_si512(s_ptr.add(i + 1));
            let d2 = _mm512_loadu_si512(d_ptr.add(i + 2));
            let s2 = _mm512_loadu_si512(s_ptr.add(i + 2));
            let d3 = _mm512_loadu_si512(d_ptr.add(i + 3));
            let s3 = _mm512_loadu_si512(s_ptr.add(i + 3));

            _mm512_storeu_si512(d_ptr.add(i), _mm512_add_epi16(d0, s0));
            _mm512_storeu_si512(d_ptr.add(i + 1), _mm512_add_epi16(d1, s1));
            _mm512_storeu_si512(d_ptr.add(i + 2), _mm512_add_epi16(d2, s2));
            _mm512_storeu_si512(d_ptr.add(i + 3), _mm512_add_epi16(d3, s3));
        }
        i += 4;
    }
}

/// AVX-512BW implementation: 32 × `VPSUBW` (`_mm512_sub_epi16`), 4× unrolled.
///
/// # Safety
/// Caller must ensure `avx512f` and `avx512bw` are supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn lthash_sub_assign_avx512(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    use std::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16};

    let d_ptr = dst.as_mut_ptr() as *mut __m512i;
    let s_ptr = src.as_ptr() as *const __m512i;

    let mut i = 0usize;
    while i < 32 {
        // SAFETY: `i + 3 < 32` keeps all 64-byte vector accesses within 2048 bytes.
        unsafe {
            let d0 = _mm512_loadu_si512(d_ptr.add(i));
            let s0 = _mm512_loadu_si512(s_ptr.add(i));
            let d1 = _mm512_loadu_si512(d_ptr.add(i + 1));
            let s1 = _mm512_loadu_si512(s_ptr.add(i + 1));
            let d2 = _mm512_loadu_si512(d_ptr.add(i + 2));
            let s2 = _mm512_loadu_si512(s_ptr.add(i + 2));
            let d3 = _mm512_loadu_si512(d_ptr.add(i + 3));
            let s3 = _mm512_loadu_si512(s_ptr.add(i + 3));

            _mm512_storeu_si512(d_ptr.add(i), _mm512_sub_epi16(d0, s0));
            _mm512_storeu_si512(d_ptr.add(i + 1), _mm512_sub_epi16(d1, s1));
            _mm512_storeu_si512(d_ptr.add(i + 2), _mm512_sub_epi16(d2, s2));
            _mm512_storeu_si512(d_ptr.add(i + 3), _mm512_sub_epi16(d3, s3));
        }
        i += 4;
    }
}

/// What [`lthash_add_assign`] and [`lthash_sub_assign`] run on this CPU.
#[inline]
pub(crate) fn lthash_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return SimdTier::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return SimdTier::Avx2;
        }
    }
    SimdTier::Scalar
}

/// Runtime-dispatched `LtHash` addition: `dst += src (mod 2^16)`.
#[inline]
pub fn lthash_add_assign(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    // SAFETY: `lthash_backend` only names a tier whose features it detected.
    #[cfg(target_arch = "x86_64")]
    match lthash_backend() {
        SimdTier::Avx512 => return unsafe { lthash_add_assign_avx512(dst, src) },
        SimdTier::Avx2 => return unsafe { lthash_add_assign_avx2(dst, src) },
        _ => {}
    }
    lthash_add_assign_scalar(dst, src);
}

/// Runtime-dispatched `LtHash` subtraction: `dst -= src (mod 2^16)`.
#[inline]
pub fn lthash_sub_assign(dst: &mut [u16; LTHASH_LANES], src: &[u16; LTHASH_LANES]) {
    // SAFETY: `lthash_backend` only names a tier whose features it detected.
    #[cfg(target_arch = "x86_64")]
    match lthash_backend() {
        SimdTier::Avx512 => return unsafe { lthash_sub_assign_avx512(dst, src) },
        SimdTier::Avx2 => return unsafe { lthash_sub_assign_avx2(dst, src) },
        _ => {}
    }
    lthash_sub_assign_scalar(dst, src);
}

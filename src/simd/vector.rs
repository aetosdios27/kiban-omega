//! SIMD Vector & Quantization FastScan Kernels (`AVX2` + `FMA` + `F16C` + `VPSHUFB` + `POPCNT`)
//! with portable scalar reference implementations.
//!
//! Every SIMD kernel is dynamically dispatched via `is_x86_feature_detected!` and
//! verified against its scalar reference in differential tests.

use crate::simd::SimdTier;
#[cfg(target_arch = "x86_64")]
use crate::simd::pocket::prefetch_read;

/// Portable scalar IEEE-754 `f32` to `f16` (binary16) conversion using round-to-nearest-even.
#[inline]
pub fn f32_to_f16_bits_scalar(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 | ((man >> 13) as u16) } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = m & rem_mask;
        let mut frac = m >> shift;
        if rem > half || (rem == half && (frac & 1) != 0) {
            frac += 1;
        }
        return sign | (frac as u16);
    }
    let rem = man & 0x1fff;
    let mut h = (sign as u32) | ((e as u32) << 10) | (man >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1; // round-to-nearest-even; carry into exponent is correct overflow behavior
    }
    h as u16
}

/// Portable scalar IEEE-754 `f16` (binary16) to `f32` conversion.
#[inline]
pub fn f16_bits_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        if man == 0 {
            sign | 0x7f80_0000
        } else {
            // Quiet NaN (matches F16C VCVTPH2PS quieting behavior)
            sign | 0x7fc0_0000 | (man << 13)
        }
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Portable scalar `f32` slice to `f16` bits conversion.
#[inline]
pub fn f32_to_f16_slice_scalar(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f32_to_f16_slice_scalar: slice length mismatch ({} vs {})",
        src.len(),
        dst.len()
    );
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16_bits_scalar(s);
    }
}

/// Portable scalar `f16` bits slice to `f32` slice conversion.
#[inline]
pub fn f16_to_f32_slice_scalar(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f16_to_f32_slice_scalar: slice length mismatch ({} vs {})",
        src.len(),
        dst.len()
    );
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16_bits_to_f32_scalar(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_to_f16_slice_avx2_f16c(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::{
        __m128i, _MM_FROUND_TO_NEAREST_INT, _mm_storeu_si128, _mm256_cvtps_ph, _mm256_loadu_ps,
    };

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let vf = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let vh = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vf);
        unsafe { _mm_storeu_si128(dp.add(i) as *mut __m128i, vh) };
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16_bits_scalar(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_to_f32_slice_avx2_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let vh = unsafe { _mm_loadu_si128(sp.add(i) as *const __m128i) };
        let vf = _mm256_cvtph_ps(vh);
        unsafe { _mm256_storeu_ps(dp.add(i), vf) };
        i += 8;
    }
    while i < n {
        dst[i] = f16_bits_to_f32_scalar(src[i]);
        i += 1;
    }
}

/// Hardware-dispatched `f32` -> `f16` slice conversion (`AVX2 + F16C` + scalar fallback).
#[inline]
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f32_to_f16_slice: slice length mismatch ({} vs {})",
        src.len(),
        dst.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C verified at runtime; equal slice lengths asserted above.
            unsafe { f32_to_f16_slice_avx2_f16c(src, dst) };
            return;
        }
    }
    f32_to_f16_slice_scalar(src, dst);
}

/// Hardware-dispatched `f16` -> `f32` slice conversion (`AVX2 + F16C` + scalar fallback).
#[inline]
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f16_to_f32_slice: slice length mismatch ({} vs {})",
        src.len(),
        dst.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C verified at runtime; equal slice lengths asserted above.
            unsafe { f16_to_f32_slice_avx2_f16c(src, dst) };
            return;
        }
    }
    f16_to_f32_slice_scalar(src, dst);
}

/// Portable scalar dot product between an `f16` bit slice and an `f32` slice.
#[inline]
pub fn dot_f16_f32_scalar(a_f16: &[u16], b_f32: &[f32]) -> f32 {
    assert_eq!(
        a_f16.len(),
        b_f32.len(),
        "dot_f16_f32_scalar: slice length mismatch ({} vs {})",
        a_f16.len(),
        b_f32.len()
    );
    let mut sum = 0.0f32;
    for (&h, &y) in a_f16.iter().zip(b_f32.iter()) {
        sum += f16_bits_to_f32_scalar(h) * y;
    }
    sum
}

/// Portable scalar dot product and squared L2 norm of an `f16` vector:
/// returns `(dot(a_f16, b_f32), dot(a_f16, a_f16))`.
#[inline]
pub fn dot_and_norm_sq_f16_f32_scalar(a_f16: &[u16], b_f32: &[f32]) -> (f32, f32) {
    assert_eq!(
        a_f16.len(),
        b_f32.len(),
        "dot_and_norm_sq_f16_f32_scalar: slice length mismatch ({} vs {})",
        a_f16.len(),
        b_f32.len()
    );
    let mut dot = 0.0f32;
    let mut norm_sq = 0.0f32;
    for (&h, &y) in a_f16.iter().zip(b_f32.iter()) {
        let x = f16_bits_to_f32_scalar(h);
        dot += x * y;
        norm_sq += x * x;
    }
    (dot, norm_sq)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_hadd_ps, _mm256_castps256_ps128, _mm256_extractf128_ps,
    };
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_hadd_ps(sum4, sum4);
    let sum1 = _mm_hadd_ps(sum2, sum2);
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn dot_f16_f32_avx2_f16c(a_f16: &[u16], b_f32: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let n = a_f16.len();
    let ap = a_f16.as_ptr();
    let bp = b_f32.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        let h0 = unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) };
        let va0 = _mm256_cvtph_ps(h0);
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let h1 = unsafe { _mm_loadu_si128(ap.add(i + 8) as *const __m128i) };
        let va1 = _mm256_cvtph_ps(h1);
        let vb1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        let h2 = unsafe { _mm_loadu_si128(ap.add(i + 16) as *const __m128i) };
        let va2 = _mm256_cvtph_ps(h2);
        let vb2 = unsafe { _mm256_loadu_ps(bp.add(i + 16)) };
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        let h3 = unsafe { _mm_loadu_si128(ap.add(i + 24) as *const __m128i) };
        let va3 = _mm256_cvtph_ps(h3);
        let vb3 = unsafe { _mm256_loadu_ps(bp.add(i + 24)) };
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);

        i += 32;
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    while i + 8 <= n {
        let h = unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) };
        let va = _mm256_cvtph_ps(h);
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }

    let mut total = unsafe { hsum256_ps(acc0) };
    while i < n {
        total += f16_bits_to_f32_scalar(a_f16[i]) * b_f32[i];
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn dot_f16_f32_4x_avx2_f16c(
    r0: &[u16],
    r1: &[u16],
    r2: &[u16],
    r3: &[u16],
    q: &[f32],
    next: Option<[*const u16; 4]>,
) -> [f32; 4] {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps,
    };

    let n = q.len();
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let qp = q.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        if let Some(next) = next
            && i.is_multiple_of(32)
        {
            for row in next {
                prefetch_read(row.wrapping_add(i));
            }
        }
        let vq0 = unsafe { _mm256_loadu_ps(qp.add(i)) };
        let v0a = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p0.add(i) as *const __m128i) });
        acc0 = _mm256_fmadd_ps(v0a, vq0, acc0);
        let v1a = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p1.add(i) as *const __m128i) });
        acc1 = _mm256_fmadd_ps(v1a, vq0, acc1);
        let v2a = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p2.add(i) as *const __m128i) });
        acc2 = _mm256_fmadd_ps(v2a, vq0, acc2);
        let v3a = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p3.add(i) as *const __m128i) });
        acc3 = _mm256_fmadd_ps(v3a, vq0, acc3);

        let vq1 = unsafe { _mm256_loadu_ps(qp.add(i + 8)) };
        let v0b = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p0.add(i + 8) as *const __m128i) });
        acc0 = _mm256_fmadd_ps(v0b, vq1, acc0);
        let v1b = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p1.add(i + 8) as *const __m128i) });
        acc1 = _mm256_fmadd_ps(v1b, vq1, acc1);
        let v2b = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p2.add(i + 8) as *const __m128i) });
        acc2 = _mm256_fmadd_ps(v2b, vq1, acc2);
        let v3b = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p3.add(i + 8) as *const __m128i) });
        acc3 = _mm256_fmadd_ps(v3b, vq1, acc3);

        i += 16;
    }

    while i + 8 <= n {
        let vq = unsafe { _mm256_loadu_ps(qp.add(i)) };
        let v0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p0.add(i) as *const __m128i) });
        acc0 = _mm256_fmadd_ps(v0, vq, acc0);
        let v1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p1.add(i) as *const __m128i) });
        acc1 = _mm256_fmadd_ps(v1, vq, acc1);
        let v2 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p2.add(i) as *const __m128i) });
        acc2 = _mm256_fmadd_ps(v2, vq, acc2);
        let v3 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p3.add(i) as *const __m128i) });
        acc3 = _mm256_fmadd_ps(v3, vq, acc3);
        i += 8;
    }

    let mut s0 = unsafe { hsum256_ps(acc0) };
    let mut s1 = unsafe { hsum256_ps(acc1) };
    let mut s2 = unsafe { hsum256_ps(acc2) };
    let mut s3 = unsafe { hsum256_ps(acc3) };

    while i < n {
        let qi = q[i];
        s0 += f16_bits_to_f32_scalar(r0[i]) * qi;
        s1 += f16_bits_to_f32_scalar(r1[i]) * qi;
        s2 += f16_bits_to_f32_scalar(r2[i]) * qi;
        s3 += f16_bits_to_f32_scalar(r3[i]) * qi;
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_and_norm_sq_f16_f32_avx2_f16c(a_f16: &[u16], b_f32: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let n = a_f16.len();
    let ap = a_f16.as_ptr();
    let bp = b_f32.as_ptr();

    let mut dot0 = _mm256_setzero_ps();
    let mut dot1 = _mm256_setzero_ps();
    let mut nsq0 = _mm256_setzero_ps();
    let mut nsq1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let va0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) });
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        dot0 = _mm256_fmadd_ps(va0, vb0, dot0);
        nsq0 = _mm256_fmadd_ps(va0, va0, nsq0);

        let va1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(ap.add(i + 8) as *const __m128i) });
        let vb1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        dot1 = _mm256_fmadd_ps(va1, vb1, dot1);
        nsq1 = _mm256_fmadd_ps(va1, va1, nsq1);

        i += 16;
    }

    dot0 = _mm256_add_ps(dot0, dot1);
    nsq0 = _mm256_add_ps(nsq0, nsq1);

    while i + 8 <= n {
        let va = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) });
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        dot0 = _mm256_fmadd_ps(va, vb, dot0);
        nsq0 = _mm256_fmadd_ps(va, va, nsq0);
        i += 8;
    }

    let mut dot = unsafe { hsum256_ps(dot0) };
    let mut nsq = unsafe { hsum256_ps(nsq0) };

    while i < n {
        let x = f16_bits_to_f32_scalar(a_f16[i]);
        dot += x * b_f32[i];
        nsq += x * x;
        i += 1;
    }
    (dot, nsq)
}

/// Hardware-dispatched `f16` · `f32` dot product (`AVX2 + F16C + FMA` on x86-64, scalar fallback).
#[inline]
pub fn dot_f16_f32(a_f16: &[u16], b_f32: &[f32]) -> f32 {
    assert_eq!(
        a_f16.len(),
        b_f32.len(),
        "dot_f16_f32: slice length mismatch ({} vs {})",
        a_f16.len(),
        b_f32.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2, F16C, and FMA verified at runtime; equal lengths asserted above.
            return unsafe { dot_f16_f32_avx2_f16c(a_f16, b_f32) };
        }
    }
    dot_f16_f32_scalar(a_f16, b_f32)
}

/// Hardware-dispatched 4-row batched `f16` · `f32` dot product (`AVX2 + F16C + FMA` + scalar fallback).
///
/// Reuses `q` in SIMD registers across 4 candidate rows simultaneously.
#[inline]
pub fn dot_f16_f32_4x(
    r0: &[u16],
    r1: &[u16],
    r2: &[u16],
    r3: &[u16],
    q: &[f32],
) -> [f32; 4] {
    let n = q.len();
    assert!(
        r0.len() == n && r1.len() == n && r2.len() == n && r3.len() == n,
        "dot_f16_f32_4x: slice length mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2, F16C, and FMA verified at runtime; all slice lengths asserted above.
            return unsafe { dot_f16_f32_4x_avx2_f16c(r0, r1, r2, r3, q, None) };
        }
    }
    [
        dot_f16_f32_scalar(r0, q),
        dot_f16_f32_scalar(r1, q),
        dot_f16_f32_scalar(r2, q),
        dot_f16_f32_scalar(r3, q),
    ]
}

/// Hardware-dispatched `(dot(a_f16, b_f32), dot(a_f16, a_f16))` in a single pass
/// (`AVX2 + F16C + FMA` + scalar fallback).
#[inline]
pub fn dot_and_norm_sq_f16_f32(a_f16: &[u16], b_f32: &[f32]) -> (f32, f32) {
    assert_eq!(
        a_f16.len(),
        b_f32.len(),
        "dot_and_norm_sq_f16_f32: slice length mismatch ({} vs {})",
        a_f16.len(),
        b_f32.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2, F16C, and FMA verified at runtime; equal lengths asserted above.
            return unsafe { dot_and_norm_sq_f16_f32_avx2_f16c(a_f16, b_f32) };
        }
    }
    dot_and_norm_sq_f16_f32_scalar(a_f16, b_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn batch_dot_f16_f32_indexed_avx2_f16c(
    matrix_f16: &[u16],
    dim: usize,
    row_offsets: &[u32],
    q: &[f32],
    out_scores: &mut [f32],
) {
    let n = row_offsets.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let o0 = row_offsets[i] as usize;
        let o1 = row_offsets[i + 1] as usize;
        let o2 = row_offsets[i + 2] as usize;
        let o3 = row_offsets[i + 3] as usize;
        let r0 = &matrix_f16[o0 * dim..(o0 + 1) * dim];
        let r1 = &matrix_f16[o1 * dim..(o1 + 1) * dim];
        let r2 = &matrix_f16[o2 * dim..(o2 + 1) * dim];
        let r3 = &matrix_f16[o3 * dim..(o3 + 1) * dim];
        // These rows are all over a large matrix, so the next ones are asked for in time.
        let next = row_offsets[i + 4..].first_chunk::<4>();
        let next = next.map(|next| next.map(|o| matrix_f16[o as usize * dim..].as_ptr()));
        let s = unsafe { dot_f16_f32_4x_avx2_f16c(r0, r1, r2, r3, q, next) };
        out_scores[i] = s[0];
        out_scores[i + 1] = s[1];
        out_scores[i + 2] = s[2];
        out_scores[i + 3] = s[3];
        i += 4;
    }
    while i < n {
        let o = row_offsets[i] as usize;
        let r = &matrix_f16[o * dim..(o + 1) * dim];
        out_scores[i] = unsafe { dot_f16_f32_avx2_f16c(r, q) };
        i += 1;
    }
}

/// Scores a list of `row_offsets` into a flat row-major `f16` matrix against `q` with a single
/// runtime SIMD dispatch and 4-row batched `AVX2 + F16C + FMA` accumulation.
pub fn batch_dot_f16_f32_indexed(
    matrix_f16: &[u16],
    dim: usize,
    row_offsets: &[u32],
    q: &[f32],
    out_scores: &mut [f32],
) {
    assert_eq!(q.len(), dim, "batch_dot_f16_f32_indexed: query dim mismatch");
    assert_eq!(
        row_offsets.len(),
        out_scores.len(),
        "batch_dot_f16_f32_indexed: output length mismatch"
    );
    if dim == 0 || row_offsets.is_empty() {
        return;
    }
    let num_rows = matrix_f16.len() / dim;
    for &o in row_offsets {
        assert!(
            (o as usize) < num_rows,
            "batch_dot_f16_f32_indexed: row offset {o} out of bounds ({num_rows})"
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2, F16C, and FMA verified at runtime; all bounds asserted above.
            unsafe {
                batch_dot_f16_f32_indexed_avx2_f16c(matrix_f16, dim, row_offsets, q, out_scores);
            }
            return;
        }
    }
    for (dst, &o) in out_scores.iter_mut().zip(row_offsets.iter()) {
        let base = o as usize * dim;
        *dst = dot_f16_f32_scalar(&matrix_f16[base..base + dim], q);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn batch_dot_f16_f32_contiguous_avx2_f16c(
    matrix_f16: &[u16],
    dim: usize,
    q: &[f32],
    out_scores: &mut [f32],
) {
    let n = out_scores.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let base = i * dim;
        let r0 = &matrix_f16[base..base + dim];
        let r1 = &matrix_f16[base + dim..base + 2 * dim];
        let r2 = &matrix_f16[base + 2 * dim..base + 3 * dim];
        let r3 = &matrix_f16[base + 3 * dim..base + 4 * dim];
        let s = unsafe { dot_f16_f32_4x_avx2_f16c(r0, r1, r2, r3, q, None) };
        out_scores[i] = s[0];
        out_scores[i + 1] = s[1];
        out_scores[i + 2] = s[2];
        out_scores[i + 3] = s[3];
        i += 4;
    }
    while i < n {
        let base = i * dim;
        out_scores[i] = unsafe { dot_f16_f32_avx2_f16c(&matrix_f16[base..base + dim], q) };
        i += 1;
    }
}

/// Scores `out_scores.len()` contiguous rows of a flat `f16` matrix against `q` with a single
/// runtime SIMD dispatch and 4-row batched `AVX2 + F16C + FMA` accumulation.
pub fn batch_dot_f16_f32_contiguous(
    matrix_f16: &[u16],
    dim: usize,
    q: &[f32],
    out_scores: &mut [f32],
) {
    assert_eq!(
        q.len(),
        dim,
        "batch_dot_f16_f32_contiguous: query dim mismatch"
    );
    let n = out_scores.len();
    assert!(
        matrix_f16.len() >= n.saturating_mul(dim),
        "batch_dot_f16_f32_contiguous: matrix too short"
    );
    if dim == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2, F16C, and FMA verified at runtime; bounds asserted above.
            unsafe {
                batch_dot_f16_f32_contiguous_avx2_f16c(matrix_f16, dim, q, out_scores);
            }
            return;
        }
    }
    for (i, dst) in out_scores.iter_mut().enumerate() {
        let base = i * dim;
        *dst = dot_f16_f32_scalar(&matrix_f16[base..base + dim], q);
    }
}

/// Portable scalar dot product over `f32` slices.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32_scalar: slice length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_hadd_ps, _mm256_add_ps, _mm256_castps256_ps128,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps,
    };

    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= n {
        let va0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }

    let lo = _mm256_castps256_ps128(acc0);
    let hi = _mm256_extractf128_ps::<1>(acc0);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_hadd_ps(sum4, sum4);
    let sum1 = _mm_hadd_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(sum1);

    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// What [`dot_f32`] runs on this CPU.
#[inline]
pub(crate) fn dot_f32_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return SimdTier::Avx2;
    }
    SimdTier::Scalar
}

/// Hardware-dispatched `f32` dot product (`AVX2 + FMA` on x86-64, scalar fallback).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32: slice length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if dot_f32_backend() == SimdTier::Avx2 {
            // SAFETY: AVX2 and FMA verified by `dot_f32_backend`, and
            // `a.len() == b.len()` is asserted above in all build profiles.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Portable scalar asymmetric 1-bit sign dot product:
/// `sum_{i=0..d} (if bit_i == 1 { +q[i] } else { -q[i] })`.
///
/// Used by Stage-2 QJL residual scoring (`sign(P_qjl * r) · (P_qjl * y)`).
#[inline]
pub fn qjl_asymmetric_dot_scalar(sign_bits: &[u64], q: &[f32]) -> f32 {
    let required_words = q.len().div_ceil(64);
    assert!(
        sign_bits.len() >= required_words,
        "qjl_asymmetric_dot_scalar: sign_bits too short ({} words < {} required for len {})",
        sign_bits.len(),
        required_words,
        q.len()
    );
    let mut acc = 0.0f32;
    let mut idx = 0usize;
    for &word in sign_bits {
        let mut w = word;
        let end = (idx + 64).min(q.len());
        while idx < end {
            let v = q[idx];
            acc += if (w & 1) != 0 { v } else { -v };
            w >>= 1;
            idx += 1;
        }
    }
    acc
}

/// Portable scalar binary XOR + POPCNT inner product for 1-bit sketches:
/// returns `d - 2 * hamming_distance(a, b)`, i.e. `sum_i (+1 if equal else -1)`.
#[inline]
pub fn binary_popcnt_dot_scalar(a: &[u64], b: &[u64], dim: usize) -> i32 {
    assert_eq!(
        a.len(),
        b.len(),
        "binary_popcnt_dot_scalar: slice length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    let mut diff = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff += (x ^ y).count_ones();
    }
    (dim as i32) - 2 * (diff as i32)
}

/// Asymmetric 1-bit sign dot product using AVX2 sign-bit XOR on `f32` lanes.
///
/// Computes `sum_i (bit_i ? +q[i] : -q[i])` by blending/XORing the IEEE-754 sign bit
/// of 8 `f32`s per cycle with zero branches.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn qjl_asymmetric_dot_avx2(sign_bits: &[u64], q: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_hadd_ps, _mm256_add_ps, _mm256_and_si256,
        _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_extractf128_ps,
        _mm256_loadu_ps, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_setzero_ps,
        _mm256_setzero_si256, _mm256_xor_ps,
    };

    let n = q.len();
    let qp = q.as_ptr();
    let bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zero_i = _mm256_setzero_si256();
    let sign_mask = _mm256_set1_epi32(i32::MIN); // 0x8000_0000

    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;

    for &word in sign_bits {
        let mut w = word;
        let mut chunk = 0usize;
        while chunk < 8 && i + 8 <= n {
            let byte = (w & 0xFF) as i32;
            let bvec = _mm256_set1_epi32(byte);
            // Non-zero where bit is 1, zero where bit is 0
            let masked = _mm256_and_si256(bvec, bit_masks);
            // 0xFFFF_FFFF where bit == 0 (need to flip sign), 0 where bit == 1
            let is_zero = _mm256_cmpeq_epi32(masked, zero_i);
            let flip = _mm256_castsi256_ps(_mm256_and_si256(is_zero, sign_mask));
            let vq = unsafe { _mm256_loadu_ps(qp.add(i)) };
            let signed_q = _mm256_xor_ps(vq, flip);
            acc = _mm256_add_ps(acc, signed_q);
            w >>= 8;
            i += 8;
            chunk += 1;
        }
    }

    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_hadd_ps(sum4, sum4);
    let sum1 = _mm_hadd_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(sum1);

    // Tail (if n not divisible by 8)
    while i < n {
        let bit = (sign_bits[i >> 6] >> (i & 63)) & 1;
        total += if bit != 0 { q[i] } else { -q[i] };
        i += 1;
    }
    total
}

/// Hardware-dispatched asymmetric 1-bit QJL dot product (`AVX2` + scalar fallback).
#[inline]
pub fn qjl_asymmetric_dot(sign_bits: &[u64], q: &[f32]) -> f32 {
    let required_words = q.len().div_ceil(64);
    assert!(
        sign_bits.len() >= required_words,
        "qjl_asymmetric_dot: sign_bits too short ({} words < {} required for len {})",
        sign_bits.len(),
        required_words,
        q.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime, and `sign_bits.len() >= q.len().div_ceil(64)`
            // is asserted above in all build profiles.
            return unsafe { qjl_asymmetric_dot_avx2(sign_bits, q) };
        }
    }
    qjl_asymmetric_dot_scalar(sign_bits, q)
}

/// Portable scalar 4-bit LUT FastScan accumulator for a block of 32 vectors.
///
/// - `packed_codes`: `num_groups` groups of 32 bytes each. Each byte `b` at offset
///   `g * 32 + v` holds two 4-bit codes for vector `v ∈ 0..32`:
///   - low nibble (`b & 0x0F`): code for coordinate `2*g`
///   - high nibble (`b >> 4`): code for coordinate `2*g + 1`
/// - `luts`: `2 * num_groups` lookup tables of 16 `u8` entries each (`luts[2*g]` for
///   low nibble, `luts[2*g + 1]` for high nibble).
/// - `out`: 32 `u16` accumulators (zeroed and filled with exact sums for the 32 vectors).
#[inline]
pub fn fastscan_4bit_lut_32_scalar(
    packed_codes: &[u8],
    luts: &[[u8; 16]],
    out: &mut [u16; 32],
) {
    assert_eq!(
        luts.len() % 2,
        0,
        "fastscan_4bit_lut_32_scalar: luts length ({}) must be even",
        luts.len()
    );
    let num_groups = luts.len() / 2;
    assert_eq!(
        packed_codes.len(),
        num_groups * 32,
        "fastscan_4bit_lut_32_scalar: packed_codes length ({}) != num_groups * 32 ({})",
        packed_codes.len(),
        num_groups * 32
    );
    *out = [0u16; 32];
    for g in 0..num_groups {
        let lut_lo = &luts[2 * g];
        let lut_hi = &luts[2 * g + 1];
        let base = g * 32;
        for v in 0..32 {
            let b = packed_codes[base + v];
            let lo = (b & 0x0F) as usize;
            let hi = (b >> 4) as usize;
            out[v] = out[v]
                .wrapping_add(lut_lo[lo] as u16)
                .wrapping_add(lut_hi[hi] as u16);
        }
    }
}

/// AVX2 `VPSHUFB` 4-bit LUT FastScan kernel, 100% bit-identical to
/// [`fastscan_4bit_lut_32_scalar`].
///
/// Two table lookups give 32 bytes each, one per vector, and 32 `u16` sums do not fit in one
/// register. Widening every lookup would take most of the time. Instead `both` adds pairs of bytes
/// as if they were one `u16`, so it ends up with the sum of the low ones plus 256 times that of the
/// high ones, and `high` adds the high ones alone. All of it is modulo 2^16, like the sums.
///
/// # Safety
/// Caller must ensure AVX2 is available, `luts.len()` is even and
/// `packed_codes.len() == (luts.len() / 2) * 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fastscan_4bit_lut_32_avx2(packed_codes: &[u8], luts: &[[u8; 16]], out: &mut [u16; 32]) {
    use std::arch::x86_64::*;

    let low_mask = _mm256_set1_epi8(0x0F);
    let mut both = _mm256_setzero_si256();
    let mut high = _mm256_setzero_si256();
    for (codes, lut) in packed_codes.as_chunks::<32>().0.iter().zip(luts.as_chunks::<2>().0) {
        // SAFETY: 32 bytes are there to read.
        let codes = unsafe { _mm256_loadu_si256(codes.as_ptr().cast()) };
        let lo_nib = _mm256_and_si256(codes, low_mask);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), low_mask);
        let res0 = _mm256_shuffle_epi8(table_avx2(&lut[0]), lo_nib);
        let res1 = _mm256_shuffle_epi8(table_avx2(&lut[1]), hi_nib);
        both = _mm256_add_epi16(both, res0);
        both = _mm256_add_epi16(both, res1);
        high = _mm256_add_epi16(high, _mm256_srli_epi16::<8>(res0));
        high = _mm256_add_epi16(high, _mm256_srli_epi16::<8>(res1));
    }
    both_and_high_avx2(both, high, out);
}

/// A table for both halves of a register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn table_avx2(lut: &[u8; 16]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: 16 bytes are there to read.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) })
}

/// The 32 sums, if every `u16` of `both` is the one of an even vector plus 256 times that of the
/// next, and those of `high` are the ones of the odd vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn both_and_high_avx2(
    both: std::arch::x86_64::__m256i,
    high: std::arch::x86_64::__m256i,
    out: &mut [u16; 32],
) {
    use std::arch::x86_64::*;
    let low = _mm256_sub_epi16(both, _mm256_slli_epi16::<8>(high));
    // `low` has vectors 0, 2, .. and `high` 1, 3, .., the first 16 in the lower half of both.
    let a = _mm256_unpacklo_epi16(low, high);
    let b = _mm256_unpackhi_epi16(low, high);
    // SAFETY: `out` is 64 bytes.
    unsafe {
        let out: *mut __m256i = out.as_mut_ptr().cast();
        _mm256_storeu_si256(out, _mm256_permute2x128_si256::<0x20>(a, b));
        _mm256_storeu_si256(out.add(1), _mm256_permute2x128_si256::<0x31>(a, b));
    }
}

/// Defines [`fastscan_4bit_small_lut_32`] for a kind of CPU. `$upper` gets the upper 4 bits of
/// every byte.
#[cfg(target_arch = "x86_64")]
macro_rules! fastscan_4bit_small_lut_32 {
    ($name:ident, $features:literal, $upper:expr) => {
        #[target_feature(enable = $features)]
        fn $name(packed_codes: &[u8], next: &[u8], luts: &[[u8; 16]], out: &mut [u16; 32]) {
            use std::arch::x86_64::*;
            let lower = |codes| _mm256_and_si256(codes, _mm256_set1_epi8(0x0F));
            let upper = $upper;
            let mut both = _mm256_setzero_si256();
            let mut high = _mm256_setzero_si256();
            let (rows, rest) = packed_codes.as_chunks::<32>().0.as_chunks::<4>();
            let rows = rows.iter().map(|four| &four[..]).chain([rest]);
            for (i, (rows, luts)) in rows.zip(luts.chunks(8)).enumerate() {
                prefetch_read(next.as_ptr().wrapping_add(i * 128));
                prefetch_read(next.as_ptr().wrapping_add(i * 128 + 64));
                let mut sum = _mm256_setzero_si256();
                for (row, lut) in rows.iter().zip(luts.as_chunks::<2>().0) {
                    // SAFETY: 32 bytes are there to read.
                    let codes = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
                    let a = _mm256_shuffle_epi8(table_avx2(&lut[0]), lower(codes));
                    let b = _mm256_shuffle_epi8(table_avx2(&lut[1]), upper(codes));
                    sum = _mm256_add_epi8(sum, _mm256_add_epi8(a, b));
                }
                both = _mm256_add_epi16(both, sum);
                high = _mm256_add_epi16(high, _mm256_srli_epi16::<8>(sum));
            }
            both_and_high_avx2(both, high, out);
        }
    };
}

#[cfg(target_arch = "x86_64")]
fastscan_4bit_small_lut_32!(fastscan_4bit_small_lut_32_avx2, "avx2", |codes| {
    _mm256_and_si256(_mm256_srli_epi16::<4>(codes), _mm256_set1_epi8(0x0F))
});
#[cfg(target_arch = "x86_64")]
fastscan_4bit_small_lut_32!(fastscan_4bit_small_lut_32_gfni, "avx2,gfni", |codes| {
    // A matrix that moves the upper 4 bits down and has nothing for the others.
    _mm256_gf2p8affine_epi64_epi8::<0>(codes, _mm256_set1_epi64x(0x1020_4080_0000_0000))
});

/// What [`fastscan_4bit_small_lut_32`] runs on this CPU.
#[inline]
pub(crate) fn fastscan_backend() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return if std::arch::is_x86_feature_detected!("gfni") {
            SimdTier::Avx2Gfni
        } else {
            SimdTier::Avx2
        };
    }
    SimdTier::Scalar
}

/// [`fastscan_4bit_lut_32`] for tables with so small entries that those for one vector from eight
/// tables in a row, starting at a multiple of eight, never add up to more than 255. Most of the
/// adding is done with bytes then. It also has the CPU fetch the codes it will be called with
/// `next`.
#[inline]
pub(crate) fn fastscan_4bit_small_lut_32(
    packed_codes: &[u8],
    next: &[u8],
    luts: &[[u8; 16]],
    out: &mut [u16; 32],
) {
    assert_eq!(packed_codes.len(), luts.len() * 16, "fastscan_4bit_small_lut_32: 32 codes of two halves");
    assert!(luts.len().is_multiple_of(2), "fastscan_4bit_small_lut_32: 32 codes of two halves");
    // SAFETY: `fastscan_backend` only names a tier whose features it detected.
    #[cfg(target_arch = "x86_64")]
    match fastscan_backend() {
        SimdTier::Avx2Gfni => {
            return unsafe { fastscan_4bit_small_lut_32_gfni(packed_codes, next, luts, out) };
        }
        SimdTier::Avx2 => {
            return unsafe { fastscan_4bit_small_lut_32_avx2(packed_codes, next, luts, out) };
        }
        _ => {}
    }
    fastscan_4bit_lut_32_scalar(packed_codes, luts, out);
}

/// Portable reference of [`fastscan_scores_32`].
pub fn fastscan_scores_32_scalar(
    sums: &[u16; 32],
    [offset, scale]: [f32; 2],
    [times, plus]: [&[f32; 32]; 2],
    min: f32,
    scores: &mut [f32; 32],
) -> u32 {
    let mut above = 0;
    for i in 0..32 {
        scores[i] = (offset + sums[i] as f32 * scale) * times[i] + plus[i];
        above |= u32::from(scores[i] > min) << i;
    }
    above
}

/// # Safety
/// Caller must ensure AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fastscan_scores_32_avx2(
    sums: &[u16; 32],
    [offset, scale]: [f32; 2],
    [times, plus]: [&[f32; 32]; 2],
    min: f32,
    scores: &mut [f32; 32],
) -> u32 {
    use std::arch::x86_64::*;
    let mut above = 0;
    for i in 0..4 {
        // SAFETY: all of the arrays have 32 elements.
        unsafe {
            let sums = _mm256_cvtepu16_epi32(_mm_loadu_si128(sums.as_ptr().add(i * 8).cast()));
            let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(sums), _mm256_set1_ps(scale));
            let unit = _mm256_add_ps(_mm256_set1_ps(offset), scaled);
            let product = _mm256_mul_ps(unit, _mm256_loadu_ps(times.as_ptr().add(i * 8)));
            let score = _mm256_add_ps(product, _mm256_loadu_ps(plus.as_ptr().add(i * 8)));
            _mm256_storeu_ps(scores.as_mut_ptr().add(i * 8), score);
            let over = _mm256_cmp_ps::<_CMP_GT_OQ>(score, _mm256_set1_ps(min));
            above |= (_mm256_movemask_ps(over) as u32) << (i * 8);
        }
    }
    above
}

/// Turns the sums from [`fastscan_4bit_lut_32`] into scores, `(offset + sum * scale) * times + plus`,
/// and returns which of them are above `min`: bit `i` is for vector `i`.
#[inline]
pub fn fastscan_scores_32(
    sums: &[u16; 32],
    offset_and_scale: [f32; 2],
    times_and_plus: [&[f32; 32]; 2],
    min: f32,
    scores: &mut [f32; 32],
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime.
        return unsafe { fastscan_scores_32_avx2(sums, offset_and_scale, times_and_plus, min, scores) };
    }
    fastscan_scores_32_scalar(sums, offset_and_scale, times_and_plus, min, scores)
}

/// Portable reference of [`sum_2bit_codes_32`].
pub fn sum_2bit_codes_32_scalar(codes: &[u8], lanes: u32, [small, large]: [f32; 2], sums: &mut [f32]) {
    for (row, sums) in codes.as_chunks::<32>().0.iter().zip(sums.as_chunks_mut::<4>().0) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let set = |bit: usize| {
                let is_set = |lane: &usize| lanes >> lane & 1 == 1 && row[*lane] >> bit & 1 == 1;
                (0..32).filter(is_set).count() as i32
            };
            let (low, high) = (set(i * 2), set(i * 2 + 1));
            let all = lanes.count_ones() as i32;
            *sum = (high + low - all) as f32 * large + (high - low) as f32 * small;
        }
    }
}

/// # Safety
/// Caller must ensure AVX2 and POPCNT are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn sum_2bit_codes_32_avx2(codes: &[u8], lanes: u32, [small, large]: [f32; 2], sums: &mut [f32]) {
    use std::arch::x86_64::*;
    let all = lanes.count_ones() as i32;
    for (row, sums) in codes.as_chunks::<32>().0.iter().zip(sums.as_chunks_mut::<4>().0) {
        // SAFETY: 32 bytes are there to read.
        let row = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
        // How many of the lanes have a bit, which has to be the highest of every byte.
        let count = |row: __m256i| (_mm256_movemask_epi8(row) as u32 & lanes).count_ones() as i32;
        let set = [
            count(_mm256_slli_epi16::<7>(row)),
            count(_mm256_slli_epi16::<6>(row)),
            count(_mm256_slli_epi16::<5>(row)),
            count(_mm256_slli_epi16::<4>(row)),
            count(_mm256_slli_epi16::<3>(row)),
            count(_mm256_slli_epi16::<2>(row)),
            count(_mm256_slli_epi16::<1>(row)),
            count(row),
        ];
        for (sum, &[low, high]) in sums.iter_mut().zip(set.as_chunks::<2>().0) {
            *sum = (high + low - all) as f32 * large + (high - low) as f32 * small;
        }
    }
}

/// Adds up the 2-bit codes of some of 32 vectors, coordinate by coordinate. The codes 0 to 3 are
/// `-large`, `-small`, `small` and `large`. They are packed like those of [`fastscan_4bit_lut_32`],
/// and bit `i` of `lanes` says whether vector `i` counts.
pub fn sum_2bit_codes_32(codes: &[u8], lanes: u32, small_and_large: [f32; 2], sums: &mut [f32]) {
    assert_eq!(codes.len(), sums.len() * 8, "sum_2bit_codes_32: a byte per vector and 4 sums");
    assert!(codes.len().is_multiple_of(32), "sum_2bit_codes_32: 32 vectors");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt") {
        // SAFETY: AVX2 and POPCNT verified at runtime.
        return unsafe { sum_2bit_codes_32_avx2(codes, lanes, small_and_large, sums) };
    }
    sum_2bit_codes_32_scalar(codes, lanes, small_and_large, sums);
}

/// Hardware-dispatched 4-bit LUT FastScan over 32 vectors (`AVX2 VPSHUFB` + scalar fallback).
#[inline]
pub fn fastscan_4bit_lut_32(packed_codes: &[u8], luts: &[[u8; 16]], out: &mut [u16; 32]) {
    assert_eq!(
        luts.len() % 2,
        0,
        "fastscan_4bit_lut_32: luts length ({}) must be even",
        luts.len()
    );
    let num_groups = luts.len() / 2;
    assert_eq!(
        packed_codes.len(),
        num_groups * 32,
        "fastscan_4bit_lut_32: packed_codes length ({}) != num_groups * 32 ({})",
        packed_codes.len(),
        num_groups * 32
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime, and `luts.len()` evenness and
            // `packed_codes.len() == (luts.len() / 2) * 32` are asserted above
            // in all build profiles.
            unsafe { fastscan_4bit_lut_32_avx2(packed_codes, luts, out) };
            return;
        }
    }
    fastscan_4bit_lut_32_scalar(packed_codes, luts, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    #[test]
    fn differential_dot_f32_and_qjl_and_fastscan_avx2_vs_scalar() {
        let mut rng = Rng(0xD1FF_51AD_9999_1111);

        // 1. dot_f32 differential
        for &len in &[1usize, 7, 8, 15, 16, 31, 384, 512, 768, 1024] {
            let a: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let s = dot_f32_scalar(&a, &b);
            let h = dot_f32(&a, &b);
            assert!(
                (s - h).abs() < 1e-3,
                "dot_f32 mismatch len={len}: scalar={s} simd={h}"
            );
        }

        // 2. qjl_asymmetric_dot differential
        for &len in &[1usize, 7, 8, 63, 64, 512, 1024] {
            let words = len.div_ceil(64);
            let bits: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
            let q: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let s = qjl_asymmetric_dot_scalar(&bits, &q);
            let h = qjl_asymmetric_dot(&bits, &q);
            assert!(
                (s - h).abs() < 1e-3,
                "qjl_asymmetric_dot mismatch len={len}: scalar={s} simd={h}"
            );
        }

        // 3. fastscan_4bit_lut_32 bit-exact differential, also where the sums overflow
        for (groups, max) in [(1usize, 120), (4, 120), (16, 256), (64, 256), (256, 120), (600, 256)] {
            let codes: Vec<u8> = (0..groups * 32)
                .map(|_| (rng.next_u64() & 0xFF) as u8)
                .collect();
            let luts: Vec<[u8; 16]> = (0..groups * 2)
                .map(|_| std::array::from_fn(|_| (rng.next_u64() % max) as u8))
                .collect();
            let mut out_scalar = [0u16; 32];
            let mut out_simd = [0u16; 32];
            fastscan_4bit_lut_32_scalar(&codes, &luts, &mut out_scalar);
            fastscan_4bit_lut_32(&codes, &luts, &mut out_simd);
            assert_eq!(
                out_scalar, out_simd,
                "fastscan_4bit_lut_32 bit mismatch at groups={groups}"
            );
            // The same with small tables, whichever way the CPU could do it. The largest sums that
            // still fit into a byte have to come out right too.
            let small = |rng: &mut Rng, most: u8| -> Vec<[u8; 16]> {
                (0..groups * 2).map(|_| std::array::from_fn(|_| (rng.next_u64() % (most as u64 + 1)) as u8)).collect()
            };
            let mut full = small(&mut rng, 31);
            for (i, lut) in full.iter_mut().enumerate() {
                *lut = [if i % 8 == 0 { 255 - 7 * 31 } else { 31 }; 16];
            }
            for luts in [small(&mut rng, 31), small(&mut rng, 3), full] {
                fastscan_4bit_lut_32_scalar(&codes, &luts, &mut out_scalar);
                for next in [&codes[..], &[]] {
                    fastscan_4bit_small_lut_32(&codes, next, &luts, &mut out_simd);
                    assert_eq!(out_scalar, out_simd);
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2") {
                        out_simd = [0; 32];
                        // SAFETY: AVX2 is there.
                        unsafe { fastscan_4bit_small_lut_32_avx2(&codes, next, &luts, &mut out_simd) };
                        assert_eq!(out_scalar, out_simd);
                    }
                }
            }

            // 4. fastscan_scores_32 bit-exact differential
            let times = std::array::from_fn(|i| if i == 7 { f32::NAN } else { rng.next_f32() });
            let plus = std::array::from_fn(|_| rng.next_f32());
            let line = [rng.next_f32(), rng.next_f32() * 1e-3];
            for min in [f32::NEG_INFINITY, 0.0, rng.next_f32(), f32::INFINITY] {
                let (mut a, mut b) = ([0.0; 32], [0.0; 32]);
                let above = fastscan_scores_32_scalar(&out_scalar, line, [&times, &plus], min, &mut a);
                assert_eq!(fastscan_scores_32(&out_simd, line, [&times, &plus], min, &mut b), above);
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn differential_sum_2bit_codes_vs_scalar() {
        let mut rng = Rng(0x5C0D_E55C_0DE5_0001);
        for groups in [1, 2, 48, 192] {
            let codes: Vec<u8> = (0..groups * 32).map(|_| rng.next_u64() as u8).collect();
            for lanes in [0, 1, 1 << 31, 0xFFFF, rng.next_u64() as u32, u32::MAX] {
                let (mut a, mut b) = (vec![1.0; groups * 4], vec![2.0; groups * 4]);
                sum_2bit_codes_32_scalar(&codes, lanes, [0.45, 1.51], &mut a);
                sum_2bit_codes_32(&codes, lanes, [0.45, 1.51], &mut b);
                assert_eq!(a, b);
                for (i, sum) in a.iter().enumerate() {
                    let of = |lane: usize| {
                        [-1.51, -0.45, 0.45, 1.51][(codes[i / 4 * 32 + lane] >> (i % 4 * 2) & 3) as usize]
                    };
                    let slow: f32 = (0..32).filter(|lane| lanes >> lane & 1 == 1).map(of).sum();
                    assert!((sum - slow).abs() < 1e-4, "{sum} {slow}");
                }
            }
        }
    }

    #[test]
    fn exhaustive_f16_to_f32_and_differential_f32_to_f16_vs_scalar() {
        // 1. Exhaustive check over all 65,536 possible u16 half-precision bit patterns.
        let all_u16: Vec<u16> = (0..=u16::MAX).collect();
        let mut out_simd = vec![0.0f32; all_u16.len()];
        let mut out_scalar = vec![0.0f32; all_u16.len()];
        f16_to_f32_slice(&all_u16, &mut out_simd);
        f16_to_f32_slice_scalar(&all_u16, &mut out_scalar);
        for (idx, (&s, &h)) in out_scalar.iter().zip(out_simd.iter()).enumerate() {
            if s.is_nan() {
                assert!(h.is_nan(), "NaN mismatch for u16=0x{idx:04x}");
            } else {
                assert_eq!(
                    s.to_bits(),
                    h.to_bits(),
                    "f16_to_f32 bit mismatch for u16=0x{idx:04x}: scalar={s} (0x{:08x}) simd={h} (0x{:08x})",
                    s.to_bits(),
                    h.to_bits()
                );
            }
        }

        // 2. Differential f32 -> f16 on edge values + random vectors across multiple lengths.
        let mut special = vec![
            0.0f32, -0.0, 1.0, -1.0, 0.5, -2.5, 0.1, 65504.0, -65504.0, 65520.0, 1e9, -1e9,
            6.103_515_6e-5, 5.960_464_5e-8, 2.980_232_2e-8, 1e-7, -1e-7, 1e-10,
            f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
            // Exact half-way tie cases (round-to-nearest-even):
            1.0 + 2.0f32.powi(-11),
            1.0 + 3.0 * 2.0f32.powi(-11),
        ];
        let mut rng = Rng(0xF16C_ABCD_1234_5678);
        for _ in 0..777 {
            special.push(rng.next_f32() * 100.0);
        }
        let mut h_simd = vec![0u16; special.len()];
        let mut h_scalar = vec![0u16; special.len()];
        f32_to_f16_slice(&special, &mut h_simd);
        f32_to_f16_slice_scalar(&special, &mut h_scalar);
        for (i, (&x, (&s, &h))) in special
            .iter()
            .zip(h_scalar.iter().zip(h_simd.iter()))
            .enumerate()
        {
            if x.is_nan() {
                assert!(
                    f16_bits_to_f32_scalar(h).is_nan(),
                    "f32_to_f16 NaN mismatch at {i}"
                );
            } else {
                assert_eq!(
                    s, h,
                    "f32_to_f16 bit mismatch at {i} for {x} (0x{:08x}): scalar=0x{s:04x} simd=0x{h:04x}",
                    x.to_bits()
                );
            }
        }
    }

    #[test]
    fn differential_f16_dot_kernels_vs_scalar() {
        let mut rng = Rng(0xF16C_D075_CAFE_BEEF);
        for &len in &[0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 384, 512, 768, 1024] {
            let q: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let rows_f32: Vec<Vec<f32>> = (0..9)
                .map(|_| (0..len).map(|_| rng.next_f32()).collect())
                .collect();
            let mut matrix_f16 = vec![0u16; 9 * len];
            for (r, vf) in rows_f32.iter().enumerate() {
                f32_to_f16_slice(vf, &mut matrix_f16[r * len..(r + 1) * len]);
            }

            // Single-row dot_f16_f32 and dot_and_norm_sq_f16_f32
            for r in 0..9 {
                let row = &matrix_f16[r * len..(r + 1) * len];
                let ds = dot_f16_f32_scalar(row, &q);
                let dh = dot_f16_f32(row, &q);
                assert!(
                    (ds - dh).abs() < 1e-3,
                    "dot_f16_f32 mismatch len={len} r={r}: scalar={ds} simd={dh}"
                );
                let (ns_dot, ns_sq) = dot_and_norm_sq_f16_f32_scalar(row, &q);
                let (nh_dot, nh_sq) = dot_and_norm_sq_f16_f32(row, &q);
                assert!(
                    (ns_dot - nh_dot).abs() < 1e-3 && (ns_sq - nh_sq).abs() < 1e-3,
                    "dot_and_norm_sq mismatch len={len} r={r}: scalar=({ns_dot},{ns_sq}) simd=({nh_dot},{nh_sq})"
                );
            }

            // 4-row batched dot_f16_f32_4x
            let r0 = &matrix_f16[0..len];
            let r1 = &matrix_f16[len..2 * len];
            let r2 = &matrix_f16[2 * len..3 * len];
            let r3 = &matrix_f16[3 * len..4 * len];
            let d4 = dot_f16_f32_4x(r0, r1, r2, r3, &q);
            for (k, row) in [r0, r1, r2, r3].iter().enumerate() {
                let ds = dot_f16_f32_scalar(row, &q);
                assert!(
                    (ds - d4[k]).abs() < 1e-3,
                    "dot_f16_f32_4x mismatch len={len} k={k}: scalar={ds} simd={}",
                    d4[k]
                );
            }

            // Contiguous batch kernel (9 rows = 2*4 + 1 tail)
            let mut out_contig = vec![0.0f32; 9];
            batch_dot_f16_f32_contiguous(&matrix_f16, len, &q, &mut out_contig);
            for (r, &got) in out_contig.iter().enumerate() {
                let ds = dot_f16_f32_scalar(&matrix_f16[r * len..(r + 1) * len], &q);
                assert!(
                    (ds - got).abs() < 1e-3,
                    "batch_dot_f16_f32_contiguous mismatch len={len} r={r}: scalar={ds} simd={got}"
                );
            }

            // Indexed batch kernel (out-of-order row offsets, 7 rows = 4 + 3 tail)
            let offsets = [8u32, 0, 5, 2, 7, 1, 4];
            let mut out_idx = vec![0.0f32; offsets.len()];
            batch_dot_f16_f32_indexed(&matrix_f16, len, &offsets, &q, &mut out_idx);
            for (&off, &got) in offsets.iter().zip(out_idx.iter()) {
                let r = off as usize;
                let ds = dot_f16_f32_scalar(&matrix_f16[r * len..(r + 1) * len], &q);
                assert!(
                    (ds - got).abs() < 1e-3,
                    "batch_dot_f16_f32_indexed mismatch len={len} off={off}: scalar={ds} simd={got}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "slice length mismatch")]
    fn dot_f16_f32_panics_on_mismatched_lengths() {
        let a = vec![0u16; 32];
        let b = vec![1.0f32; 16];
        let _ = dot_f16_f32(&a, &b);
    }

    #[test]
    #[should_panic(expected = "slice length mismatch")]
    fn dot_f32_panics_on_mismatched_lengths() {
        let a = vec![1.0f32; 32];
        let b = vec![1.0f32; 16];
        let _ = dot_f32(&a, &b);
    }

    #[test]
    #[should_panic(expected = "slice length mismatch")]
    fn dot_f32_scalar_panics_on_mismatched_lengths() {
        let a = vec![1.0f32; 8];
        let b = vec![1.0f32; 7];
        let _ = dot_f32_scalar(&a, &b);
    }

    #[test]
    #[should_panic(expected = "sign_bits too short")]
    fn qjl_asymmetric_dot_panics_on_short_sign_bits() {
        let sign_bits = [0u64; 1];
        let q = vec![1.0f32; 128];
        let _ = qjl_asymmetric_dot(&sign_bits, &q);
    }

    #[test]
    #[should_panic(expected = "sign_bits too short")]
    fn qjl_asymmetric_dot_scalar_panics_on_short_sign_bits() {
        let sign_bits = [0u64; 1];
        let q = vec![1.0f32; 65];
        let _ = qjl_asymmetric_dot_scalar(&sign_bits, &q);
    }

    #[test]
    #[should_panic(expected = "slice length mismatch")]
    fn binary_popcnt_dot_scalar_panics_on_mismatched_lengths() {
        let a = [0u64; 4];
        let b = [0u64; 3];
        let _ = binary_popcnt_dot_scalar(&a, &b, 256);
    }

    #[test]
    #[should_panic(expected = "packed_codes length")]
    fn fastscan_4bit_lut_32_panics_on_mismatched_codes_len() {
        let codes = vec![0u8; 32];
        let luts = vec![[0u8; 16]; 4]; // 2 groups => requires 64 bytes
        let mut out = [0u16; 32];
        fastscan_4bit_lut_32(&codes, &luts, &mut out);
    }

    #[test]
    #[should_panic(expected = "must be even")]
    fn fastscan_4bit_lut_32_panics_on_odd_luts_len() {
        let codes = vec![0u8; 32];
        let luts = vec![[0u8; 16]; 3];
        let mut out = [0u16; 32];
        fastscan_4bit_lut_32(&codes, &luts, &mut out);
    }

    #[test]
    #[should_panic(expected = "packed_codes length")]
    fn fastscan_4bit_lut_32_scalar_panics_on_mismatched_codes_len() {
        let codes = vec![0u8; 31];
        let luts = vec![[0u8; 16]; 2];
        let mut out = [0u16; 32];
        fastscan_4bit_lut_32_scalar(&codes, &luts, &mut out);
    }
}

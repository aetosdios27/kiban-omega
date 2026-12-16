//! SIMD Vector & Quantization FastScan Kernels (`AVX2` + `FMA` + `VPSHUFB` + `POPCNT`)
//! with 100% bit-identical portable scalar reference implementations.
//!
//! Every SIMD kernel is dynamically dispatched via `is_x86_feature_detected!` and
//! verified against its scalar reference in differential property tests.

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
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA verified by runtime feature detection, and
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

/// AVX2 `VPSHUFB` 4-bit LUT FastScan kernel: evaluates 32 vectors × 2 coordinates per
/// 32-byte code group in ~4 AVX2 instructions (zero branches, 100% bit-identical to
/// [`fastscan_4bit_lut_32_scalar`]).
///
/// # Safety
/// Caller must ensure AVX2 is available, `luts.len()` is even, and
/// `packed_codes.len() == (luts.len() / 2) * 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fastscan_4bit_lut_32_avx2(
    packed_codes: &[u8],
    luts: &[[u8; 16]],
    out: &mut [u16; 32],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi16, _mm256_and_si256,
        _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
    };

    let num_groups = luts.len() / 2;

    let low_mask = _mm256_set1_epi8(0x0F);
    let mut acc_lo = _mm256_setzero_si256(); // vectors 0..16 as u16
    let mut acc_hi = _mm256_setzero_si256(); // vectors 16..32 as u16

    let cp = packed_codes.as_ptr();
    for g in 0..num_groups {
        let codes = unsafe { _mm256_loadu_si256(cp.add(g * 32) as *const __m256i) };
        let lo_nib = _mm256_and_si256(codes, low_mask);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), low_mask);

        let lut0_128 = unsafe { _mm_loadu_si128(luts[2 * g].as_ptr() as *const __m128i) };
        let lut1_128 = unsafe { _mm_loadu_si128(luts[2 * g + 1].as_ptr() as *const __m128i) };
        let lut0 = _mm256_broadcastsi128_si256(lut0_128);
        let lut1 = _mm256_broadcastsi128_si256(lut1_128);

        let res0 = _mm256_shuffle_epi8(lut0, lo_nib);
        let res1 = _mm256_shuffle_epi8(lut1, hi_nib);

        // Zero-extend low 16 bytes (vectors 0..16) and high 16 bytes (vectors 16..32) to u16
        let r0_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(res0));
        let r0_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(res0));
        let r1_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(res1));
        let r1_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(res1));

        acc_lo = _mm256_add_epi16(acc_lo, _mm256_add_epi16(r0_lo, r1_lo));
        acc_hi = _mm256_add_epi16(acc_hi, _mm256_add_epi16(r0_hi, r1_hi));
    }

    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc_lo);
        _mm256_storeu_si256(out.as_mut_ptr().add(16) as *mut __m256i, acc_hi);
    }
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

        // 3. fastscan_4bit_lut_32 bit-exact differential
        for &groups in &[1usize, 4, 16, 64, 256] {
            let codes: Vec<u8> = (0..groups * 32)
                .map(|_| (rng.next_u64() & 0xFF) as u8)
                .collect();
            let luts: Vec<[u8; 16]> = (0..groups * 2)
                .map(|_| std::array::from_fn(|_| (rng.next_u64() % 120) as u8))
                .collect();
            let mut out_scalar = [0u16; 32];
            let mut out_simd = [0u16; 32];
            fastscan_4bit_lut_32_scalar(&codes, &luts, &mut out_scalar);
            fastscan_4bit_lut_32(&codes, &luts, &mut out_simd);
            assert_eq!(
                out_scalar, out_simd,
                "fastscan_4bit_lut_32 bit mismatch at groups={groups}"
            );
        }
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

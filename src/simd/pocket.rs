//! SIMD fingerprint probe for 64-byte Transport Pockets (8 × `u8` fingerprints).
//!
//! Portable scalar reference + SSE2/AVX2 (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`)
//! with 100% bit-exact differential equivalence.

/// Portable scalar reference: returns an 8-bit mask where bit `i` is 1 iff `fps[i] == target`.
#[inline]
pub fn probe_fp8_scalar(fps: &[u8; 8], target: u8) -> u8 {
    let mut mask = 0u8;
    for (i, &b) in fps.iter().enumerate() {
        if b == target {
            mask |= 1u8 << i;
        }
    }
    mask
}

/// x86-64 SSE2/AVX2 8-byte parallel fingerprint compare (`pcmpeqb` + `pmovmskb`).
///
/// # Safety
/// Caller must ensure `sse2` is supported (guaranteed on all x86-64 CPUs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn probe_fp8_sse2(fps: &[u8; 8], target: u8) -> u8 {
    use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_cvtsi64_si128, _mm_movemask_epi8, _mm_set1_epi8};

    let raw = i64::from_le_bytes(*fps);
    let v = _mm_cvtsi64_si128(raw);
    let t = _mm_set1_epi8(target as i8);
    let eq = _mm_cmpeq_epi8(v, t);
    (_mm_movemask_epi8(eq) & 0xFF) as u8
}

/// Runtime-dispatched 8-slot fingerprint probe returning an 8-bit match mask.
#[inline]
pub fn probe_fp8(fps: &[u8; 8], target: u8) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: `sse2` verified at runtime.
            return unsafe { probe_fp8_sse2(fps, target) };
        }
    }
    probe_fp8_scalar(fps, target)
}

/// Software prefetch hint into L1 cache (`_mm_prefetch(_MM_HINT_T0)` on x86-64,
/// `prfm pldl1keep` on aarch64). A no-op on other architectures.
#[inline(always)]
pub fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        // SAFETY: `_MM_HINT_T0` is a valid prefetch hint on x86-64.
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        // SAFETY: a prefetch hint never faults, even for null or dangling pointers.
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = ptr;
    }
}

#[cfg(test)]
mod tests {
    use super::prefetch_read;

    #[test]
    fn prefetch_read_accepts_valid_null_and_dangling_pointers() {
        let value = 42u64;
        prefetch_read(&value as *const u64);
        prefetch_read(std::ptr::null::<u64>());
        prefetch_read(std::ptr::NonNull::<u64>::dangling().as_ptr());
    }
}

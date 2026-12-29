//! Runtime-dispatched SIMD kernels with 100% bit-identical scalar references.
//!
//! Every kernel provides:
//! - A portable scalar reference implementation (`*_scalar`).
//! - Hardware-specialized x86-64 implementations (`AVX2`, `AVX2+GFNI`, `AVX-512`).
//! - Clean runtime dispatch via `is_x86_feature_detected!`.
//! - Differential property tests proving exact bit-for-bit equivalence across all tiers.

pub mod bitweaving;
pub mod gf256;
pub mod lthash;
pub mod pocket;
pub mod secret_scan;
pub(crate) mod select;
pub mod vector;

#[cfg(test)]
mod tests;

/// Detected hardware SIMD capability tier on the current CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdTier {
    Scalar,
    Avx2,
    Avx2Gfni,
    Avx512,
    Avx512Gfni,
}

impl SimdTier {
    /// Detects the highest supported SIMD tier at runtime.
    #[inline]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx512 = std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw");
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let gfni = std::arch::is_x86_feature_detected!("gfni");

            if avx512 && gfni {
                Self::Avx512Gfni
            } else if avx512 {
                Self::Avx512
            } else if avx2 && gfni {
                Self::Avx2Gfni
            } else if avx2 {
                Self::Avx2
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::Scalar
        }
    }

    /// Human-readable label for telemetry and benchmark logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx2Gfni => "avx2+gfni",
            Self::Avx512 => "avx512",
            Self::Avx512Gfni => "avx512+gfni",
        }
    }
}

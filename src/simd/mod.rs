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
pub mod manifest;
pub mod pocket;
pub mod secret_scan;
pub(crate) mod select;
pub mod vector;

#[cfg(test)]
mod tests;

// One definition and one detection for the whole crate.
pub use crate::hardware::SimdTier;

//! Part B (B5 & B6) — Succinct & Cascaded Index Structures:
//! - B5: Elias-Fano monotone locators with BMI2 `PDEP`/`TZCNT` + scalar fallback
//! - B6: Fractional cascading across `L` sorted levels (`O(log n + L)` seek)

pub mod elias_fano;
pub mod fractional_cascading;
pub mod fusion_node;
pub mod ptrhash;

#[cfg(test)]
mod tests;

pub use elias_fano::{EliasFano, select1_in_word, select1_in_word_scalar};
pub use fractional_cascading::FractionalCascade;
pub use fusion_node::{FusionIndex, FusionNode16, pext_u64, pext_u64_scalar};
pub use ptrhash::PtrHash;

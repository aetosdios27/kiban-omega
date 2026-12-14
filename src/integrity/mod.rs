//! Layer F + Part B (B11) — Algebraic Integrity (`LtHash`, `CRC32C` Combine over `GF(2)`,
//! Paired Compaction Proofs, and `GF(2^64)` Power-Sum Syndrome Diffing).

pub mod crc_combine;
pub mod lthash;
pub mod syndrome_diff;

pub use crc_combine::{CompactionFault, CompactionProof, crc32c_combine};
pub use lthash::LtHash;
pub use syndrome_diff::SyndromeSketch;

//! Part B (B1 & B2) — Read-Path Filters & Level Oracles:
//! - B1: Monkey Lagrangian-optimal per-level filter bit allocation (`BlockedBloom`)
//! - B2: Chucky-style unified cuckoo level oracle with Huffman-coded level IDs

pub mod binary_fuse;
pub mod chucky;
pub mod monkey;

#[cfg(test)]
mod tests;

pub use binary_fuse::BinaryFuse8;
pub use chucky::ChuckyOracle;
pub use monkey::{BlockedBloom, MultiLevelFilter, monkey_allocate_bits, uniform_allocate_bits};

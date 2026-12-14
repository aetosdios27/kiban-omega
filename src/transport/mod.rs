//! Layer B + Part B (B4) — Branchless Eytzinger Static Search & 1D Optimal
//! Transport Index + 64-Byte Cache-Line-Isomorphic Transport Pockets.

pub mod eytzinger;
pub mod pockets;

#[cfg(test)]
mod tests;

pub use eytzinger::EytzingerIndex;
pub use pockets::{POCKET_SLOTS, TransportIndex, TransportPocket};

//! Part A (A4) + Layer D — Self-Locating Minted IDs & Append-Only Value Manifold.
//!
//! When the engine mints a key (`put_new(value) -> MemoryId`), the 128-bit ID
//! directly encodes `(epoch, arena_id, offset, len_class, check_bits)`.
//! `get(MemoryId)` bypasses the ordered index completely (0 index bytes/key
//! beyond a tiny cache-resident per-epoch arena remap table for GC relocation).

pub mod arena;
pub mod dedup;
pub mod disk_arena;
pub mod memory_id;
pub(crate) mod scratch;

#[cfg(test)]
mod tests;

pub use arena::{GRANULE_SIZE, GcStats, ManifoldError, ValueManifold};
pub use dedup::{DedupHandle, DedupManifold, DedupStats, MAX_DELTA_DEPTH, WriteKind};
pub use disk_arena::{PUNCH_BLOCK_SIZE, PunchHoleArena};
pub use memory_id::{MemoryId, fast_crc32};

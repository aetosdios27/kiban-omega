//! Part A (A1) + Layer D — Multi-Lane WAL, Light-Cone Commit (`DurabilityToken`,
//! `durable_frontier`, `wait_durable`, `output_gate`), and `GF(2^8)` Torn-Sector
//! Parity Self-Healing.

pub mod backend;
pub mod checkpoint;
pub(crate) mod clean_marker;
pub mod cold_segments;
pub mod engine;
pub mod frame;
pub mod live_keys;
#[cfg(target_os = "linux")]
pub mod uring_backend;

pub use backend::{FileBackend, StorageBackend};
pub use checkpoint::{
    CHECKPOINT_FILENAME, CHECKPOINT_VERSION, CheckpointHeader, CheckpointMeta,
    LaneCheckpointMeta, LoadedCheckpoint, SectionBlob, SectionDesc, SectionKind,
};
pub use engine::{
    CausalTokenVec, ColdCompactStats, Durability, DurabilityToken, DurableFrontier, GateWaitStats,
    L0_LANE, MAX_CAUSAL_LANES, RecoveredState, WalConfig, WalEngine,
};
pub use frame::{FRAME_SIZE, MAX_RECORD_BYTES, PARITY_STRIPE_K, WalOp, WalRecord};
pub use live_keys::{LiveKeyMap, LiveKeyMapStats};
#[cfg(target_os = "linux")]
pub use uring_backend::{IoUringBackend, UringMode};

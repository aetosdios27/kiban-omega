//! Phase V1 — Online Zero-Training Vector Quantization (`FWHT` + `TurboQuant` + `QJL` + Extended `RaBitQ`).

pub mod fwht;
pub mod turboquant;

pub use fwht::{RandomHadamardRotation, fwht_in_place};
pub use turboquant::{PreparedQuery, TurboQuantConfig, TurboQuantIndex, VectorHit};

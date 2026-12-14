//! Part A (A2 & A3) — Query Crystals (homomorphic incremental views) and
//! Time-Invariant Decay Ranking.

pub mod decay;
pub mod registry;
pub mod views;

#[cfg(test)]
mod tests;

pub use decay::{
    DecayNamespace, DecayTopK, RankKey, decode_f64_ordered, encode_f64_ordered, naive_decay_topk,
};
pub use registry::{BaseEntry, CrystalRegistry};
pub use views::{
    CountCrystal, CountSummary, Crystal, CrystalWrite, LatestPerFieldCrystal,
    LatestPerFieldSummary, MaxByCrystal, SeenSetCrystal, TopKCrystal, TopKItem, TopKSummary,
};

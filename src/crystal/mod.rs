//! Part A (A2 & A3) — Query Crystals (homomorphic incremental views) and
//! Time-Invariant Decay Ranking.

pub mod decay;
pub mod registry;
pub mod tropical_decay;
pub mod views;

#[cfg(test)]
mod tests;

pub use decay::{
    DecayNamespace, DecayTopK, DecayTopKEntry, RankKey, decode_f64_ordered, encode_f64_ordered,
    naive_decay_topk,
};
pub use registry::{BaseEntry, CrystalMask, CrystalRegistry, PrefixCrystals};
pub use tropical_decay::{
    DecayLine, KineticTopK, TropicalDecayIndex, TropicalUpperEnvelope, brute_force_top_k,
};
pub use views::{
    CountCrystal, CountSummary, Crystal, CrystalWrite, InlineKey, LatestPerFieldCrystal,
    LatestPerFieldSummary, MaxByCrystal, SeenSetCrystal, TopKCrystal, TopKItem, TopKSummary,
};

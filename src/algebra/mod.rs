//! Layer A — Algebraic Concurrency & State.
//!
//! Lifts database state and metadata into join-semilattices `(S, ⊔, ⊥)` and
//! Galois connections `α(c1 ⊔ c2) == α(c1) ⊔ α(c2)`, paired with lock-free
//! `HlcStamp` total ordering, `TopKLattice<K>` prefix summaries, and
//! `SealedHorizon` for lock-free linearizable snapshots.

pub mod cow_branch;
pub mod hlc;
pub mod horizon;
pub mod lattice;
pub mod seqlock;
pub mod topk;

pub use cow_branch::{
    BranchEntry, CloneDiff, CloneDiffError, CowMemoryStore, MergeReceipt, ShadowClone,
    diff_clones_iblt, reconcile_clones,
};
pub use hlc::{CoreHlc, HlcStamp};
pub use horizon::{SealedHorizon, SnapshotGuard};
pub use lattice::{
    BloomSummary, ConcreteKeySet, GaloisConnection, JoinSemilattice, KeyInterval, KeySetGalois,
    KeySetSummary, PrefixBitmask,
};
pub use seqlock::AtomicSeqlock;
pub(crate) use seqlock::SeqlockTable;
pub use topk::{TopKEntry, TopKLattice, ValueLocator};

#[cfg(test)]
mod tests;

//! Phase V2 — Frontier Sparse, Associative Graph & Multi-Vector Retrieval Primitives:
//! - [`seismic`]: BM25 text search, scored eight postings at a time
//! - [`hipporag_ppr`]: HippoRAG-2 (ICML '25) Sparse Personalized PageRank for multi-hop recall
//! - [`muvera`]: MUVERA (NeurIPS '24) Fixed-Dimensional Encoding collapsing multi-vector MaxSim

pub mod anchor_verify;
#[cfg(feature = "experimental")]
pub mod deflation;
pub mod hipporag_ppr;
#[cfg(feature = "experimental")]
pub mod hopfield;
pub mod kernel_feedback;
#[cfg(feature = "experimental")]
pub mod muvera;
pub(crate) mod names;
pub(crate) mod scope;
pub mod seismic;
pub mod session_burst;
#[cfg(feature = "experimental")]
pub mod sheaf;
mod stem;

pub use anchor_verify::{
    AbstentionDecision, AnchorSession, AnchorVerifier, ConstraintSchema, PredicateRule, Reason,
    VerificationOutcome, cascade_abstain,
};
#[cfg(feature = "experimental")]
pub use deflation::{
    DeflatedHit, DeflationConfig, NegatedQuery, deflate_rerank_ids, deflate_select,
    householder_reflect, negate_concepts, orthonormalize_basis, project_out_subspace,
};
pub use hipporag_ppr::{HippoRagGraph, PprHit, extract_entities};
#[cfg(feature = "experimental")]
pub use hopfield::{
    AttractorResult, HopfieldConfig, HopfieldHit, HopfieldSearchOutcome, hopfield_converge,
    hopfield_energy, hopfield_rerank, hopfield_update, normalized_hopfield_energy,
    synthesize_attractor_prototype,
};
pub use kernel_feedback::{
    FeedbackReceipt, KernelFeedbackConfig, KernelFeedbackMemory, ReceiptCodecError,
};
#[cfg(feature = "experimental")]
pub use muvera::{MuveraConfig, MuveraEncoder, exact_maxsim};
pub use seismic::{SeismicIndex, SparseHit, tokenize};
pub use session_burst::{
    ArtifactMeta, ScoredSession, SessionSegmenter, SessionUnit, TypedCoverageConfig,
    adaptive_prefix_k, compose_hybrid_result, effective_rank_k_eff, expand_sessions,
    partition_by_boundary, score_sessions_rrf, select_typed_coverage_prefix,
};
#[cfg(feature = "experimental")]
pub use sheaf::{
    CellularSheaf, ContradictionReport, EdgeConflict, FrustratedCycle, RestrictionMap, SheafEdge,
};

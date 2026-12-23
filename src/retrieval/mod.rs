//! Phase V2 — Frontier Sparse, Associative Graph & Multi-Vector Retrieval Primitives:
//! - [`seismic`]: Seismic (SIGIR '24) Block-Summary Sparse Index over B5 Elias-Fano
//! - [`hipporag_ppr`]: HippoRAG-2 (ICML '25) Sparse Personalized PageRank for multi-hop recall
//! - [`muvera`]: MUVERA (NeurIPS '24) Fixed-Dimensional Encoding collapsing multi-vector MaxSim

pub mod anchor_verify;
pub mod deflation;
pub mod hipporag_ppr;
pub mod hopfield;
pub mod kernel_feedback;
pub mod muvera;
pub mod seismic;
pub mod session_burst;
pub mod sheaf;
mod stem;

pub use anchor_verify::{
    AbstentionDecision, AnchorSession, AnchorVerifier, ConstraintSchema, PredicateRule, Reason,
    VerificationOutcome, cascade_abstain,
};
pub use deflation::{
    DeflatedHit, DeflationConfig, NegatedQuery, deflate_rerank_ids, deflate_select,
    householder_reflect, negate_concepts, orthonormalize_basis, project_out_subspace,
};
pub use hipporag_ppr::{HippoRagGraph, PprHit, extract_entities};
pub use hopfield::{
    AttractorResult, HopfieldConfig, HopfieldHit, HopfieldSearchOutcome, hopfield_converge,
    hopfield_energy, hopfield_rerank, hopfield_update, normalized_hopfield_energy,
    synthesize_attractor_prototype,
};
pub use kernel_feedback::{
    FeedbackReceipt, KernelFeedbackConfig, KernelFeedbackMemory, ReceiptCodecError,
};
pub use muvera::{MuveraConfig, MuveraEncoder, exact_maxsim};
pub use seismic::{SEISMIC_BLOCK_SIZE, SeismicIndex, SeismicStats, SparseHit, tokenize};
pub use session_burst::{
    ArtifactMeta, ScoredSession, SessionSegmenter, SessionUnit, TypedCoverageConfig,
    adaptive_prefix_k, compose_hybrid_result, effective_rank_k_eff, expand_sessions,
    partition_by_boundary, score_sessions_rrf, select_typed_coverage_prefix,
};
pub use sheaf::{
    CellularSheaf, ContradictionReport, EdgeConflict, FrustratedCycle, RestrictionMap, SheafEdge,
};

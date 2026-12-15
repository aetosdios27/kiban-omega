//! Phase V2 — Frontier Sparse, Associative Graph & Multi-Vector Retrieval Primitives:
//! - [`seismic`]: Seismic (SIGIR '24) Block-Summary Sparse Index over B5 Elias-Fano
//! - [`hipporag_ppr`]: HippoRAG-2 (ICML '25) Sparse Personalized PageRank for multi-hop recall
//! - [`muvera`]: MUVERA (NeurIPS '24) Fixed-Dimensional Encoding collapsing multi-vector MaxSim

pub mod hipporag_ppr;
pub mod muvera;
pub mod seismic;

pub use hipporag_ppr::{HippoRagGraph, PprHit, extract_entities};
pub use muvera::{MuveraConfig, MuveraEncoder, exact_maxsim};
pub use seismic::{SEISMIC_BLOCK_SIZE, SeismicIndex, SeismicStats, SparseHit, tokenize};

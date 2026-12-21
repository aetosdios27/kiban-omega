//! Kiban-Ω (`kiban-omega`): an algebraic, hardware-co-designed embedded
//! ordered byte-key/byte-value storage engine.

pub mod algebra;
pub mod cognitive;
pub mod compaction;
pub mod compress;
pub mod crystal;
pub mod db;
pub mod exec;
pub mod filter;
pub mod governor;
pub mod index;
pub mod integrity;
pub mod maintenance;
pub mod manifold;
pub mod retrieval;
pub mod sched;
pub mod sim;
pub mod simd;
pub mod transport;
pub mod vector;
pub mod wal;

//! Layer G + Part B (B8) — 16-Way Stackless Coroutine Prefetch Pipeline &
//! Sort-then-Sweep Batch Gets (Radix Sort + Galloping Sweep).

pub mod pipeline;
pub mod prefetch_markov;

#[cfg(test)]
mod tests;

pub use pipeline::{
    PIPELINE_WIDTH, batch_galloping_sweep_u64, batch_transport_pipelined, radix_sort_pairs_u64,
};
pub use prefetch_markov::{AccessClass, MarkovPrefetcher};

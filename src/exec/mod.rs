//! Layer G + Part B (B8) — 16-Way Stackless Coroutine Prefetch Pipeline &
//! Sort-then-Sweep Batch Gets (Radix Sort + Galloping Sweep).

pub mod pipeline;

#[cfg(test)]
mod tests;

pub use pipeline::{
    PIPELINE_WIDTH, batch_galloping_sweep_u64, batch_transport_pipelined, radix_sort_pairs_u64,
};

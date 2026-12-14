//! Part B (B9) — Garsia-Wachs Optimal Alphabetic Compaction Planner.

pub mod garsia_wachs;

#[cfg(test)]
mod tests;

pub use garsia_wachs::{
    AlphabeticTree, CompactionPolicy, MergePlan, RunMeta, SimCompactionStats, garsia_wachs_plan,
    optimal_alphabetic_dp, pick_kway_merge,
};

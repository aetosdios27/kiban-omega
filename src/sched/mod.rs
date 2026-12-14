//! Part B (B10) — Pollaczek-Khinchine-Sliced Background I/O Priority Scheduler.

pub mod pk_io;

#[cfg(test)]
mod tests;

pub use pk_io::{PkIoScheduler, SliceStats};

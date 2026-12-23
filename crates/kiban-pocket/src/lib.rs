//! Hot L0 engine: one-cacheline quotiented pockets with epoch-journalled group commit.
//!
//! # How a write commits
//! 1. A session announces the current epoch `e`, then moves the key's 16-byte slot
//!    with one 128-bit CAS, stamping `e` into it.
//! 2. The CAS returned the old state, so the session knows whether it was the first to
//!    touch this key in `e`. If so it appends `(slot, old state)` to its own journal.
//! 3. The committer moves the epoch to `e + 1`, waits out sessions still in `e`, and
//!    encodes the final value of each journalled slot, once per key however often and
//!    from however many threads it was written.
//! 4. The log writer puts the record on disk while the next epochs are being filled.
//!
//! # Invariants
//! * **Epoch order = slot order.** A session in `e` that meets a slot stamped `e + 1`
//!   changes nothing and re-announces. So the epochs along one key's history never
//!   decrease, and the state after each epoch is a consistent cut.
//! * **Stamps do not alias.** They are finite, so a slot untouched for exactly one
//!   period would look "already touched". The committer sweeps old ones away in time.
//! * **The journal is exact.** The last value of a key in `e` is either still in its
//!   slot, or is the pre-image journalled by its first toucher in `e + 1`.
//! * **Epoch `e + 2` never starts before `e` is off the per-thread journals**, so two
//!   journals per session suffice.
//! * **A block is reused only two epochs after it was replaced**, when no reader can
//!   hold it and it has been logged.
//!
//! `pocket` has the slot format, `maint` table replacement, scans and checkpoints,
//! `log` the files and `io` the log writer.
//!
//! x86-64 Linux with AVX2 and CMPXCHG16B only.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(unsafe_op_in_unsafe_fn)]

mod arena;
mod engine;
pub mod format;
mod gather;
#[doc(hidden)]
pub mod hash;
mod io;
pub mod log;
mod maint;
mod order;
mod pace;
mod pocket;
mod region;
mod session;

pub use arena::MAX_BLOCK;
pub use engine::{Config, Engine, Error, Stats};
pub use log::Tail;
pub use maint::{Cursor, LiveIter};
#[doc(hidden)]
pub use region::{Big, Plain};
pub use session::{Batch, BatchSize, Entries, Entry, Found, Op, Session, Swapped};

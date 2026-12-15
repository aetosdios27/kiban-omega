//! Part B (B3) — Order-Preserving Key Compression (HOPE / Alphabetic Hu-Tucker style).
//!
//! Guarantees `a < b  <=>  enc(a) < enc(b)` under plain `memcmp` for all
//! arbitrary byte slices (empty keys, shared prefixes, 0x00/0xFF, non-ASCII).

pub mod hope;
pub mod lang_codec;
pub mod sieve_cache;

#[cfg(test)]
mod tests;

pub use hope::HopeEncoder;
pub use lang_codec::{AdaptiveBlockCodec, BlockCodecKind, LangCodec, lz_decode, lz_encode};
pub use sieve_cache::SieveCache;

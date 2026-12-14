//! Join-Semilattice `(S, ⊔, ⊥)` and Galois Connection `α(c1 ⊔ c2) == α(c1) ⊔ α(c2)`.

use std::collections::BTreeSet;

/// A bounded Join-Semilattice `(S, ⊔, ⊥)`.
///
/// Implementations must satisfy for all `a, b, c`:
/// - **Associativity:** `(a ⊔ b) ⊔ c == a ⊔ (b ⊔ c)`
/// - **Commutativity:** `a ⊔ b == b ⊔ a`
/// - **Idempotence:**   `a ⊔ a == a`
/// - **Identity:**      `a ⊔ ⊥ == a`
pub trait JoinSemilattice: Clone + PartialEq {
    /// Bottom element `⊥` (identity for `join`).
    fn bottom() -> Self;

    /// Least upper bound `self ⊔ other`.
    fn join(&self, other: &Self) -> Self;

    /// In-place join `self = self ⊔ other`.
    #[inline]
    fn join_assign(&mut self, other: &Self) {
        *self = self.join(other);
    }

    /// Partial order check `self ⊑ other` iff `self ⊔ other == other`.
    #[inline]
    fn leq(&self, other: &Self) -> bool {
        self.join(other) == *other
    }
}

/// A Galois Connection between a concrete semilattice `C` and an abstract
/// metadata semilattice `A`.
///
/// The abstraction map `α: C -> A` must be a join-semilattice homomorphism:
/// - `α(⊥_C) == ⊥_A`
/// - `α(c1 ⊔ c2) == α(c1) ⊔ α(c2)`
///
/// This guarantees that metadata summaries (key intervals, prefix bitmasks,
/// Bloom summaries, transport histograms) can be merged purely in `A` via
/// SIMD `OR`/`min`/`max` without ever touching concrete keys.
pub trait GaloisConnection<C: JoinSemilattice, A: JoinSemilattice> {
    /// Abstraction map `α: C -> A`.
    fn alpha(concrete: &C) -> A;

    /// Soundness check: `α(concrete) ⊑ abstract_val`.
    #[inline]
    fn is_sound(concrete: &C, abstract_val: &A) -> bool {
        Self::alpha(concrete).leq(abstract_val)
    }
}

/// Abstract min/max byte-key interval lattice.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum KeyInterval {
    #[default]
    Empty,
    Bounds {
        min: Vec<u8>,
        max: Vec<u8>,
    },
}

impl KeyInterval {
    /// Creates a singleton interval `[k, k]`.
    #[inline]
    pub fn singleton(key: &[u8]) -> Self {
        let v = key.to_vec();
        Self::Bounds {
            min: v.clone(),
            max: v,
        }
    }

    /// Returns `true` if `key` falls within `[min, max]`.
    #[inline]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        match self {
            Self::Empty => false,
            Self::Bounds { min, max } => key >= min.as_slice() && key <= max.as_slice(),
        }
    }
}

impl JoinSemilattice for KeyInterval {
    #[inline]
    fn bottom() -> Self {
        Self::Empty
    }

    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x.clone(),
            (
                Self::Bounds { min: lmin, max: lmax },
                Self::Bounds { min: rmin, max: rmax },
            ) => Self::Bounds {
                min: if lmin <= rmin {
                    lmin.clone()
                } else {
                    rmin.clone()
                },
                max: if lmax >= rmax {
                    lmax.clone()
                } else {
                    rmax.clone()
                },
            },
        }
    }
}

/// 256-bit leading-byte prefix presence bitmask (`join` = bitwise OR).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C, align(32))]
pub struct PrefixBitmask {
    pub words: [u64; 4],
}

impl PrefixBitmask {
    /// Sets the bit corresponding to the first byte of `key` (or bit 0 if empty).
    #[inline]
    pub fn insert_key(&mut self, key: &[u8]) {
        let byte = key.first().copied().unwrap_or(0) as usize;
        self.words[byte >> 6] |= 1u64 << (byte & 63);
    }

    /// Returns `true` if a key with the same first byte may be present.
    #[inline]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        let byte = key.first().copied().unwrap_or(0) as usize;
        (self.words[byte >> 6] & (1u64 << (byte & 63))) != 0
    }
}

impl JoinSemilattice for PrefixBitmask {
    #[inline]
    fn bottom() -> Self {
        Self { words: [0; 4] }
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self {
            words: [
                self.words[0] | other.words[0],
                self.words[1] | other.words[1],
                self.words[2] | other.words[2],
                self.words[3] | other.words[3],
            ],
        }
    }

    #[inline]
    fn join_assign(&mut self, other: &Self) {
        for i in 0..4 {
            self.words[i] |= other.words[i];
        }
    }
}

/// Fixed-width Bloom summary lattice (`join` = bitwise OR).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BloomSummary<const WORDS: usize> {
    pub bits: [u64; WORDS],
}

impl<const WORDS: usize> Default for BloomSummary<WORDS> {
    fn default() -> Self {
        Self { bits: [0; WORDS] }
    }
}

impl<const WORDS: usize> BloomSummary<WORDS> {
    #[inline]
    fn hash_pair(key: &[u8]) -> (u64, u64) {
        // Fast FNV-1a + SplitMix64 mixing (zero external deps, deterministic).
        let mut h1: u64 = 0xcbf29ce484222325;
        let mut h2: u64 = 0x9e3779b97f4a7c15;
        for &b in key {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 = h2.wrapping_add(b as u64).wrapping_mul(0xbf58476d1ce4e5b9);
            h2 ^= h2 >> 31;
        }
        h1 ^= h1 >> 30;
        h1 = h1.wrapping_mul(0xbf58476d1ce4e5b9);
        h1 ^= h1 >> 27;
        h1 = h1.wrapping_mul(0x94d049bb133111eb);
        h1 ^= h1 >> 31;
        (h1, h2 | 1)
    }

    /// Inserts a key using 3 Kirsch-Mitzenmacher probes.
    #[inline]
    pub fn insert_key(&mut self, key: &[u8]) {
        if WORDS == 0 {
            return;
        }
        let total_bits = (WORDS * 64) as u64;
        let (h1, h2) = Self::hash_pair(key);
        for i in 0..3u64 {
            let bit = h1.wrapping_add(i.wrapping_mul(h2)) % total_bits;
            self.bits[(bit >> 6) as usize] |= 1u64 << (bit & 63);
        }
    }

    /// Returns `true` if `key` may be present.
    #[inline]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        if WORDS == 0 {
            return true;
        }
        let total_bits = (WORDS * 64) as u64;
        let (h1, h2) = Self::hash_pair(key);
        for i in 0..3u64 {
            let bit = h1.wrapping_add(i.wrapping_mul(h2)) % total_bits;
            if (self.bits[(bit >> 6) as usize] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
        true
    }
}

impl<const WORDS: usize> JoinSemilattice for BloomSummary<WORDS> {
    #[inline]
    fn bottom() -> Self {
        Self { bits: [0; WORDS] }
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        let mut out = [0u64; WORDS];
        for i in 0..WORDS {
            out[i] = self.bits[i] | other.bits[i];
        }
        Self { bits: out }
    }

    #[inline]
    fn join_assign(&mut self, other: &Self) {
        for i in 0..WORDS {
            self.bits[i] |= other.bits[i];
        }
    }
}

/// Product abstract metadata lattice combining interval, prefix bitmask, and Bloom filter.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct KeySetSummary {
    pub interval: KeyInterval,
    pub prefix_mask: PrefixBitmask,
    pub bloom: BloomSummary<4>,
}

impl KeySetSummary {
    /// Conservative membership test across all three abstract domains.
    #[inline]
    pub fn may_contain(&self, key: &[u8]) -> bool {
        self.interval.may_contain(key)
            && self.prefix_mask.may_contain(key)
            && self.bloom.may_contain(key)
    }
}

impl JoinSemilattice for KeySetSummary {
    fn bottom() -> Self {
        Self {
            interval: KeyInterval::bottom(),
            prefix_mask: PrefixBitmask::bottom(),
            bloom: BloomSummary::bottom(),
        }
    }

    fn join(&self, other: &Self) -> Self {
        Self {
            interval: self.interval.join(&other.interval),
            prefix_mask: self.prefix_mask.join(&other.prefix_mask),
            bloom: self.bloom.join(&other.bloom),
        }
    }

    fn join_assign(&mut self, other: &Self) {
        self.interval.join_assign(&other.interval);
        self.prefix_mask.join_assign(&other.prefix_mask);
        self.bloom.join_assign(&other.bloom);
    }
}

/// Concrete set of byte keys (join = set union).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ConcreteKeySet {
    pub keys: BTreeSet<Vec<u8>>,
}

impl ConcreteKeySet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: Vec<u8>) {
        self.keys.insert(key);
    }
}

impl JoinSemilattice for ConcreteKeySet {
    fn bottom() -> Self {
        Self {
            keys: BTreeSet::new(),
        }
    }

    fn join(&self, other: &Self) -> Self {
        let mut keys = self.keys.clone();
        keys.extend(other.keys.iter().cloned());
        Self { keys }
    }

    fn join_assign(&mut self, other: &Self) {
        self.keys.extend(other.keys.iter().cloned());
    }
}

/// Galois connection `ConcreteKeySet <-> KeySetSummary`.
pub struct KeySetGalois;

impl GaloisConnection<ConcreteKeySet, KeySetSummary> for KeySetGalois {
    fn alpha(concrete: &ConcreteKeySet) -> KeySetSummary {
        let mut summary = KeySetSummary::bottom();
        if let (Some(min), Some(max)) = (concrete.keys.first(), concrete.keys.last()) {
            summary.interval = KeyInterval::Bounds {
                min: min.clone(),
                max: max.clone(),
            };
        }
        for key in &concrete.keys {
            summary.prefix_mask.insert_key(key);
            summary.bloom.insert_key(key);
        }
        summary
    }
}

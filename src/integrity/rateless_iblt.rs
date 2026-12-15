//! Layer F — Rateless Invertible Bloom Lookup Tables (Rateless IBLT).
//!
//! Implements **Practical Rateless Set Reconciliation** (Yang, Gilad, Alizadeh —
//! ACM SIGCOMM 2024) for `O(d)` pure-XOR set reconciliation with zero prior
//! knowledge of the symmetric difference size `d = |A Δ B|`.
//!
//! Each key `k` is mapped deterministically to an infinite sequence of coded
//! symbol indices `0 = s_0 < s_1 < s_2 < ...` with marginal probability
//! `ρ(s) = 1 / (1 + s / 2)`. Both peers stream coded symbols `0, 1, 2, ...` on
//! demand in `O(log n)` amortized time per symbol, and the receiver peels
//! `diff_i = sym_a[i] - sym_b[i]` incrementally until all received symbols are
//! reduced to zero.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet, VecDeque};

/// SplitMix64 mixing constant (golden ratio).
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// Separate domain constant for the rateless mapping PRNG seed so that the
/// symbol mapping sequence is statistically independent of [`symbol_hash`].
const MAPPING_DOMAIN_SEP: u64 = 0xD1B5_4A32_D192_ED03;

/// Deterministic 64-bit hash (SplitMix64 finalizer) used for purity checks.
#[inline]
pub fn symbol_hash(key: u64) -> u64 {
    let mut x = key.wrapping_add(SPLITMIX_GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A single coded symbol in a Rateless IBLT.
///
/// Accumulates the signed count, key XOR, and hash XOR of all source keys
/// mapped to this symbol index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodedSymbol {
    pub count: i64,
    pub key_xor: u64,
    pub hash_xor: u64,
}

impl CodedSymbol {
    /// Insert `key` into this coded symbol (`count += 1`).
    #[inline]
    pub fn add_key(&mut self, key: u64) {
        self.count += 1;
        self.key_xor ^= key;
        self.hash_xor ^= symbol_hash(key);
    }

    /// Remove `key` from this coded symbol (`count -= 1`).
    #[inline]
    pub fn remove_key(&mut self, key: u64) {
        self.count -= 1;
        self.key_xor ^= key;
        self.hash_xor ^= symbol_hash(key);
    }

    /// Compute `self = self - other` in place (`A - B`).
    #[inline]
    pub fn sub_assign(&mut self, other: &Self) {
        self.count -= other.count;
        self.key_xor ^= other.key_xor;
        self.hash_xor ^= other.hash_xor;
    }

    /// Returns `Some((key, sign))` if and only if this symbol is pure:
    /// `(count == 1 || count == -1) && symbol_hash(key_xor) == hash_xor`.
    ///
    /// `sign == 1` indicates `key ∈ A \ B`; `sign == -1` indicates `key ∈ B \ A`.
    #[inline]
    pub fn is_pure(&self) -> Option<(u64, i64)> {
        if (self.count == 1 || self.count == -1) && symbol_hash(self.key_xor) == self.hash_xor {
            Some((self.key_xor, self.count))
        } else {
            None
        }
    }

    /// Returns `true` when this symbol has been completely peeled to zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.count == 0 && self.key_xor == 0 && self.hash_xor == 0
    }
}

/// Deterministic SIGCOMM '24 rateless symbol mapping iterator for a single key.
///
/// Produces an infinite strictly increasing sequence `0 = s_0 < s_1 < s_2 < ...`
/// where each jump follows the Yang et al. (SIGCOMM '24) distribution with
/// marginal mapping probability `ρ(s) = 1 / (1 + s / 2)`:
///
/// `s_{i+1} = s_i + ceil((s_i + 1.5) * (1 / sqrt(u) - 1))`
///
/// where `u ∈ (0, 1)` is drawn deterministically from a per-key SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct RatelessMapping {
    prng_state: u64,
    next_idx: u64,
}

impl RatelessMapping {
    /// Initialize the mapping for `key`, starting at coded symbol index `0`.
    #[inline]
    pub fn new(key: u64) -> Self {
        Self {
            prng_state: symbol_hash(key ^ MAPPING_DOMAIN_SEP),
            next_idx: 0,
        }
    }

    /// Return the current mapped symbol index and advance to the next one.
    #[inline]
    pub fn next_index(&mut self) -> u64 {
        let current = self.next_idx;

        self.prng_state = self.prng_state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.prng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;

        // Uniform u in (0, 1) with full 53-bit IEEE-754 mantissa precision.
        const INV_TWO_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);
        let u = ((z >> 11) as f64 + 0.5) * INV_TWO_POW_53;

        let step_f = ((current as f64 + 1.5) * (1.0 / u.sqrt() - 1.0)).ceil();
        let step = if step_f <= 1.0 {
            1u64
        } else if step_f >= (u64::MAX as f64) {
            u64::MAX
        } else {
            step_f as u64
        };

        self.next_idx = current.saturating_add(step);
        current
    }
}

impl Iterator for RatelessMapping {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        Some(self.next_index())
    }
}

/// Streaming Rateless IBLT encoder.
///
/// Holds a set of source keys and a min-heap of `(next_symbol_idx, key_idx)` to
/// emit coded symbols `0, 1, 2, ...` on demand in `O(log n)` amortized time per
/// mapped key event.
#[derive(Clone, Debug)]
pub struct RatelessIbltEncoder {
    keys: Vec<u64>,
    mappings: Vec<RatelessMapping>,
    heap: BinaryHeap<Reverse<(u64, usize)>>,
    next_emit_idx: u64,
}

impl RatelessIbltEncoder {
    /// Construct an encoder over `keys`.
    pub fn new(keys: impl Into<Vec<u64>>) -> Self {
        let keys = keys.into();
        let n = keys.len();
        let mut mappings = Vec::with_capacity(n);
        let mut heap = BinaryHeap::with_capacity(n);

        for (key_idx, &key) in keys.iter().enumerate() {
            let mut mapping = RatelessMapping::new(key);
            let first_idx = mapping.next_index();
            mappings.push(mapping);
            heap.push(Reverse((first_idx, key_idx)));
        }

        Self {
            keys,
            mappings,
            heap,
            next_emit_idx: 0,
        }
    }

    /// Number of source keys in this encoder.
    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` if the encoder holds no keys.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Index of the next coded symbol that [`Self::next_symbol`] will emit.
    #[inline]
    pub fn next_emit_index(&self) -> u64 {
        self.next_emit_idx
    }

    /// Emit the next coded symbol in the rateless stream.
    pub fn next_symbol(&mut self) -> CodedSymbol {
        let target_idx = self.next_emit_idx;
        self.next_emit_idx += 1;

        let mut sym = CodedSymbol::default();
        while let Some(&Reverse((sym_idx, key_idx))) = self.heap.peek() {
            if sym_idx != target_idx {
                break;
            }
            self.heap.pop();
            sym.add_key(self.keys[key_idx]);
            let next_idx = self.mappings[key_idx].next_index();
            self.heap.push(Reverse((next_idx, key_idx)));
        }
        sym
    }

    /// Emit the next `m` coded symbols.
    pub fn emit_symbols(&mut self, m: usize) -> Vec<CodedSymbol> {
        let mut out = Vec::with_capacity(m);
        for _ in 0..m {
            out.push(self.next_symbol());
        }
        out
    }
}

/// Internal tracking entry for an already-peeled key so it can be subtracted
/// from future coded symbols in `O(log d)` time.
#[derive(Clone, Debug)]
struct DecodedEntry {
    key: u64,
    sign: i64,
    mapping: RatelessMapping,
}

/// Incremental peeling decoder for Rateless IBLT difference symbols.
#[derive(Clone, Debug, Default)]
pub struct RatelessIbltDecoder {
    symbols: Vec<Option<CodedSymbol>>,
    received_count: usize,
    nonzero_symbols: usize,
    worklist: VecDeque<usize>,
    decoded_keys: HashSet<u64>,
    decoded_entries: Vec<DecodedEntry>,
    decoded_heap: BinaryHeap<Reverse<(u64, usize)>>,
    only_in_a: Vec<u64>,
    only_in_b: Vec<u64>,
}

impl RatelessIbltDecoder {
    /// Create an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a difference symbol `diff = sym_a - sym_b` at index `sym_idx` and
    /// run incremental peeling.
    pub fn add_diff_symbol(&mut self, sym_idx: u64, mut diff: CodedSymbol) {
        let idx_usize = sym_idx as usize;

        if idx_usize < self.symbols.len() {
            // Out-of-order fill for an earlier index: peel any already-decoded
            // keys that map to `sym_idx`.
            if self.symbols[idx_usize].is_some() {
                return;
            }
            for entry in &self.decoded_entries {
                let mut m = RatelessMapping::new(entry.key);
                loop {
                    let mapped = m.next_index();
                    if mapped == sym_idx {
                        apply_peel(&mut diff, entry.key, entry.sign);
                        break;
                    }
                    if mapped > sym_idx {
                        break;
                    }
                }
            }
            self.symbols[idx_usize] = Some(diff);
        } else {
            // Standard sequential (or forward-advancing) arrival.
            // Advance decoded_heap past any skipped indices, then peel all
            // already-decoded keys that map to `sym_idx`.
            while let Some(&Reverse((mapped_idx, entry_idx))) = self.decoded_heap.peek() {
                if mapped_idx > sym_idx {
                    break;
                }
                self.decoded_heap.pop();
                let entry = &mut self.decoded_entries[entry_idx];
                if mapped_idx == sym_idx {
                    apply_peel(&mut diff, entry.key, entry.sign);
                }
                let next_idx = entry.mapping.next_index();
                self.decoded_heap.push(Reverse((next_idx, entry_idx)));
            }

            if idx_usize > self.symbols.len() {
                self.symbols.resize(idx_usize, None);
            }
            self.symbols.push(Some(diff));
        }

        self.received_count += 1;
        if !diff.is_zero() {
            self.nonzero_symbols += 1;
        }
        if diff.is_pure().is_some() {
            self.worklist.push_back(idx_usize);
        }

        self.peel();
    }

    /// Run peeling until the pure-symbol worklist is empty.
    fn peel(&mut self) {
        let limit = self.symbols.len() as u64;

        while let Some(sym_idx) = self.worklist.pop_front() {
            let Some(sym) = self.symbols[sym_idx] else {
                continue;
            };
            let Some((key, sign)) = sym.is_pure() else {
                continue;
            };
            if !self.decoded_keys.insert(key) {
                continue;
            }

            if sign > 0 {
                self.only_in_a.push(key);
            } else {
                self.only_in_b.push(key);
            }

            // Peel `key` from all previously received symbols `<= max_sym_idx`
            // that `key` maps to, queuing any newly pure symbols.
            let mut mapping = RatelessMapping::new(key);
            let next_future_idx = loop {
                let mapped = mapping.next_index();
                if mapped >= limit {
                    break mapped;
                }
                let mapped_usize = mapped as usize;
                if let Some(cell) = self.symbols[mapped_usize].as_mut() {
                    let was_zero = cell.is_zero();
                    apply_peel(cell, key, sign);
                    let is_zero = cell.is_zero();
                    if was_zero && !is_zero {
                        self.nonzero_symbols += 1;
                    } else if !was_zero && is_zero {
                        self.nonzero_symbols -= 1;
                    }
                    if cell.is_pure().is_some() {
                        self.worklist.push_back(mapped_usize);
                    }
                }
            };

            let entry_idx = self.decoded_entries.len();
            self.decoded_entries.push(DecodedEntry {
                key,
                sign,
                mapping,
            });
            self.decoded_heap.push(Reverse((next_future_idx, entry_idx)));
        }
    }

    /// Returns `true` when at least one symbol has been received and all
    /// received symbols have been peeled to `(0, 0, 0)`.
    #[inline]
    pub fn is_decoded(&self) -> bool {
        self.received_count > 0 && self.nonzero_symbols == 0
    }

    /// Number of difference symbols received so far.
    #[inline]
    pub fn symbols_received(&self) -> usize {
        self.received_count
    }

    /// Keys recovered in `A \ B`.
    #[inline]
    pub fn only_in_a(&self) -> &[u64] {
        &self.only_in_a
    }

    /// Keys recovered in `B \ A`.
    #[inline]
    pub fn only_in_b(&self) -> &[u64] {
        &self.only_in_b
    }

    /// Consume the decoder and return `(only_in_a, only_in_b)`.
    #[inline]
    pub fn into_results(self) -> (Vec<u64>, Vec<u64>) {
        (self.only_in_a, self.only_in_b)
    }
}

#[inline]
fn apply_peel(cell: &mut CodedSymbol, key: u64, sign: i64) {
    if sign > 0 {
        cell.remove_key(key);
    } else {
        cell.add_key(key);
    }
}

/// Reconcile two sets `set_a` and `set_b` by streaming Rateless IBLT symbols
/// until `decoder.is_decoded()` becomes `true`.
///
/// Returns `(only_in_a, only_in_b, symbols_used)`.
pub fn reconcile_sets(set_a: &[u64], set_b: &[u64]) -> (Vec<u64>, Vec<u64>, usize) {
    let mut enc_a = RatelessIbltEncoder::new(set_a);
    let mut enc_b = RatelessIbltEncoder::new(set_b);
    let mut decoder = RatelessIbltDecoder::new();

    let mut sym_idx = 0u64;
    while !decoder.is_decoded() {
        let mut diff = enc_a.next_symbol();
        let sym_b = enc_b.next_symbol();
        diff.sub_assign(&sym_b);
        decoder.add_diff_symbol(sym_idx, diff);
        sym_idx += 1;
    }

    let symbols_used = decoder.symbols_received();
    let (only_in_a, only_in_b) = decoder.into_results();
    (only_in_a, only_in_b, symbols_used)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_sets(base_size: usize, only_a_count: usize, only_b_count: usize) -> (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>) {
        // Deterministic distinct 64-bit keys derived via SplitMix64.
        let mut common = Vec::with_capacity(base_size);
        for i in 0..base_size {
            common.push(symbol_hash(i as u64 + 1));
        }

        let mut expected_a = Vec::with_capacity(only_a_count);
        for i in 0..only_a_count {
            expected_a.push(symbol_hash(1_000_000 + i as u64));
        }

        let mut expected_b = Vec::with_capacity(only_b_count);
        for i in 0..only_b_count {
            expected_b.push(symbol_hash(2_000_000 + i as u64));
        }

        let mut set_a = common.clone();
        set_a.extend_from_slice(&expected_a);

        let mut set_b = common;
        set_b.extend_from_slice(&expected_b);

        expected_a.sort_unstable();
        expected_b.sort_unstable();
        (set_a, set_b, expected_a, expected_b)
    }

    #[test]
    fn coded_symbol_operations_and_purity() {
        let mut sym = CodedSymbol::default();
        assert!(sym.is_zero());
        assert_eq!(sym.is_pure(), None);

        sym.add_key(42);
        assert!(!sym.is_zero());
        assert_eq!(sym.is_pure(), Some((42, 1)));

        sym.add_key(99);
        assert_eq!(sym.count, 2);
        assert_eq!(sym.is_pure(), None);

        sym.remove_key(42);
        assert_eq!(sym.is_pure(), Some((99, 1)));

        let mut sym_b = CodedSymbol::default();
        sym_b.add_key(99);
        sym_b.add_key(7);

        sym.sub_assign(&sym_b);
        assert_eq!(sym.is_pure(), Some((7, -1)));

        sym.add_key(7);
        assert!(sym.is_zero());
        assert_eq!(sym.is_pure(), None);
    }

    #[test]
    fn mapping_is_deterministic_and_strictly_increasing() {
        let seq1: Vec<u64> = RatelessMapping::new(0xDEAD_BEEF).take(64).collect();
        let seq2: Vec<u64> = RatelessMapping::new(0xDEAD_BEEF).take(64).collect();
        assert_eq!(seq1, seq2);
        assert_eq!(seq1[0], 0);
        for w in seq1.windows(2) {
            assert!(w[1] > w[0], "mapping must be strictly increasing: {:?}", w);
        }
    }

    #[test]
    fn reconcile_exact_recovery_across_diff_sizes() {
        let cases: &[(usize, usize)] = &[
            (0, 0),     // d = 0
            (1, 0),     // d = 1 (only in A)
            (0, 1),     // d = 1 (only in B)
            (3, 2),     // d = 5
            (10, 10),   // d = 20
            (55, 45),   // d = 100
            (500, 500), // d = 1_000
        ];

        for &(a_extra, b_extra) in cases {
            let d = a_extra + b_extra;
            let (set_a, set_b, expected_a, expected_b) = make_sets(10_000, a_extra, b_extra);

            let (mut got_a, mut got_b, symbols_used) = reconcile_sets(&set_a, &set_b);
            got_a.sort_unstable();
            got_b.sort_unstable();

            assert_eq!(got_a, expected_a, "only_in_a mismatch for d={d}");
            assert_eq!(got_b, expected_b, "only_in_b mismatch for d={d}");

            if d == 0 {
                assert_eq!(symbols_used, 1, "d=0 should terminate on symbol 0");
            } else if d >= 20 {
                let overhead = symbols_used as f64 / d as f64;
                assert!(
                    overhead < 2.2,
                    "overhead too high for d={d}: symbols_used={symbols_used}, ratio={overhead:.3}"
                );
            }
        }
    }

    #[test]
    fn reconcile_out_of_order_diff_symbols() {
        let (set_a, set_b, expected_a, expected_b) = make_sets(500, 15, 15);
        let mut enc_a = RatelessIbltEncoder::new(&set_a[..]);
        let mut enc_b = RatelessIbltEncoder::new(&set_b[..]);

        let syms_a = enc_a.emit_symbols(120);
        let syms_b = enc_b.emit_symbols(120);

        let mut diffs: Vec<(u64, CodedSymbol)> = syms_a
            .into_iter()
            .zip(syms_b)
            .enumerate()
            .map(|(i, (mut a, b))| {
                a.sub_assign(&b);
                (i as u64, a)
            })
            .collect();

        // Deliver in reverse order to exercise out-of-order peeling.
        diffs.reverse();

        let mut decoder = RatelessIbltDecoder::new();
        for (idx, diff) in diffs {
            decoder.add_diff_symbol(idx, diff);
        }

        assert!(decoder.is_decoded());
        let (mut got_a, mut got_b) = decoder.into_results();
        got_a.sort_unstable();
        got_b.sort_unstable();
        assert_eq!(got_a, expected_a);
        assert_eq!(got_b, expected_b);
    }

    #[test]
    fn reconcile_key_zero_and_empty_sets() {
        let (mut only_a, mut only_b, used) = reconcile_sets(&[0, 1, 2], &[2, 3]);
        only_a.sort_unstable();
        only_b.sort_unstable();
        assert_eq!(only_a, vec![0, 1]);
        assert_eq!(only_b, vec![3]);
        assert!(used >= 1);

        let (only_a, only_b, used) = reconcile_sets(&[], &[]);
        assert!(only_a.is_empty());
        assert!(only_b.is_empty());
        assert_eq!(used, 1);
    }
}

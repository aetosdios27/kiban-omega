//! O(1) Copy-on-Write Memory Branching + Algebraic Semilattice Delta Merge (`LtHash` + `Rateless IBLT`).
//!
//! Implements **Shadow Clones (`Kage Bunshin`)** for speculative agentic execution:
//! - [`CowMemoryStore`] holds a persistent B-tree paired with an
//!   incremental Abelian homomorphic [`LtHash`] digest over all live `(key, value)` pairs.
//! - [`CowMemoryStore::fork`] creates a [`ShadowClone`] in `O(1)` time by cloning only the `Arc`
//!   pointer alongside an empty private delta overlay and zero [`LtHash`] delta.
//! - [`BranchEntry`] forms a bounded join-semilattice under the deterministic total order
//!   `(stamp, branch_id, value)`, guaranteeing commutativity, associativity, and idempotence
//!   when merging any number of parallel shadow clones in any order.
//! - [`diff_clones_iblt`] uses Kiban-Omega's [`RatelessIbltEncoder`] and [`RatelessIbltDecoder`]
//!   to recover the exact symmetric difference between two diverged shadow clones in `O(Δ)` coded
//!   symbols.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

use crate::algebra::lattice::JoinSemilattice;
use crate::integrity::lthash::LtHash;
use crate::integrity::rateless_iblt::{RatelessIbltDecoder, RatelessIbltEncoder};

/// Branch identifier reserved for direct writes to the base [`CowMemoryStore`].
pub const BASE_BRANCH_ID: u64 = 0;

/// Versioned KV entry forming an LWW / HLC-ordered join-semilattice.
///
/// Entries are totally ordered by `(stamp, branch_id, value)`, where `None`
/// represents a tombstone (`None < Some(_)`). The join `a ⊔ b = max(a, b)`
/// satisfies:
/// - **Commutativity:** `a ⊔ b == b ⊔ a`
/// - **Associativity:** `(a ⊔ b) ⊔ c == a ⊔ (b ⊔ c)`
/// - **Idempotence:**   `a ⊔ a == a`
/// - **Identity:**      `a ⊔ ⊥ == a` for `⊥ = BranchEntry { value: None, stamp: 0, branch_id: 0 }`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchEntry {
    /// `Some(bytes)` for a live value, `None` for a tombstone deletion.
    pub value: Option<Vec<u8>>,
    /// Monotonic logical/HLC timestamp.
    pub stamp: u64,
    /// Deterministic tie-breaker identifying the originating shadow clone.
    pub branch_id: u64,
}

impl BranchEntry {
    /// Creates a live value entry.
    #[inline]
    pub fn live(value: Vec<u8>, stamp: u64, branch_id: u64) -> Self {
        Self {
            value: Some(value),
            stamp,
            branch_id,
        }
    }

    /// Creates a tombstone entry.
    #[inline]
    pub fn tombstone(stamp: u64, branch_id: u64) -> Self {
        Self {
            value: None,
            stamp,
            branch_id,
        }
    }

    /// Returns `true` if this entry is a tombstone.
    #[inline]
    pub fn is_tombstone(&self) -> bool {
        self.value.is_none()
    }
}

impl Ord for BranchEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.stamp
            .cmp(&other.stamp)
            .then_with(|| self.branch_id.cmp(&other.branch_id))
            .then_with(|| self.value.cmp(&other.value))
    }
}

impl PartialOrd for BranchEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl JoinSemilattice for BranchEntry {
    #[inline]
    fn bottom() -> Self {
        Self {
            value: None,
            stamp: 0,
            branch_id: 0,
        }
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        if self >= other {
            self.clone()
        } else {
            other.clone()
        }
    }
}

/// Receipt emitted after merging a [`ShadowClone`] into a [`CowMemoryStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeReceipt {
    /// Branch identifier of the merged shadow clone.
    pub branch_id: u64,
    /// Number of delta keys that won the LWW semilattice join and were applied to base.
    pub keys_applied: usize,
    /// Number of delta keys superseded by an equal or newer entry already in base.
    pub keys_superseded: usize,
    /// Number of applied keys that were tombstones.
    pub tombstones_applied: usize,
    /// Verified Abelian homomorphic [`LtHash`] digest of the store immediately after the merge.
    pub post_merge_lthash: LtHash,
}

// Each node holds at most FANOUT - 1 sorted records. Children, when present,
// straddle those records. Deletions are ordinary inserts of tombstones, so
// the only structural change we need is splitting an overflowing node.
const FANOUT: usize = 32;

// A path copy shares the other records in each node, including large payloads.
type Record = Arc<(Vec<u8>, BranchEntry)>;

#[derive(Clone, Debug, Default)]
struct Node {
    records: Vec<Record>,
    children: Vec<Arc<Node>>,
}

impl Node {
    fn search(&self, key: &[u8]) -> Result<usize, usize> {
        self.records.binary_search_by(|r| r.0.as_slice().cmp(key))
    }

    /// Insert into a unique node. A split promotes the median and its new right sibling.
    fn insert(&mut self, record: Record, len: &mut usize) -> Option<(Record, Arc<Node>)> {
        match self.search(&record.0) {
            Ok(i) => {
                self.records[i] = record;
                return None;
            }
            Err(i) if self.children.is_empty() => {
                self.records.insert(i, record);
                *len += 1;
            }
            Err(i) => {
                let (median, right) = Arc::make_mut(&mut self.children[i]).insert(record, len)?;
                self.records.insert(i, median);
                self.children.insert(i + 1, right);
            }
        }
        if self.records.len() < FANOUT {
            return None;
        }

        let mid = FANOUT / 2;
        let right = Node {
            records: self.records.split_off(mid + 1),
            children: if self.children.is_empty() {
                Vec::new()
            } else {
                self.children.split_off(mid + 1)
            },
        };
        Some((self.records.pop().unwrap(), Arc::new(right)))
    }
}

#[derive(Clone, Debug, Default)]
struct PersistentMap {
    root: Arc<Node>,
    len: usize,
}

impl PersistentMap {
    fn get(&self, key: &[u8]) -> Option<&BranchEntry> {
        let mut node = self.root.as_ref();
        loop {
            match node.search(key) {
                Ok(i) => return Some(&node.records[i].1),
                Err(i) => node = node.children.get(i)?,
            }
        }
    }

    fn insert(&mut self, key: Vec<u8>, entry: BranchEntry) {
        let root = Arc::make_mut(&mut self.root);
        if let Some((median, right)) = root.insert(Arc::new((key, entry)), &mut self.len) {
            let left = Arc::new(std::mem::take(root));
            root.records.push(median);
            root.children.extend([left, right]);
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn iter(&self) -> impl Iterator<Item = (&Vec<u8>, &BranchEntry)> {
        // Each frame points at the next record after its left subtree.
        let mut stack = Vec::new();
        let mut descend = Some(self.root.as_ref());
        std::iter::from_fn(move || {
            loop {
                while let Some(node) = descend {
                    stack.push((node, 0));
                    descend = node.children.first().map(Arc::as_ref);
                }
                let (node, i) = stack.pop()?;
                if let Some(record) = node.records.get(i) {
                    stack.push((node, i + 1));
                    descend = node.children.get(i + 1).map(Arc::as_ref);
                    return Some((&record.0, &record.1));
                }
            }
        })
    }
}

/// Copy-on-write memory store backed by a persistent B-tree and a running
/// [`LtHash`] over all live `(key, value)` pairs.
#[derive(Debug)]
pub struct CowMemoryStore {
    base: PersistentMap,
    lthash: Arc<LtHash>,
    // Only materialized for callers of the legacy borrowed BTreeMap API.
    snapshot: OnceLock<BTreeMap<Vec<u8>, BranchEntry>>,
}

impl Clone for CowMemoryStore {
    fn clone(&self) -> Self {
        Self {
            base: self.base.clone(),
            lthash: Arc::clone(&self.lthash),
            snapshot: OnceLock::new(),
        }
    }
}

impl Default for CowMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CowMemoryStore {
    /// Creates an empty [`CowMemoryStore`].
    pub fn new() -> Self {
        Self {
            base: PersistentMap::default(),
            lthash: Arc::default(),
            snapshot: OnceLock::new(),
        }
    }

    /// Reads the live value associated with `key`, or `None` if absent or tombstoned.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.base.get(key).and_then(|e| e.value.as_deref())
    }

    /// Reads the raw [`BranchEntry`] (including tombstones) for `key`.
    #[inline]
    pub fn get_entry(&self, key: &[u8]) -> Option<&BranchEntry> {
        self.base.get(key)
    }

    /// Number of live (non-tombstone) keys currently in the store.
    pub fn live_len(&self) -> usize {
        self.base.iter().filter(|(_, e)| e.value.is_some()).count()
    }

    /// Total number of stored entries (live + tombstones).
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.base.len()
    }

    /// Returns `true` if there are no live entries in the store.
    pub fn is_empty(&self) -> bool {
        self.live_len() == 0
    }

    /// Returns the running incremental [`LtHash`] digest of all live `(key, value)` pairs.
    #[inline]
    pub fn lthash(&self) -> &LtHash {
        &self.lthash
    }

    /// Returns the current `Arc` strong reference count of the base state (useful for
    /// verifying `O(1)` zero-copy sharing across active shadow clones).
    #[inline]
    pub fn base_strong_count(&self) -> usize {
        Arc::strong_count(&self.base.root)
    }

    /// Materialize the ordered map on first use (O(N)). Subsequent writes
    /// update this view incrementally, and forks never copy or retain it.
    pub fn snapshot_map(&self) -> &BTreeMap<Vec<u8>, BranchEntry> {
        self.snapshot.get_or_init(|| {
            self.base
                .iter()
                .map(|(k, e)| (k.clone(), e.clone()))
                .collect()
        })
    }

    /// Inserts or updates `(key, value)` at `stamp` on the base store (`branch_id = 0`)
    /// using the LWW semilattice join and updating [`LtHash`] incrementally.
    pub fn put(&mut self, key: Vec<u8>, value: Vec<u8>, stamp: u64) {
        self.apply_entry(key, BranchEntry::live(value, stamp, BASE_BRANCH_ID));
    }

    /// Writes a tombstone for `key` at `stamp` on the base store (`branch_id = 0`)
    /// using the LWW semilattice join and updating [`LtHash`] incrementally.
    pub fn delete(&mut self, key: Vec<u8>, stamp: u64) {
        self.apply_entry(key, BranchEntry::tombstone(stamp, BASE_BRANCH_ID));
    }

    /// Applies a single [`BranchEntry`] to the base store via LWW semilattice join.
    /// Returns `true` if `incoming` strictly won over the existing entry.
    fn apply_entry(&mut self, key: Vec<u8>, incoming: BranchEntry) -> bool {
        let current = self.base.get(&key);
        if current.is_some_and(|old| old >= &incoming) {
            return false;
        }
        update_lthash_transition(
            Arc::make_mut(&mut self.lthash),
            &key,
            current.and_then(|e| e.value.as_deref()),
            incoming.value.as_deref(),
        );
        if let Some(snapshot) = self.snapshot.get_mut() {
            snapshot.insert(key.clone(), incoming.clone());
        }
        self.base.insert(key, incoming);
        true
    }

    /// Creates an `O(1)` zero-copy [`ShadowClone`] by cloning only the `Arc` pointer
    /// with an empty private overlay. The delta digest is lazy.
    #[inline]
    pub fn fork(&self, branch_id: u64) -> ShadowClone {
        ShadowClone {
            branch_id,
            base: self.base.clone(),
            delta: BTreeMap::new(),
            delta_lthash: OnceLock::new(),
        }
    }

    /// Merges a [`ShadowClone`]'s delta overlay into this store using the LWW
    /// semilattice join, updates [`LtHash`] incrementally, and verifies bit-exact
    /// [`LtHash`] conservation against a full recompute in debug builds.
    pub fn merge_clone(&mut self, clone: ShadowClone) -> MergeReceipt {
        let ShadowClone {
            branch_id,
            base,
            delta,
            ..
        } = clone;
        drop(base);
        let receipt = self.merge_delta(branch_id, delta);
        debug_assert_eq!(
            *self.lthash,
            self.recompute_lthash(),
            "LtHash conservation check failed after merge_clone(branch_id={branch_id})"
        );
        receipt
    }

    fn merge_delta(
        &mut self,
        branch_id: u64,
        delta: BTreeMap<Vec<u8>, BranchEntry>,
    ) -> MergeReceipt {
        let count = delta.len();
        let mut keys_applied = 0;
        let mut tombstones_applied = 0;
        for (key, incoming) in delta {
            let tombstone = incoming.is_tombstone();
            if self.apply_entry(key, incoming) {
                keys_applied += 1;
                tombstones_applied += usize::from(tombstone);
            }
        }
        MergeReceipt {
            branch_id,
            keys_applied,
            keys_superseded: count - keys_applied,
            tombstones_applied,
            post_merge_lthash: self.lthash().clone(),
        }
    }

    /// Alias for [`Self::merge_clone`]: pops a completed shadow clone and merges its
    /// delta into the base store.
    #[inline]
    pub fn pop_and_merge(&mut self, clone: ShadowClone) -> MergeReceipt {
        self.merge_clone(clone)
    }

    /// Merges `N` parallel [`ShadowClone`]s in any order.
    ///
    /// Releases all input roots before writing, so only paths shared with
    /// other live snapshots need to be copied.
    ///
    /// Because [`BranchEntry`] join is commutative, associative, and idempotent and
    /// [`LtHash`] is an Abelian group, merging the same set of clones in any permutation
    /// yields the exact same final KV map and bit-identical [`LtHash`].
    pub fn merge_clones_commutative(&mut self, clones: Vec<ShadowClone>) -> Vec<MergeReceipt> {
        let extracted: Vec<_> = clones.into_iter().map(|c| (c.branch_id, c.delta)).collect();
        let receipts = extracted
            .into_iter()
            .map(|(id, delta)| self.merge_delta(id, delta))
            .collect();

        debug_assert_eq!(
            *self.lthash,
            self.recompute_lthash(),
            "LtHash conservation check failed after merge_clones_commutative"
        );
        receipts
    }

    /// Alias for [`Self::merge_clones_commutative`].
    #[inline]
    pub fn merge_many(&mut self, clones: Vec<ShadowClone>) -> Vec<MergeReceipt> {
        self.merge_clones_commutative(clones)
    }

    /// Computes a fresh [`LtHash`] from scratch over all live `(key, value)` pairs.
    pub fn recompute_lthash(&self) -> LtHash {
        let mut digest = LtHash::zero();
        for (key, entry) in self.base.iter() {
            if let Some(val) = entry.value.as_deref() {
                digest.insert_kv(key, val);
            }
        }
        digest
    }

    /// Verifies that the incremental [`LtHash`] matches a fresh full recomputation.
    pub fn verify_lthash(&self) -> bool {
        *self.lthash == self.recompute_lthash()
    }
}

/// An `O(1)` copy-on-write shadow clone forked from a [`CowMemoryStore`] (or another
/// [`ShadowClone`]).
///
/// Mutations are isolated strictly to `delta` and never touch `base` or sibling clones.
#[derive(Clone, Debug)]
pub struct ShadowClone {
    branch_id: u64,
    base: PersistentMap,
    delta: BTreeMap<Vec<u8>, BranchEntry>,
    // Worked out from `delta` when somebody first asks, and kept up to date from then on.
    delta_lthash: OnceLock<Box<LtHash>>,
}

impl ShadowClone {
    /// Returns this shadow clone's branch identifier.
    #[inline]
    pub fn branch_id(&self) -> u64 {
        self.branch_id
    }

    /// Reads the live value for `key`, checking the local delta overlay first and
    /// falling back to the immutable `Arc` base.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.get_entry(key).and_then(|e| e.value.as_deref())
    }

    /// Reads the raw [`BranchEntry`] for `key`, checking `delta` before `base`.
    #[inline]
    pub fn get_entry(&self, key: &[u8]) -> Option<&BranchEntry> {
        self.delta.get(key).or_else(|| self.base.get(key))
    }

    /// Writes `(key, value)` at `stamp` into the local delta overlay only.
    pub fn put(&mut self, key: Vec<u8>, value: Vec<u8>, stamp: u64) {
        self.apply_local(key, BranchEntry::live(value, stamp, self.branch_id));
    }

    /// Writes a tombstone for `key` at `stamp` into the local delta overlay only.
    pub fn delete(&mut self, key: Vec<u8>, stamp: u64) {
        self.apply_local(key, BranchEntry::tombstone(stamp, self.branch_id));
    }

    /// Applies an entry into `self.delta` if it strictly wins the LWW semilattice join
    /// against the clone's current effective entry, updating `delta_lthash` if it is in use.
    fn apply_local(&mut self, key: Vec<u8>, incoming: BranchEntry) -> bool {
        let current = self.delta.get(&key).or_else(|| self.base.get(&key));
        let wins = match current {
            None => true,
            Some(existing) => incoming > *existing,
        };
        if !wins {
            return false;
        }

        if let Some(digest) = self.delta_lthash.get_mut() {
            update_lthash_transition(
                digest,
                &key,
                current.and_then(|e| e.value.as_deref()),
                incoming.value.as_deref(),
            );
        }
        self.delta.insert(key, incoming);
        true
    }

    /// Recursively forks a nested [`ShadowClone`] that inherits this clone's base
    /// (`O(1)` `Arc` clone) and current delta overlay without polluting the parent.
    pub fn fork_nested(&self, child_branch_id: u64) -> ShadowClone {
        ShadowClone {
            branch_id: child_branch_id,
            base: self.base.clone(),
            delta: self.delta.clone(),
            delta_lthash: self.delta_lthash.clone(),
        }
    }

    /// Pops a nested child [`ShadowClone`] back into this parent clone using the LWW
    /// semilattice join. Returns the number of delta keys applied.
    pub fn merge_child(&mut self, child: ShadowClone) -> usize {
        let mut applied = 0usize;
        for (key, incoming) in child.delta {
            if self.apply_local(key, incoming) {
                applied += 1;
            }
        }
        applied
    }

    /// Drops this shadow clone in `O(1)` (relative to base size), discarding a dead-end
    /// speculative branch with zero parent pollution.
    #[inline]
    pub fn discard(self) {
        drop(self);
    }

    /// Number of keys currently modified in this clone's private delta overlay.
    #[inline]
    pub fn delta_len(&self) -> usize {
        self.delta.len()
    }

    /// Read-only view of this clone's private delta overlay.
    #[inline]
    pub fn delta(&self) -> &BTreeMap<Vec<u8>, BranchEntry> {
        &self.delta
    }

    /// Homomorphic [`LtHash`] delta `ΔH` such that `H(base) + ΔH == H(clone)`.
    ///
    /// The first call hashes the whole overlay. Only what is written later adds to that.
    pub fn delta_lthash(&self) -> &LtHash {
        static ZERO: LtHash = LtHash::zero();
        if self.delta.is_empty() {
            return &ZERO;
        }
        self.delta_lthash.get_or_init(|| {
            let mut digest = Box::<LtHash>::default();
            for (key, entry) in &self.delta {
                update_lthash_transition(
                    &mut digest,
                    key,
                    self.base.get(key).and_then(|e| e.value.as_deref()),
                    entry.value.as_deref(),
                );
            }
            digest
        })
    }

    /// Returns `true` if `self` and `other` share the exact same underlying `Arc` base.
    #[inline]
    pub fn shares_base_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.base.root, &other.base.root)
    }
}

/// Exact key-level difference between two [`ShadowClone`]s recovered via Rateless IBLT.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloneDiff {
    /// Sorted keys present/modified only in clone A.
    pub only_in_a: Vec<Vec<u8>>,
    /// Sorted keys present/modified only in clone B.
    pub only_in_b: Vec<Vec<u8>>,
    /// Sorted keys modified to distinct entries in both clone A and clone B.
    pub conflicting_keys: Vec<Vec<u8>>,
    /// Number of Rateless IBLT coded symbols exchanged to peel the symmetric difference.
    pub symbols_used: usize,
}

impl CloneDiff {
    /// Returns `true` if both clones have identical effective state.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.only_in_a.is_empty()
            && self.only_in_b.is_empty()
            && self.conflicting_keys.is_empty()
    }

    /// Total number of distinct differing keys across `only_in_a`, `only_in_b`, and
    /// `conflicting_keys`.
    #[inline]
    pub fn total_diff_count(&self) -> usize {
        self.only_in_a.len() + self.only_in_b.len() + self.conflicting_keys.len()
    }

    /// Returns a sorted list of every differing key between the two clones.
    pub fn all_differing_keys(&self) -> Vec<Vec<u8>> {
        let mut all = BTreeSet::new();
        all.extend(self.only_in_a.iter().cloned());
        all.extend(self.only_in_b.iter().cloned());
        all.extend(self.conflicting_keys.iter().cloned());
        all.into_iter().collect()
    }
}

/// Errors that can occur during Rateless IBLT clone reconciliation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CloneDiffError {
    /// A 64-bit entry fingerprint collided within the same clone's key set.
    FingerprintCollision,
    /// Rateless IBLT peeling did not complete within the bounded symbol budget.
    PeelingFailed { symbols_attempted: usize },
}

impl fmt::Display for CloneDiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FingerprintCollision => {
                write!(f, "64-bit Rateless IBLT entry fingerprint collision")
            }
            Self::PeelingFailed { symbols_attempted } => {
                write!(
                    f,
                    "Rateless IBLT peeling did not converge after {symbols_attempted} symbols"
                )
            }
        }
    }
}

impl std::error::Error for CloneDiffError {}

/// Identifies exact differing keys between two diverged [`ShadowClone`]s in `O(Δ)`
/// coded symbols using Kiban-Omega's [`RatelessIbltEncoder`] and [`RatelessIbltDecoder`].
///
/// When both clones share the same `Arc` base (`Arc::ptr_eq`), only their delta overlays
/// are encoded because untouched base entries are guaranteed identical. When their bases
/// differ, each clone's full effective state is encoded and reconciled.
pub fn diff_clones_iblt(a: &ShadowClone, b: &ShadowClone) -> Result<CloneDiff, CloneDiffError> {
    let (set_a, map_a, set_b, map_b) = if a.shares_base_with(b) {
        let (sa, ma) = build_fingerprint_set(a.delta.iter().map(|(k, e)| (k.as_slice(), e)))?;
        let (sb, mb) = build_fingerprint_set(b.delta.iter().map(|(k, e)| (k.as_slice(), e)))?;
        (sa, ma, sb, mb)
    } else {
        let (sa, ma) = build_effective_fingerprint_set(a)?;
        let (sb, mb) = build_effective_fingerprint_set(b)?;
        (sa, ma, sb, mb)
    };

    let mut enc_a = RatelessIbltEncoder::new(set_a);
    let mut enc_b = RatelessIbltEncoder::new(set_b);
    let mut decoder = RatelessIbltDecoder::new();

    let max_symbols = (enc_a.len() + enc_b.len()).max(16).saturating_mul(8) + 64;
    let mut sym_idx = 0u64;
    while !decoder.is_decoded() {
        if (sym_idx as usize) >= max_symbols {
            return Err(CloneDiffError::PeelingFailed {
                symbols_attempted: sym_idx as usize,
            });
        }
        let mut diff = enc_a.next_symbol();
        let sym_b = enc_b.next_symbol();
        diff.sub_assign(&sym_b);
        decoder.add_diff_symbol(sym_idx, diff);
        sym_idx += 1;
    }

    let symbols_used = decoder.symbols_received();
    let (raw_only_a, raw_only_b) = decoder.into_results();

    let mut keys_a = BTreeSet::new();
    for fp in raw_only_a {
        if let Some(key) = map_a.get(&fp) {
            keys_a.insert(key.clone());
        }
    }

    let mut keys_b = BTreeSet::new();
    for fp in raw_only_b {
        if let Some(key) = map_b.get(&fp) {
            keys_b.insert(key.clone());
        }
    }

    let mut only_in_a = Vec::new();
    let mut only_in_b = Vec::new();
    let mut conflicting_keys = Vec::new();

    for k in &keys_a {
        if keys_b.contains(k) {
            conflicting_keys.push(k.clone());
        } else {
            only_in_a.push(k.clone());
        }
    }
    for k in &keys_b {
        if !keys_a.contains(k) {
            only_in_b.push(k.clone());
        }
    }

    Ok(CloneDiff {
        only_in_a,
        only_in_b,
        conflicting_keys,
        symbols_used,
    })
}

/// Reconciles two diverged [`ShadowClone`]s by first identifying exact differing keys via
/// [`diff_clones_iblt`] and then computing the LWW semilattice join (`a ⊔ b`) for every
/// differing key.
pub fn reconcile_clones(
    a: &ShadowClone,
    b: &ShadowClone,
) -> Result<(BTreeMap<Vec<u8>, BranchEntry>, CloneDiff), CloneDiffError> {
    let diff = diff_clones_iblt(a, b)?;
    let mut resolved = BTreeMap::new();

    for key in diff.all_differing_keys() {
        let merged = match (a.get_entry(&key), b.get_entry(&key)) {
            (Some(ea), Some(eb)) => ea.join(eb),
            (Some(ea), None) => ea.clone(),
            (None, Some(eb)) => eb.clone(),
            (None, None) => continue,
        };
        resolved.insert(key, merged);
    }

    Ok((resolved, diff))
}

/// Updates an [`LtHash`] for a single key's live-value transition `old_val -> new_val`.
#[inline]
fn update_lthash_transition(
    digest: &mut LtHash,
    key: &[u8],
    old_val: Option<&[u8]>,
    new_val: Option<&[u8]>,
) {
    if old_val == new_val {
        return;
    }
    if let Some(old) = old_val {
        digest.remove_kv(key, old);
    }
    if let Some(new) = new_val {
        digest.insert_kv(key, new);
    }
}

/// Deterministic, domain-separated 64-bit fingerprint of `(key, BranchEntry)` for
/// Rateless IBLT set reconciliation.
fn entry_fingerprint(key: &[u8], entry: &BranchEntry) -> u64 {
    let mut h: u64 = 0x243F_6A88_85A3_08D3 ^ (key.len() as u64);

    #[inline(always)]
    fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    let absorb = |state: &mut u64, bytes: &[u8], domain: u64| {
        *state = mix64(*state ^ domain);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for ch in chunks {
            let word = u64::from_le_bytes(*ch);
            *state = mix64(*state ^ word);
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            *state = mix64(*state ^ u64::from_le_bytes(tail));
        }
    };

    absorb(&mut h, key, 0x6B65_795F_6962_6C74);
    h = mix64(h ^ entry.stamp);
    h = mix64(h ^ entry.branch_id);
    match entry.value.as_deref() {
        Some(val) => {
            h = mix64(h ^ 0x0000_0000_0000_0001 ^ (val.len() as u64));
            absorb(&mut h, val, 0x7661_6C5F_6962_6C74);
        }
        None => {
            h = mix64(h ^ 0xDEAD_BEEF_CAFE_BABE);
        }
    }
    h
}

type FingerprintSet = (Vec<u64>, HashMap<u64, Vec<u8>>);

fn build_fingerprint_set<'a>(
    entries: impl Iterator<Item = (&'a [u8], &'a BranchEntry)>,
) -> Result<FingerprintSet, CloneDiffError> {
    let mut fps = Vec::new();
    let mut rev = HashMap::new();
    for (k, e) in entries {
        let fp = entry_fingerprint(k, e);
        if rev.insert(fp, k.to_vec()).is_some() {
            return Err(CloneDiffError::FingerprintCollision);
        }
        fps.push(fp);
    }
    Ok((fps, rev))
}

fn build_effective_fingerprint_set(
    clone: &ShadowClone,
) -> Result<FingerprintSet, CloneDiffError> {
    let mut fps = Vec::with_capacity(clone.base.len() + clone.delta.len());
    let mut rev = HashMap::with_capacity(clone.base.len() + clone.delta.len());

    for (k, e) in clone.base.iter() {
        if !clone.delta.contains_key(k) {
            let fp = entry_fingerprint(k, e);
            if rev.insert(fp, k.clone()).is_some() {
                return Err(CloneDiffError::FingerprintCollision);
            }
            fps.push(fp);
        }
    }
    for (k, e) in clone.delta.iter() {
        let fp = entry_fingerprint(k, e);
        if rev.insert(fp, k.clone()).is_some() {
            return Err(CloneDiffError::FingerprintCollision);
        }
        fps.push(fp);
    }
    Ok((fps, rev))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_entry_semilattice_axioms() {
        let samples = [
            BranchEntry::bottom(),
            BranchEntry::tombstone(10, 1),
            BranchEntry::live(b"alpha".to_vec(), 10, 1),
            BranchEntry::live(b"beta".to_vec(), 10, 1),
            BranchEntry::live(b"alpha".to_vec(), 10, 2),
            BranchEntry::tombstone(11, 1),
            BranchEntry::live(b"gamma".to_vec(), 20, 3),
        ];

        for a in &samples {
            // Identity & idempotence
            assert_eq!(a.join(&BranchEntry::bottom()), *a);
            assert_eq!(a.join(a), *a);

            for b in &samples {
                // Commutativity
                assert_eq!(a.join(b), b.join(a));

                for c in &samples {
                    // Associativity
                    assert_eq!(a.join(b).join(c), a.join(&b.join(c)));
                }
            }
        }
    }

    #[test]
    fn o1_fork_isolation_and_discard() {
        let mut store = CowMemoryStore::new();
        for i in 0..50u32 {
            store.put(
                format!("base_key_{i:03}").into_bytes(),
                format!("base_val_{i:03}").into_bytes(),
                10,
            );
        }
        let initial_lthash = store.lthash().clone();
        assert_eq!(store.base_strong_count(), 1);

        let mut clone_a = store.fork(1);
        let mut clone_b = store.fork(2);

        // O(1) zero-copy Arc sharing: base + clone_a + clone_b share the exact same Arc.
        assert_eq!(store.base_strong_count(), 3);
        assert!(clone_a.shares_base_with(&clone_b));
        assert_eq!(clone_a.delta_len(), 0);
        assert_eq!(clone_b.delta_len(), 0);

        // Mutate & delete in clone A.
        clone_a.put(b"base_key_000".to_vec(), b"mutated_by_a".to_vec(), 20);
        clone_a.put(b"only_a".to_vec(), b"secret_a".to_vec(), 21);
        clone_a.delete(b"base_key_001".to_vec(), 22);
        assert_eq!(clone_a.delta_len(), 3);

        // Clone A sees its own mutations and untouched base keys.
        assert_eq!(clone_a.get(b"base_key_000"), Some(b"mutated_by_a".as_slice()));
        assert_eq!(clone_a.get(b"only_a"), Some(b"secret_a".as_slice()));
        assert_eq!(clone_a.get(b"base_key_001"), None);
        assert_eq!(clone_a.get(b"base_key_002"), Some(b"base_val_002".as_slice()));

        // Base and Clone B are completely isolated from Clone A.
        assert_eq!(store.get(b"base_key_000"), Some(b"base_val_000".as_slice()));
        assert_eq!(store.get(b"base_key_001"), Some(b"base_val_001".as_slice()));
        assert_eq!(store.get(b"only_a"), None);
        assert_eq!(clone_b.get(b"base_key_000"), Some(b"base_val_000".as_slice()));
        assert_eq!(clone_b.get(b"base_key_001"), Some(b"base_val_001".as_slice()));
        assert_eq!(clone_b.get(b"only_a"), None);

        // Hallucinate in Clone B, then discard it.
        clone_b.put(b"hallucination".to_vec(), b"garbage".to_vec(), 999);
        clone_b.delete(b"base_key_010".to_vec(), 999);
        clone_b.discard();

        assert_eq!(store.base_strong_count(), 2);
        assert_eq!(store.get(b"hallucination"), None);
        assert_eq!(store.get(b"base_key_010"), Some(b"base_val_010".as_slice()));
        assert_eq!(store.lthash(), &initial_lthash);

        // Merge Clone A and verify delta_lthash conservation: H(base) + ΔH(A) == H(post_merge).
        let expected_post_lthash = initial_lthash.add(clone_a.delta_lthash());
        let receipt = store.pop_and_merge(clone_a);
        assert_eq!(receipt.branch_id, 1);
        assert_eq!(receipt.keys_applied, 3);
        assert_eq!(receipt.keys_superseded, 0);
        assert_eq!(receipt.tombstones_applied, 1);
        assert_eq!(receipt.post_merge_lthash, expected_post_lthash);
        assert!(store.verify_lthash());
        assert_eq!(store.base_strong_count(), 1);
    }

    #[test]
    fn delta_lthash_is_the_same_whenever_it_is_first_asked_for() {
        let mut store = CowMemoryStore::new();
        for i in 0..8u8 {
            store.put(vec![i], vec![i; 3], 1);
        }
        let (mut early, mut late) = (store.fork(1), store.fork(1));
        let write = |clone: &mut ShadowClone, i: u8| match i % 3 {
            0 => clone.put(vec![i % 11], vec![i; 5], u64::from(i) + 2),
            1 => clone.put(vec![i % 5], vec![i], u64::from(i) + 2),
            _ => clone.delete(vec![i % 7], u64::from(i) + 2),
        };
        write(&mut early, 0);
        assert!(!early.delta_lthash().is_zero());
        for i in 1..40 {
            write(&mut early, i);
        }
        for i in 0..40 {
            write(&mut late, i);
        }
        assert_eq!(early.delta_lthash(), late.delta_lthash());
        let child = late.fork_nested(1);
        assert_eq!(child.delta_lthash(), early.delta_lthash());
        let expected = store.lthash().add(late.delta_lthash());
        assert_eq!(store.merge_clone(late).post_merge_lthash, expected);
        assert!(store.verify_lthash());
    }

    #[test]
    fn single_key_merge_with_live_fork_copies_only_one_path() {
        let mut store = CowMemoryStore::new();
        for i in 0..10_000u32 {
            store.put(i.to_be_bytes().to_vec(), i.to_le_bytes().to_vec(), 1);
        }
        let held = store.fork(1);
        let mut writer = store.fork(2);
        assert_eq!(store.base_strong_count(), 3);
        let key = 0u32.to_be_bytes();
        writer.put(key.to_vec(), b"changed".to_vec(), 2);

        let start = std::time::Instant::now();
        let receipt = store.merge_clone(writer);
        let elapsed = start.elapsed();
        assert_eq!(receipt.keys_applied, 1);
        assert_eq!(store.base_strong_count(), 1);
        assert_eq!(store.get(&key), Some(b"changed".as_slice()));
        assert_eq!(store.entry_count(), 10_000);

        // The minimum key lives in the leftmost leaf. Check actual sharing
        // instead of imposing a wall-clock limit on a busy CI machine.
        let (mut before, mut after) = (&held.base.root, &store.base.root);
        let mut copied = 0;
        loop {
            assert!(!Arc::ptr_eq(before, after));
            copied += 1;
            assert_eq!(before.children.len(), after.children.len());
            if before.children.is_empty() {
                break;
            }
            for (a, b) in before.children.iter().zip(&after.children).skip(1) {
                assert!(Arc::ptr_eq(a, b));
            }
            (before, after) = (&before.children[0], &after.children[0]);
        }
        eprintln!("one-key merge with a live 10,000-key fork: {elapsed:?}, {copied} nodes copied");
        assert!((3..=4).contains(&copied));
        assert_eq!(held.base.iter().count(), 10_000);
        for i in 0..10_000u32 {
            let entry = held.get_entry(&i.to_be_bytes()).unwrap();
            assert_eq!((entry.stamp, entry.branch_id), (1, BASE_BRANCH_ID));
            assert_eq!(entry.value.as_deref(), Some(i.to_le_bytes().as_slice()));
        }
        assert!(store.verify_lthash());
    }

    #[test]
    fn split_and_overwrite_match_ordered_map_with_and_without_snapshots() {
        let mut store = CowMemoryStore::new();
        let mut expected = BTreeMap::new();
        // A permutation of 0..2048 exercises splits away from the right edge.
        for i in 0..2048u32 {
            let key = ((i * 7919) % 2048).to_be_bytes().to_vec();
            let value = i.to_le_bytes().to_vec();
            store.put(key.clone(), value.clone(), 1);
            expected.insert(key, BranchEntry::live(value, 1, BASE_BRANCH_ID));
        }
        assert!(store.base.iter().eq(expected.iter()));
        assert_eq!(store.snapshot_map(), &expected);
        let held = store.fork(1);
        store.delete(0u32.to_be_bytes().to_vec(), 0);
        assert_eq!(
            store.base_strong_count(),
            2,
            "a stale write copied the root"
        );
        for i in (0..4096u32).step_by(2) {
            let key = i.to_be_bytes().to_vec();
            store.delete(key.clone(), 2);
            expected.insert(key, BranchEntry::tombstone(2, BASE_BRANCH_ID));
        }
        assert!(store.base.iter().eq(expected.iter()));
        assert_eq!(store.snapshot_map(), &expected);
        assert_eq!(store.entry_count(), expected.len());
        assert_eq!(store.live_len(), 1024);
        assert_eq!(held.base.len(), 2048);
        assert!(held.base.iter().all(|(_, entry)| !entry.is_tombstone()));
        assert!(store.verify_lthash());
    }

    #[test]
    fn semilattice_all_six_permutations_identical_state_and_lthash() {
        let mut base = CowMemoryStore::new();
        base.put(b"shared_1".to_vec(), b"init_1".to_vec(), 1);
        base.put(b"shared_2".to_vec(), b"init_2".to_vec(), 1);
        base.put(b"to_delete".to_vec(), b"alive".to_vec(), 1);

        let make_clones = |store: &CowMemoryStore| -> [ShadowClone; 3] {
            let mut c1 = store.fork(1);
            c1.put(b"shared_1".to_vec(), b"c1_v".to_vec(), 10);
            c1.put(b"shared_2".to_vec(), b"c1_tie".to_vec(), 15);
            c1.put(b"k_c1".to_vec(), b"only_1".to_vec(), 5);
            c1.delete(b"to_delete".to_vec(), 12);

            let mut c2 = store.fork(2);
            c2.put(b"shared_1".to_vec(), b"c2_v".to_vec(), 20); // higher stamp than c1
            c2.put(b"shared_2".to_vec(), b"c2_tie".to_vec(), 15); // same stamp as c1, higher branch_id
            c2.put(b"k_c2".to_vec(), b"only_2".to_vec(), 6);
            c2.put(b"to_delete".to_vec(), b"resurrected".to_vec(), 14); // beats c1 tombstone

            let mut c3 = store.fork(3);
            c3.put(b"shared_1".to_vec(), b"c3_stale".to_vec(), 12); // loses to c2
            c3.delete(b"shared_2".to_vec(), 18); // highest stamp -> tombstone wins
            c3.put(b"k_c3".to_vec(), b"only_3".to_vec(), 7);

            [c1, c2, c3]
        };

        let permutations: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];

        let mut reference_map: Option<BTreeMap<Vec<u8>, BranchEntry>> = None;
        let mut reference_lthash: Option<LtHash> = None;

        for perm in permutations {
            let mut store = base.clone();
            let [c0, c1, c2] = make_clones(&store);
            let mut pool = [Some(c0), Some(c1), Some(c2)];
            let ordered: Vec<ShadowClone> = perm
                .into_iter()
                .map(|idx| pool[idx].take().unwrap())
                .collect();

            let receipts = store.merge_clones_commutative(ordered);
            assert_eq!(receipts.len(), 3);
            assert!(store.verify_lthash());

            let final_map = store.snapshot_map().clone();
            let final_lthash = store.lthash().clone();

            // Check expected LWW winners.
            assert_eq!(store.get(b"shared_1"), Some(b"c2_v".as_slice()));
            assert_eq!(store.get(b"shared_2"), None);
            assert_eq!(store.get(b"to_delete"), Some(b"resurrected".as_slice()));
            assert_eq!(store.get(b"k_c1"), Some(b"only_1".as_slice()));
            assert_eq!(store.get(b"k_c2"), Some(b"only_2".as_slice()));
            assert_eq!(store.get(b"k_c3"), Some(b"only_3".as_slice()));

            match (&reference_map, &reference_lthash) {
                (None, None) => {
                    reference_map = Some(final_map);
                    reference_lthash = Some(final_lthash);
                }
                (Some(ref_map), Some(ref_hash)) => {
                    assert_eq!(&final_map, ref_map, "KV map diverged for perm {perm:?}");
                    assert_eq!(&final_lthash, ref_hash, "LtHash diverged for perm {perm:?}");
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn lthash_conservation_over_100_ops_and_merges() {
        let mut store = CowMemoryStore::new();
        let mut stamp = 1u64;

        // 40 initial base puts
        for i in 0..40u32 {
            store.put(
                format!("k_{i:03}").into_bytes(),
                format!("v0_{i:03}").into_bytes(),
                stamp,
            );
            stamp += 1;
        }
        assert!(store.verify_lthash());

        // 20 base updates + 10 base deletes
        for i in 0..20u32 {
            store.put(
                format!("k_{i:03}").into_bytes(),
                format!("v1_{i:03}").into_bytes(),
                stamp,
            );
            stamp += 1;
        }
        for i in 20..30u32 {
            store.delete(format!("k_{i:03}").into_bytes(), stamp);
            stamp += 1;
        }
        assert!(store.verify_lthash());

        // Fork 3 clones and perform 30+ mixed puts/updates/deletes across them
        let mut c1 = store.fork(101);
        let mut c2 = store.fork(102);
        let mut c3 = store.fork(103);

        for i in 0..15u32 {
            c1.put(
                format!("k_{i:03}").into_bytes(),
                format!("c1_{i:03}").into_bytes(),
                stamp + i as u64,
            );
        }
        for i in 10..25u32 {
            c2.delete(format!("k_{i:03}").into_bytes(), stamp + 20 + i as u64);
        }
        for i in 40..55u32 {
            c3.put(
                format!("k_{i:03}").into_bytes(),
                format!("c3_{i:03}").into_bytes(),
                stamp + 50 + i as u64,
            );
        }
        // Also resurrect some tombstoned keys in c3
        for i in 20..25u32 {
            c3.put(
                format!("k_{i:03}").into_bytes(),
                format!("resurrect_{i:03}").into_bytes(),
                stamp + 100 + i as u64,
            );
        }

        let receipts = store.merge_clones_commutative(vec![c1, c2, c3]);
        assert_eq!(receipts.len(), 3);
        assert_eq!(store.lthash(), &store.recompute_lthash());
        assert_eq!(receipts.last().unwrap().post_merge_lthash, store.recompute_lthash());
    }

    #[test]
    fn rateless_iblt_diff_recovers_all_diverged_keys() {
        let mut store = CowMemoryStore::new();
        for i in 0..500u32 {
            store.put(
                format!("shared_{i:04}").into_bytes(),
                format!("val_{i:04}").into_bytes(),
                1,
            );
        }

        let mut clone_a = store.fork(1);
        let mut clone_b = store.fork(2);

        // Identical clones -> empty diff in 1 coded symbol.
        let empty_diff = diff_clones_iblt(&clone_a, &clone_b).unwrap();
        assert!(empty_diff.is_empty());
        assert_eq!(empty_diff.symbols_used, 1);

        let mut expected_only_a = Vec::new();
        let mut expected_only_b = Vec::new();
        let mut expected_conflicts = Vec::new();

        // 12 keys modified only in A
        for i in 0..12u32 {
            let k = format!("only_a_{i:02}").into_bytes();
            clone_a.put(k.clone(), format!("a_val_{i}").into_bytes(), 10 + i as u64);
            expected_only_a.push(k);
        }
        // 10 keys modified only in B (including tombstones on base keys)
        for i in 0..5u32 {
            let k = format!("only_b_{i:02}").into_bytes();
            clone_b.put(k.clone(), format!("b_val_{i}").into_bytes(), 10 + i as u64);
            expected_only_b.push(k);
        }
        for i in 0..5u32 {
            let k = format!("shared_{i:04}").into_bytes();
            clone_b.delete(k.clone(), 20 + i as u64);
            expected_only_b.push(k);
        }
        // 8 conflicting keys modified differently in both A and B
        for i in 100..108u32 {
            let k = format!("shared_{i:04}").into_bytes();
            clone_a.put(k.clone(), format!("from_a_{i}").into_bytes(), 30 + i as u64);
            clone_b.put(k.clone(), format!("from_b_{i}").into_bytes(), 40 + i as u64);
            expected_conflicts.push(k);
        }

        expected_only_a.sort();
        expected_only_b.sort();
        expected_conflicts.sort();

        let diff = diff_clones_iblt(&clone_a, &clone_b).unwrap();
        assert_eq!(diff.only_in_a, expected_only_a);
        assert_eq!(diff.only_in_b, expected_only_b);
        assert_eq!(diff.conflicting_keys, expected_conflicts);
        assert_eq!(diff.total_diff_count(), 30);
        assert!(diff.symbols_used > 0);

        // Verify reconcile_clones resolves every differing key via LWW join.
        let (resolved, _) = reconcile_clones(&clone_a, &clone_b).unwrap();
        assert_eq!(resolved.len(), 30);
        for k in &expected_conflicts {
            // clone_b had strictly higher stamps (40+i > 30+i)
            assert_eq!(resolved.get(k), clone_b.get_entry(k));
        }
    }

    #[test]
    fn rateless_iblt_diff_across_separate_base_snapshots() {
        let mut store = CowMemoryStore::new();
        for i in 0..50u32 {
            store.put(
                format!("k_{i:02}").into_bytes(),
                format!("v_{i:02}").into_bytes(),
                1,
            );
        }

        let mut clone_early = store.fork(1);
        clone_early.put(b"early_only".to_vec(), b"e1".to_vec(), 5);

        // Mutate base after fork so the next fork has a distinct Arc base.
        store.put(b"k_00".to_vec(), b"updated_base".to_vec(), 10);
        let mut clone_late = store.fork(2);
        clone_late.put(b"late_only".to_vec(), b"l1".to_vec(), 15);

        assert!(!clone_early.shares_base_with(&clone_late));

        let diff = diff_clones_iblt(&clone_early, &clone_late).unwrap();
        assert_eq!(diff.only_in_a, vec![b"early_only".to_vec()]);
        assert_eq!(diff.only_in_b, vec![b"late_only".to_vec()]);
        assert_eq!(diff.conflicting_keys, vec![b"k_00".to_vec()]);
        assert_eq!(diff.total_diff_count(), 3);
    }

    #[test]
    fn nested_shadow_clone_fork_and_pop() {
        let mut store = CowMemoryStore::new();
        store.put(b"root".to_vec(), b"v0".to_vec(), 1);

        let mut parent = store.fork(10);
        parent.put(b"parent_key".to_vec(), b"p1".to_vec(), 10);

        // Fork two nested children from parent: one succeeds, one is discarded.
        let mut child_good = parent.fork_nested(11);
        let mut child_bad = parent.fork_nested(12);

        // Nested children inherit parent's uncommitted delta.
        assert_eq!(child_good.get(b"root"), Some(b"v0".as_slice()));
        assert_eq!(child_good.get(b"parent_key"), Some(b"p1".as_slice()));

        // Mutate both children independently.
        child_good.put(b"child_key".to_vec(), b"c1".to_vec(), 20);
        child_good.put(b"parent_key".to_vec(), b"p1_refined".to_vec(), 21);

        child_bad.put(b"bad_key".to_vec(), b"hallucinated".to_vec(), 99);
        child_bad.delete(b"root".to_vec(), 99);
        child_bad.discard();

        // Parent is untouched until child_good is popped back.
        assert_eq!(parent.get(b"child_key"), None);
        assert_eq!(parent.get(b"parent_key"), Some(b"p1".as_slice()));
        assert_eq!(parent.get(b"bad_key"), None);

        // Pop child_good back into parent.
        let applied_to_parent = parent.merge_child(child_good);
        assert_eq!(applied_to_parent, 2);
        assert_eq!(parent.get(b"child_key"), Some(b"c1".as_slice()));
        assert_eq!(parent.get(b"parent_key"), Some(b"p1_refined".as_slice()));

        // Base is still untouched until parent is popped into store.
        assert_eq!(store.get(b"parent_key"), None);
        assert_eq!(store.get(b"child_key"), None);

        let expected_hash = store.lthash().add(parent.delta_lthash());
        let receipt = store.pop_and_merge(parent);
        assert_eq!(receipt.keys_applied, 2);
        assert_eq!(receipt.post_merge_lthash, expected_hash);
        assert_eq!(store.get(b"root"), Some(b"v0".as_slice()));
        assert_eq!(store.get(b"parent_key"), Some(b"p1_refined".as_slice()));
        assert_eq!(store.get(b"child_key"), Some(b"c1".as_slice()));
        assert_eq!(store.get(b"bad_key"), None);
        assert!(store.verify_lthash());
    }
}

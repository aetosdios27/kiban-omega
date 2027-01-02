//! Unified `KibanOmega` Embedded Storage Engine (`src/db.rs`).
//!
//! Wires all verified winners from Phases 0–8A into a single cohesive public API:
//! - Light-Cone Commit multi-lane WAL (`DurabilityToken`, `CausalTokenVec`, `output_gate`)
//! - `GF(2^8)` torn-sector parity self-healing on recovery
//! - Self-locating 128-bit `MemoryId` + `ValueManifold` (`GranuleRankRemap`)
//! - A6 `DedupManifold` (BLAKE3 exact + MinHash/LSH depth <= 2 deltas)
//! - A5 `LangCodec` (Order-1 rANS + surprise novelty signal)
//! - A2 `CrystalRegistry` + A3 decay ranking (the top 10 per agent)
//! - 1D Optimal Transport + 64B Pockets + 16-way prefetch pipeline
//! - B10 `PkIoScheduler` (256 KiB Pareto-knee slicing) + B9 Garsia-Wachs planner
//! - B11 `CRC32C-combine` + `LtHash` compaction verification + `GF(2^64)` syndrome diff
//! - A7 `MarkovPrefetcher` + Entropic Mirror-Descent Governor
//!
//! Logged negatives (B6 Fractional Cascading, B8 sparse Sort-then-Sweep) are
//! intentionally excluded from the default hot path.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::ops::Bound;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use std::time::Duration;

use crate::algebra::{SeqlockTable, CoreHlc, HlcStamp, ValueLocator};
use crate::branch::{
    AgentBranches, BranchDiff, BranchId, DetailedBranchDiff, BranchInfo, BranchManager, BranchMergeOutcome,
    BranchRecord, MAIN_BRANCH_ID, Marker, QuarantinedWrite, agent_of, no_ids_left,
};
use crate::cognitive::{
    AgentCognitiveIndex, Bitemporal, COGNITIVE_WAL_PREFIX, CognitiveChange, CognitiveHit,
    CognitiveHyperbolicHit, CognitiveRecord, CognitiveSearchOutcome, Extras, HybridWeights, TimeTravel,
};
use crate::compress::{LangCodec, SieveCache};
use crate::crystal::{DecayNamespace, DecayTopKEntry, TopKItem};
use crate::exec::MarkovPrefetcher;
use crate::filter::monkey::hash_key_64;
use crate::governor::MirrorDescentGovernor;
use crate::integrity::{CompactionProof, LtHash, SyndromeSketch};
use crate::manifold::scratch::Scratch;
use crate::manifold::{DedupManifold, ManifoldError, MemoryId, ValueManifold, fast_crc32};
use crate::retrieval::{AbstentionDecision, ConstraintSchema, Reason, TypedCoverageConfig};
use crate::sched::PkIoScheduler;
use crate::security::{
    BlameReport, GuardAction, GuardedText, KnownSecret, MarkerKey, Provenance, ProvenanceDraft,
    ScrubOutcome, SecretGuardMode, SecretRegistry, SigningKey, TrustTier, Verification,
    strip_terminal_escapes,
};
use crate::sync::AgentSyncIndex;
use crate::transport::TransportIndex;

pub(crate) const BTX_PREFIX: &[u8] = b"\x00btx:";

pub(crate) fn is_reserved_internal_key(key: &[u8]) -> bool {
    key.starts_with(COGNITIVE_WAL_PREFIX)
        || key.starts_with(BTX_PREFIX)
        || parse_agent_id(key).is_some()
}
const BTX_ITEM_PREFIX: &[u8] = b"\x00btx:m:";
const BTX_DEL_PREFIX: &[u8] = b"\x00btx:d:";
const BTX_OK_PREFIX: &[u8] = b"\x00btx:ok:";

/// Names a memory by the number in its key, which is known before the memory is written.
fn btx_item_key(tx_id: u64, agent_id: u32, global_seq: u64) -> [u8; 27] {
    let mut k = [0u8; 27];
    k[0..7].copy_from_slice(BTX_ITEM_PREFIX);
    k[7..15].copy_from_slice(&tx_id.to_be_bytes());
    k[15..19].copy_from_slice(&agent_id.to_be_bytes());
    k[19..27].copy_from_slice(&global_seq.to_be_bytes());
    k
}

fn btx_del_key(tx_id: u64, agent_id: u32, id: MemoryId) -> [u8; 35] {
    let mut k = [0u8; 35];
    k[0..7].copy_from_slice(BTX_DEL_PREFIX);
    k[7..15].copy_from_slice(&tx_id.to_be_bytes());
    k[15..19].copy_from_slice(&agent_id.to_be_bytes());
    k[19..35].copy_from_slice(&id.0.to_be_bytes());
    k
}

fn btx_ok_key(tx_id: u64) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(BTX_OK_PREFIX);
    k[8..16].copy_from_slice(&tx_id.to_be_bytes());
    k
}

fn parse_btx_item_key(key: &[u8]) -> Option<(u64, u32, u64)> {
    let rest = key.strip_prefix(BTX_ITEM_PREFIX)?;
    if rest.len() != 20 {
        return None;
    }
    let tx_id = u64::from_be_bytes(rest[0..8].try_into().ok()?);
    let agent_id = u32::from_be_bytes(rest[8..12].try_into().ok()?);
    let global_seq = u64::from_be_bytes(rest[12..20].try_into().ok()?);
    Some((tx_id, agent_id, global_seq))
}

fn parse_btx_del_key(key: &[u8]) -> Option<(u64, u32, u128)> {
    let rest = key.strip_prefix(BTX_DEL_PREFIX)?;
    if rest.len() != 28 {
        return None;
    }
    let tx_id = u64::from_be_bytes(rest[0..8].try_into().ok()?);
    let agent_id = u32::from_be_bytes(rest[8..12].try_into().ok()?);
    let mem_id = u128::from_be_bytes(rest[12..28].try_into().ok()?);
    Some((tx_id, agent_id, mem_id))
}

fn parse_btx_ok_key(key: &[u8]) -> Option<u64> {
    let rest = key.strip_prefix(BTX_OK_PREFIX)?;
    if rest.len() != 8 {
        return None;
    }
    Some(u64::from_be_bytes(rest.try_into().ok()?))
}

/// What a merge has logged so far.
struct MergeLog {
    tx_id: u64,
    lane: u16,
    markers: std::cell::RefCell<Vec<Marker>>,
    new_ids: std::cell::RefCell<Vec<MemoryId>>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod disk;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod hot;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[path = "db/hot_stub.rs"]
mod hot;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use hot as disk;
#[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
mod tiered;
use disk::Disk;
pub use disk::DiskStats;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use disk::{block_checksum_backend, block_checksum_matches_scalar};
use hot::{Found, Hot};
pub use tiered::{PocketL0Config, PocketL0Stats, ValueBatch};

use crate::wal::clean_marker::{CleanMarker, PocketTail};
use crate::wal::engine::NextRecord;
use crate::wal::{
    CausalTokenVec, CheckpointMeta, ColdCompactStats, DurabilityToken, DurableFrontier,
    FileBackend, GateWaitStats, MAX_RECORD_BYTES, SectionBlob, SectionKind, StorageBackend,
    WalConfig, WalEngine, WalOp, WalRecord,
};

/// Controls when A5 `LangCodec` (Order-1 rANS) and A6 `DedupManifold` run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressionPolicy {
    /// Default: store hot foreground writes raw in `ValueManifold` for sub-microsecond
    /// `get_id()` and high-throughput `put_new()`; compress cold records
    /// asynchronously/explicitly during `compact()` while preserving immutable `MemoryId`s.
    HotRawColdRans,
    /// Space-first opt-in profile: run Order-1 rANS + MinHash/LSH dedup inline on every
    /// `put_new()` and decode inline on every `get_id()`.
    InlineRans,
}

/// Configuration for `KibanOmega`.
#[derive(Clone)]
pub struct KibanOmegaOptions {
    pub num_lanes: usize,
    pub enable_parity: bool,
    pub bg_flush_interval: Duration,
    pub arena_capacity: usize,
    pub decay_half_life_secs: f64,
    pub pk_slice_bytes: usize,
    /// With [`CompressionPolicy::InlineRans`], also put every new memory into an in-memory
    /// `DedupManifold`, which only feeds [`KibanOmega::dedup_stats`] (default: false). It keeps
    /// a copy of each distinct value, also of deleted memories, until the store is closed.
    /// No effect with other policies.
    pub enable_dedup: bool,
    pub lang_codec: Option<LangCodec>,
    pub compression_policy: CompressionPolicy,
    /// Byte budget for the NSDI '24 SIEVE cold-read decompression cache (default: 32 MiB).
    pub sieve_cache_bytes: usize,
    /// Write a binary checkpoint after every `n`-th `compact()` (0 = never). A checkpoint is the
    /// size of the live data, and a later compaction that rewrites the cold extents makes the
    /// previous checkpoint unusable, so frequent checkpoints trade throughput for reopen time.
    pub checkpoint_every_compactions: u32,
    /// Write a checkpoint when the database is dropped, so a clean shutdown reopens without
    /// replaying the WAL. A crash still recovers by replay (or from the last valid checkpoint).
    pub checkpoint_on_close: bool,
    /// Keep recently written keys in a `kiban-pocket` engine in front of everything else.
    /// `None` (the default) turns this off; a tier left by an earlier run is then moved to
    /// the cold tier on open. Needs a backend with a directory, x86-64 Linux and AVX2.
    ///
    /// Builds from before this option existed do not see that tier. Before going back to
    /// one, open the store once with `None`. See `docs/pocket-l0.md`.
    pub pocket_l0: Option<PocketL0Config>,
    /// Keep values and the embeddings that decide the final order of a search in an unnamed file
    /// next to the store instead of in RAM (default: false). Searches return the same as without.
    ///
    /// The kernel caches that file like any other, so this is about as fast as long as the machine
    /// has memory to spare, and much slower than RAM when it has not. The file needs about as much
    /// disk as the values and embeddings need RAM otherwise. The store then neither reads nor
    /// writes a checkpoint by itself, so every open replays the log.
    ///
    /// Can be changed with every open. Has no effect on a backend without a directory.
    pub low_memory: bool,
    /// Pre-WAL secret/credential guard applied to cognitive memory text before WAL/index writes.
    /// Defaults to [`SecretGuardMode::Redact`] so credentials never hit disk raw.
    pub secret_guard: SecretGuardMode,
    /// Caller-registered secret values scrubbed across raw, URL, JSON, Base64, and masked forms.
    pub known_secrets: Vec<KnownSecret>,
    /// Optional 32-byte signing key for keyed BLAKE3 provenance commitments (`KPR1` / `blame_memory`).
    pub signing_key: Option<SigningKey>,
    /// Create the store directory and metadata files when they are missing (default: true).
    /// When false, opening a missing or uninitialized store returns `NotFound` without
    /// creating any directory, metadata, lock, or WAL files.
    pub create_if_missing: bool,
}

impl Default for KibanOmegaOptions {
    fn default() -> Self {
        Self {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 4 * 1024 * 1024,
            decay_half_life_secs: 86_400.0 * 7.0,
            pk_slice_bytes: 256 * 1024, // 256 KiB Pareto knee from B10
            enable_dedup: false,
            lang_codec: None,
            compression_policy: CompressionPolicy::HotRawColdRans,
            sieve_cache_bytes: 32 * 1024 * 1024,
            checkpoint_every_compactions: 0,
            checkpoint_on_close: true,
            pocket_l0: None,
            low_memory: false,
            secret_guard: SecretGuardMode::default(),
            known_secrets: Vec::new(),
            signing_key: None,
            create_if_missing: true,
        }
    }
}

/// Immutable lightweight snapshot descriptor for `diff_snapshots()` & verification.
#[derive(Clone, Debug)]
pub struct EngineSnapshot {
    pub stamp: HlcStamp,
    pub lthash: LtHash,
    pub syndrome: SyndromeSketch<64>,
    pub live_keys: usize,
}

/// Telemetry returned by `KibanOmega::compact()`.
#[derive(Clone, Copy, Debug)]
pub struct CompactReport {
    /// Total ordered keys indexed across all shards' `TransportIndex` generations
    /// (including shards whose `TransportIndex` was reused without rebuilding).
    pub transport_keys_indexed: usize,
    pub cold_compressed_records: usize,
    pub dedup_rebased_records: usize,
    /// True iff:
    /// 1. Every carried-proof delta check executed during this compaction matched
    ///    (`base_carried_lthash + delta_lt == live_ordered_lthash`),
    /// 2. The cold-tier WAL `CompactionProof` matched, AND
    /// 3. Every shard whose rotating incremental `LtHash` scan completed during
    ///    this compaction matched `base_carried_lthash`.
    ///
    /// Does NOT claim that unchanged entries outside the rotating scan window
    /// were re-hashed in this compaction; see `lthash_entries_verified` and
    /// `lthash_shards_verified` for exact coverage, or call
    /// [`KibanOmega::verify_all_ordered_shards`] for an immediate full scan.
    pub lthash_verified: bool,
    /// True iff `crc32c_combine` over the stored immutable `key_block_crcs`
    /// matched the recomputed key CRC32C (and strict key sort order) for every
    /// block scanned by the rotating incremental verifier during this compaction.
    ///
    /// Replaces the previous redundant double-pass CRC over the same merged array.
    /// See `crc_blocks_verified` for how many blocks were actually checked.
    pub crc_combine_verified: bool,
    /// Number of base entries whose `LtHash` was actually recomputed from raw
    /// `(key, value)` bytes by the rotating incremental verifier during this
    /// compaction (bounded by `INCREMENTAL_VERIFY_BUDGET`).
    pub lthash_entries_verified: usize,
    /// Number of ordered shards whose rotating incremental `LtHash` sweep
    /// completed during this compaction.
    pub lthash_shards_verified: usize,
    /// Total number of ordered shards in the engine.
    pub lthash_shards_total: usize,
    /// Number of immutable `VERIFY_BLOCK_ENTRIES`-key blocks verified with
    /// `crc32c_combine` and strict sort-order checking during this compaction.
    pub crc_blocks_verified: usize,
    /// Number of ordered shards that performed a full merge + `TransportIndex`
    /// rebuild during this compaction.
    pub ordered_shards_rebuilt: usize,
    /// Total number of keys placed into rebuilt `TransportIndex` generations
    /// during this compaction (0 for overwrite-only compaction).
    pub ordered_keys_rebuilt: usize,
    /// Number of overwrites folded into existing `base` slots in place during
    /// this compaction without rebuilding `TransportIndex`.
    pub ordered_overwrites_absorbed: usize,
    /// Number of ordered shards whose small new-key delta was left deferred
    /// (coalesced into a single compact `SealedDelta`) instead of rebuilding.
    pub ordered_deltas_deferred: usize,
}

/// Cache-line-aligned per-lane hot shard (`RwLock`-protected) so concurrent threads
/// across lanes never contend on a global lock during `put_new`, `top_important`,
/// or `recent_for_agent`.
#[repr(C, align(64))]
struct HotAgentShard {
    top_memories: HashMap<u32, TopMemories>,
    syndrome: SyndromeSketch<64>,
    hlc: CoreHlc,
    seq: u64,
}

/// Shared immutable byte payload used for ordered keys and values so immutable
/// generations share payload allocations without copying bytes across merges.
type SharedBytes = Arc<[u8]>;

/// Fast deterministic non-cryptographic hasher for in-memory shard deltas.
/// Processes 8-byte chunks with golden-ratio mixing (zero SipHash overhead).
#[derive(Clone, Copy, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        let mut h = self.0;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(FX_SEED);
        }
        self.0 = h;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(FX_SEED);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Sparse immutable delta produced by sealing a shard's `active` map.
type OrderedDelta = HashMap<SharedBytes, SharedBytes, FxBuildHasher>;

/// Cache-line-aligned per-shard slot separating writer-writer WAL ordering from
/// the shard's read/write state lock. Readers and compaction never acquire
/// `write_order`, so `get_key` / `get_batch_pipelined` never stall during
/// `wal.put()` or off-lock `LtHash::from_kv()` computation.
#[repr(align(64))]
struct OrderedShardSlot {
    write_order: Mutex<()>,
    state: RwLock<OrderedShard>,
}

impl OrderedShardSlot {
    fn new(shard: OrderedShard) -> Self {
        Self {
            write_order: Mutex::new(()),
            state: RwLock::new(shard),
        }
    }

    #[cfg(test)]
    #[inline]
    fn lock(
        &self,
    ) -> std::sync::LockResult<std::sync::RwLockWriteGuard<'_, OrderedShard>> {
        self.state.write()
    }
}

/// Target total word-local delta-gate memory across all ordered shards (256 KiB,
/// matching the sweet spot in `examples/delta_gate.rs` and `docs/sustained/delta-gate.txt`).
const DELTA_GATE_TOTAL_BYTES: usize = 256 * 1024;
const DELTA_GATE_MIN_WORDS: usize = 512;
const DELTA_GATE_MAX_WORDS: usize = 1024;

/// The ordered shard, of `n`, that a key with this hash belongs to.
#[inline]
const fn shard_of(n: usize, hash: u64) -> usize {
    if n.is_power_of_two() { hash as usize & (n - 1) } else { hash as usize % n }
}

#[inline]
const fn delta_gate_words_for_shards(shard_count: usize) -> usize {
    let total_words = DELTA_GATE_TOTAL_BYTES / std::mem::size_of::<u64>();
    let denom = (if shard_count == 0 { 1 } else { shard_count }).next_power_of_two();
    let words = total_words / denom;
    if words < DELTA_GATE_MIN_WORDS {
        DELTA_GATE_MIN_WORDS
    } else if words > DELTA_GATE_MAX_WORDS {
        DELTA_GATE_MAX_WORDS
    } else {
        words
    }
}

/// Low `ceil(log2(shard_count))` bits correlate with shard routing (`hash % shard_count`).
/// Shifting past them keeps every `DeltaGate` word-index bit independent within a shard.
#[inline]
const fn shard_hash_shift(shard_count: usize) -> u32 {
    (if shard_count == 0 { 1 } else { shard_count }).next_power_of_two().trailing_zeros()
}

/// Three 6-bit word-local probes matching `examples/delta_gate.rs`.
#[inline]
const fn delta_gate_mask(hash: u64) -> u64 {
    (1u64 << ((hash >> 32) & 63))
        | (1u64 << ((hash >> 38) & 63))
        | (1u64 << ((hash >> 44) & 63))
}

/// Safe, word-local membership filter for a shard's sparse delta map(s),
/// modeled after `examples/delta_gate.rs`.
///
/// Allocates lazily on the first write into a delta and drops back to 0 bytes
/// at steady state. An empty backing slice represents the exact-fallback
/// wildcard ("may contain any key"), so false negatives are impossible.
#[derive(Clone, Debug)]
struct DeltaGate {
    words: Box<[u64]>,
    target_words: usize,
    shift: u32,
}

impl DeltaGate {
    #[inline]
    fn empty(target_words: usize, shift: u32) -> Self {
        debug_assert!(target_words.is_power_of_two());
        Self {
            words: Box::new([]),
            target_words,
            shift,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.words = Box::new([]);
    }

    #[inline]
    fn reserve(&mut self) {
        if self.words.is_empty() {
            self.words = vec![0u64; self.target_words].into_boxed_slice();
        }
    }

    #[inline]
    fn take(&mut self) -> Self {
        Self {
            words: std::mem::take(&mut self.words),
            target_words: self.target_words,
            shift: self.shift,
        }
    }

    #[inline]
    fn copy_from(&mut self, other: &Self) {
        debug_assert_eq!(self.target_words, other.target_words);
        debug_assert_eq!(self.shift, other.shift);
        if other.words.is_empty() {
            self.words = Box::new([]);
            return;
        }
        if self.words.len() != other.words.len() {
            self.words = other.words.clone();
        } else {
            self.words.copy_from_slice(&other.words);
        }
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        debug_assert_eq!(self.target_words, other.target_words);
        debug_assert_eq!(self.shift, other.shift);
        // Empty backing slice represents the exact-fallback wildcard.
        if self.words.is_empty() {
            return;
        }
        if other.words.is_empty() {
            self.words = Box::new([]);
            return;
        }
        debug_assert_eq!(self.words.len(), other.words.len());
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    #[inline]
    fn insert_hash(&mut self, hash: u64) {
        if self.words.is_empty() {
            self.words = vec![0u64; self.target_words].into_boxed_slice();
        }
        let idx = ((hash >> self.shift) as usize) & (self.words.len() - 1);
        self.words[idx] |= delta_gate_mask(hash);
    }

    #[inline]
    fn may_contain_hash(&self, hash: u64) -> bool {
        let len = self.words.len();
        if len == 0 {
            return true;
        }
        let idx = ((hash >> self.shift) as usize) & (len - 1);
        let mask = delta_gate_mask(hash);
        (self.words[idx] & mask) == mask
    }
}

/// Immutable sealed sparse delta paired with its exact word-local membership gate.
#[derive(Debug)]
struct SealedDelta {
    entries: OrderedDelta,
    gate: DeltaGate,
}

/// Number of sorted entries per immutable `key_block_crcs` verification block.
const VERIFY_BLOCK_ENTRIES: usize = 1_024;
/// Maximum base entries scanned per `try_compact()` by the rotating incremental
/// verifier (aligned to `VERIFY_BLOCK_ENTRIES`; at least 1 block if any shard is
/// non-empty). At ~540 ns/entry, 4,096 entries costs ~2.2 ms CPU per compaction
/// instead of re-hashing millions of unchanged entries.
const INCREMENTAL_VERIFY_BUDGET: usize = 4_096;
/// Maximum number of overwrites applied per `state.write()` lock hold during
/// in-place delta overwrite absorption. Keeps reader/writer tail latency flat.
const OVERWRITE_ABSORB_BATCH: usize = 256;
/// Cost-based merge threshold parameters:
/// - Rebuilding a shard of size `B` copies `O(B)` `Arc` pairs and rebuilds
///   `TransportIndex` (no unchanged entries are hashed).
/// - Deferring `D_new` unindexed keys in a compact `SealedDelta` adds one
///   word-local `DeltaGate` probe (~1-2 ns) per read. Each shard's gate has at
///   least `W = 512` 64-bit words (32K bits, 3 probes/word).
/// - Merging when `D_new >= B / MERGE_BASE_DIVISOR` (6.25% growth) bounds
///   amortized rebuild work to `O(1)` per inserted key across exponential growth.
/// - Tiny shards (`B <= MERGE_MIN_REBUILD_BASE`) merge immediately (`threshold = 1`)
///   so small shards stay completely flat at microsecond cost.
/// - Capping at `MAX_DELTA_NEW_KEYS` bounds `DeltaGate` load to `<= 4096 / 512 = 8`
///   keys/word (`fill = 1 - e^(-24/64) ≈ 31%`, false-positive rate `0.31^3 ≈ 3.1%`)
///   and bounds delta `HashMap` memory even when `B >> 65K`.
const MERGE_BASE_DIVISOR: usize = 16;
const MERGE_MIN_REBUILD_BASE: usize = 256;
const MAX_DELTA_NEW_KEYS: usize = 4_096;
/// Maximum number of sealed deltas before forcing a merge when `base` is shared
/// (cannot be mutated in place).
const MAX_SEALED_DELTAS: usize = 4;

/// Pockets a lookup walks past before it turns to binary search. Runs of up to 4 pockets
/// with one coordinate, there and back, are still walked, as that is cheaper.
const MAX_POCKET_STEPS: usize = 8;

/// Returns the number of distinct new (unindexed) keys in a shard's delta layer
/// at which compaction triggers a full merge + `TransportIndex` rebuild.
#[inline]
const fn ordered_merge_threshold(base_len: usize) -> usize {
    if base_len <= MERGE_MIN_REBUILD_BASE {
        1
    } else {
        let ratio = base_len / MERGE_BASE_DIVISOR;
        if ratio < 1 {
            1
        } else if ratio > MAX_DELTA_NEW_KEYS {
            MAX_DELTA_NEW_KEYS
        } else {
            ratio
        }
    }
}

/// Computes `(crc32c, byte_len)` for each `VERIFY_BLOCK_ENTRIES` slice of keys
/// in a sorted `OrderedGeneration`.
///
/// Each key is prefixed by its 4-byte little-endian length so key-boundary
/// shifts inside a block cannot collide. Keys and positions in an
/// `OrderedGeneration` never change on in-place value overwrites, so these
/// block CRCs stay valid across in-place overwrites and are verified via
/// `crc32c_combine` during rotating incremental verification.
fn compute_key_block_crcs(entries: &[(SharedBytes, SharedBytes)]) -> Box<[(u32, usize)]> {
    if entries.is_empty() {
        return Box::new([]);
    }
    let num_blocks = entries.len().div_ceil(VERIFY_BLOCK_ENTRIES);
    let mut out = Vec::with_capacity(num_blocks);
    let mut scratch = Vec::with_capacity(16 * 1024);
    for chunk in entries.chunks(VERIFY_BLOCK_ENTRIES) {
        scratch.clear();
        for (k, _) in chunk {
            scratch.extend_from_slice(&(k.len() as u32).to_le_bytes());
            scratch.extend_from_slice(k);
        }
        out.push((fast_crc32(&scratch), scratch.len()));
    }
    out.into_boxed_slice()
}

/// Tracks an in-progress rotating incremental `LtHash` scan over `shard.base`.
///
/// Never pins an `Arc<OrderedGeneration>` between compactions: concurrent
/// in-place overwrites at `pos < cursor` add their `lt_delta` to `running_lt`,
/// while overwrites at `pos >= cursor` will be read directly when the scan
/// reaches `pos`. If a merge replaces `shard.base` (changing `gen_id`), the
/// scan resets cleanly to cursor 0 on the next step.
struct ShardVerifyState {
    active: bool,
    gen_id: u64,
    cursor: usize,
    running_lt: LtHash,
}

impl ShardVerifyState {
    const fn idle() -> Self {
        Self {
            active: false,
            gen_id: 0,
            cursor: 0,
            running_lt: LtHash::zero(),
        }
    }

    /// Progress of a sweep over generation `gen_id`, if one is under way.
    fn progress(&self, gen_id: u64) -> Option<(usize, LtHash)> {
        (self.active && self.gen_id == gen_id).then(|| (self.cursor, self.running_lt.clone()))
    }

    fn reset(&mut self) {
        self.active = false;
        self.gen_id = 0;
        self.cursor = 0;
        self.running_lt = LtHash::zero();
    }
}

/// Immutable, sorted, deduplicated generation for a single `OrderedShard`.
///
/// Keys, key order, `transport`, and `key_block_crcs` are strictly immutable
/// for the lifetime of the generation. Value `Arc<[u8]>` pointers inside
/// `entries` may be swapped in place via `Arc::get_mut` when no merge,
/// snapshot, checkpoint, or verifier scan holds another `Arc` clone.
#[derive(Clone, Debug)]
struct OrderedGeneration {
    entries: Box<[(SharedBytes, SharedBytes)]>,
    transport: TransportIndex,
    key_block_crcs: Box<[(u32, usize)]>,
    gen_id: u64,
}

impl OrderedGeneration {
    fn empty() -> Self {
        Self {
            entries: Box::new([]),
            transport: TransportIndex::build::<&[u8]>(&[], 1),
            key_block_crcs: Box::new([]),
            gen_id: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn get_index(&self, key: &[u8]) -> Option<usize> {
        let (pred, coord, fp) = self.transport.prefetch_key(key)?;
        self.get_index_prefetched(key, pred, coord, fp)
    }

    /// Second half of [`Self::get_index`], after [`TransportIndex::prefetch_key`].
    #[inline]
    fn get_index_prefetched(&self, key: &[u8], pred: usize, coord: u64, fp: u8) -> Option<usize> {
        let is_key = |i: u32| {
            let entry = &self.entries[i as usize];
            // Overlap the value DRAM miss with the key-verification DRAM miss.
            let vptr = entry.1.as_ptr();
            let vlen = entry.1.len();
            crate::simd::pocket::prefetch_read(vptr);
            if vlen > 1 && ((vptr as usize) & 63) + vlen > 64 {
                // SAFETY: `vlen > 1` guarantees `vlen - 1` is in-bounds of `entry.1`.
                crate::simd::pocket::prefetch_read(unsafe { vptr.add(vlen - 1) });
            }
            entry.0.as_ref() == key
        };
        match self.transport.probe_within(MAX_POCKET_STEPS, pred, coord, fp, is_key) {
            Some(found) => found.map(|i| i as usize),
            None => self.search_index(key),
        }
    }

    /// Finds a key whose pocket the index cannot tell from its neighbours.
    #[cold]
    #[inline(never)]
    fn search_index(&self, key: &[u8]) -> Option<usize> {
        self.entries.binary_search_by(|e| e.0.as_ref().cmp(key)).ok()
    }

    #[inline]
    fn get_entry(&self, key: &[u8]) -> Option<(&SharedBytes, &SharedBytes)> {
        self.get_index(key)
            .map(|idx| (&self.entries[idx].0, &self.entries[idx].1))
    }

    #[inline]
    fn get_value(&self, key: &[u8]) -> Option<&SharedBytes> {
        self.get_index(key).map(|idx| &self.entries[idx].1)
    }
}

// Route by key, independently of the caller's WAL lane. Multi-shard operations
// always acquire guards in increasing order before entering the WAL.
//
// Read precedence is strictly newest -> oldest: `active` -> `sealed` (rev) -> `base`.
// Steady state after recovery or merge keeps `active` and `sealed` empty and stores
// every committed ordered key and value once inside `base`.
#[repr(align(64))]
struct OrderedShard {
    base: Arc<OrderedGeneration>,
    /// Sealed immutable sparse deltas awaiting merge (oldest -> newest).
    sealed: Vec<Arc<SealedDelta>>,
    /// Sparse mutable delta containing only writes since the latest seal.
    active: OrderedDelta,
    /// Word-local membership gate covering `active` (empty when `active` is empty).
    active_gate: DeltaGate,
    /// Word-local union gate covering `sealed` when `sealed.len() >= 2`.
    /// When `sealed.len() == 1`, readers probe `sealed[0].gate` directly with zero copy.
    sealed_gate: DeltaGate,
    /// Exact unique live key count across `base`, `sealed`, and `active`.
    live_count: usize,
    /// Monotonic per-shard generation counter (advances on seal and base publish).
    next_gen_id: u64,
    /// Prevents overlapping merges on the same shard; cleared on publish or unwind.
    merge_in_flight: bool,
    syndrome: SyndromeSketch<64>,
    live_ordered_lthash: LtHash,
    /// Carried `LtHash` of `base.entries` ONLY (updated on init, in-place base
    /// overwrite, batched overwrite absorption, and merge). Allows compaction
    /// to verify deltas in `O(|deltas|)` hashes while the rotating incremental
    /// verifier independently checks unchanged `base` entries.
    base_carried_lthash: LtHash,
    /// Incremental rotating `LtHash` verification cursor over `base.entries`.
    verify_state: ShardVerifyState,
    /// The keys of all deltas in order, for scans.
    delta_order: RwLock<DeltaOrder>,
}

/// The keys of a shard's deltas in order. Scans build it and keep it sorted; until the
/// first scan, writes pay nothing for it.
///
/// Once built, it has every key of every delta. It may also have keys that have since been
/// merged into `base`.
#[derive(Default)]
struct DeltaOrder {
    built: bool,
    sorted: BTreeSet<SharedBytes>,
    /// Added since the last scan. The next one sorts them in, so that writes need not.
    fresh: Vec<SharedBytes>,
    #[cfg(test)]
    rebuilds: usize,
}

impl DeltaOrder {
    /// This many keys are never worth starting over for.
    const FEW: usize = 1024;

    /// A key is new in a delta.
    #[inline]
    fn add(&mut self, key: &SharedBytes) {
        if self.built {
            self.fresh.push(Arc::clone(key));
            if self.fresh.len() > self.sorted.len() + Self::FEW {
                // Nobody has scanned for long. Sorting from scratch is as good by now, and
                // until then there is no need to remember anything.
                self.clear();
            }
        }
    }

    fn remove(&mut self, key: &[u8]) {
        self.sort_fresh();
        self.sorted.remove(key);
    }

    fn clear(&mut self) {
        self.built = false;
        self.sorted = BTreeSet::new();
        self.fresh = Vec::new();
    }

    fn sort_fresh(&mut self) {
        self.sorted.extend(self.fresh.drain(..));
    }

    /// Whether a scan can use it as it is, with `live` keys in the deltas.
    fn ready(&self, live: usize) -> bool {
        self.built && self.fresh.is_empty() && !self.mostly_stale(live)
    }

    fn mostly_stale(&self, live: usize) -> bool {
        // An empty delta costs nothing to rebuild from, and lets go of all keys.
        self.sorted.len() > if live == 0 { 0 } else { 2 * live + Self::FEW }
    }
}

/// Keys to take out of an `OrderedShard`, with everything that takes long already done.
struct Removal<'k> {
    /// Keys the shard has, and their hashes.
    keys: Vec<(&'k [u8], u64)>,
    /// `base` without them; `None` if it had none of them.
    base: Option<OrderedGeneration>,
    base_lt: LtHash,
    live_lt: LtHash,
}

impl OrderedShard {
    /// Prepares the removal of `keys` (no duplicates) with their hashes. The result is
    /// valid until the shard's keys or values, or its `base`, change. One removal
    /// rebuilds `base` once, however many keys it takes out.
    fn plan_removal<'k>(&self, keys: impl IntoIterator<Item = (&'k [u8], u64)>) -> Removal<'k> {
        let mut out = Removal {
            keys: Vec::new(),
            base: None,
            base_lt: LtHash::zero(),
            live_lt: LtHash::zero(),
        };
        let mut gone = Vec::new();
        for (key, hash) in keys {
            let Some(live) = self.get_shared_hashed(key, hash) else { continue };
            out.live_lt.insert_kv(key, live);
            out.keys.push((key, hash));
            if let Some(i) = self.base.get_index(key) {
                out.base_lt.insert_kv(key, &self.base.entries[i].1);
                gone.push(i);
            }
        }
        if !gone.is_empty() {
            gone.sort_unstable();
            let mut gone = gone.into_iter().peekable();
            let entries: Box<[_]> = (self.base.entries.iter().enumerate())
                .filter(|(i, _)| gone.next_if_eq(i).is_none())
                .map(|(_, e)| e.clone())
                .collect();
            let items: Vec<_> = entries
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.as_ref(), i as u32))
                .collect();
            let transport = TransportIndex::build(&items, 1);
            let key_block_crcs = compute_key_block_crcs(&entries);
            out.base = Some(OrderedGeneration { entries, transport, key_block_crcs, gen_id: 0 });
        }
        out
    }

    fn apply_removal(&mut self, plan: Removal<'_>) {
        for (key, hash) in &plan.keys {
            self.active.remove(*key);
            self.delta_order.get_mut().unwrap().remove(key);
            self.live_count -= 1;
            self.syndrome.toggle(*hash);
        }
        if self.active.is_empty() {
            self.active_gate.clear();
        }
        // Gates may stay as they are: they only ever say "maybe".
        for delta in &mut self.sealed {
            if plan.keys.iter().any(|(k, _)| delta.entries.contains_key(*k)) {
                let mut entries = delta.entries.clone();
                plan.keys.iter().for_each(|(k, _)| drop(entries.remove(*k)));
                *delta = Arc::new(SealedDelta { entries, gate: delta.gate.clone() });
            }
        }
        self.live_ordered_lthash.sub_assign(&plan.live_lt);
        if let Some(mut base) = plan.base {
            self.next_gen_id = self.next_gen_id.wrapping_add(1);
            base.gen_id = self.next_gen_id;
            self.base = Arc::new(base);
            self.base_carried_lthash.sub_assign(&plan.base_lt);
            self.verify_state.reset();
        }
    }
}

impl OrderedShard {
    /// Removes all keys that start with `prefix`.
    fn drop_prefix(&mut self, prefix: &[u8]) {
        let sealed = self.sealed.iter().flat_map(|d| d.entries.keys());
        let keys = self.base.entries.iter().map(|e| &e.0).chain(sealed).chain(self.active.keys());
        let keys: BTreeSet<SharedBytes> = keys.filter(|k| k.starts_with(prefix)).cloned().collect();
        if !keys.is_empty() {
            let plan = self.plan_removal(keys.iter().map(|k| (&k[..], hash_key_64(k).max(1))));
            self.apply_removal(plan);
        }
    }

    fn empty(shard_count: usize) -> Self {
        let gate_words = delta_gate_words_for_shards(shard_count);
        let gate_shift = shard_hash_shift(shard_count);
        Self {
            base: Arc::new(OrderedGeneration::empty()),
            sealed: Vec::new(),
            active: OrderedDelta::with_hasher(FxBuildHasher),
            active_gate: DeltaGate::empty(gate_words, gate_shift),
            delta_order: Default::default(),
            sealed_gate: DeltaGate::empty(gate_words, gate_shift),
            live_count: 0,
            next_gen_id: 0,
            merge_in_flight: false,
            syndrome: SyndromeSketch::new(),
            live_ordered_lthash: LtHash::zero(),
            base_carried_lthash: LtHash::zero(),
            verify_state: ShardVerifyState::idle(),
        }
    }

    /// Consumes `active` during recovery to build the initial immutable `base`
    /// generation with zero byte copies and empty deltas/gates.
    fn rebuild_initial_base(&mut self) {
        debug_assert!(self.base.len() == 0 && self.sealed.is_empty());
        debug_assert!(self.active_gate.is_empty() && self.sealed_gate.is_empty());
        let mut entries_vec: Vec<(SharedBytes, SharedBytes)> =
            std::mem::take(&mut self.active).into_iter().collect();
        entries_vec.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let entries: Box<[(SharedBytes, SharedBytes)]> = entries_vec.into_boxed_slice();
        let items: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.as_ref(), i as u32))
            .collect();
        let transport = TransportIndex::build(&items, 1);
        let key_block_crcs = compute_key_block_crcs(&entries);
        self.active_gate.clear();
        self.sealed_gate.clear();
        self.next_gen_id = self.next_gen_id.wrapping_add(1);
        self.live_count = entries.len();
        self.base = Arc::new(OrderedGeneration {
            entries,
            transport,
            key_block_crcs,
            gen_id: self.next_gen_id,
        });
        self.base_carried_lthash = self.live_ordered_lthash.clone();
        self.verify_state.reset();
    }

    #[inline]
    fn has_deltas(&self) -> bool {
        !self.active.is_empty() || !self.sealed.is_empty()
    }

    #[inline]
    fn get_sealed_entry_hashed(
        &self,
        key: &[u8],
        hash: u64,
    ) -> Option<(&SharedBytes, &SharedBytes)> {
        let sealed_len = self.sealed.len();
        if sealed_len == 0 {
            return None;
        }
        if sealed_len == 1 {
            let delta = &self.sealed[0];
            if delta.gate.may_contain_hash(hash) {
                return delta.entries.get_key_value(key);
            }
            return None;
        }
        if !self.sealed_gate.may_contain_hash(hash) {
            return None;
        }
        for delta in self.sealed.iter().rev() {
            if delta.gate.may_contain_hash(hash)
                && let Some(entry) = delta.entries.get_key_value(key)
            {
                return Some(entry);
            }
        }
        None
    }

    #[inline]
    fn get_delta_shared_hashed(&self, key: &[u8], hash: u64) -> Option<&SharedBytes> {
        if !self.active.is_empty()
            && self.active_gate.may_contain_hash(hash)
            && let Some(v) = self.active.get(key)
        {
            return Some(v);
        }
        let sealed_len = self.sealed.len();
        if sealed_len == 1 {
            let delta = &self.sealed[0];
            if delta.gate.may_contain_hash(hash) {
                return delta.entries.get(key);
            }
        } else if sealed_len > 1 && self.sealed_gate.may_contain_hash(hash) {
            for delta in self.sealed.iter().rev() {
                if delta.gate.may_contain_hash(hash)
                    && let Some(v) = delta.entries.get(key)
                {
                    return Some(v);
                }
            }
        }
        None
    }

    #[inline]
    fn get_shared_hashed(&self, key: &[u8], hash: u64) -> Option<&SharedBytes> {
        if self.has_deltas()
            && let Some(v) = self.get_delta_shared_hashed(key, hash)
        {
            return Some(v);
        }
        self.base.get_value(key)
    }

    #[inline]
    fn get_delta_entry_hashed(
        &self,
        key: &[u8],
        hash: u64,
    ) -> Option<(&SharedBytes, &SharedBytes)> {
        if !self.active.is_empty()
            && self.active_gate.may_contain_hash(hash)
            && let Some(entry) = self.active.get_key_value(key)
        {
            return Some(entry);
        }
        self.get_sealed_entry_hashed(key, hash)
    }

    fn rebuild_sealed_gate(&mut self) {
        if self.sealed.len() <= 1 {
            self.sealed_gate.clear();
            return;
        }
        self.sealed_gate.copy_from(&self.sealed[0].gate);
        for delta in &self.sealed[1..] {
            self.sealed_gate.union_with(&delta.gate);
        }
    }

    /// The keys of all deltas in order, brought up to date.
    fn delta_order(&self) -> RwLockReadGuard<'_, DeltaOrder> {
        // Compaction leaves some keys in several deltas, so this may count too many.
        let live = self.active.len() + self.sealed.iter().map(|d| d.entries.len()).sum::<usize>();
        let order = self.delta_order.read().unwrap();
        if order.ready(live) {
            return order;
        }
        drop(order);
        let mut order = self.delta_order.write().unwrap();
        if !order.built || order.mostly_stale(live) {
            order.clear();
            let maps = self.sealed.iter().map(|d| &d.entries).chain([&self.active]);
            order.sorted = maps.flat_map(|m| m.keys().cloned()).collect();
            order.built = true;
            #[cfg(test)]
            (order.rebuilds += 1);
        } else {
            order.sort_fresh();
        }
        drop(order);
        // Still up to date: adding a key takes `&mut self`.
        self.delta_order.read().unwrap()
    }

    /// Pairs with keys from `start` on and before `end`, in order: the first `most`.
    fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize, out: &mut Vec<(SharedBytes, SharedBytes)>) {
        let order = self.delta_order();
        let inside = |k: &[u8]| end.is_none_or(|e| k < e);
        let base = &self.base.entries;
        let mut base = base[base.partition_point(|e| e.0.as_ref() < start)..].iter().take_while(|e| inside(&e.0)).peekable();
        let names = order.sorted.range::<[u8], _>((Bound::Included(start), Bound::Unbounded));
        let mut names = names.take_while(|k| inside(k)).peekable();
        let full = out.len().saturating_add(most);
        while out.len() < full {
            let from_base = match (base.peek(), names.peek()) {
                (None, None) => return,
                (Some(b), Some(n)) => b.0 < **n,
                (b, _) => b.is_some(),
            };
            if from_base {
                out.extend(base.next().cloned());
            } else {
                let k = names.next().unwrap();
                base.next_if(|b| b.0 == *k);
                out.extend(self.get_shared_hashed(k, hash_key_64(k).max(1)).map(|v| (k.clone(), v.clone())));
            }
        }
    }

    /// Cheap O(1) seal: moves `(active, active_gate)` into an immutable
    /// `Arc<SealedDelta>` on `sealed` without cloning any keys or values.
    /// Zero extra gate copy on the 0 -> 1 transition; updates the union gate
    /// only when 2+ sealed deltas coexist. Returns `true` if a non-empty delta
    /// was sealed.
    fn seal_active(&mut self) -> bool {
        if self.active.is_empty() {
            return false;
        }
        let old_len = self.sealed.len();
        // Perform fallible reservations before taking `active` / `active_gate`.
        self.sealed.reserve(1);
        if old_len >= 1 {
            self.sealed_gate.reserve();
        }
        let entries = std::mem::take(&mut self.active);
        let gate = self.active_gate.take();
        self.sealed.push(Arc::new(SealedDelta { entries, gate }));
        if old_len == 1 {
            self.sealed_gate.copy_from(&self.sealed[0].gate);
            self.sealed_gate.union_with(&self.sealed[1].gate);
        } else if old_len >= 2 {
            self.sealed_gate.union_with(&self.sealed[old_len].gate);
        }
        self.next_gen_id = self.next_gen_id.wrapping_add(1);
        true
    }

    /// Applies an already-ordered, WAL-durable write into `active`, reusing the
    /// caller's `key_arc` and `is_overwrite` result from under `write_order`.
    #[inline]
    fn apply_active_hashed(
        &mut self,
        key: &[u8],
        hash: u64,
        key_arc: SharedBytes,
        value: SharedBytes,
        is_overwrite: bool,
    ) {
        if !self.active.is_empty()
            && self.active_gate.may_contain_hash(hash)
            && let Some(slot) = self.active.get_mut(key)
        {
            *slot = value;
            return;
        }
        self.active_gate.insert_hash(hash);
        if !is_overwrite {
            self.live_count += 1;
        }
        self.delta_order.get_mut().unwrap().add(&key_arc);
        self.active.insert(key_arc, value);
    }

    /// Upserts `(key, value)` into the sparse `active` delta.
    ///
    /// Reuses existing key `Arc<[u8]>` allocations whenever overwriting a key
    /// already present in `active`, `sealed`, or `base`, returning the shadowed
    /// previous value (if any) so `live_ordered_lthash` stays exact.
    /// Uses `active_gate` / `sealed_gate` to skip unnecessary `HashMap` searches.
    fn upsert_active_hashed(
        &mut self,
        key: &[u8],
        hash: u64,
        value: SharedBytes,
    ) -> Option<SharedBytes> {
        if !self.active.is_empty()
            && self.active_gate.may_contain_hash(hash)
            && let Some(slot) = self.active.get_mut(key)
        {
            return Some(std::mem::replace(slot, value));
        }
        if let Some((existing_key, existing_val)) = self
            .get_sealed_entry_hashed(key, hash)
            .or_else(|| self.base.get_entry(key))
        {
            let shared_key = Arc::clone(existing_key);
            let old_val = Arc::clone(existing_val);
            // Set gate bit before inserting into `active` so allocation happens first.
            self.active_gate.insert_hash(hash);
            self.delta_order.get_mut().unwrap().add(&shared_key);
            self.active.insert(shared_key, value);
            return Some(old_val);
        }
        self.active_gate.insert_hash(hash);
        self.live_count += 1;
        let key: SharedBytes = Arc::from(key);
        self.delta_order.get_mut().unwrap().add(&key);
        self.active.insert(key, value);
        None
    }
}

struct MergeGuard<'a> {
    shard: &'a RwLock<OrderedShard>,
    active: bool,
}

impl Drop for MergeGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut shard) = self.shard.write()
        {
            shard.merge_in_flight = false;
        }
    }
}

struct MergeInput {
    base: Arc<OrderedGeneration>,
    /// Exact number of oldest `sealed` deltas captured from the shard.
    sealed_count: usize,
    deltas: Vec<Arc<SealedDelta>>,
    in_lt: LtHash,
    base_carried_lt: LtHash,
    next_base_gen_id: u64,
}

struct MergeOutput {
    /// `None` when `deltas` was empty (no rebuild needed).
    new_base: Option<Arc<OrderedGeneration>>,
    out_lt: LtHash,
    new_base_carried_lt: LtHash,
    bytes: usize,
    indexed_len: usize,
}

struct ShardCompactStats {
    in_lt: LtHash,
    out_lt: LtHash,
    base_len: usize,
    rebuilt: bool,
    keys_rebuilt: usize,
    overwrites_absorbed: usize,
    deferred: bool,
    /// Set when a full merge finished the in-progress rotating sweep of the
    /// `base` it retired.
    finished_sweep: Option<BaseRangeCheck>,
}

/// Recomputed proofs over a block-aligned range of a generation's entries.
struct BaseRangeCheck {
    lt: LtHash,
    entries: usize,
    crc_blocks: usize,
    lt_ok: bool,
    crc_ok: bool,
}

/// Rehashes `base.entries[start..end]` and checks key order and key block CRCs.
/// `start` must be a multiple of `VERIFY_BLOCK_ENTRIES`. `lt_ok` is left `true`:
/// only a caller that has covered the whole generation can compare `lt`.
fn check_base_range(base: &OrderedGeneration, start: usize, end: usize) -> BaseRangeCheck {
    use crate::integrity::crc32c_combine;
    debug_assert!(start.is_multiple_of(VERIFY_BLOCK_ENTRIES));
    let mut lt = LtHash::zero();
    let mut crc_ok = true;
    let mut expected_crc = 0u32;
    let mut actual_crc = 0u32;
    let mut crc_blocks = 0usize;
    let mut scratch = Vec::with_capacity(16 * 1024);
    let mut prev_key: Option<&[u8]> = start
        .checked_sub(1)
        .map(|prev| base.entries[prev].0.as_ref());
    let first_block = start / VERIFY_BLOCK_ENTRIES;
    for (rel, blk) in base.entries[start..end]
        .chunks(VERIFY_BLOCK_ENTRIES)
        .enumerate()
    {
        scratch.clear();
        for (k, v) in blk {
            if prev_key.is_some_and(|prev| prev >= k.as_ref()) {
                crc_ok = false;
            }
            prev_key = Some(k.as_ref());
            lt.insert_kv(k, v);
            scratch.extend_from_slice(&(k.len() as u32).to_le_bytes());
            scratch.extend_from_slice(k);
        }
        actual_crc = crc32c_combine(actual_crc, fast_crc32(&scratch), scratch.len());
        if let Some(&(exp_crc, exp_len)) = base.key_block_crcs.get(first_block + rel) {
            expected_crc = crc32c_combine(expected_crc, exp_crc, exp_len);
        } else {
            crc_ok = false;
        }
        crc_blocks += 1;
    }
    BaseRangeCheck {
        lt,
        entries: end - start,
        crc_blocks,
        lt_ok: true,
        crc_ok: crc_ok && expected_crc == actual_crc,
    }
}

/// Finishes an in-progress rotating sweep of a `base` that a full merge is about
/// to retire. A merge resets the sweep, so without this a shard merged on every
/// compaction would never be fully verified and would hold up the rotation.
///
/// `sweep` is `(cursor, running_lt)` captured under the same lock as `base` and
/// `carried_lt`; the held `Arc` keeps `base` unchanged since then.
fn finish_sweep(
    base: &OrderedGeneration,
    carried_lt: &LtHash,
    sweep: Option<(usize, LtHash)>,
) -> Option<BaseRangeCheck> {
    let (cursor, mut running_lt) = sweep?;
    let mut check = check_base_range(base, cursor, base.len());
    running_lt.add_assign(&check.lt);
    check.lt_ok = running_lt == *carried_lt;
    Some(check)
}

struct IncrementalVerifyStats {
    entries_verified: usize,
    shards_verified: usize,
    crc_blocks_verified: usize,
    lt_ok: bool,
    crc_ok: bool,
}

fn merge_base_with_sorted<'a>(
    base: &'a [(SharedBytes, SharedBytes)],
    delta: impl Iterator<Item = (&'a SharedBytes, &'a SharedBytes)>,
    delta_len_hint: usize,
) -> Box<[(SharedBytes, SharedBytes)]> {
    let mut out = Vec::with_capacity(base.len() + delta_len_hint);
    let mut bi = base.iter().peekable();
    let mut di = delta.peekable();
    loop {
        match (bi.peek(), di.peek()) {
            (Some((bk, bv)), Some((dk, dv))) => match bk.as_ref().cmp(dk.as_ref()) {
                std::cmp::Ordering::Less => {
                    out.push((Arc::clone(bk), Arc::clone(bv)));
                    bi.next();
                }
                std::cmp::Ordering::Greater => {
                    out.push((Arc::clone(dk), Arc::clone(dv)));
                    di.next();
                }
                std::cmp::Ordering::Equal => {
                    // Newer delta shadows base.
                    out.push((Arc::clone(dk), Arc::clone(dv)));
                    bi.next();
                    di.next();
                }
            },
            (Some((bk, bv)), None) => {
                out.push((Arc::clone(bk), Arc::clone(bv)));
                bi.next();
            }
            (None, Some((dk, dv))) => {
                out.push((Arc::clone(dk), Arc::clone(dv)));
                di.next();
            }
            (None, None) => break,
        }
    }
    out.into_boxed_slice()
}

/// Merges `base` with sorted `delta` entries and computes the exact `LtHash`
/// difference over ONLY the changed/inserted entries (`O(|delta|)` hashes).
fn merge_base_with_sorted_and_delta_lt<'a>(
    base: &'a [(SharedBytes, SharedBytes)],
    delta: impl Iterator<Item = (&'a SharedBytes, &'a SharedBytes)>,
    delta_len_hint: usize,
) -> (Box<[(SharedBytes, SharedBytes)]>, LtHash) {
    let mut out = Vec::with_capacity(base.len() + delta_len_hint);
    let mut delta_lt = LtHash::zero();
    let mut bi = base.iter().peekable();
    let mut di = delta.peekable();
    loop {
        match (bi.peek(), di.peek()) {
            (Some((bk, bv)), Some((dk, dv))) => match bk.as_ref().cmp(dk.as_ref()) {
                std::cmp::Ordering::Less => {
                    out.push((Arc::clone(bk), Arc::clone(bv)));
                    bi.next();
                }
                std::cmp::Ordering::Greater => {
                    delta_lt.insert_kv(dk, dv);
                    out.push((Arc::clone(dk), Arc::clone(dv)));
                    di.next();
                }
                std::cmp::Ordering::Equal => {
                    // Newer delta shadows base; hash only the replaced pair.
                    delta_lt.remove_kv(bk, bv);
                    delta_lt.insert_kv(dk, dv);
                    out.push((Arc::clone(dk), Arc::clone(dv)));
                    bi.next();
                    di.next();
                }
            },
            (Some((bk, bv)), None) => {
                out.push((Arc::clone(bk), Arc::clone(bv)));
                bi.next();
            }
            (None, Some((dk, dv))) => {
                delta_lt.insert_kv(dk, dv);
                out.push((Arc::clone(dk), Arc::clone(dv)));
                di.next();
            }
            (None, None) => break,
        }
    }
    (out.into_boxed_slice(), delta_lt)
}

/// Merges `base` with immutable `deltas` (ordered oldest -> newest) without
/// copying key/value bytes or hashing unchanged `base` entries.
fn merge_generations_with_lt(
    base: &OrderedGeneration,
    deltas: &[Arc<SealedDelta>],
) -> (Box<[(SharedBytes, SharedBytes)]>, LtHash) {
    debug_assert!(!deltas.is_empty());
    if deltas.len() == 1 {
        let mut sorted: Vec<(&SharedBytes, &SharedBytes)> =
            Vec::with_capacity(deltas[0].entries.len());
        sorted.extend(deltas[0].entries.iter());
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let len = sorted.len();
        return merge_base_with_sorted_and_delta_lt(&base.entries, sorted.into_iter(), len);
    }
    let cap: usize = deltas.iter().map(|d| d.entries.len()).sum();
    let mut combined: HashMap<&[u8], (&SharedBytes, &SharedBytes), FxBuildHasher> =
        HashMap::with_capacity_and_hasher(cap, FxBuildHasher);
    for delta in deltas {
        for (k, v) in delta.entries.iter() {
            combined.insert(k.as_ref(), (k, v));
        }
    }
    let mut sorted: Vec<(&SharedBytes, &SharedBytes)> = combined.into_values().collect();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let len = sorted.len();
    merge_base_with_sorted_and_delta_lt(&base.entries, sorted.into_iter(), len)
}

/// Phase 1 (under `shard_lock`): cheap O(1) seal of `active` onto `sealed` and
/// capture of immutable `Arc` references + point-in-time carried `LtHash`es.
#[cfg(test)]
fn begin_ordered_merge<'a>(shard_lock: &'a RwLock<OrderedShard>) -> (MergeGuard<'a>, MergeInput) {
    let mut shard = shard_lock.write().unwrap();
    assert!(
        !shard.merge_in_flight,
        "concurrent merge started on the same ordered shard"
    );
    shard.merge_in_flight = true;
    shard.seal_active();
    let base = Arc::clone(&shard.base);
    let sealed_count = shard.sealed.len();
    let deltas: Vec<Arc<SealedDelta>> = shard.sealed.iter().map(Arc::clone).collect();
    let in_lt = shard.live_ordered_lthash.clone();
    let base_carried_lt = shard.base_carried_lthash.clone();
    let next_base_gen_id = shard.next_gen_id.wrapping_add(1);
    if !deltas.is_empty() {
        shard.next_gen_id = next_base_gen_id;
    }
    drop(shard);
    let guard = MergeGuard {
        shard: shard_lock,
        active: true,
    };
    let input = MergeInput {
        base,
        sealed_count,
        deltas,
        in_lt,
        base_carried_lt,
        next_base_gen_id,
    };
    (guard, input)
}

/// Phase 2 (zero locks held): merges immutable `base` + `sealed` deltas using
/// carried `LtHash` algebra so only changed/inserted entries are hashed, builds
/// the new `TransportIndex`, and computes immutable `key_block_crcs`.
fn build_ordered_merge(input: &MergeInput) -> MergeOutput {
    if input.deltas.is_empty() {
        return MergeOutput {
            new_base: None,
            out_lt: input.in_lt.clone(),
            new_base_carried_lt: input.base_carried_lt.clone(),
            bytes: 0,
            indexed_len: input.base.len(),
        };
    }

    let (merged, delta_lt) = merge_generations_with_lt(&input.base, &input.deltas);
    let new_base_carried_lt = input.base_carried_lt.add(&delta_lt);
    let out_lt = new_base_carried_lt.clone();
    let bytes: usize = merged.iter().map(|(k, v)| k.len() + v.len()).sum();

    let items: Vec<_> = merged
        .iter()
        .enumerate()
        .map(|(i, (k, _))| (k.as_ref(), i as u32))
        .collect();
    let transport = TransportIndex::build(&items, 1);
    let key_block_crcs = compute_key_block_crcs(&merged);
    let indexed_len = merged.len();
    let new_base = Arc::new(OrderedGeneration {
        entries: merged,
        transport,
        key_block_crcs,
        gen_id: input.next_base_gen_id,
    });
    MergeOutput {
        new_base: Some(new_base),
        out_lt,
        new_base_carried_lt,
        bytes,
        indexed_len,
    }
}

/// Phase 3 (under `shard_lock`): atomically installs `new_base`, updates
/// `base_carried_lthash`, resets the incremental verifier, and drains only the
/// merged prefix of `sealed`. Any delta sealed after Phase 1 and all writes in
/// `active` remain intact and continue to shadow `new_base`.
fn publish_ordered_merge(
    shard_lock: &RwLock<OrderedShard>,
    mut guard: MergeGuard<'_>,
    input: MergeInput,
    output: MergeOutput,
) -> (LtHash, LtHash, u32, u32, usize, usize) {
    {
        let mut shard = shard_lock.write().unwrap();
        guard.active = false;
        shard.merge_in_flight = false;
        assert!(
            Arc::ptr_eq(&shard.base, &input.base),
            "ordered shard base changed during merge"
        );
        assert!(
            shard.sealed.len() >= input.sealed_count
                && shard.sealed[..input.sealed_count]
                    .iter()
                    .zip(&input.deltas)
                    .all(|(a, b)| Arc::ptr_eq(a, b)),
            "ordered shard sealed deltas changed during merge"
        );
        if let Some(mut new_base) = output.new_base {
            shard.next_gen_id = shard.next_gen_id.wrapping_add(1);
            let next_id = shard.next_gen_id;
            Arc::get_mut(&mut new_base)
                .expect("freshly built OrderedGeneration must be uniquely owned")
                .gen_id = next_id;
            debug_assert_ne!(new_base.gen_id, shard.base.gen_id);
            shard.base = new_base;
            shard.base_carried_lthash = output.new_base_carried_lt;
            shard.verify_state.reset();
            shard.sealed.drain(..input.sealed_count);
            shard.rebuild_sealed_gate();
        } else {
            debug_assert_eq!(input.sealed_count, 0);
        }
    }
    (
        input.in_lt,
        output.out_lt,
        0,
        0,
        output.bytes,
        output.indexed_len,
    )
}

/// Builds a single compact `SealedDelta` from a slice of `(key, value)` pairs.
fn build_sealed_delta(entries: Vec<(SharedBytes, SharedBytes)>, gate_words: usize, gate_shift: u32) -> Arc<SealedDelta> {
    let mut map = OrderedDelta::with_capacity_and_hasher(entries.len(), FxBuildHasher);
    let mut gate = DeltaGate::empty(gate_words, gate_shift);
    for (k, v) in entries {
        let h = hash_key_64(&k).max(1);
        gate.insert_hash(h);
        map.insert(k, v);
    }
    Arc::new(SealedDelta { entries: map, gate })
}

/// Compacts a single `OrderedShard` with work proportional to what changed:
/// - No deltas: O(1) return, zero allocation, zero hashing.
/// - Overwrite-only deltas: folds overwrites into `base` in place in batches of
///   `OVERWRITE_ABSORB_BATCH` under short `state.write()` lock holds, hashing
///   only the overwritten entries and NEVER rebuilding `TransportIndex`.
/// - Small mixed deltas (below `ordered_merge_threshold(base.len())`): folds
///   overwrites into `base` in place and coalesces only the new keys into a
///   single compact `SealedDelta`.
/// - Large new-key deltas (or shared `base` with oversized deltas): performs a
///   full off-lock merge + `TransportIndex` rebuild using carried `LtHash`
///   algebra so unchanged `base` entries are still not re-hashed.
fn compact_ordered_shard(slot: &OrderedShardSlot) -> ShardCompactStats {
    // Phase 1: seal active in O(1) and snapshot immutable Arcs + carried proofs.
    let (
        mut guard,
        base_arc,
        base_gen_id,
        sealed_count,
        deltas,
        in_lt,
        base_carried_lt,
        next_base_gen_id,
        sweep,
        gate_words,
        gate_shift,
    ) = {
        let mut shard = slot.state.write().unwrap();
        assert!(
            !shard.merge_in_flight,
            "concurrent merge started on the same ordered shard"
        );
        shard.seal_active();
        if shard.sealed.is_empty() {
            let lt = shard.live_ordered_lthash.clone();
            return ShardCompactStats {
                in_lt: lt.clone(),
                out_lt: lt,
                base_len: shard.base.len(),
                rebuilt: false,
                keys_rebuilt: 0,
                overwrites_absorbed: 0,
                deferred: false,
                finished_sweep: None,
            };
        }
        shard.merge_in_flight = true;
        let base_arc = Arc::clone(&shard.base);
        let base_gen_id = base_arc.gen_id;
        let sealed_count = shard.sealed.len();
        let deltas: Vec<Arc<SealedDelta>> = shard.sealed[..sealed_count].iter().map(Arc::clone).collect();
        let in_lt = shard.live_ordered_lthash.clone();
        let base_carried_lt = shard.base_carried_lthash.clone();
        let next_base_gen_id = shard.next_gen_id.wrapping_add(1);
        let sweep = shard.verify_state.progress(base_gen_id);
        let gate_words = shard.active_gate.target_words;
        let gate_shift = shard.active_gate.shift;
        drop(shard);
        (
            MergeGuard {
                shard: &slot.state,
                active: true,
            },
            base_arc,
            base_gen_id,
            sealed_count,
            deltas,
            in_lt,
            base_carried_lt,
            next_base_gen_id,
            sweep,
            gate_words,
            gate_shift,
        )
    };

    // Phase 2 (zero locks held): collapse deltas (oldest -> newest) and classify
    // each unique key as either an overwrite in `base` or a new unindexed key.
    let cap: usize = deltas.iter().map(|d| d.entries.len()).sum();
    let mut combined: HashMap<&[u8], (SharedBytes, SharedBytes), FxBuildHasher> =
        HashMap::with_capacity_and_hasher(cap, FxBuildHasher);
    for delta in &deltas {
        for (k, v) in delta.entries.iter() {
            combined.insert(k.as_ref(), (Arc::clone(k), Arc::clone(v)));
        }
    }

    let base_len = base_arc.len();
    let mut overwrites: Vec<(usize, SharedBytes, SharedBytes, SharedBytes)> = Vec::new();
    let mut new_keys: Vec<(SharedBytes, SharedBytes)> = Vec::new();
    for (_, (k, v_new)) in combined {
        if let Some(pos) = base_arc.get_index(&k) {
            let old_val = Arc::clone(&base_arc.entries[pos].1);
            overwrites.push((pos, k, v_new, old_val));
        } else {
            new_keys.push((k, v_new));
        }
    }

    let merge_thresh = ordered_merge_threshold(base_len);
    let should_full_merge = !new_keys.is_empty() && new_keys.len() >= merge_thresh;

    if should_full_merge {
        drop(overwrites);
        drop(new_keys);
        let finished_sweep = finish_sweep(&base_arc, &base_carried_lt, sweep);
        let input = MergeInput {
            base: base_arc,
            sealed_count,
            deltas,
            in_lt,
            base_carried_lt,
            next_base_gen_id,
        };
        let output = build_ordered_merge(&input);
        let (in_lt, out_lt, _, _, _, indexed_len) =
            publish_ordered_merge(&slot.state, guard, input, output);
        return ShardCompactStats {
            in_lt,
            out_lt,
            base_len: indexed_len,
            rebuilt: true,
            keys_rebuilt: indexed_len,
            overwrites_absorbed: 0,
            deferred: false,
            finished_sweep,
        };
    }

    // Release our `base_arc` clone before attempting `Arc::get_mut` in Phase 3.
    drop(base_arc);

    // Sort overwrites by base index for cache-friendly in-place updates.
    overwrites.sort_unstable_by_key(|(pos, _, _, _)| *pos);

    let update_verify = sweep.is_some();
    let verify_cursor = sweep.as_ref().map_or(0, |(cursor, _)| *cursor);
    let total_delta_entries = overwrites.len() + new_keys.len();

    // Hash new keys (kept in a compact `SealedDelta` if any) off-lock.
    let mut new_keys_lt = LtHash::zero();
    for (k, v) in &new_keys {
        new_keys_lt.insert_kv(k, v);
    }
    let compact_new_delta = if new_keys.is_empty() {
        None
    } else {
        Some(build_sealed_delta(new_keys, gate_words, gate_shift))
    };

    // Fold overwrites into `base` in place in small batches with short write locks.
    let mut total_ow_delta_lt = LtHash::zero();
    let mut overwrites_absorbed = 0usize;
    let mut shared_base_blocked = false;
    let batch_count = if overwrites.is_empty() {
        0
    } else {
        overwrites.len().div_ceil(OVERWRITE_ABSORB_BATCH)
    };

    for batch_idx in 0..batch_count {
        let start = batch_idx * OVERWRITE_ABSORB_BATCH;
        let end = (start + OVERWRITE_ABSORB_BATCH).min(overwrites.len());
        let batch = &overwrites[start..end];
        let is_last_batch = batch_idx + 1 == batch_count;

        let mut batch_delta_lt = LtHash::zero();
        let mut batch_verify_lt = LtHash::zero();
        for (pos, k, v_new, v_old) in batch {
            let mut d = LtHash::from_kv(k, v_new);
            let old = LtHash::from_kv(k, v_old);
            d.sub_assign(&old);
            batch_delta_lt.add_assign(&d);
            if update_verify && *pos < verify_cursor {
                batch_verify_lt.add_assign(&d);
            }
        }

        let mut shard = slot.state.write().unwrap();
        assert!(
            shard.base.gen_id == base_gen_id,
            "ordered shard base gen_id changed during overwrite absorption"
        );
        if let Some(base_mut) = Arc::get_mut(&mut shard.base) {
            for (pos, k, v_new, _) in batch {
                debug_assert_eq!(base_mut.entries[*pos].0.as_ref(), k.as_ref());
                base_mut.entries[*pos].1 = Arc::clone(v_new);
            }
            shard.base_carried_lthash.add_assign(&batch_delta_lt);
            if update_verify
                && shard.verify_state.active
                && shard.verify_state.gen_id == base_gen_id
                && shard.verify_state.cursor == verify_cursor
            {
                shard.verify_state.running_lt.add_assign(&batch_verify_lt);
            }
            overwrites_absorbed += batch.len();
            total_ow_delta_lt.add_assign(&batch_delta_lt);

            if is_last_batch {
                // Drain `sealed[..sealed_count]` (or replace with compact `new_keys` delta).
                match compact_new_delta.as_ref() {
                    None => {
                        shard.sealed.drain(..sealed_count);
                    }
                    Some(new_delta) => {
                        shard
                            .sealed
                            .splice(..sealed_count, std::iter::once(Arc::clone(new_delta)));
                    }
                }
                shard.rebuild_sealed_gate();
                guard.active = false;
                shard.merge_in_flight = false;
                let out_lt = base_carried_lt.add(&total_ow_delta_lt).add(&new_keys_lt);
                return ShardCompactStats {
                    in_lt,
                    out_lt,
                    base_len: shard.base.len(),
                    rebuilt: false,
                    keys_rebuilt: 0,
                    overwrites_absorbed,
                    deferred: compact_new_delta.is_some(),
                    finished_sweep: None,
                };
            }
        } else {
            // `base` is shared with a snapshot/checkpoint/verifier scan.
            // Earlier batches (if any) already updated `base`, `base_carried_lthash`,
            // and `verify_state.running_lt` atomically, and `sealed[..sealed_count]`
            // still shadows `base`, so every invariant remains exact.
            // Account for remaining unapplied overwrites in the carried proof check.
            total_ow_delta_lt.add_assign(&batch_delta_lt);
            for (_, k, v_new, v_old) in &overwrites[end..] {
                total_ow_delta_lt.insert_kv(k, v_new);
                total_ow_delta_lt.remove_kv(k, v_old);
            }
            shared_base_blocked = true;
            break;
        }
    }

    // Either there were zero overwrites (small new-keys-only delta) or `base` was
    // shared while absorbing overwrites.
    if shared_base_blocked && (total_delta_entries >= MAX_DELTA_NEW_KEYS || sealed_count >= MAX_SEALED_DELTAS) {
        // Delta layer hit its hard bound while `base` was shared; build a brand
        // new immutable generation off-lock so reads stay fast without mutating
        // the caller's held `Arc`.
        let (base_arc_now, fresh_base_carried_lt, fresh_sweep) = {
            let shard = slot.state.read().unwrap();
            (
                Arc::clone(&shard.base),
                shard.base_carried_lthash.clone(),
                shard.verify_state.progress(shard.base.gen_id),
            )
        };
        let finished_sweep = finish_sweep(&base_arc_now, &fresh_base_carried_lt, fresh_sweep);
        let input = MergeInput {
            base: base_arc_now,
            sealed_count,
            deltas,
            in_lt,
            base_carried_lt: fresh_base_carried_lt,
            next_base_gen_id,
        };
        let output = build_ordered_merge(&input);
        let (in_lt, _merge_out_lt, _, _, _, indexed_len) =
            publish_ordered_merge(&slot.state, guard, input, output);
        // Compare against the Phase 1 `base_carried_lt` snapshot (not `fresh_base_carried_lt`)
        // so unrelated concurrent in-place overwrites on non-delta keys cannot cause a false mismatch.
        let out_lt = base_carried_lt.add(&total_ow_delta_lt).add(&new_keys_lt);
        return ShardCompactStats {
            in_lt,
            out_lt,
            base_len: indexed_len,
            rebuilt: true,
            keys_rebuilt: indexed_len,
            overwrites_absorbed,
            deferred: false,
            finished_sweep,
        };
    }

    let out_lt = base_carried_lt.add(&total_ow_delta_lt).add(&new_keys_lt);
    let mut deferred = compact_new_delta.is_some();
    let final_base_len = {
        let mut shard = slot.state.write().unwrap();
        if !shared_base_blocked && batch_count == 0 {
            // Zero overwrites and small `new_keys`: coalesce `sealed[..sealed_count]`
            // into a single compact `SealedDelta` so `sealed.len()` stays bounded.
            match compact_new_delta.as_ref() {
                None => {
                    shard.sealed.drain(..sealed_count);
                }
                Some(new_delta) => {
                    shard
                        .sealed
                        .splice(..sealed_count, std::iter::once(Arc::clone(new_delta)));
                }
            }
            shard.rebuild_sealed_gate();
        } else {
            deferred = true;
        }
        guard.active = false;
        shard.merge_in_flight = false;
        shard.base.len()
    };
    ShardCompactStats {
        in_lt,
        out_lt,
        base_len: final_base_len,
        rebuilt: false,
        keys_rebuilt: 0,
        overwrites_absorbed,
        deferred,
        finished_sweep: None,
    }
}

/// Runs the rotating incremental verifier across `ordered`, scanning at most
/// `INCREMENTAL_VERIFY_BUDGET` base entries per compaction (rounded to
/// `VERIFY_BLOCK_ENTRIES`, at least 1 block if any shard is non-empty).
///
/// For every scanned block, checks:
/// 1. Strict key sort order across entries (including block boundaries).
/// 2. `crc32c_combine` over stored immutable `key_block_crcs` vs recomputed
///    framed key CRC32C.
/// 3. Running `LtHash` accumulated across blocks against `base_carried_lthash`
///    once the shard's sweep completes.
///
/// Holds an `Arc` clone of `shard.base` only for the duration of a single
/// off-lock chunk so concurrent in-place overwrites are never pinned between
/// compactions and remain mathematically exact.
fn incremental_verify_ordered_shards(
    ordered: &[OrderedShardSlot],
    cursor_shard: &mut usize,
) -> IncrementalVerifyStats {
    let shard_count = ordered.len();
    if shard_count == 0 {
        return IncrementalVerifyStats {
            entries_verified: 0,
            shards_verified: 0,
            crc_blocks_verified: 0,
            lt_ok: true,
            crc_ok: true,
        };
    }

    let mut cursor = *cursor_shard % shard_count;
    let mut remaining = INCREMENTAL_VERIFY_BUDGET;
    let mut entries_verified = 0usize;
    let mut shards_verified = 0usize;
    let mut crc_blocks_verified = 0usize;
    let mut lt_ok = true;
    let mut crc_ok = true;
    let mut shards_rotated = 0usize;

    while remaining > 0 && shards_rotated < shard_count {
        let slot = &ordered[cursor];
        let (base_snap, expected_gen_id, start, end, len) = {
            let mut shard = slot.state.write().unwrap();
            if !shard.verify_state.active || shard.verify_state.gen_id != shard.base.gen_id {
                shard.verify_state.active = true;
                shard.verify_state.gen_id = shard.base.gen_id;
                shard.verify_state.cursor = 0;
                shard.verify_state.running_lt = LtHash::zero();
            }
            let len = shard.base.entries.len();
            if len == 0 {
                if shard.verify_state.running_lt != shard.base_carried_lthash {
                    lt_ok = false;
                }
                shard.verify_state.reset();
                cursor = (cursor + 1) % shard_count;
                shards_rotated += 1;
                continue;
            }
            let start = shard.verify_state.cursor;
            let blocks = (remaining / VERIFY_BLOCK_ENTRIES).max(1);
            let end = (start + blocks * VERIFY_BLOCK_ENTRIES).min(len);
            if start >= end {
                let ok = shard.verify_state.running_lt == shard.base_carried_lthash;
                if !ok {
                    lt_ok = false;
                }
                shards_verified += 1;
                shards_rotated += 1;
                shard.verify_state.reset();
                cursor = (cursor + 1) % shard_count;
                continue;
            }
            (
                Arc::clone(&shard.base),
                shard.base.gen_id,
                start,
                end,
                len,
            )
        };

        // Hash and CRC-verify `base_snap.entries[start..end]` completely off-lock.
        let check = check_base_range(&base_snap, start, end);
        crc_ok &= check.crc_ok;
        crc_blocks_verified += check.crc_blocks;

        // Commit chunk progress back under `state.write()` BEFORE dropping `base_snap`.
        // Holding `base_snap` across the commit guarantees no writer can call
        // `Arc::get_mut(&mut shard.base)` and overwrite an index in `[start..end)`
        // before `verify_state.cursor` advances to `end`.
        let mut shard = slot.state.write().unwrap();
        let committed = shard.verify_state.active
            && shard.verify_state.gen_id == expected_gen_id
            && shard.verify_state.cursor == start;
        if committed {
            shard.verify_state.running_lt.add_assign(&check.lt);
            shard.verify_state.cursor = end;
            entries_verified += end - start;
            remaining = remaining.saturating_sub(end - start);
            if end == len {
                if shard.verify_state.running_lt != shard.base_carried_lthash {
                    lt_ok = false;
                }
                shards_verified += 1;
                shards_rotated += 1;
                shard.verify_state.reset();
                cursor = (cursor + 1) % shard_count;
            }
        }
        drop(shard);
        drop(base_snap);
        if !committed {
            break;
        }
    }

    *cursor_shard = cursor;
    IncrementalVerifyStats {
        entries_verified,
        shards_verified,
        crc_blocks_verified,
        lt_ok,
        crc_ok,
    }
}

struct ColdAuxiliaryState {
    dedup: DedupManifold,
    prefetcher: MarkovPrefetcher,
    governor: MirrorDescentGovernor,
    last_verified_lthash: LtHash,
    verify_cursor_shard: usize,
}

/// Number of dense per-agent lock-free `AtomicSeqlock` fast-path slots (`agent_id < 8192`).
const FAST_AGENT_SLOTS: usize = 8_192;

/// Fixed-size `Copy` snapshot of an agent's top-10 decaying memories stored in a
/// zero-UB `AtomicSeqlock` for lock-free, zero-allocation reads.
#[repr(C)]
#[derive(Clone, Copy)]
struct DecaySlot10 {
    entries: [DecayTopKEntry; 10],
    len: u64,
}

impl Default for DecaySlot10 {
    fn default() -> Self {
        Self {
            entries: [DecayTopKEntry::EMPTY; 10],
            len: 0,
        }
    }
}

/// An agent's most important memories: always the first ten, and some that follow, so that few
/// deletes have to look through all of the agent's memories for the next one.
#[derive(Debug, Default)]
struct TopMemories {
    /// The first memories of the agent in order of importance, with none left out in between.
    ranked: VecDeque<DecayTopKEntry>,
    /// There are memories below the last of `ranked`.
    more: bool,
}

impl TopMemories {
    const KEEP: usize = 32;

    #[inline]
    fn insert(&mut self, new: DecayTopKEntry) {
        let at = self.ranked.partition_point(|e| e.order_key() > new.order_key());
        if self.ranked.get(at).is_some_and(|e| e.order_key() == new.order_key()) {
            return;
        }
        // Whether something not kept here comes before it is unknown.
        if at == self.ranked.len() && (self.more || at == Self::KEEP) {
            self.more = true;
            return;
        }
        if self.ranked.len() == Self::KEEP {
            self.ranked.pop_back();
            self.more = true;
        }
        self.ranked.insert(at, new);
    }

    /// Takes a memory out. `None` if it is not here, else whether the first ten still are.
    fn remove(&mut self, locator: ValueLocator) -> Option<bool> {
        let at = self.ranked.iter().position(|e| e.locator == locator)?;
        self.ranked.remove(at);
        Some(self.ranked.len() >= 10 || !self.more)
    }

    fn first_ten(&self) -> DecaySlot10 {
        let mut slot = DecaySlot10::default();
        for (to, from) in slot.entries.iter_mut().zip(&self.ranked) {
            *to = *from;
            slot.len += 1;
        }
        slot
    }

    /// From the first ten, as [`Self::first_ten`] gives them.
    fn from_ten(entries: [DecayTopKEntry; 10]) -> Self {
        let ranked: VecDeque<_> = entries.into_iter().take_while(|e| !e.is_empty()).collect();
        Self { more: ranked.len() == 10, ranked }
    }
}

/// Where the record of a memory for its search index is.
struct SidecarPlace {
    lane: usize,
    locator: ValueLocator,
    revision: u32,
}

/// Adds a memory to its agent's index. Owns all it needs.
type LateInsert = Box<dyn FnOnce(&mut AgentCognitiveIndex) + Send>;

/// The search index of every agent. A search keeps its lock until it is done, and a write does not
/// wait for that: it leaves the memory in a queue, and whoever gets the lock next adds it. As that
/// includes every search that starts later, a memory can be found as soon as its write returns.
#[derive(Default)]
struct AgentIndexes {
    /// Held by whoever waits for `map` to write to it. The lock itself wakes a waiting writer but
    /// does not keep `map` for it, so one busy searcher could be there first again and again.
    door: Mutex<()>,
    /// Whether searches have to stop at the door.
    closed: std::sync::atomic::AtomicBool,
    /// Locked after `door` and before `queue`.
    map: RwLock<HashMap<u32, AgentCognitiveIndex>>,
    queue: Mutex<Vec<(u32, LateInsert)>>,
    /// The length of `queue`.
    waiting: std::sync::atomic::AtomicUsize,
    /// Where new indexes put what they can keep out of RAM.
    scratch: Option<Arc<Scratch>>,
}

impl AgentIndexes {
    /// A write waits for its turn, as it would without the queue, if so many are in it.
    const QUEUE: usize = 256;

    fn index_of<'a>(
        &self,
        map: &'a mut HashMap<u32, AgentCognitiveIndex>,
        agent_id: u32,
    ) -> &'a mut AgentCognitiveIndex {
        map.entry(agent_id).or_insert_with(|| AgentCognitiveIndex::with_scratch(self.scratch.clone()))
    }

    fn read(&self) -> RwLockReadGuard<'_, HashMap<u32, AgentCognitiveIndex>> {
        let waiting = || self.waiting.load(std::sync::atomic::Ordering::Acquire) > 0;
        if waiting() || self.closed.load(std::sync::atomic::Ordering::Acquire) {
            let door = self.door.lock().unwrap();
            if waiting() {
                drop(self.write_through(door));
            }
        }
        self.map.read().unwrap()
    }

    fn write(&self) -> RwLockWriteGuard<'_, HashMap<u32, AgentCognitiveIndex>> {
        self.write_through(self.door.lock().unwrap())
    }

    /// Waits for the searches under way, but not for later ones.
    fn write_through(&self, door: MutexGuard<'_, ()>) -> RwLockWriteGuard<'_, HashMap<u32, AgentCognitiveIndex>> {
        self.closed.store(true, std::sync::atomic::Ordering::Release);
        let map = self.map.write();
        self.closed.store(false, std::sync::atomic::Ordering::Release);
        drop(door);
        self.catch_up(map.unwrap())
    }

    fn catch_up<'a>(
        &self,
        mut map: RwLockWriteGuard<'a, HashMap<u32, AgentCognitiveIndex>>,
    ) -> RwLockWriteGuard<'a, HashMap<u32, AgentCognitiveIndex>> {
        if self.waiting.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let late = {
                let mut queue = self.queue.lock().unwrap();
                self.waiting.store(0, std::sync::atomic::Ordering::Release);
                std::mem::take(&mut *queue)
            };
            for (agent_id, insert) in late {
                insert(self.index_of(&mut map, agent_id));
            }
        }
        map
    }

    /// Indexes the memory `id` of `agent_id` with `index`, or later with what `later` makes, if
    /// `is_there` says that it still exists. Whoever deletes it does so before asking for the lock,
    /// and so finds it in the index if that was in time.
    fn insert(
        &self,
        agent_id: u32,
        id: MemoryId,
        is_there: impl Fn() -> bool,
        index: impl FnOnce(&mut AgentCognitiveIndex, MemoryId),
        later: Option<&dyn Fn(MemoryId) -> LateInsert>,
    ) -> bool {
        let mut map = match (self.map.try_write(), later) {
            (Ok(map), _) => self.catch_up(map),
            (Err(TryLockError::WouldBlock), Some(later)) => {
                let insert = later(id);
                let mut queue = self.queue.lock().unwrap();
                if queue.len() < Self::QUEUE {
                    let is_there = is_there();
                    if is_there {
                        queue.push((agent_id, insert));
                        self.waiting.store(queue.len(), std::sync::atomic::Ordering::Release);
                    }
                    return is_there;
                }
                drop(queue);
                self.write()
            }
            _ => self.write(),
        };
        let is_there = is_there();
        if is_there {
            index(self.index_of(&mut map, agent_id), id);
        }
        is_there
    }
}

/// Unified `KibanOmega` embedded storage engine.
pub struct KibanOmega<B: StorageBackend> {
    wal: Arc<WalEngine<B>>,
    /// Without the `known_secrets`, which are in `secrets`.
    opts: KibanOmegaOptions,
    secrets: SecretRegistry,
    decay_ns: DecayNamespace,
    hot_shards: Vec<RwLock<HotAgentShard>>,
    /// Lock-free `AtomicSeqlock` fast-path cache for `top_important_into(agent_id)` (`agent_id < 8192`).
    decay_fast_slots: SeqlockTable<DecaySlot10, 52>,
    /// NSDI '24 SIEVE decompression cache for cold-compacted rANS records (zero pointer mutation on hit).
    cold_sieve_cache: RwLock<SieveCache<MemoryId, Vec<u8>>>,
    /// Phase V3 per-agent cognitive retrieval indexes (lazily populated on `put_memory_cognitive`).
    cognitive: AgentIndexes,
    branches: BranchManager,
    /// Incremental per-agent canonical sync state (`O(1)` `LtHash` equality + `O(Δ)` disk fetch).
    sync_indexes: RwLock<HashMap<u32, AgentSyncIndex>>,
    /// Nothing reads or makes this before the first secret is redacted.
    marker_key: MarkerKey,
    next_btx_id: std::sync::atomic::AtomicU64,
    ordered: Arc<[OrderedShardSlot]>,
    ordered_mask: usize,
    aux: Arc<Mutex<ColdAuxiliaryState>>,
    pk_sched: PkIoScheduler,
    frames_healed_on_open: usize,
    loaded_from_checkpoint: bool,
    compactions: std::sync::atomic::AtomicU64,
    /// Lock-free logical write counters for cognitive memory records.
    cognitive_logical_writes: std::sync::atomic::AtomicU64,
    cognitive_logical_bytes: std::sync::atomic::AtomicU64,
    /// See `tiered`.
    hot: Option<Arc<Hot>>,
    /// The cold tier for keys that come from the hot one, if it is not in memory.
    disk: Option<Arc<Disk>>,
    /// Set when the whole open path finished. A partial open must not record a clean close.
    opened: bool,
}

/// The pocket log state that a clean close recorded, checked before any file is changed.
fn check_pocket_clean_marker(dir: &Path, marker: &CleanMarker) -> io::Result<()> {
    let Some(expected) = &marker.pocket else { return Ok(()) };
    if !dir.join("pocket-l0").exists() {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            "pocket-l0 is missing, so the store was not opened and nothing in it was changed"));
    }
    let got = capture_pocket_tail(dir)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("pocket-l0 log is damaged: {e}")))?;
    if got.as_ref() != Some(expected) {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            "pocket-l0 log is damaged or incomplete, so the store was not opened and nothing in it was changed"));
    }
    Ok(())
}

fn preflight_clean_marker(dir: &Path, marker: &CleanMarker) -> io::Result<()> {
    marker.check_cold(dir)?;
    check_pocket_clean_marker(dir, marker)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn capture_pocket_tail(dir: &Path) -> io::Result<Option<PocketTail>> {
    let path = dir.join("pocket-l0");
    if !path.exists() { return Ok(None); }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let t = kiban_pocket::log::recover(&path, cores)?.tail;
    Ok(Some(PocketTail { seq: t.seq, valid_bytes: t.valid_bytes, epoch: t.epoch, digest: t.digest }))
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn capture_pocket_tail(_dir: &Path) -> io::Result<Option<PocketTail>> { Ok(None) }

impl KibanOmega<FileBackend> {
    /// Opens (or creates and recovers) a `KibanOmega` database backed by real files in `dir`.
    pub fn open(dir: &Path, opts: KibanOmegaOptions) -> io::Result<Self> {
        if !opts.create_if_missing {
            Self::ensure_existing_store(dir)?;
        }
        let marker = CleanMarker::load(dir);
        if let Some(marker) = &marker {
            preflight_clean_marker(dir, marker)?;
            marker.check_lane_files(dir)?;
        }
        let backend = Arc::new(FileBackend::open(dir, opts.num_lanes)?);
        let db = Self::open_with_loaded_marker(backend, opts, marker)?;
        db.wal.start_background_flusher();
        Ok(db)
    }

    /// Checks that `dir` already holds an initialized store without creating or
    /// modifying anything on disk.
    fn ensure_existing_store(dir: &Path) -> io::Result<()> {
        match std::fs::metadata(dir.join("kiban_omega.meta")) {
            Ok(meta) if meta.is_file() => Ok(()),
            Ok(_) => Err(io::Error::new(io::ErrorKind::NotFound, "store does not exist")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(io::Error::new(io::ErrorKind::NotFound, "store does not exist"))
            }
            Err(e) => Err(e),
        }
    }
}

impl<B: StorageBackend> Drop for KibanOmega<B> {
    fn drop(&mut self) {
        let dir = self.wal.backend().checkpoint_dir().map(Path::to_path_buf);
        let opened = self.opened;
        // Simulated crash backends have no directory and keep their unsynced state exactly as
        // the test left it. A real store that closes in order records that fact below.
        let synced = opened && dir.is_some() && self.sync_all().is_ok();
        self.close_hot();
        // Stop cold-tier mergers before recording what its files are.
        drop(self.disk.take());
        if opened && self.opts.checkpoint_on_close && !self.opts.low_memory && dir.is_some() {
            // Best effort: a missing or stale checkpoint only means the next open replays the WAL.
            let _ = self.flush_checkpoint();
        }
        // Break the Arc<WalEngine> cycle held by the background flusher thread so WalEngine
        // and all lane file descriptors are released deterministically on close.
        self.wal.stop_background_flusher();
        if let (Some(dir), true) = (dir.as_deref(), synced)
            && let (Ok(pocket), Ok(cold)) = (capture_pocket_tail(dir), CleanMarker::cold_dir_hash(dir))
        {
            let _ = CleanMarker { lanes: self.wal.clean_lane_state(), pocket, cold }.save(dir);
        }
    }
}

impl<B: StorageBackend> KibanOmega<B> {
    /// Opens (and recovers if existing WAL frames are present) a `KibanOmega` engine
    /// over any `StorageBackend` (`FileBackend` or `SimBackend`).
    pub fn open_with_backend(backend: Arc<B>, opts: KibanOmegaOptions) -> io::Result<Self> {
        let dir = backend.checkpoint_dir().map(Path::to_path_buf);
        let marker = dir.as_deref().and_then(CleanMarker::load);
        if let (Some(dir), Some(marker)) = (dir.as_deref(), &marker) {
            preflight_clean_marker(dir, marker)?;
            marker.check_lane_files(dir)?;
        }
        Self::open_with_loaded_marker(backend, opts, marker)
    }

    fn open_with_loaded_marker(backend: Arc<B>, opts: KibanOmegaOptions, marker: Option<CleanMarker>) -> io::Result<Self> {
        let mut db = Self::open_cold(backend, opts, marker)?;
        db.marker_key = MarkerKey::new(db.wal.backend().checkpoint_dir().map(Path::to_path_buf));
        // The registry has the only copy from here on. Nothing looks for them without a guard.
        let known = std::mem::take(&mut db.opts.known_secrets);
        if db.opts.secret_guard != SecretGuardMode::Off {
            db.secrets = SecretRegistry::new(known);
        }
        db.open_hot()?;
        db.opened = true;
        Ok(db)
    }

    /// Opens everything but the pocket L0 tier.
    fn open_cold(backend: Arc<B>, opts: KibanOmegaOptions, marker: Option<CleanMarker>) -> io::Result<Self> {
        let scratch = match backend.checkpoint_dir() {
            Some(dir) if opts.low_memory => Some(Scratch::create(dir)?),
            _ => None,
        };
        // A checkpoint is loaded into RAM as a whole.
        if scratch.is_none()
            && let Some(dir) = backend.checkpoint_dir()
            && let Some(db) =
                Self::try_open_from_checkpoint(&backend, &opts, dir, marker.as_ref())?
        {
            return Ok(db);
        }
        let wal_cfg = WalConfig {
            num_lanes: opts.num_lanes,
            enable_parity: opts.enable_parity,
            bg_flush_interval: opts.bg_flush_interval,
            arena_capacity: opts.arena_capacity,
        };
        let manifold = ValueManifold::with_scratch(0, 1, opts.arena_capacity, scratch.clone());
        let recovered =
            WalEngine::recover_into(manifold, backend.as_ref(), opts.num_lanes, opts.enable_parity)?;
        if let Some(marker) = &marker {
            marker.check_lanes(&recovered.lane_frame_counts, &recovered.lane_chain_hashes)?;
            if let Some(dir) = backend.checkpoint_dir() { CleanMarker::consume(dir)?; }
        }
        let frames_healed_on_open = recovered.frames_healed_by_parity;
        let half_saved = recovered.half_saved.clone();

        let decay_ns = DecayNamespace::from_half_life(opts.decay_half_life_secs, 0.0);
        let num_lanes = opts.num_lanes;
        let mut shard_states: Vec<HotAgentShard> = (0..num_lanes)
            .map(|i| HotAgentShard {
                top_memories: HashMap::new(),
                syndrome: SyndromeSketch::<64>::new(),
                hlc: CoreHlc::new(i as u16),
                seq: 0,
            })
            .collect();
        let shard_count = (num_lanes * 4).min(64);
        let mut ordered: Vec<_> = (0..shard_count)
            .map(|_| OrderedShard::empty(shard_count))
            .collect();

        // Track only IDs referenced by sidecars during recovery.
        let mut owners = HashMap::new();
        for (key, entry) in &recovered.state.live_keys {
            if !entry.is_delete && key.starts_with(COGNITIVE_WAL_PREFIX) {
                let (id, _) = CognitiveRecord::parse_wal_key(key).ok_or_else(||
                    io::Error::new(io::ErrorKind::InvalidData, "invalid cognitive key"))?;
                owners.insert(id, None);
            }
        }
        // Rebuild sharded crystals, ordered map, syndrome sketch, and LtHash from recovered WAL state.
        for (k, entry) in &recovered.state.live_keys {
            if entry.is_delete {
                // The key of a deleted memory must not be used again either.
                if entry.field.as_deref() == Some(b"mem")
                    && let (Some(agent), Some(seq)) = (parse_agent_id(k), parse_agent_seq(k))
                {
                    let shard = &mut shard_states[agent as usize % num_lanes];
                    shard.seq = shard.seq.max(seq / num_lanes as u64);
                }
                continue;
            }
            let loc = entry.locator;
            let kh = hash_key_64(k).max(1);
            if let Some(rank_raw) = entry.rank_metric
                && let Some(agent_id) = parse_agent_id(k)
            {
                if !owners.is_empty() && let Some((id, _, _)) = recovered.state.manifold.get_at_locator(loc.arena_id(), loc.offset()) && let Some(owner) = owners.get_mut(&id.0) {
                    *owner = Some(agent_id);
                }
                let shard = &mut shard_states[agent_id as usize % num_lanes];
                shard.syndrome.toggle(kh);
                // Strictly monotonic sequence floor parsed from key so crash/delete never reuses a seq.
                if let Some(parsed_seq) = parse_agent_seq(k) {
                    let local_seq = parsed_seq / (num_lanes as u64);
                    shard.seq = shard.seq.max(local_seq);
                } else {
                    shard.seq += 1;
                }
                let (s0, t0) = entry
                    .decay_meta
                    .map(|(sb, tb)| (f64::from_bits(sb), f64::from_bits(tb)))
                    .unwrap_or((1.0, 0.0));
                shard.top_memories.entry(agent_id).or_default().insert(DecayTopKEntry {
                    rank: crate::crystal::RankKey(rank_raw),
                    s0,
                    t0,
                    stamp: entry.stamp,
                    locator: loc,
                });
            } else if !k.starts_with(COGNITIVE_WAL_PREFIX) && !k.starts_with(BTX_PREFIX) {
                let shard = &mut ordered[kh as usize % shard_count];
                // Restore the exact value bytes from the recovered ValueManifold for `put_key` entries.
                if let Some((_, raw_bytes, is_comp)) = recovered
                    .state
                    .manifold
                    .get_at_locator(loc.arena_id(), loc.offset())
                {
                    let val_bytes = if is_comp {
                        opts.lang_codec
                            .as_ref()
                            .and_then(|c| c.decode(raw_bytes))
                            .unwrap_or_else(|| raw_bytes.to_vec())
                    } else {
                        raw_bytes.to_vec()
                    };
                    shard.syndrome.toggle(kh);
                    shard.live_ordered_lthash.insert_kv(k, &val_bytes);
                    shard
                        .active
                        .insert(Arc::from(k.as_slice()), Arc::from(val_bytes));
                    shard.live_count += 1;
                }
            }
        }

        let mut live_ordered_lthash = LtHash::zero();
        for shard in &mut ordered {
            shard.rebuild_initial_base();
            live_ordered_lthash.add_assign(&shard.live_ordered_lthash);
        }

        // SAFETY: It consists of numbers, and `len` says that none of the entries count.
        let decay_fast_slots = unsafe { SeqlockTable::<DecaySlot10, 52>::zeroed(FAST_AGENT_SLOTS) };
        for shard in &shard_states {
            for (&agent_id, top) in &shard.top_memories {
                if let Some(slot) = decay_fast_slots.get(agent_id as usize) {
                    slot.store(top.first_ten());
                }
            }
        }

        let wal = Arc::new(WalEngine::try_from_recovered(backend, wal_cfg, recovered)?);
        let hot_shards = shard_states.into_iter().map(RwLock::new).collect();
        let aux = ColdAuxiliaryState {
            dedup: DedupManifold::new(),
            prefetcher: MarkovPrefetcher::new(4096, 0.4),
            governor: MirrorDescentGovernor::new(0.25, 0.05),
            last_verified_lthash: live_ordered_lthash,
            verify_cursor_shard: 0,
        };

        let ordered_mask = if shard_count.is_power_of_two() {
            shard_count - 1
        } else {
            0
        };
        let db = Self {
            wal,
            opts: opts.clone(),
            secrets: SecretRegistry::default(),
            decay_ns,
            hot_shards,
            decay_fast_slots,
            cold_sieve_cache: RwLock::new(SieveCache::new(opts.sieve_cache_bytes)),
            branches: BranchManager::default(),
            sync_indexes: RwLock::new(HashMap::new()),
            marker_key: MarkerKey::new(None), // The real one comes in `open_with_backend`.
            next_btx_id: std::sync::atomic::AtomicU64::new(1),
            cognitive: AgentIndexes { scratch, ..Default::default() },
            ordered: ordered.into_iter().map(OrderedShardSlot::new).collect(),
            ordered_mask,
            aux: Arc::new(Mutex::new(aux)),
            pk_sched: PkIoScheduler::new(opts.pk_slice_bytes),
            frames_healed_on_open,
            loaded_from_checkpoint: false,
            compactions: std::sync::atomic::AtomicU64::new(0),
            cognitive_logical_writes: std::sync::atomic::AtomicU64::new(0),
            cognitive_logical_bytes: std::sync::atomic::AtomicU64::new(0),
            hot: None,
            disk: None,
            opened: false,
        };

        // Rebuild Phase V3 cognitive indexes from persisted `\x00cog:` sidecar records.
        Self::rebuild_cognitive_indexes(&db, &owners, &half_saved)?;

        Ok(db)
    }

    /// The record in `st`, which must be that lane's state.
    fn sidecar_at(&self, st: &crate::wal::engine::WiredState, place: &SidecarPlace) -> io::Result<(CognitiveRecord, Extras)> {
        let invalid = |what| io::Error::new(io::ErrorKind::InvalidData, what);
        let (_, v, compressed) = st
            .manifold
            .get_at_locator(place.locator.arena_id(), place.locator.offset())
            .ok_or_else(|| invalid("a live key has no record"))?;
        CognitiveRecord::decode_with(&self.uncompressed(v, compressed)?)
            .ok_or_else(|| invalid("invalid cognitive record"))
    }

    /// The live memory under the key that `global_seq` gives, if there is one.
    fn memory_with_seq(&self, agent_id: u32, global_seq: u64) -> Option<MemoryId> {
        let key = format_agent_key(&format_agent_prefix(agent_id), global_seq);
        self.wal.with_shard(agent_id as usize % self.opts.num_lanes, |st| {
            // From a checkpoint, not all of them are in the index.
            let minted = || st.minted_log.iter().find(|m| m.agent_id == agent_id && m.global_seq == global_seq);
            match st.live_keys.get(&key).filter(|e| !e.is_delete) {
                Some(e) => Some(st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset())?.0),
                None => minted().map(|m| m.memory_id),
            }
        })
    }

    /// Reads the search records, and finishes or undoes the merges that a crash cut short.
    fn rebuild_cognitive_indexes(
        db: &Self,
        owners: &HashMap<u128, Option<u32>>,
        half_saved: &[Vec<u8>],
    ) -> io::Result<()> {
        // Only the places of the records, as all embeddings at once would take a lot of RAM.
        let mut latest: HashMap<u128, SidecarPlace> = HashMap::new();
        let mut orphans: Vec<Vec<u8>> = Vec::new();
        let (mut markers, mut ok_markers): (Vec<Marker>, Vec<Marker>) = Default::default();
        let mut committed_btx: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut btx_items: Vec<(u64, u32, u64)> = Vec::new();
        let mut btx_deletes: Vec<(u64, u32, u128)> = Vec::new();
        let invalid = |what| io::Error::new(io::ErrorKind::InvalidData, what);
        for lane in 0..db.wal.num_lanes() {
            db.wal.with_shard(lane, |st| {
                for (k, entry) in st.live_keys.iter().filter(|(_, e)| !e.is_delete) {
                    if let Some(tx_id) = parse_btx_ok_key(k) {
                        committed_btx.insert(tx_id);
                        ok_markers.push((lane as u16, k.to_vec()));
                        continue;
                    }
                    if let Some((tx_id, agent_id, global_seq)) = parse_btx_item_key(k) {
                        btx_items.push((tx_id, agent_id, global_seq));
                        markers.push((lane as u16, k.to_vec()));
                        continue;
                    }
                    if let Some((tx_id, agent_id, mem_id)) = parse_btx_del_key(k) {
                        btx_deletes.push((tx_id, agent_id, mem_id));
                        markers.push((lane as u16, k.to_vec()));
                        continue;
                    }
                    if !k.starts_with(COGNITIVE_WAL_PREFIX) {
                        continue;
                    }
                    let place = SidecarPlace {
                        lane,
                        locator: entry.locator,
                        revision: CognitiveRecord::parse_wal_key(k).map_or(0, |(_, revision)| revision),
                    };
                    let (rec, _) = db.sidecar_at(st, &place)?;
                    let (agent_id, id) = (rec.agent_id, rec.memory_id);
                    if *k != CognitiveRecord::wal_key_of(agent_id, id, place.revision) {
                        return Err(invalid("cognitive memory ownership mismatch"));
                    }
                    if owners.get(&id.0) != Some(&Some(agent_id)) {
                        // A crash can hit the writer of a memory that was being deleted by another.
                        if !db.wal.is_erased(id) {
                            return Err(invalid("cognitive memory ownership mismatch"));
                        }
                        orphans.push(k.to_vec());
                        continue;
                    }
                    // Keep the latest entry of a memory. A crash during a rewrite can leave two
                    // revisions.
                    let revision = place.revision;
                    let other = match latest.get(&id.0) {
                        Some(newer) if newer.revision > revision => Some(revision),
                        _ => latest.insert(id.0, place).map(|old| old.revision).filter(|&o| o < revision),
                    };
                    orphans.extend(other.map(|old| CognitiveRecord::wal_key_of(agent_id, id, old)));
                }
                io::Result::Ok(())
            })?;
        }
        // Merges a crash cut short, by the records that `publish_branch` describes:
        // 1. Without a `btx:ok`, the memories named by `btx:m` go, together with their search
        //    records. Nothing else does: what others wrote meanwhile looks just the same.
        // 2. With one, the memories named by `btx:d` go, if they are still there.
        // 3. These deletes are durable before the markers are erased, `btx:ok` last. So another
        //    crash at any point leaves the next open with the same to do, or nothing.
        let mut recovery_deletes: Vec<(u32, MemoryId)> = Vec::new();
        // A memory without its search record: the crash hit the one who wrote or deleted it, and who
        // was never told that this is done. `recent` would show it, and no search would find it.
        let half_saved = half_saved.iter().filter_map(|key| {
            let agent_id = parse_agent_id(key)?;
            Some((agent_id, db.memory_with_seq(agent_id, parse_agent_seq(key)?)?))
        });
        let half_deleted = db.wal.deleted_keys(COGNITIVE_WAL_PREFIX).into_iter().filter_map(|key| {
            Some((CognitiveRecord::agent_of_wal_key(&key)?, MemoryId(CognitiveRecord::parse_wal_key(&key)?.0)))
        });
        // Those whose text is gone as well are skipped below.
        recovery_deletes.extend(half_saved.chain(half_deleted).filter(|(_, id)| !latest.contains_key(&id.0)));
        for (tx_id, agent_id, global_seq) in btx_items {
            let lane = agent_id as usize % db.opts.num_lanes;
            {
                // The memory itself may not have made it to the disk. The markers go before
                // anybody can write, but a number that one of them names is not used again anyway.
                let mut shard = db.hot_shards[lane].write().unwrap();
                shard.seq = shard.seq.max(global_seq / db.opts.num_lanes as u64);
            }
            if !committed_btx.contains(&tx_id)
                && let Some(id) = db.memory_with_seq(agent_id, global_seq)
            {
                if let Some(place) = latest.remove(&id.0) {
                    orphans.push(CognitiveRecord::wal_key_of(agent_id, id, place.revision));
                }
                recovery_deletes.push((agent_id, id));
            }
        }
        for (tx_id, agent_id, mem_id) in btx_deletes {
            if committed_btx.contains(&tx_id) {
                if let Some(place) = latest.remove(&mem_id) {
                    orphans.push(CognitiveRecord::wal_key_of(
                        agent_id,
                        MemoryId(mem_id),
                        place.revision,
                    ));
                }
                recovery_deletes.push((agent_id, MemoryId(mem_id)));
            }
        }
        let mut lanes = BTreeSet::new();
        for (agent_id, mem_id) in recovery_deletes {
            if let Some(token) = db.delete_memory_inner(agent_id, mem_id)? {
                lanes.insert(token.lane_id);
            }
        }
        // Not `wait_durable`: after an error it waits for the background flusher, which does not
        // run yet.
        for lane in lanes {
            db.wal.flush_and_sync_lane(lane)?;
        }
        {
            let aux = db.aux.lock().unwrap();
            orphans.iter().try_for_each(|key| db.erase_sidecar(&aux, key))?;
            markers.append(&mut ok_markers);
            db.erase_btx_markers(&aux, markers)?;
        }
        if !latest.is_empty() {
            // Replay in the order of insertion, which decides between versions of a fact with
            // the same times. Ids are positions in a log that only grows, one per agent.
            let mut unique: Vec<_> = latest.into_iter().collect();
            unique.sort_unstable_by_key(|&(id, _)| MemoryId(id));
            let mut cog_map = db.cognitive.write();
            for (_, place) in unique {
                let (rec, extras) = db.wal.with_shard(place.lane, |st| db.sidecar_at(st, &place))?;
                let text = db
                    .get_id(rec.memory_id)
                    .ok()
                    .flatten()
                    .and_then(|b| String::from_utf8(b).ok())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "missing or invalid cognitive text",
                        )
                    })?;
                db.branches.agent(rec.agent_id).write().unwrap().mirror(
                    &rec, &text, &rec.encode_with(&extras),
                );
                let ent_refs: Vec<&str> = rec.entities.iter().map(|s| s.as_str()).collect();
                let trust = extras
                    .provenance
                    .as_ref()
                    .map_or(TrustTier::VerifiedAgent, |prov| prov.trust);
                let idx = db.cognitive.index_of(&mut cog_map, rec.agent_id);
                idx.insert_bitemporal_scoped(
                    rec.memory_id,
                    &extras.scope,
                    &text,
                    &rec.embedding,
                    &ent_refs,
                    rec.lambda,
                    rec.s0,
                    rec.t0,
                    rec.fact_key.as_deref(),
                    rec.bitemporal,
                    trust,
                );
                idx.set_revision(rec.memory_id, place.revision);
                if let Some(prov) = extras.provenance {
                    idx.set_provenance(rec.memory_id, prov);
                }
                if let Some(radius) = extras.hyperbolic {
                    idx.place_hyperbolic(rec.memory_id, &rec.embedding, radius);
                }
            }
            // Only once, now that all of them are there.
            for idx in cog_map.values_mut() {
                idx.sort_first_hyperbolic();
            }
        }
        Ok(())
    }

    fn try_open_from_checkpoint(
        backend: &Arc<B>,
        opts: &KibanOmegaOptions,
        dir: &Path,
        marker: Option<&CleanMarker>,
    ) -> io::Result<Option<Self>> {
        let num_lanes = opts.num_lanes;
        let shard_count = (num_lanes * 4).min(64);
        let loaded = match crate::wal::checkpoint::load_checkpoint_verified(
            dir,
            num_lanes as u32,
            shard_count as u32,
            opts.decay_half_life_secs.to_bits(),
            |lanes| {
                lanes
                    .iter()
                    .all(|meta| crate::wal::checkpoint::verify_lane_anchor(backend.as_ref(), meta))
            },
        ) {
            Some(c) => c,
            None => return Ok(None),
        };

        let decay_ns = DecayNamespace::from_half_life(opts.decay_half_life_secs, 0.0);

        // Partition section blobs by kind while keeping ids explicit.
        let mut wal_blobs: Vec<Option<Vec<u8>>> = (0..num_lanes).map(|_| None).collect();
        let mut ord_blobs: Vec<Option<Vec<u8>>> = (0..shard_count).map(|_| None).collect();
        let mut hot_blobs: Vec<Option<Vec<u8>>> = (0..num_lanes).map(|_| None).collect();
        let mut aux_blob: Option<Vec<u8>> = None;
        for blob in loaded.sections {
            match blob.kind {
                SectionKind::WalShard => {
                    let id = blob.id as usize;
                    if id >= num_lanes || wal_blobs[id].is_some() {
                        return Ok(None);
                    }
                    wal_blobs[id] = Some(blob.data);
                }
                SectionKind::OrderedShard => {
                    let id = blob.id as usize;
                    if id >= shard_count || ord_blobs[id].is_some() {
                        return Ok(None);
                    }
                    ord_blobs[id] = Some(blob.data);
                }
                SectionKind::HotShard => {
                    let id = blob.id as usize;
                    if id >= num_lanes || hot_blobs[id].is_some() {
                        return Ok(None);
                    }
                    hot_blobs[id] = Some(blob.data);
                }
                SectionKind::AuxMeta => {
                    if blob.id != 0 || aux_blob.is_some() {
                        return Ok(None);
                    }
                    aux_blob = Some(blob.data);
                }
                SectionKind::LaneMeta => return Ok(None),
            }
        }
        let Some(aux_data) = aux_blob else {
            return Ok(None);
        };
        let Some(last_verified_lthash) = decode_lthash_exact(&aux_data) else {
            return Ok(None);
        };
        let wal_data: Vec<Vec<u8>> = match wal_blobs.into_iter().collect() {
            Some(v) => v,
            None => return Ok(None),
        };
        let ord_data: Vec<Vec<u8>> = match ord_blobs.into_iter().collect() {
            Some(v) => v,
            None => return Ok(None),
        };
        let hot_data: Vec<Vec<u8>> = match hot_blobs.into_iter().collect() {
            Some(v) => v,
            None => return Ok(None),
        };

        // Decode all WAL shards, Ordered shards, and Hot shards in parallel!
        let (wal_shards_opt, ord_shards_opt, hot_shards_opt, tail_res) =
            std::thread::scope(|scope| {
                let wal_handle = scope.spawn(|| {
                    let workers = num_lanes.min(8);
                    let chunk = num_lanes.div_ceil(workers);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = wal_data
                            .chunks(chunk)
                            .map(|tile| {
                                s.spawn(move || {
                                    tile.iter()
                                        .map(|b| WalEngine::<B>::decode_shard_snapshot(b))
                                        .collect::<Option<Vec<_>>>()
                                })
                            })
                            .collect();
                        hs.into_iter()
                            .map(|h| h.join().unwrap())
                            .collect::<Option<Vec<_>>>()
                            .map(|v| v.into_iter().flatten().collect::<Vec<_>>())
                    })
                });
                let ord_handle = scope.spawn(|| {
                    let workers = shard_count.min(8);
                    let chunk = shard_count.div_ceil(workers);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = ord_data
                            .chunks(chunk)
                            .map(|tile| {
                                s.spawn(move || {
                                    tile.iter()
                                        .map(|b| decode_ordered_shard_snapshot(b, shard_count))
                                        .collect::<Option<Vec<_>>>()
                                })
                            })
                            .collect();
                        hs.into_iter()
                            .map(|h| h.join().unwrap())
                            .collect::<Option<Vec<_>>>()
                            .map(|v| v.into_iter().flatten().collect::<Vec<_>>())
                    })
                });
                let hot_handle = scope.spawn(|| {
                    hot_data
                        .iter()
                        .map(|b| decode_hot_shard_snapshot(b))
                        .collect::<Option<Vec<_>>>()
                });
                let tail_handle = scope.spawn(|| {
                    WalEngine::recover_tail_from_checkpoint(
                        backend.as_ref(),
                        num_lanes,
                        opts.enable_parity,
                        &loaded.lanes,
                    )
                });
                (
                    wal_handle.join().unwrap(),
                    ord_handle.join().unwrap(),
                    hot_handle.join().unwrap(),
                    tail_handle.join().unwrap(),
                )
            });

        let (Some(wal_shards), Some(mut ordered), Some(mut shard_states)) =
            (wal_shards_opt, ord_shards_opt, hot_shards_opt)
        else {
            return Ok(None);
        };
        // Version 1 had the search records here as well. The log's shards have them in any version.
        for shard in &mut ordered {
            shard.drop_prefix(COGNITIVE_WAL_PREFIX);
            shard.drop_prefix(BTX_PREFIX);
        }
        let tail = match tail_res {
            Ok(t) => t,
            Err(_) => return Ok(None),
        };
        let frames_healed_on_open = tail.frames_healed_by_parity;
        if let Some(marker) = marker {
            marker.check_lanes(&tail.lane_frame_counts, &tail.lane_chain_hashes)?;
            CleanMarker::consume(dir)?;
        }

        let wal_cfg = WalConfig {
            num_lanes: opts.num_lanes,
            enable_parity: opts.enable_parity,
            bg_flush_interval: opts.bg_flush_interval,
            arena_capacity: opts.arena_capacity,
        };
        let half_saved = tail.half_saved.clone();
        let (wal, applied_tail) = match WalEngine::try_from_checkpoint(
            Arc::clone(backend),
            wal_cfg,
            loaded.header.meta.last_tick_ns,
            &loaded.lanes,
            wal_shards,
            tail,
        ) {
            Ok(v) => v,
            // Checkpoint disagrees with the cold extent on disk: fall back to full replay.
            Err(e) if e.kind() == io::ErrorKind::InvalidData => return Ok(None),
            Err(e) => return Err(e),
        };
        let wal = Arc::new(wal);

        // Reconcile any delete tombstones recorded before the checkpoint (e.g. via `wal().delete()`)
        // unless a newer `Put` superseded the tombstone.
        let mut doomed: Vec<HashMap<&[u8], u64>> = vec![HashMap::new(); shard_count];
        for lane_meta in &loaded.lanes {
            for (k, tomb_rec) in &lane_meta.tombstones {
                let is_still_deleted = (0..num_lanes).all(|lane_idx| {
                    wal.with_shard(lane_idx, |st| {
                        st.live_keys
                            .get(k)
                            .is_none_or(|e| e.is_delete || e.stamp <= tomb_rec.stamp)
                    })
                });
                if is_still_deleted {
                    let kh = hash_key_64(k).max(1);
                    doomed[kh as usize % shard_count].insert(k.as_slice(), kh);
                }
            }
        }
        for (shard, keys) in ordered.iter_mut().zip(&mut doomed) {
            let plan = shard.plan_removal(keys.drain());
            shard.apply_removal(plan);
        }

        // Apply post-checkpoint tail records to `ordered` and `hot_shards`. Of a key's records
        // only the last matters to `ordered`; deletes are collected and applied in one go,
        // since each removal rebuilds a whole shard.
        let mut last: HashMap<&[u8], usize> = HashMap::new();
        for (i, rec) in applied_tail.iter().enumerate() {
            last.insert(&rec.key, i);
        }
        let mut lost_memories: std::collections::BTreeSet<u32> = Default::default();
        for (i, rec) in applied_tail.iter().enumerate() {
            let is_last = last[rec.key.as_slice()] == i;
            let kh = hash_key_64(&rec.key).max(1);
            match rec.op {
                WalOp::Put => {
                    if let Some(rank_raw) = rec.rank_metric
                        && let Some(agent_id) = parse_agent_id(&rec.key)
                    {
                        let shard = &mut shard_states[agent_id as usize % num_lanes];
                        shard.syndrome.toggle(kh);
                        if let Some(parsed_seq) = parse_agent_seq(&rec.key) {
                            let local_seq = parsed_seq / (num_lanes as u64);
                            shard.seq = shard.seq.max(local_seq);
                        } else {
                            shard.seq += 1;
                        }
                        let (s0, t0) = rec
                            .decay_meta
                            .map(|(sb, tb)| (f64::from_bits(sb), f64::from_bits(tb)))
                            .unwrap_or((1.0, 0.0));
                        shard.top_memories.entry(agent_id).or_default().insert(DecayTopKEntry {
                            rank: crate::crystal::RankKey(rank_raw),
                            s0,
                            t0,
                            stamp: rec.stamp,
                            locator: ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset()),
                        });
                    } else if is_last
                        && !rec.key.starts_with(COGNITIVE_WAL_PREFIX)
                        && !rec.key.starts_with(BTX_PREFIX)
                    {
                        let shard = &mut ordered[kh as usize % shard_count];
                        let val_bytes = if rec.compressed {
                            opts.lang_codec
                                .as_ref()
                                .and_then(|c| c.decode(&rec.value))
                                .unwrap_or_else(|| rec.value.clone())
                        } else {
                            rec.value.clone()
                        };
                        let val_arc: SharedBytes = Arc::from(val_bytes.as_slice());
                        if let Some(old_val) = shard.upsert_active_hashed(&rec.key, kh, val_arc) {
                            shard.live_ordered_lthash.remove_kv(&rec.key, &old_val);
                        } else {
                            shard.syndrome.toggle(kh);
                        }
                        shard.live_ordered_lthash.insert_kv(&rec.key, &val_bytes);
                    }
                }
                WalOp::Delete => {
                    if rec.field.as_deref() == Some(b"mem")
                        && let Some(agent_id) = parse_agent_id(&rec.key)
                    {
                        shard_states[agent_id as usize % num_lanes].syndrome.toggle(kh);
                        lost_memories.insert(agent_id);
                    }
                    if is_last {
                        doomed[kh as usize % shard_count].insert(&rec.key, kh);
                    }
                }
            }
        }
        for (shard, keys) in ordered.iter_mut().zip(&mut doomed) {
            let plan = shard.plan_removal(keys.drain());
            shard.apply_removal(plan);
        }

        for agent_id in lost_memories {
            let top = Self::rebuild_top(&wal, agent_id);
            shard_states[agent_id as usize % num_lanes].top_memories.insert(agent_id, top);
        }

        // Rebuild `decay_fast_slots` from `hot_shards`.
        // SAFETY: It consists of numbers, and `len` says that none of the entries count.
        let decay_fast_slots = unsafe { SeqlockTable::<DecaySlot10, 52>::zeroed(FAST_AGENT_SLOTS) };
        for shard in &shard_states {
            for (&agent_id, top) in &shard.top_memories {
                if let Some(slot) = decay_fast_slots.get(agent_id as usize) {
                    slot.store(top.first_ten());
                }
            }
        }

        // Only collect cognitive owners if there is at least one `\x00cog:` key.
        let mut owners: HashMap<u128, Option<u32>> = HashMap::new();
        let mut merging = false;
        for lane in 0..num_lanes {
            let known = wal.with_shard(lane, |st| {
                merging |= st.live_keys.iter().any(|(k, e)| !e.is_delete && k.starts_with(BTX_PREFIX));
                st.live_keys.iter().filter(|(k, e)| !e.is_delete && k.starts_with(COGNITIVE_WAL_PREFIX)).all(
                    |(k, _)| match CognitiveRecord::parse_wal_key(k) {
                        Some((id, _)) => {
                            owners.insert(id, None);
                            true
                        }
                        None => false,
                    },
                )
            });
            if !known {
                return Ok(None);
            }
        }
        if !owners.is_empty() {
            for lane in 0..num_lanes {
                wal.with_shard(lane, |st| {
                    for (k, entry) in &st.live_keys {
                        if entry.is_delete {
                            continue;
                        }
                        if let Some(agent_id) = parse_agent_id(k)
                            && let Some((id, _, _)) = st
                                .manifold
                                .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                            && let Some(owner) = owners.get_mut(&id.0)
                        {
                            *owner = Some(agent_id);
                        }
                    }
                    for m in &st.minted_log {
                        if let Some(owner) = owners.get_mut(&m.memory_id.0) {
                            *owner = Some(m.agent_id);
                        }
                    }
                });
            }
        }

        let hot_shards = shard_states.into_iter().map(RwLock::new).collect();
        let aux = ColdAuxiliaryState {
            dedup: DedupManifold::new(),
            prefetcher: MarkovPrefetcher::new(4096, 0.4),
            governor: MirrorDescentGovernor::new(0.25, 0.05),
            last_verified_lthash,
            verify_cursor_shard: 0,
        };
        let ordered_mask = if ordered.len().is_power_of_two() {
            ordered.len() - 1
        } else {
            0
        };
        let db = Self {
            wal,
            opts: opts.clone(),
            secrets: SecretRegistry::default(),
            decay_ns,
            hot_shards,
            decay_fast_slots,
            cold_sieve_cache: RwLock::new(SieveCache::new(opts.sieve_cache_bytes)),
            branches: BranchManager::default(),
            sync_indexes: RwLock::new(HashMap::new()),
            marker_key: MarkerKey::new(None), // The real one comes in `open_with_backend`.
            next_btx_id: std::sync::atomic::AtomicU64::new(1),
            cognitive: AgentIndexes::default(),
            ordered: ordered.into_iter().map(OrderedShardSlot::new).collect(),
            ordered_mask,
            aux: Arc::new(Mutex::new(aux)),
            pk_sched: PkIoScheduler::new(opts.pk_slice_bytes),
            frames_healed_on_open,
            loaded_from_checkpoint: true,
            compactions: std::sync::atomic::AtomicU64::new(0),
            cognitive_logical_writes: std::sync::atomic::AtomicU64::new(0),
            cognitive_logical_bytes: std::sync::atomic::AtomicU64::new(0),
            hot: None,
            disk: None,
            opened: false,
        };
        let deleted = || !db.wal.deleted_keys(COGNITIVE_WAL_PREFIX).is_empty();
        if (merging || !owners.is_empty() || !half_saved.is_empty() || deleted())
            && Self::rebuild_cognitive_indexes(&db, &owners, &half_saved).is_err()
        {
            return Ok(None);
        }
        Ok(Some(db))
    }

    /// Persists a crash-safe, BLAKE3 + CRC32C-verified binary checkpoint snapshot to disk.
    ///
    /// Returns `Ok(None)` when the backing storage backend has no directory (e.g., `SimBackend`).
    /// Otherwise returns `Ok(Some(bytes_written))`.
    pub fn flush_checkpoint(&self) -> io::Result<Option<u64>> {
        let last_verified_lthash = self.aux.lock().unwrap().last_verified_lthash.clone();
        self.save_checkpoint_with_lthash(last_verified_lthash)
    }

    fn save_checkpoint_with_lthash(&self, last_verified_lthash: LtHash) -> io::Result<Option<u64>> {
        let Some(dir) = self.wal.backend().checkpoint_dir().map(Path::to_path_buf) else {
            return Ok(None);
        };
        let num_lanes = self.opts.num_lanes;
        let shard_count = self.ordered.len();

        // Pre-flush buffered frames outside all foreground locks so the critical cut
        // only has to seal/flush the tiny delta written since `sync_all()`.
        let _ = self.wal.sync_all()?;

        // Linearizable cut in strict DAG lock order:
        // `ordered[0..M]` -> `hot_shards[0..N]` -> `wal.lane_compaction_locks[0..N]`.
        let ord_snaps: Vec<OrderedShardSnapshot>;
        let hot_snaps: Vec<HotShardSnapshot>;
        let lane_blobs: Vec<io::Result<Vec<u8>>>;
        let wal_blobs: Vec<Vec<u8>>;
        let last_tick_ns: u64;
        let total_live_keys: u64;
        {
            // `write_order` first (the same order writers use): no writer can be between its WAL
            // append and its publish while the cut is taken. Readers keep running.
            let _ord_order: Vec<_> =
                self.ordered.iter().map(|m| m.write_order.lock().unwrap()).collect();
            let ord_guards: Vec<_> = self.ordered.iter().map(|m| m.state.read().unwrap()).collect();
            let hot_guards: Vec<_> = self.hot_shards.iter().map(|m| m.read().unwrap()).collect();
            let _wal_write_guards = self.wal.lock_all_compaction_write();

            // Seal open frames and encode LaneMeta + WalShard snapshots in parallel.
            let (lb, wb) = std::thread::scope(|scope| {
                let lh = scope.spawn(|| {
                    (0..num_lanes)
                        .map(|i| self.wal.encode_lane_meta_and_seal(i))
                        .collect::<Vec<_>>()
                });
                let wh = scope.spawn(|| {
                    let workers = num_lanes.min(8);
                    let chunk = num_lanes.div_ceil(workers);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = (0..num_lanes)
                            .collect::<Vec<_>>()
                            .chunks(chunk)
                            .map(|tile| {
                                let tile_vec = tile.to_vec();
                                s.spawn(move || {
                                    tile_vec
                                        .into_iter()
                                        .map(|i| self.wal.encode_shard_snapshot(i))
                                        .collect::<Vec<_>>()
                                })
                            })
                            .collect();
                        hs.into_iter().flat_map(|h| h.join().unwrap()).collect::<Vec<_>>()
                    })
                });
                (lh.join().unwrap(), wh.join().unwrap())
            });
            lane_blobs = lb;
            wal_blobs = wb;
            last_tick_ns = self.wal.last_tick_ns();
            total_live_keys = self.wal.total_live_count() as u64;

            // Instant Arc/metadata captures for ordered & hot shards before dropping locks!
            ord_snaps = ord_guards
                .iter()
                .map(|s| OrderedShardSnapshot {
                    base: Arc::clone(&s.base),
                    sealed: s.sealed.iter().map(Arc::clone).collect(),
                    active: if s.active.is_empty() {
                        None
                    } else {
                        Some(s.active.clone())
                    },
                    next_gen_id: s.next_gen_id,
                    live_count: s.live_count,
                    syndrome: s.syndrome.clone(),
                    live_ordered_lthash: s.live_ordered_lthash.clone(),
                })
                .collect();
            hot_snaps = hot_guards
                .iter()
                .map(|s| HotShardSnapshot {
                    core_id: s.hlc.core_id(),
                    last_ns: s.hlc.last_ns(),
                    seq: s.seq,
                    syndrome: s.syndrome.clone(),
                    crystals: s
                        .top_memories
                        .iter()
                        .map(|(&aid, top)| (aid, top.first_ten().entries))
                        .collect(),
                })
                .collect();
        }

        // All locks released! Encode ordered, hot, and aux sections in parallel and write atomically.
        let mut sections = Vec::with_capacity(num_lanes * 3 + shard_count + 1);
        for (i, res) in lane_blobs.into_iter().enumerate() {
            sections.push(SectionBlob {
                kind: SectionKind::LaneMeta,
                id: i as u32,
                data: res?,
            });
        }
        for (i, data) in wal_blobs.into_iter().enumerate() {
            sections.push(SectionBlob {
                kind: SectionKind::WalShard,
                id: i as u32,
                data,
            });
        }
        let ord_blobs: Vec<Vec<u8>> = if ord_snaps.len() > 1 {
            let workers = ord_snaps.len().min(8);
            let chunk = ord_snaps.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let hs: Vec<_> = ord_snaps
                    .chunks(chunk)
                    .map(|tile| {
                        scope.spawn(move || {
                            tile.iter()
                                .map(encode_ordered_shard_snapshot)
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        } else {
            ord_snaps.iter().map(encode_ordered_shard_snapshot).collect()
        };
        for (i, data) in ord_blobs.into_iter().enumerate() {
            sections.push(SectionBlob {
                kind: SectionKind::OrderedShard,
                id: i as u32,
                data,
            });
        }
        for (i, hs) in hot_snaps.iter().enumerate() {
            sections.push(SectionBlob {
                kind: SectionKind::HotShard,
                id: i as u32,
                data: encode_hot_shard_snapshot(hs),
            });
        }
        sections.push(SectionBlob {
            kind: SectionKind::AuxMeta,
            id: 0,
            data: encode_lthash(&last_verified_lthash),
        });

        let meta = CheckpointMeta {
            num_lanes: num_lanes as u32,
            shard_count: shard_count as u32,
            decay_half_life_bits: self.opts.decay_half_life_secs.to_bits(),
            last_tick_ns,
            total_live_keys,
        };
        let bytes = crate::wal::checkpoint::save_checkpoint_atomic(&dir, meta, &sections)?;
        Ok(Some(bytes))
    }

    /// Returns `true` if this engine was restored from a verified binary checkpoint
    /// (plus any post-checkpoint WAL tail) rather than full WAL replay.
    #[inline]
    pub const fn loaded_from_checkpoint(&self) -> bool {
        self.loaded_from_checkpoint
    }

    #[inline]
    pub const fn frames_healed_on_open(&self) -> usize {
        self.frames_healed_on_open
    }

    /// The cold tier's WAL. It knows nothing of the pocket L0 tier: with that,
    /// `wal().sync_all()` does **not** make recent writes durable. Use [`Self::sync_all`]
    /// or [`Self::wait_durable`] instead.
    pub fn wal(&self) -> &Arc<WalEngine<B>> {
        &self.wal
    }

    /// Mints a new self-locating `MemoryId` for `agent_id` via Light-Cone Commit:
    /// - Optionally boosts `importance_s0` with A5 model surprise and encodes payload.
    /// - Records in A6 `DedupManifold` (when enabled) + Light-Cone WAL (`ValueManifold` + `CrystalRegistry`).
    /// - Updates the agent's A3 top list and `GF(2^64)` syndrome sketch.
    ///
    /// Returns `(MemoryId, DurabilityToken)` immediately with zero foreground `fdatasync`.
    pub fn put_new(
        &self,
        agent_id: u32,
        importance_s0: f64,
        ts_secs: f64,
        value: &[u8],
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_new_after(agent_id, importance_s0, ts_secs, value, |_| Ok(()), None)
    }

    /// [`Self::put_new`] with something to log just before the memory, given the number in its key.
    /// If that fails, so does this. `before` runs with the agent's hot shard locked, and may take
    /// the same locks as the write itself: `lane_compaction_locks`, the WAL's shard and its front.
    ///
    /// `next` makes the memory's search record, which follows it in the log. After a crash either
    /// both are there or none. It runs with all those locks held.
    #[inline]
    fn put_new_after(
        &self,
        agent_id: u32,
        importance_s0: f64,
        ts_secs: f64,
        value: &[u8],
        before: impl FnOnce(u64) -> io::Result<()>,
        next: Option<&mut NextRecord<'_>>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        let lane_id = shard_idx as u16;
        let prefix = format_agent_prefix(agent_id);

        let inline_rans = self.opts.compression_policy == CompressionPolicy::InlineRans;
        let (encoded_buf, is_compressed, logical_crc, boosted_s0) = if inline_rans
            && let Some(ref codec) = self.opts.lang_codec
        {
            let s0 = codec.novelty_boosted_s0(importance_s0, value);
            let enc = codec.encode(value);
            (Some(enc), true, Some(fast_crc32(value)), s0)
        } else {
            (None, false, None, importance_s0)
        };
        let payload_ref: &[u8] = encoded_buf.as_deref().unwrap_or(value);
        let decay_meta = (boosted_s0.to_bits(), ts_secs.to_bits());
        // Validate WAL record size BEFORE mutating `hot_shards` or `aux.dedup`.
        WalRecord::validate_slices(
            Some(decay_meta),
            &prefix,
            &[0u8; 21],
            Some(b"mem"),
            payload_ref,
        )?;

        // Before the agent lock: deletes hold `aux` when they take that one.
        if inline_rans && self.opts.enable_dedup {
            let _ = self.aux.lock().unwrap().dedup.put(payload_ref);
        }
        let rank_key = self.decay_ns.rank_key(boosted_s0, ts_secs);
        let mut shard = self.hot_shards[shard_idx].write().unwrap();
        shard.seq += 1;
        // Globally unique key sequence with zero shared atomic counter!
        let global_seq = shard.seq * (self.opts.num_lanes as u64) + (shard_idx as u64);
        before(global_seq)?;
        let stamp = shard.hlc.next(global_seq);
        let key = format_agent_key(&prefix, global_seq);
        shard.syndrome.toggle(hash_key_64(&key).max(1));
        let (mem_id, tok) = self.wal.put_minted_zero_alloc(
            lane_id,
            agent_id,
            global_seq,
            &prefix,
            &key,
            payload_ref,
            is_compressed,
            logical_crc,
            rank_key.0,
            (boosted_s0.to_bits(), ts_secs.to_bits()),
            next,
        )?;

        let top = shard.top_memories.entry(agent_id).or_default();
        top.insert(DecayTopKEntry {
            rank: rank_key,
            s0: boosted_s0,
            t0: ts_secs,
            stamp,
            locator: ValueLocator::new(mem_id.arena_id(), mem_id.offset()),
        });
        self.publish_top(agent_id, top);

        Ok((mem_id, tok))
    }

    /// Makes an agent's top memories visible to the lock-free readers.
    #[inline]
    fn publish_top(&self, agent_id: u32, top: &TopMemories) {
        if let Some(slot) = self.decay_fast_slots.get(agent_id as usize) {
            slot.store(top.first_ten());
        }
    }

    /// Deletes a memory of `agent_id`: from reads, search (time travel included) and the top
    /// and recent lists. If it was the current version of a fact, the one before it is current
    /// again. Returns `None` if the agent has no such memory.
    ///
    /// Like a write, this survives a crash once the token is durable. The text itself leaves
    /// the disk with the next [`Self::purge_deleted`]. Waits for a running compaction.
    pub fn delete_memory(
        &self,
        agent_id: u32,
        id: MemoryId,
    ) -> io::Result<Option<DurabilityToken>> {
        let state = self.branches.agent(agent_id);
        let mut branches = state.write().unwrap();
        let token = self.delete_memory_inner(agent_id, id)?;
        if token.is_some() {
            branches.forget(id);
        }
        Ok(token)
    }

    // Called with the agent's branch write lock held. During a merge the
    // lattice join itself takes care of updating the main mirror.
    fn delete_memory_inner(
        &self,
        agent_id: u32,
        id: MemoryId,
    ) -> io::Result<Option<DurabilityToken>> {
        let lane = agent_id as usize % self.opts.num_lanes;
        if id.arena_id() as usize % self.opts.num_lanes != lane {
            return Ok(None);
        }
        let aux = self.aux.lock().unwrap();
        let Some(key) = self.wal.find_memory(agent_id, id) else {
            return Ok(None);
        };
        // The search record first, so that no crash leaves one without its text.
        let revision = self.cognitive.read().get(&agent_id).and_then(|i| i.revision(id));
        let sidecar = CognitiveRecord::wal_key_of(agent_id, id, revision.unwrap_or(0));
        self.erase_sidecar(&aux, &sidecar)?;
        let tok = {
            let mut shard = self.hot_shards[lane].write().unwrap();
            let prefix = format_agent_prefix(agent_id);
            let tok = self.wal.erase(lane as u16, &prefix, &key, id, Some(b"mem"))?;
            shard.syndrome.toggle(hash_key_64(&key).max(1));
            let loc = ValueLocator::new(id.arena_id(), id.offset());
            if let Some(top) = shard.top_memories.get_mut(&agent_id)
                && let Some(enough) = top.remove(loc)
            {
                if !enough {
                    *top = Self::rebuild_top(&self.wal, agent_id);
                }
                self.publish_top(agent_id, top);
            }
            tok
        };
        // Again, for a memory whose writer was between its two records.
        self.erase_sidecar(&aux, &sidecar)?;
        drop(aux);
        self.cold_sieve_cache.write().unwrap().remove(&id);
        if let Some(idx) = self.cognitive.write().get_mut(&agent_id) {
            idx.delete(id);
        }
        if let Some(sync_idx) = self.sync_indexes.write().unwrap().get_mut(&agent_id) {
            sync_idx.record_delete(id);
        }
        Ok(Some(tok))
    }

    /// Replaces the embeddings of memories stored earlier, for example because there was no
    /// model at the time, or a different one. An empty one takes the embedding away. All
    /// embeddings an agent has at a time need the same length to be searched together: to
    /// change it, take the old ones away first. A memory in the hyperbolic index moves there as
    /// well, and keeps its abstraction radius if it was stored with one.
    ///
    /// Durable when this returns. Gives the number of memories changed: ids `agent_id` has no
    /// memory for are skipped. Waits for a running compaction.
    pub fn set_embeddings(
        &self,
        agent_id: u32,
        embeddings: &[(MemoryId, &[f32])],
    ) -> io::Result<usize> {
        let state = self.branches.agent(agent_id);
        let mut branches = state.write().unwrap();
        let lane = agent_id as usize % self.opts.num_lanes;
        // Keeps deletes out, as well as merges.
        let aux = self.aux.lock().unwrap();
        let mut changed = Vec::new();
        let mut newest = None;
        for &(id, embedding) in embeddings {
            let revision = self.cognitive.read().get(&agent_id).and_then(|i| i.revision(id));
            let Some(revision) = revision else { continue };
            let old_key = CognitiveRecord::wal_key_of(agent_id, id, revision);
            let (mut rec, extras) = self
                .sidecar(lane, &old_key)?
                .and_then(|v| CognitiveRecord::decode_with(&v))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "a memory has no search record"))?;
            rec.embedding = embedding.to_vec();
            let key = CognitiveRecord::wal_key_of(agent_id, id, revision + 1);
            if embedding.len() > u16::MAX as usize {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "embedding too long"));
            }
            newest = Some(self.put_sidecar(lane as u16, &key, &rec.encode_with(&extras))?);
            if let Some(idx) = self.cognitive.write().get_mut(&agent_id) {
                idx.set_embedding(id, embedding, revision + 1);
                if let Some(radius) = extras.hyperbolic {
                    idx.place_hyperbolic(id, embedding, radius);
                }
            }
            if extras.hyperbolic.is_some() {
                self.sort_in_hyperbolic(agent_id);
            }
            branches.set_embedding(id, embedding)?;
            if self.sync_indexes.read().unwrap().contains_key(&agent_id) {
                let updated = self
                    .get_id(id)
                    .ok()
                    .flatten()
                    .and_then(|raw| String::from_utf8(raw).ok())
                    .and_then(|text| {
                        let mut rec_for_sync = BranchRecord {
                            agent_id,
                            memory_id: id,
                            text,
                            scope: extras.scope.clone(),
                            fact_key: rec.fact_key.clone(),
                            embedding: rec.embedding.clone(),
                            entities: rec.entities.clone(),
                            lambda: rec.lambda,
                            s0: rec.s0,
                            t0: rec.t0,
                            bitemporal: rec.bitemporal,
                            provenance: extras.provenance.clone(),
                        };
                        crate::sync::guard_record(self, &mut rec_for_sync)
                            .ok()
                            .map(|()| rec_for_sync)
                    });
                let mut sync_map = self.sync_indexes.write().unwrap();
                match updated {
                    Some(rec_for_sync) => {
                        if let Some(sync_idx) = sync_map.get_mut(&agent_id) {
                            sync_idx.record_insert(&rec_for_sync);
                        }
                    }
                    None => {
                        sync_map.remove(&agent_id);
                    }
                }
            }
            changed.push(old_key);
        }
        // Deletes may reach the disk sooner than writes to another lane.
        if let Some(tok) = newest {
            self.wal.wait_durable(tok);
        }
        changed.iter().try_for_each(|key| self.erase_sidecar(&aux, key))?;
        Ok(changed.len())
    }

    /// Every memory with a search record, by agent and oldest first, with the length of the
    /// embedding it is searched by (0 if it has none).
    pub fn embedding_dims(&self) -> Vec<(u32, MemoryId, usize)> {
        let cog = self.cognitive.read();
        let mut agents: Vec<_> = cog.iter().collect();
        agents.sort_unstable_by_key(|a| a.0);
        agents.iter().flat_map(|(a, i)| i.embedding_dims().map(|(id, dim)| (**a, id, dim))).collect()
    }

    /// Whether a newer memory with the same `fact_key` has replaced this one, by the clock of
    /// this machine: one that has ended, or is yet to start, replaces nothing.
    pub fn is_superseded(&self, agent_id: u32, id: MemoryId) -> bool {
        self.cognitive.read().get(&agent_id).is_some_and(|i| i.is_superseded(id, unix_now()))
    }

    fn rebuild_top(wal: &WalEngine<B>, agent_id: u32) -> TopMemories {
        let mut top = TopMemories::default();
        for e in wal.agent_memories(agent_id) {
            let (s0, t0) = e.decay_meta.unwrap_or((1f64.to_bits(), 0f64.to_bits()));
            top.insert(DecayTopKEntry {
                rank: crate::crystal::RankKey(e.rank_metric.expect("a memory has a rank")),
                s0: f64::from_bits(s0),
                t0: f64::from_bits(t0),
                stamp: e.stamp,
                locator: e.locator,
            });
        }
        top
    }

    /// Removes the text of deleted memories from the store's files: rewrites the parts of the log
    /// holding it, and drops the checkpoint if that may have any. The next one is written when the
    /// store is closed, or by [`Self::flush_checkpoint`].
    ///
    /// Covers every [`Self::delete_memory`] that returned before the call. Other copies are out
    /// of its reach: backups, file system snapshots, and blocks the drive has not reused yet.
    pub fn purge_deleted(&self) -> io::Result<CompactReport> {
        if !self.wal.can_purge() {
            let report = self.try_compact()?;
            if let Some(dir) = self.wal.backend().checkpoint_dir()
                && dir.join(crate::wal::checkpoint::CHECKPOINT_FILENAME).exists()
            {
                self.flush_checkpoint()?;
            }
            return Ok(report);
        }
        let compress = self.opts.compression_policy == CompressionPolicy::HotRawColdRans;
        let codec = self.opts.lang_codec.as_ref().filter(|_| compress);
        let (cold, _) = self.pk_sched.run_background_slice(|| {
            // As with any compaction, no other one and no delete runs meanwhile.
            let _aux = self.aux.lock().unwrap();
            self.wal.purge_erased(codec)
        });
        let cold = cold?;
        let zero = LtHash::zero();
        let proof =
            CompactionProof::verify(&zero, &cold.in_lthash, &zero, &cold.out_lthash, &[], 0);
        let ordered = self.ordered.iter().map(|shard| shard.state.read().unwrap().base.len());
        Ok(CompactReport {
            transport_keys_indexed: ordered.sum(),
            cold_compressed_records: cold.compressed_records,
            dedup_rebased_records: 0,
            lthash_verified: proof.is_ok(),
            crc_combine_verified: true,
            lthash_entries_verified: 0,
            lthash_shards_verified: 0,
            lthash_shards_total: self.ordered.len(),
            crc_blocks_verified: 0,
            ordered_shards_rebuilt: 0,
            ordered_keys_rebuilt: 0,
            ordered_overwrites_absorbed: 0,
            ordered_deltas_deferred: 0,
        })
    }

    /// The id of the memory at `locator`, as found in [`Self::top_important`] and
    /// [`Self::recent_for_agent`]. `None` if it has been deleted since.
    pub fn memory_id_at(&self, locator: ValueLocator) -> Option<MemoryId> {
        let lane = locator.arena_id() as usize % self.opts.num_lanes;
        self.wal.with_shard(lane, |st| {
            st.manifold.get_at_locator(locator.arena_id(), locator.offset()).map(|r| r.0)
        })
    }

    #[inline(always)]
    fn ordered_idx(&self, hash: u64) -> usize {
        if self.ordered_mask != 0 {
            (hash as usize) & self.ordered_mask
        } else {
            (hash as usize) % self.ordered.len()
        }
    }

    /// Inserts an ordered user-chosen key via Light-Cone WAL.
    ///
    /// With a pocket L0 tier the write goes there instead, `lane_id` is ignored, and the
    /// token must be waited for with [`Self::wait_durable`] or [`Self::output_gate`]:
    /// syncing a WAL lane does nothing for it.
    #[inline]
    pub fn put_key(&self, lane_id: u16, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        if is_reserved_internal_key(key) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "reserved internal key"));
        }
        if let Some(hot) = &self.hot {
            return Self::put_hot(hot, key, value);
        }
        self.put_ordered(lane_id, key, value)
    }

    fn put_ordered(&self, lane_id: u16, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        Self::put_cold(&self.wal, &self.ordered, lane_id, key, value)
    }

    /// Writes the search record of a memory. Only the log has it: nobody reads it by its key while
    /// the store is open, and the index has what searches need.
    fn put_sidecar(&self, lane_id: u16, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        let hash = hash_key_64(key).max(1);
        Ok(self.wal.put_hashed(lane_id, b"kv:", key, hash, value, None, None)?.1)
    }

    /// The search record under `key`, written by [`Self::put_sidecar`] to `lane`.
    fn sidecar(&self, lane: usize, key: &[u8]) -> io::Result<Option<Vec<u8>>> {
        let found = self.wal.with_shard(lane, |st| {
            let e = st.live_keys.get(key).filter(|e| !e.is_delete)?;
            let (_, v, compressed) = st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset())?;
            Some((v.to_vec(), compressed))
        });
        found.map(|(v, compressed)| self.uncompressed(&v, compressed).map(|v| v.into_owned())).transpose()
    }

    fn uncompressed<'a>(&self, value: &'a [u8], compressed: bool) -> io::Result<std::borrow::Cow<'a, [u8]>> {
        if !compressed {
            return Ok(value.into());
        }
        let decoded = self.opts.lang_codec.as_ref().and_then(|c| c.decode(value));
        decoded.map(Into::into).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "a record cannot be decompressed: the store needs its codec")
        })
    }

    fn put_cold(
        wal: &WalEngine<B>,
        ordered: &[OrderedShardSlot],
        lane_id: u16,
        key: &[u8],
        value: &[u8],
    ) -> io::Result<DurabilityToken> {
        let hash = hash_key_64(key).max(1);
        // Precompute new entry's LtHash element before acquiring `write_order`
        // so concurrent writers on the same shard overlap their XOF work.
        let mut lt_delta = LtHash::from_kv(key, value);
        let slot = &ordered[shard_of(ordered.len(), hash)];
        let _write_order = slot.write_order.lock().unwrap();

        // Peek existing entry under a shared read lock. Holding `write_order` guarantees
        // no concurrent writer on this shard can alter `key`'s value or delta membership
        // before publish below (compaction only moves entries downward: active -> sealed -> base).
        let (existing_key, old_val, base_hint) = {
            let shard = slot.state.read().unwrap();
            if shard.has_deltas() {
                if let Some((k, v)) = shard.get_delta_entry_hashed(key, hash) {
                    (Some(Arc::clone(k)), Some(Arc::clone(v)), None)
                } else if let Some(pos) = shard.base.get_index(key) {
                    let (k, v) = &shard.base.entries[pos];
                    (
                        Some(Arc::clone(k)),
                        Some(Arc::clone(v)),
                        Some((shard.base.gen_id, pos)),
                    )
                } else {
                    (None, None, None)
                }
            } else if let Some(pos) = shard.base.get_index(key) {
                let (k, v) = &shard.base.entries[pos];
                (
                    Some(Arc::clone(k)),
                    Some(Arc::clone(v)),
                    Some((shard.base.gen_id, pos)),
                )
            } else {
                (None, None, None)
            }
        };

        // Finish homomorphic LtHash delta completely outside `state` lock.
        let is_overwrite = old_val.is_some();
        if let Some(prev) = old_val {
            let old_lt = LtHash::from_kv(key, &prev);
            lt_delta.sub_assign(&old_lt);
        }

        // Append to WAL outside `state` lock so readers never stall during WAL I/O/locks.
        let (_, tok) = wal.put_hashed(lane_id, b"kv:", key, hash, value, None, None)?;
        let key_arc = existing_key.unwrap_or_else(|| Arc::from(key));
        let val_arc: SharedBytes = Arc::from(value);

        // Brief exclusive update: when overwriting an unshadowed key in `base` and
        // no merge/checkpoint/verifier scan holds another `Arc` clone of `base`,
        // swap the value pointer in place with zero delta entry.
        {
            let mut shard = slot.state.write().unwrap();
            let mut wrote_in_place = false;
            if let Some((base_gen_id, pos)) = base_hint
                && let Some(base_mut) = Arc::get_mut(&mut shard.base)
            {
                let target_pos = if base_mut.gen_id == base_gen_id {
                    debug_assert_eq!(base_mut.entries[pos].0.as_ref(), key);
                    Some(pos)
                } else {
                    base_mut.get_index(key)
                };
                if let Some(p) = target_pos {
                    let cur_gen_id = base_mut.gen_id;
                    base_mut.entries[p].1 = Arc::clone(&val_arc);
                    shard.base_carried_lthash.add_assign(&lt_delta);
                    if shard.verify_state.active
                        && shard.verify_state.gen_id == cur_gen_id
                        && p < shard.verify_state.cursor
                    {
                        shard.verify_state.running_lt.add_assign(&lt_delta);
                    }
                    wrote_in_place = true;
                }
            }
            if !wrote_in_place {
                shard.apply_active_hashed(key, hash, key_arc, val_arc, is_overwrite);
                if !is_overwrite {
                    shard.syndrome.toggle(hash);
                }
            }
            shard.live_ordered_lthash.add_assign(&lt_delta);
        }
        Ok(tok)
    }

    /// Direct zero-index `MemoryId` lookup:
    /// - Under `HotRawColdRans`, hot records return verified raw bytes directly with
    ///   zero decompression overhead.
    /// - Cold-compacted (or `InlineRans`) records flagged `FLAG_COMPRESSED` are
    ///   transparently decoded with A5 `LangCodec` and verified against `id.check_bits`.
    pub fn get_id(&self, id: MemoryId) -> Result<Option<Vec<u8>>, ManifoldError> {
        self.get_id_with(id, |bytes| bytes.to_vec())
    }

    /// Zero-copy `MemoryId` lookup: invokes `f(&[u8])` directly on the verified
    /// `ValueManifold` arena slice for hot-raw records (zero heap allocation, zero copy).
    #[inline]
    pub fn get_id_with<R>(
        &self,
        id: MemoryId,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<Option<R>, ManifoldError> {
        enum FastResult<R> {
            Missing,
            RawDone(R),
            Compressed(Vec<u8>),
        }
        let mut f_opt = Some(f);
        let res = self.wal.with_id_shard(id, |st| -> Result<FastResult<R>, ManifoldError> {
            match st.manifold.get_with_flags(id)? {
                None => Ok(FastResult::Missing),
                Some((slice, false)) => Ok(FastResult::RawDone((f_opt.take().unwrap())(slice))),
                Some((slice, true)) => Ok(FastResult::Compressed(slice.to_vec())),
            }
        })?;
        match res {
            FastResult::Missing => Ok(None),
            FastResult::RawDone(val) => Ok(Some(val)),
            FastResult::Compressed(bytes) => {
                // Fast path: check SIEVE cold-read cache under shared RwLock::read (zero list mutation!)
                if self.opts.sieve_cache_bytes > 0
                    && let Some(hit) = self
                        .cold_sieve_cache
                        .read()
                        .unwrap()
                        .get_with(&id, |v| (f_opt.take().unwrap())(v.as_slice()))
                {
                    return Ok(Some(hit));
                }
                let Some(ref codec) = self.opts.lang_codec else {
                    return Err(ManifoldError::InvalidMagic);
                };
                let Some(decoded) = codec.decode(&bytes) else {
                    return Err(ManifoldError::ChecksumMismatch);
                };
                if !id.verify_check_bits(fast_crc32(&decoded)) {
                    return Err(ManifoldError::ChecksumMismatch);
                }
                let out = (f_opt.take().unwrap())(&decoded);
                if self.opts.sieve_cache_bytes > 0 {
                    let len = decoded.len();
                    self.cold_sieve_cache
                        .write()
                        .unwrap()
                        .insert(id, decoded, len);
                }
                Ok(Some(out))
            }
        }
    }

    /// Ordered key point lookup (checks word-local delta gates before sparse
    /// `active` / `sealed` deltas, then the immutable `base` generation's
    /// 1D Optimal Transport index).
    pub fn get_key(&self, key: &[u8]) -> Option<Vec<u8>> {
        if let Some(hot) = &self.hot {
            let mut out = Vec::new();
            match hot.find(key, &mut out) {
                Found::Live => return Some(out),
                Found::Buried => return None,
                Found::Absent => {}
            }
        }
        self.get_below(key)
    }

    /// Value of a key the hot tier does not know.
    fn get_below(&self, key: &[u8]) -> Option<Vec<u8>> {
        if let Some(disk) = &self.disk {
            let mut out = Vec::new();
            match disk.find(key, &mut out) {
                Found::Live => return Some(out),
                Found::Buried => return None,
                Found::Absent => {}
            }
        }
        self.get_cold(key)
    }

    fn get_cold(&self, key: &[u8]) -> Option<Vec<u8>> {
        let hash = hash_key_64(key).max(1);
        let shard = self.ordered[self.ordered_idx(hash)].state.read().unwrap();
        shard.get_shared_hashed(key, hash).map(|v| v.to_vec())
    }

    /// 16-way pipelined batch lookup over per-shard word-local delta gates,
    /// sparse deltas, and immutable 1D Optimal Transport base generations.
    ///
    /// Acquires all touched shard read locks once in ascending order for the entire
    /// batch (preserving atomic duplicate reads while running concurrently with
    /// other readers), runs a single continuous 16-way sliding-window prefetch
    /// pipeline without per-shard grouping allocations, and materializes owned
    /// `Vec<u8>` outputs directly without intermediate `Arc` refcount traffic.
    pub fn get_batch_pipelined(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        match &self.hot {
            Some(hot) => self.get_batch_tiered(hot, keys),
            None => self.get_batch_cold(keys),
        }
    }

    fn get_batch_cold(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        let n = keys.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![self.get_cold(keys[0])];
        }
        if n <= 64 {
            let mut touched = 0u64;
            let mut routes = [0u8; 64];
            let mut hashes = [0u64; 64];
            for i in 0..n {
                let hash = hash_key_64(keys[i]).max(1);
                let idx = self.ordered_idx(hash);
                touched |= 1u64 << idx;
                routes[i] = idx as u8;
                hashes[i] = hash;
            }
            return self.lookup_batch_locked(keys, &routes[..n], &hashes[..n], touched);
        }
        if n <= 256 {
            let mut touched = 0u64;
            let mut routes = [0u8; 256];
            let mut hashes = [0u64; 256];
            for i in 0..n {
                let hash = hash_key_64(keys[i]).max(1);
                let idx = self.ordered_idx(hash);
                touched |= 1u64 << idx;
                routes[i] = idx as u8;
                hashes[i] = hash;
            }
            return self.lookup_batch_locked(keys, &routes[..n], &hashes[..n], touched);
        }
        let mut touched = 0u64;
        let mut routes = Vec::with_capacity(n);
        let mut hashes = Vec::with_capacity(n);
        for &key in keys {
            let hash = hash_key_64(key).max(1);
            let idx = self.ordered_idx(hash);
            touched |= 1u64 << idx;
            routes.push(idx as u8);
            hashes.push(hash);
        }
        self.lookup_batch_locked(keys, &routes, &hashes, touched)
    }

    fn lookup_batch_locked(
        &self,
        keys: &[&[u8]],
        routes: &[u8],
        hashes: &[u64],
        mut touched: u64,
    ) -> Vec<Option<Vec<u8>>> {
        let mut guards: [Option<std::sync::RwLockReadGuard<'_, OrderedShard>>; 64] =
            [const { None }; 64];
        while touched != 0 {
            let idx = touched.trailing_zeros() as usize;
            guards[idx] = Some(self.ordered[idx].state.read().unwrap());
            touched &= touched - 1;
        }
        let n = keys.len();
        if n <= 64 {
            let mut out_refs: [Option<&[u8]>; 64] = [None; 64];
            Self::pipeline_lookup_refs(&guards, keys, routes, hashes, &mut out_refs[..n]);
            let mut out = Vec::with_capacity(n);
            for slot in &out_refs[..n] {
                out.push(slot.map(<[u8]>::to_vec));
            }
            out
        } else if n <= 256 {
            let mut out_refs: [Option<&[u8]>; 256] = [None; 256];
            Self::pipeline_lookup_refs(&guards, keys, routes, hashes, &mut out_refs[..n]);
            let mut out = Vec::with_capacity(n);
            for slot in &out_refs[..n] {
                out.push(slot.map(<[u8]>::to_vec));
            }
            out
        } else {
            let mut out_refs: Vec<Option<&[u8]>> = vec![None; n];
            Self::pipeline_lookup_refs(&guards, keys, routes, hashes, &mut out_refs);
            out_refs.into_iter().map(|s| s.map(<[u8]>::to_vec)).collect()
        }
    }

    #[inline]
    fn pipeline_lookup_refs<'a>(
        guards: &'a [Option<std::sync::RwLockReadGuard<'_, OrderedShard>>; 64],
        keys: &[&[u8]],
        routes: &[u8],
        hashes: &[u64],
        out_refs: &mut [Option<&'a [u8]>],
    ) {
        const WIDTH: usize = 16;
        let n = keys.len();
        let mut ring: [Option<(usize, u64, u8)>; WIDTH] = [None; WIDTH];

        let launch = |i: usize, out_refs: &mut [Option<&'a [u8]>]| -> Option<(usize, u64, u8)> {
            let shard = guards[routes[i] as usize].as_ref().unwrap();
            let key = keys[i];
            if shard.has_deltas()
                && let Some(v) = shard.get_delta_shared_hashed(key, hashes[i])
            {
                let bytes = v.as_ref();
                crate::simd::pocket::prefetch_read(bytes.as_ptr());
                out_refs[i] = Some(bytes);
                None
            } else {
                shard.base.transport.prefetch_key(key)
            }
        };

        let prime = n.min(WIDTH);
        for (i, slot) in ring.iter_mut().enumerate().take(prime) {
            *slot = launch(i, out_refs);
        }
        for i in 0..n {
            let slot = i & (WIDTH - 1);
            if let Some((pred, coord, fp)) = ring[slot] {
                let shard = guards[routes[i] as usize].as_ref().unwrap();
                let key = keys[i];
                if let Some(at) = shard.base.get_index_prefetched(key, pred, coord, fp) {
                    out_refs[i] = Some(shard.base.entries[at].1.as_ref());
                }
            }
            let next = i + WIDTH;
            if next < n {
                ring[slot] = launch(next, out_refs);
            }
        }
    }

    /// A3: Zero-allocation, lock-free `AtomicSeqlock` read of the top-10 decaying
    /// memories for `agent_id` directly into caller stack buffer `out` (`agent_id < 8192`).
    #[inline]
    pub fn top_important_into(&self, agent_id: u32, out: &mut [DecayTopKEntry; 10]) -> usize {
        if (agent_id as usize) < FAST_AGENT_SLOTS {
            let snap = self.decay_fast_slots[agent_id as usize].load();
            let n = (snap.len as usize).min(10);
            out[..n].copy_from_slice(&snap.entries[..n]);
            return n;
        }
        let shard = self.hot_shards[agent_id as usize % self.opts.num_lanes]
            .read()
            .unwrap();
        let Some(top) = shard.top_memories.get(&agent_id) else { return 0 };
        let snap = top.first_ten();
        let n = snap.len as usize;
        out[..n].copy_from_slice(&snap.entries[..n]);
        n
    }

    /// A3: Returns the top-`k` most important decaying memories for `agent_id` in `O(1)`.
    pub fn top_important(&self, agent_id: u32, k: usize) -> Vec<DecayTopKEntry> {
        let mut buf = [DecayTopKEntry::EMPTY; 10];
        let n = self.top_important_into(agent_id, &mut buf).min(k);
        buf[..n].to_vec()
    }

    /// A2: Zero-allocation stack-buffer read of the `<= 10` most recent memories for `agent_id`.
    #[inline]
    pub fn recent_for_agent_into(&self, agent_id: u32, out: &mut [TopKItem; 10]) -> usize {
        let prefix = format_agent_prefix(agent_id);
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        self.wal.with_shard(shard_idx, |st| {
            st.crystals
                .get(&prefix)
                .and_then(|c| c.top_recent.as_deref())
                .map_or(0, |tr| {
                    let top = tr.top_k();
                    let n = top.len().min(10);
                    out[..n].copy_from_slice(&top[..n]);
                    n
                })
        })
    }

    /// A2: Returns the `k` most recent memories for `agent_id` in `O(1)` from the
    /// shard-local `CrystalRegistry` under `RwLock::read` (zero cross-lane contention).
    pub fn recent_for_agent(&self, agent_id: u32, k: usize) -> Vec<TopKItem> {
        let prefix = format_agent_prefix(agent_id);
        let shard_idx = agent_id as usize % self.opts.num_lanes;
        self.wal.with_shard(shard_idx, |st| {
            st.crystals
                .get(&prefix)
                .and_then(|c| c.top_recent.as_deref())
                .map(|tr| tr.top_k().iter().take(k).copied().collect())
                .unwrap_or_default()
        })
    }

    /// A1 External-synchrony gate: blocks until all transitive causal writes in
    /// `causal` are durable on disk, then executes `emit_output()`.
    #[inline]
    pub fn output_gate<T, F: FnOnce() -> T>(
        &self,
        causal: &CausalTokenVec,
        emit_output: F,
    ) -> (T, GateWaitStats) {
        let stats = self.wait_durable_causal(causal);
        (emit_output(), stats)
    }

    /// Classic synchronous durability barrier across all WAL lanes and the pocket L0 tier.
    pub fn sync_all(&self) -> io::Result<DurableFrontier> {
        let frontier = self.wal.sync_all()?;
        self.sync_hot(frontier)
    }

    /// A7 idle / LLM-wait hint: warms predicted next reads via Markov model.
    pub fn on_llm_wait_hint(&self, agent_id: u32) -> Option<usize> {
        let aux = self.aux.lock().unwrap();
        self.ordered.iter().find_map(|shard| {
            let shard = shard.state.read().unwrap();
            aux.prefetcher
                .on_llm_wait_hint(agent_id, shard.base.transport.pockets())
        })
    }

    /// Captures a lightweight snapshot descriptor (`LtHash` + `GF(2^64)` syndrome sketch).
    /// With a pocket L0 tier this reads all of that tier, and is exact only while nobody
    /// writes to it.
    pub fn snapshot(&self) -> EngineSnapshot {
        let _still = self.hold_drains();
        let shards: Vec<_> = self.ordered.iter().map(|s| s.state.read().unwrap()).collect();
        let mut lt = LtHash::zero();
        let mut combined_syn = SyndromeSketch::new();
        for shard in &shards {
            lt.add_assign(&shard.live_ordered_lthash);
            combined_syn = combined_syn.diff_sketch(&shard.syndrome);
        }
        let mut total_seq = 0u64;
        for s in &self.hot_shards {
            let guard = s.read().unwrap();
            combined_syn = combined_syn.diff_sketch(&guard.syndrome);
            total_seq += guard.seq;
        }
        let live_keys = self.wal.total_live_count();
        drop(shards);
        let mut snap = EngineSnapshot {
            stamp: HlcStamp::new(total_seq, 0),
            lthash: lt,
            syndrome: combined_syn,
            live_keys,
        };
        self.overlay_hot(&mut snap);
        snap
    }

    /// `O(diff^2)` snapshot diffing via `GF(2^64)` power-sum syndromes.
    pub fn diff_snapshots(a: &EngineSnapshot, b: &EngineSnapshot) -> Option<Vec<u64>> {
        a.syndrome.decode_diff(&b.syndrome)
    }

    /// Compaction boundary:
    /// - Rebuilds 1D Optimal Transport index over sorted ordered keys.
    /// - Compacts & rebases A6 `DedupManifold` chains (`depth <= 2`).
    /// - Runs B11 `CRC32C-combine` + `LtHash` verification (`CompactionProof`).
    /// - Steps the Entropic Mirror-Descent RUM governor.
    ///
    /// Panics if cold-tier WAL compaction fails. Prefer [`Self::try_compact`] to handle
    /// storage I/O errors explicitly.
    pub fn compact(&self) -> CompactReport {
        self.try_compact().expect("KibanOmega::compact failed")
    }

    /// Returns the number of ordered shards in the engine.
    pub fn ordered_shard_count(&self) -> usize {
        self.ordered.len()
    }

    /// Recomputes `LtHash` over every live entry in ordered shard `shard_idx`
    /// (checking both `base` against `base_carried_lthash` and the resolved
    /// `active -> sealed -> base` view against `live_ordered_lthash`) and
    /// verifies `key_block_crcs` + strict key sort order.
    ///
    /// Runs hashing off-lock over an immutable point-in-time snapshot of the
    /// shard. Returns `(entries_checked, ok)`.
    pub fn verify_ordered_shard(&self, shard_idx: usize) -> (usize, bool) {
        use crate::integrity::crc32c_combine;
        let slot = &self.ordered[shard_idx];
        let (base_snap, sealed_snaps, active_snap, expected_base_lt, expected_live_lt) = {
            let shard = slot.state.read().unwrap();
            let active_snap = if shard.active.is_empty() {
                None
            } else {
                Some(shard.active.clone())
            };
            (
                Arc::clone(&shard.base),
                shard.sealed.iter().map(Arc::clone).collect::<Vec<_>>(),
                active_snap,
                shard.base_carried_lthash.clone(),
                shard.live_ordered_lthash.clone(),
            )
        };

        // 1. Recompute `LtHash`, `key_block_crcs` CRC32C-combine, and sort order over `base`.
        let mut actual_base_lt = LtHash::zero();
        let mut expected_crc = 0u32;
        let mut actual_crc = 0u32;
        let mut ok = true;
        let mut prev_key: Option<&[u8]> = None;
        let mut scratch = Vec::with_capacity(16 * 1024);
        for (blk_idx, blk) in base_snap.entries.chunks(VERIFY_BLOCK_ENTRIES).enumerate() {
            scratch.clear();
            for (k, v) in blk {
                if let Some(prev) = prev_key
                    && prev >= k.as_ref()
                {
                    ok = false;
                }
                prev_key = Some(k.as_ref());
                actual_base_lt.insert_kv(k, v);
                scratch.extend_from_slice(&(k.len() as u32).to_le_bytes());
                scratch.extend_from_slice(k);
            }
            actual_crc = crc32c_combine(actual_crc, fast_crc32(&scratch), scratch.len());
            if let Some(&(exp_crc, exp_len)) = base_snap.key_block_crcs.get(blk_idx) {
                expected_crc = crc32c_combine(expected_crc, exp_crc, exp_len);
            } else {
                ok = false;
            }
        }
        if actual_base_lt != expected_base_lt || actual_crc != expected_crc {
            ok = false;
        }

        // 2. Fold resolved deltas (oldest sealed -> newest sealed -> active) to verify `live_ordered_lthash`.
        let mut resolved: HashMap<&[u8], (&SharedBytes, &SharedBytes), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);
        for d in &sealed_snaps {
            for (k, v) in &d.entries {
                resolved.insert(k.as_ref(), (k, v));
            }
        }
        if let Some(ref active) = active_snap {
            for (k, v) in active {
                resolved.insert(k.as_ref(), (k, v));
            }
        }
        let mut actual_live_lt = actual_base_lt;
        let mut checked = base_snap.len();
        for (_, (k, v_new)) in resolved {
            actual_live_lt.insert_kv(k, v_new);
            if let Some(v_base) = base_snap.get_value(k) {
                actual_live_lt.remove_kv(k, v_base);
            } else {
                checked += 1;
            }
        }
        if actual_live_lt != expected_live_lt {
            ok = false;
        }
        (checked, ok)
    }

    /// Verifies every ordered shard in full via [`Self::verify_ordered_shard`].
    /// Returns `(total_entries_checked, all_ok)`.
    pub fn verify_all_ordered_shards(&self) -> (usize, bool) {
        let mut total = 0usize;
        let mut all_ok = true;
        for i in 0..self.ordered.len() {
            let (n, ok) = self.verify_ordered_shard(i);
            total += n;
            if !ok {
                all_ok = false;
            }
        }
        (total, all_ok)
    }

    /// Fallible variant of [`Self::compact`].
    ///
    /// Propagates any error from cold-tier WAL compaction (sync or atomic lane replacement)
    /// instead of swallowing it. Ordered shards compact proportionally to what changed:
    /// overwrite-only deltas fold into `base` in place in batches without rebuilding
    /// `TransportIndex`; small new-key deltas stay deferred below the cost-based merge
    /// threshold; carried `LtHash` proofs hash only changed entries; and a rotating
    /// incremental verifier re-checks unchanged `base` entries (both `LtHash` and
    /// `key_block_crcs` `crc32c_combine`) with a bounded budget per compaction.
    ///
    /// Also drains the pocket L0 tier if it is close to its budget.
    pub fn try_compact(&self) -> io::Result<CompactReport> {
        self.relieve_hot()?;
        let (report, _) = self.pk_sched.run_background_slice(|| -> io::Result<CompactReport> {
            let mut aux = self.aux.lock().unwrap();

            // 1. Compact each ordered shard independently without holding all shard locks
            //    or holding any shard lock across index construction / cold compaction.
            let total_keys: usize = self
                .ordered
                .iter()
                .map(|s| s.state.read().unwrap().live_count)
                .sum();
            let shard_results: Vec<ShardCompactStats> = if total_keys >= 8192 {
                let width = self.ordered.len().div_ceil(8);
                std::thread::scope(|scope| {
                    let workers: Vec<_> = self
                        .ordered
                        .chunks(width)
                        .map(|tile| {
                            scope.spawn(move || {
                                tile.iter()
                                    .map(compact_ordered_shard)
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    workers
                        .into_iter()
                        .flat_map(|w| w.join().unwrap())
                        .collect()
                })
            } else {
                self.ordered.iter().map(compact_ordered_shard).collect()
            };

            // 2. Run rotating incremental verification over unchanged `base` entries
            //    (bounded by `INCREMENTAL_VERIFY_BUDGET`, never pinning `base` across compactions).
            //    A merge that already finished the current shard's sweep moves the rotation on.
            if shard_results
                .get(aux.verify_cursor_shard)
                .is_some_and(|st| st.finished_sweep.is_some())
            {
                aux.verify_cursor_shard = (aux.verify_cursor_shard + 1) % self.ordered.len();
            }
            let mut verify_stats = incremental_verify_ordered_shards(
                &self.ordered,
                &mut aux.verify_cursor_shard,
            );

            // 3. Run verified cold-tier rANS compaction with ZERO ordered locks held.
            //    The returned `LtHash` delta covers every record modified in place from the exact
            //    same snapshot under the WAL compaction barrier, avoiding false positives under
            //    concurrent `put_key` / `put_new` writes.
            let compress = self.opts.compression_policy == CompressionPolicy::HotRawColdRans;
            //    Without a codec this still syncs all lanes.
            let cold_stats = if compress || self.wal.has_pending_erase() {
                let codec = self.opts.lang_codec.as_ref().filter(|_| compress);
                self.wal.compact_cold_records_verified(codec, None)?
            } else {
                ColdCompactStats::empty()
            };
            let rebased = aux.dedup.compact_and_rebase();

            // 4. Reduce carried-proof shard results in canonical shard order.
            let mut in_ordered_lt = LtHash::zero();
            let mut out_ordered_lt = LtHash::zero();
            let mut transport_keys_indexed = 0usize;
            let mut ordered_shards_rebuilt = 0usize;
            let mut ordered_keys_rebuilt = 0usize;
            let mut ordered_overwrites_absorbed = 0usize;
            let mut ordered_deltas_deferred = 0usize;
            for st in shard_results {
                in_ordered_lt.add_assign(&st.in_lt);
                out_ordered_lt.add_assign(&st.out_lt);
                transport_keys_indexed += st.base_len;
                if st.rebuilt {
                    ordered_shards_rebuilt += 1;
                    ordered_keys_rebuilt += st.keys_rebuilt;
                }
                ordered_overwrites_absorbed += st.overwrites_absorbed;
                if st.deferred {
                    ordered_deltas_deferred += 1;
                }
                if let Some(sweep) = st.finished_sweep {
                    verify_stats.entries_verified += sweep.entries;
                    verify_stats.crc_blocks_verified += sweep.crc_blocks;
                    verify_stats.shards_verified += 1;
                    verify_stats.lt_ok &= sweep.lt_ok;
                    verify_stats.crc_ok &= sweep.crc_ok;
                }
            }
            let total_out_lt = out_ordered_lt.add(&cold_stats.out_lthash);
            let zero = LtHash::zero();

            let proof_res = CompactionProof::verify(
                &in_ordered_lt,
                &cold_stats.in_lthash,
                &zero,
                &total_out_lt,
                &[],
                0,
            );
            let lthash_verified = proof_res.is_ok() && verify_stats.lt_ok;
            let crc_combine_verified = verify_stats.crc_ok;
            aux.last_verified_lthash = total_out_lt.clone();
            aux.governor.step([-0.2, -0.3, -0.5]);
            drop(aux);
            let n = self.compactions.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let every = u64::from(self.opts.checkpoint_every_compactions);
            if every > 0 && n.is_multiple_of(every) && !self.opts.low_memory {
                let _ = self.save_checkpoint_with_lthash(total_out_lt)?;
            }

            Ok(CompactReport {
                transport_keys_indexed,
                cold_compressed_records: cold_stats.compressed_records,
                dedup_rebased_records: rebased,
                lthash_verified,
                crc_combine_verified,
                lthash_entries_verified: verify_stats.entries_verified,
                lthash_shards_verified: verify_stats.shards_verified,
                lthash_shards_total: self.ordered.len(),
                crc_blocks_verified: verify_stats.crc_blocks_verified,
                ordered_shards_rebuilt,
                ordered_keys_rebuilt,
                ordered_overwrites_absorbed,
                ordered_deltas_deferred,
            })
        });
        report
    }

    /// Returns A6 `DedupManifold` statistics (measured WA, exact/near-dup hit rates).
    /// Logical write counters also include cognitive memory writes; device bytes and
    /// dedup hit counters stay zero unless [`KibanOmegaOptions::enable_dedup`] applies.
    pub fn dedup_stats(&self) -> crate::manifold::DedupStats {
        let mut stats = self.aux.lock().unwrap().dedup.stats();
        stats.logical_writes += self
            .cognitive_logical_writes
            .load(std::sync::atomic::Ordering::Relaxed);
        stats.logical_bytes_written += self
            .cognitive_logical_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        stats
    }

    /// Phase V3 — Stores a cognitive agent memory through the Light-Cone WAL + `GF(2^8)` parity
    /// and indexes it online across:
    /// - **V1 TurboQuant** (`2 b/dim` centered block-quantized vector search + `f16` exact rerank)
    /// - **V2.1 Seismic** (SIGIR '24 sparse BM25 over B5 Elias-Fano)
    /// - **V2.2 HippoRAG-2** (ICML '25 sparse Personalized PageRank entity graph)
    /// - **Tropical Multi-`λ` Decay** + **`fact_key` Knowledge-Update Superseding**
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_memory_bitemporal(
            agent_id, text, embedding, entities, lambda, s0, t0, fact_key, Bitemporal::point(t0),
        )
    }

    /// Bitemporal cognitive write: `bt.valid_from..bt.valid_to` is when the fact holds in the
    /// world, `bt.tx_time` is when it was learned. Versions sharing a `fact_key` form a chain that
    /// [`Self::search_cognitive_time_travel`] can query at any (valid time, transaction time).
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_bitemporal(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_memory_scoped(agent_id, "", text, embedding, entities, lambda, s0, t0, fact_key, bt)
    }

    /// [`Self::put_memory_bitemporal`] for an agent that works on several projects: `scope` names
    /// the one this memory belongs to, or is empty. Case and outer spaces do not matter.
    ///
    /// Searches still cover everything. Once an agent has scopes, they rank near copies of other
    /// memories lower, and prefer the projects that the question names something of or whose words
    /// it matches best. Searches of the past, or without an embedding, do neither.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_scoped(
        &self,
        agent_id: u32,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let scope_cow = self.guard_opt_str(scope.trim())?;
        let scope = scope_cow.as_ref();
        let fk_cow = match fact_key {
            Some(fk) => Some(self.guard_opt_str(fk)?),
            None => None,
        };
        let fact_key = fk_cow.as_deref();
        let ent_owned = self.guard_entities(entities)?;
        let ent_refs: Vec<&str> = match &ent_owned {
            Some(v) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        let entities = if ent_owned.is_some() {
            ent_refs.as_slice()
        } else {
            entities
        };
        let extras = Extras { scope: scope.to_string(), ..Default::default() };
        let (id, tok, _) = self.put_memory_indexed(
            agent_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            extras,
            None,
            |idx, id, scrubbed, _| {
                idx.insert_bitemporal_scoped(
                    id, scope, scrubbed, embedding, entities, lambda, s0, t0, fact_key, bt,
                    TrustTier::VerifiedAgent,
                );
            },
            Some(&|id, scrubbed, _| {
                let embedding = embedding.to_vec();
                let entities: Vec<String> = entities.iter().map(|&e| e.to_owned()).collect();
                let (fact_key, scope) = (fact_key.map(str::to_owned), scope.to_owned());
                Box::new(move |idx| {
                    let entities: Vec<&str> = entities.iter().map(String::as_str).collect();
                    idx.insert_bitemporal_scoped(
                        id,
                        &scope,
                        &scrubbed,
                        &embedding,
                        &entities,
                        lambda,
                        s0,
                        t0,
                        fact_key.as_deref(),
                        bt,
                        TrustTier::VerifiedAgent,
                    );
                })
            }),
        )?;
        Ok((id, tok))
    }

    /// Stores a scoped, bitemporal cognitive memory with tamper-evident `KPR1` cryptographic
    /// provenance sealed over the exact persisted (post-secret-guard) bytes.
    ///
    /// If `provenance.parent_hash` is all zeros, it automatically chains from the previous
    /// provenance commitment on `(agent_id, provenance.branch_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_with_provenance(
        &self,
        agent_id: u32,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        mut provenance: ProvenanceDraft,
    ) -> io::Result<(MemoryId, DurabilityToken, Provenance)> {
        let scope_cow = self.guard_opt_str(scope.trim())?;
        let scope = scope_cow.as_ref();
        let fk_cow = match fact_key {
            Some(fk) => Some(self.guard_opt_str(fk)?),
            None => None,
        };
        let fact_key = fk_cow.as_deref();
        let ent_owned = self.guard_entities(entities)?;
        let ent_refs: Vec<&str> = match &ent_owned {
            Some(v) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        let entities = if ent_owned.is_some() {
            ent_refs.as_slice()
        } else {
            entities
        };
        if let std::borrow::Cow::Owned(clean_src) = self.guard_opt_str(&provenance.source)? {
            provenance.source = clean_src;
        }
        let extras = Extras { scope: scope.to_string(), ..Default::default() };
        let (id, tok, sealed) = self.put_memory_indexed(
            agent_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            extras,
            Some(provenance),
            |idx, id, scrubbed, prov| {
                let trust = prov.as_ref().map_or(TrustTier::VerifiedAgent, |p| p.trust);
                idx.insert_bitemporal_scoped(
                    id, scope, scrubbed, embedding, entities, lambda, s0, t0, fact_key, bt, trust,
                );
                if let Some(p) = prov {
                    idx.set_provenance(id, p);
                }
            },
            Some(&|id, scrubbed, prov| {
                let embedding = embedding.to_vec();
                let entities: Vec<String> = entities.iter().map(|&e| e.to_owned()).collect();
                let (fact_key, scope) = (fact_key.map(str::to_owned), scope.to_owned());
                Box::new(move |idx| {
                    let entities: Vec<&str> = entities.iter().map(String::as_str).collect();
                    let trust = prov.as_ref().map_or(TrustTier::VerifiedAgent, |p| p.trust);
                    idx.insert_bitemporal_scoped(
                        id,
                        &scope,
                        &scrubbed,
                        &embedding,
                        &entities,
                        lambda,
                        s0,
                        t0,
                        fact_key.as_deref(),
                        bt,
                        trust,
                    );
                    if let Some(p) = prov {
                        idx.set_provenance(id, p);
                    }
                })
            }),
        )?;
        Ok((id, tok, sealed.expect("provenance draft always produces sealed provenance")))
    }

    /// `kiban why`: inspects a memory's full provenance chain, trust tier, terminal-sanitized
    /// text and entities, and checks its `KPR1` commitment against the persisted bytes in the store
    /// using `self.opts.signing_key`. What that proves is in [`BlameReport::verification`].
    pub fn blame_memory(&self, agent_id: u32, id: MemoryId) -> Option<BlameReport> {
        self.blame_memory_with_key(agent_id, id, self.opts.signing_key.as_ref())
    }

    /// Same as [`Self::blame_memory`], verifying signed `KPR1` commitments against an explicit
    /// caller-provided [`SigningKey`].
    pub fn blame_memory_with_key(
        &self,
        agent_id: u32,
        id: MemoryId,
        key: Option<&SigningKey>,
    ) -> Option<BlameReport> {
        let (indexed_text, scope, fact_key, bitemporal, superseded, provenance) = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)?.inspect_for_blame(id, unix_now())?
        };
        let persisted_bytes = self
            .get_id(id)
            .ok()
            .flatten()
            .unwrap_or_else(|| indexed_text.as_bytes().to_vec());
        let verification = Verification::of(provenance.as_ref(), agent_id, id, &persisted_bytes, key);
        let signature_valid = verification.is_verified();
        let trusted = provenance.as_ref().is_none_or(|p| !p.trust.is_tainted());
        let display_source = String::from_utf8_lossy(&persisted_bytes);
        let safe_text = strip_terminal_escapes(&display_source);
        Some(BlameReport {
            agent_id,
            memory_id: id,
            safe_text,
            scope,
            fact_key,
            bitemporal,
            superseded,
            entities: self.entities_of(agent_id, id),
            provenance,
            commitment_valid: verification.commitment_valid(),
            verification,
            signature_valid,
            trusted,
            verified: signature_valid,
        })
    }

    /// The entities a memory was stored with, from its search record. The index in memory only has
    /// them as graph nodes, so this reads and decodes the record. Empty if there is none any more.
    fn entities_of(&self, agent_id: u32, id: MemoryId) -> Vec<String> {
        // `set_embeddings` may replace the record between the two reads.
        for _ in 0..4 {
            let revision = self.cognitive.read().get(&agent_id).and_then(|idx| idx.revision(id));
            let Some(revision) = revision else { break };
            let key = CognitiveRecord::wal_key_of(agent_id, id, revision);
            if let Ok(Some(raw)) = self.sidecar(agent_id as usize % self.opts.num_lanes, &key) {
                return CognitiveRecord::decode_with(&raw).map_or_else(Vec::new, |(rec, _)| {
                    rec.entities.iter().map(|entity| strip_terminal_escapes(entity)).collect()
                });
            }
        }
        Vec::new()
    }

    /// What the secret guard of this store makes of `text`, without storing anything. For callers
    /// that send a text elsewhere before they store it, such as to an embedding model. Writes go
    /// through the guard anyway.
    pub fn scrub_text(&self, text: &str) -> GuardedText {
        let mode = self.opts.secret_guard;
        let scrubbed = match mode {
            SecretGuardMode::Off => None,
            _ => Some(self.redact(text)).filter(|s| s.had_secrets()),
        };
        let Some(scrubbed) = scrubbed else {
            return GuardedText { action: GuardAction::Pass, text: text.to_owned(), rules: Vec::new() };
        };
        let mut rules = Vec::new();
        for finding in &scrubbed.findings {
            if !rules.contains(&finding.signal) {
                rules.push(finding.signal);
            }
        }
        if mode == SecretGuardMode::Reject {
            return GuardedText { action: GuardAction::Reject, text: String::new(), rules };
        }
        GuardedText { action: GuardAction::Redact, text: scrubbed.text, rules }
    }

    /// Scrubs `text` with the markers of this store. Without a guard it knows no registered secrets.
    pub(crate) fn redact(&self, text: &str) -> ScrubOutcome {
        self.secrets.scrub_text_with_key(text, &self.marker_key)
    }

    fn guard_memory_text<'a>(&self, text: &'a str) -> io::Result<std::borrow::Cow<'a, str>> {
        match self.opts.secret_guard {
            SecretGuardMode::Off => Ok(std::borrow::Cow::Borrowed(text)),
            SecretGuardMode::Redact => Ok(self.secrets.scrub(text, &self.marker_key).0),
            SecretGuardMode::Reject => {
                if self.secrets.refuses(text) {
                    Err(io::Error::from(io::ErrorKind::PermissionDenied))
                } else {
                    Ok(std::borrow::Cow::Borrowed(text))
                }
            }
        }
    }

    #[inline]
    fn guard_opt_str<'a>(&self, s: &'a str) -> io::Result<std::borrow::Cow<'a, str>> {
        if s.is_empty() || self.opts.secret_guard == SecretGuardMode::Off {
            return Ok(std::borrow::Cow::Borrowed(s));
        }
        self.guard_memory_text(s)
    }

    fn guard_entities(&self, entities: &[&str]) -> io::Result<Option<Vec<String>>> {
        if entities.is_empty() || self.opts.secret_guard == SecretGuardMode::Off {
            return Ok(None);
        }
        let mut owned: Option<Vec<String>> = None;
        for (i, &ent) in entities.iter().enumerate() {
            match self.guard_opt_str(ent)? {
                std::borrow::Cow::Borrowed(_) => {
                    if let Some(v) = &mut owned {
                        v.push(ent.to_owned());
                    }
                }
                std::borrow::Cow::Owned(redacted) => {
                    let v = owned.get_or_insert_with(|| {
                        entities[..i].iter().map(|&s| s.to_owned()).collect()
                    });
                    v.push(redacted);
                }
            }
        }
        Ok(owned)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_cognitive(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        extras: &Extras,
        provenance_draft: Option<&ProvenanceDraft>,
    ) -> io::Result<()> {
        if bt.valid_from.is_nan()
            || bt.valid_to.is_nan()
            || bt.tx_time.is_nan()
            || bt.valid_from > bt.valid_to
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid bitemporal interval",
            ));
        }
        let signer_id_len = self.opts.signing_key.as_ref().map_or(0, |k| k.id().len());
        let prov_wire_len = if let Some(draft) = provenance_draft {
            if draft.source.len() > u16::MAX as usize || signer_id_len > u16::MAX as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "provenance source or signer id exceeds u16 wire limit",
                ));
            }
            // KPR1(4) + ver(1) + trust(1) + branch(8) + src_len(2) + src + src_hash(32)
            // + parent_hash(32) + signer_len(2) + signer + commitment(32)
            4 + 1 + 1 + 8 + 2 + draft.source.len() + 32 + 32 + 2 + signer_id_len + 32
        } else {
            0
        };

        // Validate BOTH the text record and the cognitive sidecar record BEFORE mutating state.
        let prefix = format_agent_prefix(agent_id);
        WalRecord::validate_slices(
            Some((s0.to_bits(), t0.to_bits())),
            &prefix,
            &[0u8; 21],
            Some(b"mem"),
            text.as_bytes(),
        )?;
        let cog_encoded_len = 4usize
            .saturating_add(4)
            .saturating_add(16)
            .saturating_add(24)
            .saturating_add(1)
            .saturating_add(2)
            .saturating_add(fact_key.map_or(0, str::len))
            .saturating_add(2)
            .saturating_add(
                entities
                    .iter()
                    .fold(0usize, |acc, e| acc.saturating_add(2).saturating_add(e.len())),
            )
            .saturating_add(2)
            .saturating_add(embedding.len().saturating_mul(4))
            .saturating_add(24)
            .saturating_add(extras.len())
            .saturating_add(prov_wire_len);
        let dummy_wal_key = CognitiveRecord::wal_key(agent_id, MemoryId::from_le_bytes([0u8; 16]));
        let cog_wal_len = 44usize
            .saturating_add(b"kv:".len())
            .saturating_add(dummy_wal_key.len())
            .saturating_add(cog_encoded_len);
        if cog_wal_len > MAX_RECORD_BYTES
            || fact_key.is_some_and(|s| s.len() > u16::MAX as usize)
            || entities.len() > u16::MAX as usize
            || entities.iter().any(|s| s.len() > u16::MAX as usize)
            || embedding.len() > u16::MAX as usize
            || extras.scope.len() > u16::MAX as usize
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cognitive record ({cog_wal_len} bytes, {} dims) exceeds WAL/wire limits",
                    embedding.len()
                ),
            ));
        }

        Ok(())
    }

    /// Writes a memory and its search record, then has `index` add it to the agent's index.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn put_memory_indexed(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        extras: Extras,
        provenance_draft: Option<ProvenanceDraft>,
        index: impl FnOnce(&mut AgentCognitiveIndex, MemoryId, &str, Option<Provenance>),
        later: Option<&dyn Fn(MemoryId, String, Option<Provenance>) -> LateInsert>,
    ) -> io::Result<(MemoryId, DurabilityToken, Option<Provenance>)> {
        // Pre-WAL secret guard: scrub or fail closed BEFORE any WAL, manifold, or index mutation.
        let scrubbed = self.guard_memory_text(text)?;
        let text = scrubbed.as_ref();

        self.validate_cognitive(
            agent_id, text, embedding, entities, s0, t0, fact_key, bt, &extras, provenance_draft.as_ref(),
        )?;
        let state = self.branches.agent(agent_id);
        let mut branches = state.write().unwrap();
        let provenance_draft = provenance_draft.map(|mut draft| {
            if draft.parent_hash == [0u8; 32] {
                let parent = self
                    .cognitive
                    .read()
                    .get(&agent_id)
                    .map_or([0u8; 32], |idx| idx.last_provenance_commitment(draft.branch_id));
                draft.parent_hash = parent;
            }
            draft
        });

        self.persist_indexed(
            Some(&mut branches), None, agent_id, text, embedding, entities, lambda, s0, t0, fact_key,
            bt, extras, provenance_draft, index, later,
        )
    }

    // The caller has already guarded and validated the exact bytes to persist.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn persist_indexed(
        &self,
        mirror: Option<&mut AgentBranches>,
        merge: Option<&MergeLog>,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        mut extras: Extras,
        mut provenance_draft: Option<ProvenanceDraft>,
        index: impl FnOnce(&mut AgentCognitiveIndex, MemoryId, &str, Option<Provenance>),
        later: Option<&dyn Fn(MemoryId, String, Option<Provenance>) -> LateInsert>,
    ) -> io::Result<(MemoryId, DurabilityToken, Option<Provenance>)> {
        let mut made = None;
        // Makes the search record, once the id is known.
        let mut make = |mem_id, write: &mut dyn FnMut(&[u8], &[u8])| {
            let sealed = provenance_draft
                .take()
                .map(|draft| Provenance::seal(draft, agent_id, mem_id, text.as_bytes(), self.opts.signing_key.as_ref()));
            if let Some(prov) = &sealed {
                extras.provenance = Some(prov.clone());
            }
            let rec = CognitiveRecord {
                agent_id,
                memory_id: mem_id,
                lambda,
                s0,
                t0,
                fact_key: fact_key.map(|s| s.to_string()),
                entities: entities.iter().map(|s| s.to_string()).collect(),
                embedding: embedding.to_vec(),
                bitemporal: bt,
            };
            let payload = rec.encode_with(&extras);
            write(&CognitiveRecord::wal_key(agent_id, mem_id), &payload);
            made = Some((rec, sealed, payload));
        };
        let (mem_id, tok2) = match merge {
            None => self.put_new_after(agent_id, s0, t0, text.as_bytes(), |_| Ok(()), Some(&mut make))?,
            // A crash in here is undone by the merge's markers.
            Some(merge) => {
                let mark = |seq| {
                    self.mark(merge, &btx_item_key(merge.tx_id, agent_id, seq))?;
                    self.fail_point("memory")
                };
                let (id, _) = self.put_new_after(agent_id, s0, t0, text.as_bytes(), mark, None)?;
                merge.new_ids.borrow_mut().push(id);
                self.crash_point();
                self.fail_point("search record")?;
                let mut token = None;
                make(id, &mut |key, value| {
                    token = Some(self.put_sidecar((agent_id as usize % self.opts.num_lanes) as u16, key, value));
                });
                (id, token.expect("a search record was made")?)
            }
        };
        let (rec, sealed_prov, payload) = made.expect("the search record was just written");
        let wal_key = CognitiveRecord::wal_key(agent_id, mem_id);
        let logical_bytes = text.len() + payload.len();
        self.cognitive_logical_writes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cognitive_logical_bytes.fetch_add(
            logical_bytes as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if merge.is_some() {
            self.crash_point();
        }

        // Somebody may have found it in the recent list and have deleted it already.
        let is_there =
            || self.wal.with_id_shard(mem_id, |st| matches!(st.manifold.get_with_flags(mem_id), Ok(Some(_))));
        let prov_for_index = sealed_prov.clone();
        let later_adapter = later.map(|f| {
            let owned_text = text.to_owned();
            let owned_prov = sealed_prov.clone();
            move |id: MemoryId| f(id, owned_text.clone(), owned_prov.clone())
        });
        let indexed = self.cognitive.insert(
            agent_id,
            mem_id,
            is_there,
            |idx, id| index(idx, id, text, prov_for_index),
            later_adapter.as_ref().map(|f| f as &dyn Fn(MemoryId) -> LateInsert),
        );
        if !indexed {
            self.erase_sidecar(&self.aux.lock().unwrap(), &wal_key)?;
        } else {
            if let Some(branches) = mirror {
                branches.mirror(&rec, text, &payload);
            }
            if self.sync_indexes.read().unwrap().contains_key(&agent_id) {
                let mut rec_for_sync = BranchRecord {
                    agent_id,
                    memory_id: mem_id,
                    text: text.to_owned(),
                    scope: extras.scope.clone(),
                    fact_key: rec.fact_key.clone(),
                    embedding: rec.embedding.clone(),
                    entities: rec.entities.clone(),
                    lambda,
                    s0,
                    t0,
                    bitemporal: bt,
                    provenance: sealed_prov.clone(),
                };
                if crate::sync::guard_record(self, &mut rec_for_sync).is_ok() {
                    if let Some(sync_idx) = self.sync_indexes.write().unwrap().get_mut(&agent_id) {
                        sync_idx.record_insert(&rec_for_sync);
                    }
                } else {
                    self.sync_indexes.write().unwrap().remove(&agent_id);
                }
            }
        }
        Ok((mem_id, tok2, sealed_prov))
    }

    /// Phase V3 — Hybrid cognitive search fusing 2-bit TurboQuant + `f16` rerank (semantic) + Seismic (lexical)
    /// + HippoRAG-2 PPR (multi-hop) + heterogeneous exponential decay + `fact_key` superseding
    /// + calibrated score-floor abstention.
    pub fn search_cognitive(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search(query_text, query_embedding, now_t, k, weights),
            None => Vec::new(),
        }
    }

    /// Cognitive search seen through a bitemporal lens: only memories valid at `tt.as_of_valid`
    /// (or overlapping `tt.valid_between`) and recorded by `tt.as_of_tx` participate, and fact
    /// versions are resolved as they stood at that point.
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_time_travel(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        tt: TimeTravel,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_time_travel(query_text, query_embedding, now_t, k, weights, tt),
            None => Vec::new(),
        }
    }

    /// What changed about the things the query is about, optionally only `between` two times: pairs
    /// of versions of a fact, before and after. See [`AgentCognitiveIndex::search_changes`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_changes(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        between: Option<(f64, f64)>,
    ) -> Vec<CognitiveChange> {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_changes(query_text, query_embedding, now_t, k, weights, between),
            None => Vec::new(),
        }
    }

    /// Records a gated kernel online feedback receipt for `agent_id` from cited vs. ignored
    /// memory IDs, adapting subsequent semantic queries with zero index rebuilds.
    pub fn record_cognitive_feedback(
        &self,
        agent_id: u32,
        receipt_id: u64,
        query_embedding: &[f32],
        cited_ids: &[MemoryId],
        ignored_ids: &[MemoryId],
    ) -> bool {
        let mut cog = self.cognitive.write();
        self.cognitive
            .index_of(&mut cog, agent_id)
            .record_feedback(receipt_id, query_embedding, cited_ids, ignored_ids)
    }

    /// Sets (or clears when empty) the static model-keyed query offset `b_0` for `agent_id`.
    pub fn set_cognitive_static_offset(&self, agent_id: u32, offset: Vec<f32>) {
        let mut cog = self.cognitive.write();
        self.cognitive
            .index_of(&mut cog, agent_id)
            .set_static_query_offset(offset);
    }

    /// Stores a cognitive memory through the Light-Cone WAL and attaches session-burst,
    /// external-boundary, typed-entity, and speaker context metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive_with_context(
        &self,
        agent_id: u32,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        channel: &str,
        kind: &str,
        is_external: bool,
        typed_entities: HashMap<String, Vec<String>>,
        speakers: Vec<String>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        // In one step: context attached later throws away the caches that searches rely on.
        let fk_cow = match fact_key {
            Some(fk) => Some(self.guard_opt_str(fk)?),
            None => None,
        };
        let fact_key = fk_cow.as_deref();
        let ent_owned = self.guard_entities(entities)?;
        let ent_refs: Vec<&str> = match &ent_owned {
            Some(v) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        let entities = if ent_owned.is_some() {
            ent_refs.as_slice()
        } else {
            entities
        };
        let (id, tok, _) = self.put_memory_indexed(
            agent_id,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            Bitemporal::point(t0),
            Extras::default(),
            None,
            |idx, id, scrubbed, _| {
                idx.insert_with_context(
                    id,
                    scrubbed,
                    embedding,
                    entities,
                    lambda,
                    s0,
                    t0,
                    fact_key,
                    channel,
                    kind,
                    is_external,
                    typed_entities,
                    speakers,
                );
            },
            None,
        )?;
        Ok((id, tok))
    }

    /// Session-aware hybrid cognitive search combining chunk-level hybrid retrieval,
    /// timestamp-gap session bursts, external-boundary partitioning, and typed budgeted max-coverage.
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_sessions(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        coverage_cfg: &TypedCoverageConfig,
        allow_external: bool,
        gap_secs: f64,
    ) -> Vec<CognitiveHit> {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_session_hybrid(
                query_text,
                query_embedding,
                now_t,
                k,
                weights,
                coverage_cfg,
                allow_external,
                gap_secs,
            ),
            None => Vec::new(),
        }
    }

    /// Configures the workspace [`ConstraintSchema`] for Stage-2 (`OOD-B`) anchor-then-verify
    /// abstention on `agent_id`.
    pub fn set_cognitive_constraint_schema(&self, agent_id: u32, schema: ConstraintSchema) {
        let mut cog = self.cognitive.write();
        self.cognitive
            .index_of(&mut cog, agent_id)
            .set_constraint_schema(schema);
    }

    /// Two-stage calibrated abstention cognitive search (`OOD-A` cosine threshold +
    /// `OOD-B` typed anchor-then-verify constraint verification).
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_with_abstention(
        &self,
        agent_id: u32,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
        cosine_threshold: f32,
    ) -> CognitiveSearchOutcome {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_with_abstention(
                query_text,
                query_embedding,
                now_t,
                k,
                weights,
                cosine_threshold,
            ),
            None => {
                let decision = if 0.0 < cosine_threshold {
                    AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
                } else {
                    AbstentionDecision::Answer
                };
                CognitiveSearchOutcome {
                    hits: Vec::new(),
                    max_cosine: 0.0,
                    decision,
                    verification: None,
                }
            }
        }
    }

    /// Stores a cognitive memory through the Light-Cone WAL (`put_memory_bitemporal`) and
    /// additionally indexes it in the agent's opt-in Lorentz-Hyperbolic hierarchy index, at the
    /// abstraction radius (up to 16) or else that of the vector's own length. Both survive a reopen.
    ///
    /// Each time an agent's index has doubled, the write that did it sorts all of it anew before it
    /// returns. Searches and other writes do not wait for that.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_cognitive_hyperbolic(
        &self,
        agent_id: u32,
        text: &str,
        tangent_embedding: &[f32],
        abstraction_radius: Option<f32>,
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let radius = abstraction_radius.map(|r| r.max(0.0));
        let fk_cow = match fact_key {
            Some(fk) => Some(self.guard_opt_str(fk)?),
            None => None,
        };
        let fact_key = fk_cow.as_deref();
        let ent_owned = self.guard_entities(entities)?;
        let ent_refs: Vec<&str> = match &ent_owned {
            Some(v) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        let entities = if ent_owned.is_some() {
            ent_refs.as_slice()
        } else {
            entities
        };
        let extras = Extras { hyperbolic: Some(radius), ..Default::default() };
        let (id, tok, _) = self.put_memory_indexed(
            agent_id,
            text,
            tangent_embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            extras,
            None,
            |idx, id, scrubbed, _| {
                idx.insert_bitemporal(
                    id, scrubbed, tangent_embedding, entities, lambda, s0, t0, fact_key, bt,
                );
                idx.place_hyperbolic(id, tangent_embedding, radius);
            },
            None,
        )?;
        self.sort_in_hyperbolic(agent_id);
        Ok((id, tok))
    }

    /// Does the upkeep of the agent's hyperbolic index that is due after a write to it.
    fn sort_in_hyperbolic(&self, agent_id: u32) {
        let due = self.cognitive.write().get_mut(&agent_id).and_then(|i| i.sort_in_hyperbolic());
        if let Some(mut made) = due {
            made.build();
            if let Some(idx) = self.cognitive.write().get_mut(&agent_id) {
                idx.adopt_hyperbolic(made);
            }
        }
    }

    /// Searches the agent's opt-in Lorentz-Hyperbolic hierarchy index, supporting both full
    /// geodesic nearest-neighbor recall and abstraction-band radius zooming (`min_radius..max_radius`).
    #[allow(clippy::too_many_arguments)]
    pub fn search_cognitive_hyperbolic(
        &self,
        agent_id: u32,
        query_tangent: &[f32],
        query_radius: Option<f32>,
        min_radius: Option<f32>,
        max_radius: Option<f32>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<CognitiveHyperbolicHit> {
        let cog = self.cognitive.read();
        match cog.get(&agent_id) {
            Some(idx) => idx.search_hyperbolic(
                query_tangent,
                query_radius,
                min_radius,
                max_radius,
                k,
                rerank_candidates,
            ),
            None => Vec::new(),
        }
    }
}

impl<B: StorageBackend> KibanOmega<B> {
    /// Fork an empty speculative overlay in O(1) without copying the search
    /// index or writing to the WAL. Unmerged branches end when this handle closes.
    pub fn fork_memory_branch(&self, agent_id: u32, name: &str) -> BranchId {
        // Not under the agent's lock, which a panic would poison.
        self.branches.fork(agent_id, name, None).expect("branch IDs exhausted")
    }

    /// Forks `count` branches off the same state of main under one lock, for a few nanoseconds
    /// each. They are called `name` and their place in the batch, from 0, and their IDs ascend.
    ///
    /// Fails without forking any if the agent has not enough branch IDs left. It gets 2³² - 1 of
    /// them each time the store is opened.
    pub fn fork_memory_branches(
        &self,
        agent_id: u32,
        name: &str,
        count: usize,
    ) -> io::Result<Vec<BranchId>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let n = u32::try_from(count).map_err(|_| no_ids_left())?;
        let name = name.into();
        let first = self.branches.agent(agent_id).write().unwrap().fork_many(agent_id, name, n);
        let first = first.ok_or_else(no_ids_left)?;
        Ok((0..n).map(|i| first + u64::from(i)).collect())
    }

    /// Fork a quarantine which can only be published by explicit promotion.
    pub fn fork_tainted_branch(
        &self,
        agent_id: u32,
        name: &str,
        trust: TrustTier,
        source: &str,
    ) -> io::Result<BranchId> {
        if !trust.is_tainted() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a tainted trust tier",
            ));
        }
        self.branches.fork(agent_id, name, Some((source.to_owned(), trust))).ok_or_else(no_ids_left)
    }

    /// Guard, seal and index a private memory. The returned ID is local to the
    /// overlay. Use the merge outcome for the corresponding durable IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_on_branch(
        &self,
        branch_id: BranchId,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        mut provenance: ProvenanceDraft,
    ) -> io::Result<(MemoryId, Provenance)> {
        let agent = agent_of(branch_id);
        let state = self.branches.locate(branch_id)?;
        let record = self.prepare_branch_record(
            agent,
            scope,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            &mut provenance,
        )?;
        state
            .write()
            .unwrap()
            .put(branch_id, record, provenance, self.opts.signing_key.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_branch_record(
        &self,
        agent_id: u32,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        draft: &mut ProvenanceDraft,
    ) -> io::Result<BranchRecord> {
        let text = self.guard_memory_text(text)?;
        let scope_cow = self.guard_opt_str(scope.trim())?;
        let fk_cow = match fact_key {
            Some(fk) => Some(self.guard_opt_str(fk)?),
            None => None,
        };
        let fact_key = fk_cow.as_deref();
        let ent_owned = self.guard_entities(entities)?;
        let ent_refs: Vec<&str> = match &ent_owned {
            Some(v) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        let entities = if ent_owned.is_some() {
            ent_refs.as_slice()
        } else {
            entities
        };
        if let std::borrow::Cow::Owned(clean_src) = self.guard_opt_str(&draft.source)? {
            draft.source = clean_src;
        }
        let extras = Extras {
            scope: scope_cow.into_owned(),
            ..Default::default()
        };
        self.validate_cognitive(
            agent_id,
            &text,
            embedding,
            entities,
            s0,
            t0,
            fact_key,
            bt,
            &extras,
            Some(draft),
        )?;
        Ok(BranchRecord {
            agent_id,
            memory_id: MemoryId::default(),
            scope: extras.scope,
            text: text.into_owned(),
            embedding: embedding.to_vec(),
            entities: entities.iter().map(|s| s.to_string()).collect(),
            lambda,
            s0,
            t0,
            fact_key: fact_key.map(str::to_owned),
            bitemporal: bt,
            provenance: None,
        })
    }

    /// Route trusted input to main. Tainted input uses the draft's explicit
    /// quarantine, or a session shared by this agent, source and trust tier.
    #[allow(clippy::too_many_arguments)]
    pub fn put_memory_quarantined(
        &self,
        agent_id: u32,
        scope: &str,
        text: &str,
        embedding: &[f32],
        entities: &[&str],
        lambda: f64,
        s0: f64,
        t0: f64,
        fact_key: Option<&str>,
        bt: Bitemporal,
        mut provenance: ProvenanceDraft,
    ) -> io::Result<QuarantinedWrite> {
        if !provenance.trust.is_tainted() {
            let (memory_id, token, provenance) = self.put_memory_with_provenance(
                agent_id,
                scope,
                text,
                embedding,
                entities,
                lambda,
                s0,
                t0,
                fact_key,
                bt,
                provenance.with_branch(MAIN_BRANCH_ID),
            )?;
            return Ok(QuarantinedWrite::Committed {
                memory_id,
                token,
                provenance,
            });
        }
        let record = self.prepare_branch_record(
            agent_id,
            scope,
            text,
            embedding,
            entities,
            lambda,
            s0,
            t0,
            fact_key,
            bt,
            &mut provenance,
        )?;
        let state = self.branches.agent(agent_id);
        let mut branches = state.write().unwrap();
        let branch_id = branches.quarantine(agent_id, &provenance)?;
        let (memory_id, provenance) =
            branches.put(branch_id, record, provenance, self.opts.signing_key.as_ref())?;
        Ok(QuarantinedWrite::Quarantined {
            branch_id,
            memory_id,
            provenance,
        })
    }

    /// Mask a visible memory until discard or publication of the tombstone.
    pub fn delete_memory_on_branch(&self, branch_id: BranchId, memory_id: MemoryId) -> io::Result<()> {
        self.branches
            .locate(branch_id)?
            .write()
            .unwrap()
            .delete(branch_id, memory_id)
    }

    /// Rank the live main view and this branch's private memories together.
    pub fn search_memory_branch(
        &self,
        branch_id: BranchId,
        query_text: &str,
        query_embedding: &[f32],
        now_t: f64,
        k: usize,
        weights: HybridWeights,
    ) -> io::Result<Vec<CognitiveHit>> {
        let state = self.branches.locate(branch_id)?;
        let branches = state.read().unwrap();
        let main = self.cognitive.read();
        branches.search(
            branch_id,
            main.get(&agent_of(branch_id)),
            query_text,
            query_embedding,
            now_t,
            k,
            weights,
        )
    }

    /// Changes the branch proposes against current main, sorted by key.
    pub fn diff_memory_branch(&self, branch_id: BranchId) -> io::Result<BranchDiff> {
        self.diff_two_memory_branches(branch_id, MAIN_BRANCH_ID)
    }

    /// Compare two overlays of the same agent using rateless IBLT reconciliation.
    /// Added entries belong to the left side. The right side may be main.
    pub fn diff_two_memory_branches(&self, left: BranchId, right: BranchId) -> io::Result<BranchDiff> {
        let state = self.branches.locate(left)?;
        if right != MAIN_BRANCH_ID && agent_of(left) != agent_of(right) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "branches belong to different agents",
            ));
        }
        state.read().unwrap().diff(left, right)
    }

    /// [`Self::diff_memory_branch`] with both sides of every entry: what is on main now and what
    /// the branch would put there. For looking at a branch. The digest is the same.
    pub fn diff_memory_branch_detailed(&self, branch_id: BranchId) -> io::Result<DetailedBranchDiff> {
        self.branches.locate(branch_id)?.read().unwrap().diff_detailed(branch_id, MAIN_BRANCH_ID)
    }

    /// Join a speculative branch into main, persisting only winning changes.
    /// Tainted branches require [explicit promotion](Self::promote_tainted_branch).
    ///
    /// Durable when this returns. Other threads can use the agent's branches during the wait, so
    /// merges that come at the same time share an `fdatasync`.
    pub fn merge_memory_branch(&self, branch_id: BranchId) -> io::Result<BranchMergeOutcome> {
        self.publish_branch_durably(branch_id, None)
    }

    /// Merges many branches, of any agents, and makes them durable together: one `fdatasync` for
    /// each WAL lane they are in, however many branches there are. An agent is in one lane.
    ///
    /// The results are in the order of `branch_ids`. This is a batch, not a transaction:
    ///
    /// - Every branch is merged or refused by itself, just as if [`Self::merge_memory_branch`]
    ///   had been called for each in turn. One that is tainted, unknown or listed twice gets an
    ///   error, stays as it is, and does not keep the others from merging.
    /// - If several branches changed the same fact or memory, the newest change wins in any order.
    ///   The others count it in [`BranchMergeOutcome::keys_superseded`].
    /// - All branches with an `Ok` are durable when this returns. After a crash before that, each
    ///   branch is there with all of its changes or with none. Of one agent's branches, those that
    ///   are there come first in `branch_ids`.
    pub fn merge_memory_branches(&self, branch_ids: &[BranchId]) -> Vec<io::Result<BranchMergeOutcome>> {
        let mut newest = vec![None; self.opts.num_lanes];
        let results = branch_ids
            .iter()
            .map(|&id| {
                let (outcome, token) = self.publish_branch(id, None)?;
                if let Some(token) = token {
                    newest[token.lane_id as usize] = Some(token);
                }
                Ok(outcome)
            })
            .collect();
        self.sweep_btx_markers();
        // Lanes sync side by side in about the time of one.
        let mut lanes = newest.into_iter().flatten();
        let mine = lanes.next();
        std::thread::scope(|scope| {
            for token in lanes {
                scope.spawn(move || self.wal.wait_durable(token));
            }
            if let Some(token) = mine {
                self.wal.wait_durable(token);
            }
        });
        results
    }

    /// Join a speculative branch into main via the Light-Cone WAL without blocking on
    /// `wait_durable`, returning the [`DurabilityToken`] for batched [`Self::output_gate`]
    /// group-commit across parallel agent branches.
    /// Tainted branches require [explicit promotion](Self::promote_tainted_branch).
    pub fn merge_memory_branch_async(
        &self,
        branch_id: BranchId,
    ) -> io::Result<(BranchMergeOutcome, Option<DurabilityToken>)> {
        let published = self.publish_branch(branch_id, None)?;
        // Nobody may ever make a durable merge, which would do this.
        if self.branches.settled() >= 64 {
            self.sweep_btx_markers();
        }
        Ok(published)
    }

    /// Promote a reviewed quarantine. The approval must bind the current diff
    /// and identify the approver. Each promoted commitment links to its original.
    pub fn promote_tainted_branch(
        &self,
        branch_id: BranchId,
        expected_diff_digest: [u8; 32],
        promoted_trust: TrustTier,
        approver: &str,
    ) -> io::Result<BranchMergeOutcome> {
        self.publish_branch_durably(branch_id, Some((expected_diff_digest, promoted_trust, approver)))
    }

    /// Promotes a quarantined tainted branch into `main` using a single-use, non-replayable
    /// [`crate::security::PromotionGate`] capability token bound to the branch's live
    /// `diff_digest` (preventing TOCTOU mutation between human review and merge).
    pub fn promote_tainted_branch_with_gate(
        &self,
        gate: &crate::security::PromotionGate,
        ticket_id: &str,
        token: &str,
        approver: &str,
        now_ms: u64,
    ) -> io::Result<(BranchMergeOutcome, crate::security::PromotionReceipt)> {
        let ticket = gate
            .get_ticket(ticket_id)
            .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e.to_string()))?
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown promotion ticket"))?;
        if ticket.status.is_terminal() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "promotion ticket already decided",
            ));
        }
        let diff = self.diff_memory_branch(ticket.source_branch_id)?;
        let receipt = gate
            .approve_with_token(ticket_id, token, diff.diff_digest, approver, now_ms)
            .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e.to_string()))?;
        let outcome = self.promote_tainted_branch(
            ticket.source_branch_id,
            diff.diff_digest,
            receipt.ticket().target_trust,
            approver,
        )?;
        Ok((outcome, receipt))
    }

    fn publish_branch_durably(
        &self,
        branch_id: BranchId,
        approval: Option<([u8; 32], TrustTier, &str)>,
    ) -> io::Result<BranchMergeOutcome> {
        let (outcome, token) = self.publish_branch(branch_id, approval)?;
        if let Some(token) = token {
            // First, so that what this logs is in the same `fdatasync`, and not in one of the
            // background flusher's that the next merge has to wait for.
            self.sweep_btx_markers();
            self.wal.wait_durable(token);
        }
        Ok(outcome)
    }

    /// Merges a branch into main and logs that as one transaction. It is durable once the token
    /// is, which is `None` if there was nothing to log.
    ///
    /// Everything goes to the agent's own lane, whose log survives a crash up to some point and
    /// not at all beyond it. So the order of these records is all that recovery needs:
    ///
    /// 1. For each change a `btx:m`, which names the new memory by its key, then that memory and
    ///    its search record, then a `btx:d` naming the old one. Without a `btx:ok` after it,
    ///    recovery undoes this. Other threads' records may be in between, and stay.
    /// 2. `btx:ok`. From here on, recovery finishes the merge instead.
    /// 3. The deletes of the old memories.
    /// 4. The deletes of the markers, `btx:ok` last: see [`Self::erase_btx_markers`].
    fn publish_branch(
        &self,
        branch_id: BranchId,
        approval: Option<([u8; 32], TrustTier, &str)>,
    ) -> io::Result<(BranchMergeOutcome, Option<DurabilityToken>)> {
        let state = self.branches.locate(branch_id)?;
        let mut branches = state.write().unwrap();
        let agent = agent_of(branch_id);
        let lane = (agent as usize % self.opts.num_lanes) as u16;
        let now_salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u64, |d| d.as_nanos() as u64);
        let seq = self
            .next_btx_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tx_id = ((now_salt & 0xFFFF_FFFF) << 32) | (seq & 0xFFFF_FFFF);
        let log = MergeLog { tx_id, lane, markers: Default::default(), new_ids: Default::default() };
        let mut pending_deletes: Vec<MemoryId> = Vec::new();
        let mut committed = None;

        let merged = branches.merge(
            branch_id,
            approval,
            self.opts.signing_key.as_ref(),
            |rec, draft| {
                let entities: Vec<_> = rec.entities.iter().map(String::as_str).collect();
                let extras = Extras {
                    scope: rec.scope.clone(),
                    ..Default::default()
                };
                self.validate_cognitive(
                    agent,
                    &rec.text,
                    &rec.embedding,
                    &entities,
                    rec.s0,
                    rec.t0,
                    rec.fact_key.as_deref(),
                    rec.bitemporal,
                    &extras,
                    Some(draft),
                )
            },
            |write, previous| {
                let mut new = None;
                if let Some((rec, draft)) = write {
                    let entities: Vec<_> = rec.entities.iter().map(String::as_str).collect();
                    let extras = Extras {
                        scope: rec.scope.clone(),
                        ..Default::default()
                    };
                    let (id, _, _) = self.persist_indexed(
                        None,
                        Some(&log),
                        agent,
                        &rec.text,
                        &rec.embedding,
                        &entities,
                        rec.lambda,
                        rec.s0,
                        rec.t0,
                        rec.fact_key.as_deref(),
                        rec.bitemporal,
                        extras,
                        Some(draft),
                        |idx, id, _, p| rec.index(idx, id, p),
                        None,
                    )?;
                    new = Some(id);
                }
                if let Some(old) = previous {
                    // The old record itself goes after `btx:ok`, so an uncommitted crash never
                    // loses prior main data.
                    self.mark(&log, &btx_del_key(tx_id, agent, old))?;
                    pending_deletes.push(old);
                }
                Ok(new)
            },
            || {
                self.fail_point("commit")?;
                if !log.markers.borrow().is_empty() {
                    committed = Some(self.mark(&log, &btx_ok_key(tx_id))?);
                }
                Ok(())
            },
        );
        let MergeLog { markers, new_ids, .. } = log;
        let (markers, new_ids) = (markers.into_inner(), new_ids.into_inner());
        let outcome = match merged {
            Ok(outcome) => outcome,
            Err(err) => {
                // Take back what is logged and indexed. Best-effort across every new record so
                // one delete failure never leaves remaining ghosts behind.
                for id in new_ids {
                    let _ = self.delete_memory_inner(agent, id);
                }
                let _ = self.erase_btx_markers(&self.aux.lock().unwrap(), markers);
                return Err(err);
            }
        };
        let mut del_err: Option<io::Error> = None;
        for old in pending_deletes {
            match self.delete_memory_inner(agent, old) {
                Ok(Some(token)) => committed = Some(token),
                Ok(None) => {}
                Err(e) if del_err.is_none() => del_err = Some(e),
                Err(_) => {}
            }
            self.crash_point();
        }
        if let Some(err) = del_err {
            return Err(err);
        }
        self.branches.settle(markers);
        Ok((outcome, committed))
    }

    /// Logs a marker. It is on the list to erase even if that or what follows fails.
    fn mark(&self, log: &MergeLog, key: &[u8]) -> io::Result<DurabilityToken> {
        log.markers.borrow_mut().push((log.lane, key.to_vec()));
        let token = self.put_sidecar(log.lane, key, &[])?;
        self.crash_point();
        Ok(token)
    }

    /// Erases the markers of finished merges, unless a compaction or a delete is under way.
    /// Then a later call or the next open does it. They do no harm until then.
    fn sweep_btx_markers(&self) {
        if let Ok(aux) = self.aux.try_lock() {
            // An error leaves the markers there for the next open.
            let _ = self.erase_btx_markers(&aux, self.branches.take_settled());
        }
    }

    /// Erases markers in the given order, in which a transaction's `btx:ok` has to come last: with
    /// any other marker still there and no `btx:ok`, recovery would undo a finished merge. Nothing
    /// has to be synced in between, as all of a transaction is in one lane.
    fn erase_btx_markers(&self, _no_merge: &ColdAuxiliaryState, markers: Vec<Marker>) -> io::Result<()> {
        for (lane, key) in markers {
            let hash = hash_key_64(&key).max(1);
            let id = self.wal.with_shard(lane as usize, |st| {
                let e = st.live_keys.get_hashed(&key, hash).filter(|e| !e.is_delete)?;
                Some(st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset())?.0)
            });
            if let Some(id) = id {
                self.wal.erase(lane, b"kv:", &key, id, None)?;
                self.crash_point();
            }
        }
        Ok(())
    }

    /// Where tests look at what a crash would leave behind.
    #[inline(always)]
    fn crash_point(&self) {
        #[cfg(test)]
        tests::crash_point(&self.wal);
    }

    /// Where tests make a merge fail, as an I/O error would.
    #[inline(always)]
    fn fail_point(&self, _step: &str) -> io::Result<()> {
        #[cfg(test)]
        if tests::FAIL_AT.get() == Some(_step) {
            tests::FAIL_AT.set(None);
            return Err(io::Error::other(format!("{_step} failed for a test")));
        }
        Ok(())
    }

    /// Drop an overlay without touching main or its WAL.
    pub fn discard_memory_branch(&self, branch_id: BranchId) -> io::Result<()> {
        let state = self.branches.locate(branch_id)?;
        let gone = state.write().unwrap().discard(branch_id)?;
        // Takes its time only now that the lock is free.
        drop(gone);
        Ok(())
    }

    /// Active, unmerged branches in creation order. Main is implicit.
    pub fn list_memory_branches(&self, agent_id: u32) -> Vec<BranchInfo> {
        self.branches.agent(agent_id).read().unwrap().list(agent_id)
    }

    /// Deletes EVERY version of `fact_key` for `agent_id` across all scopes and purges their bytes
    /// from disk (`purge_deleted`) so an older superseded version is never silently resurrected.
    pub fn forget_fact(&self, agent_id: u32, fact_key: &str) -> io::Result<Vec<MemoryId>> {
        let ids = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)
                .map(|idx| idx.fact_chain_ids(fact_key))
                .unwrap_or_default()
        };
        self.forget_fact_ids(agent_id, ids)
    }

    /// Deletes every version of `fact_key` for `agent_id` within one scope.
    pub fn forget_fact_in_scope(
        &self,
        agent_id: u32,
        scope: &str,
        fact_key: &str,
    ) -> io::Result<Vec<MemoryId>> {
        let ids = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)
                .map(|idx| idx.fact_chain_ids_in_scope(fact_key, scope))
                .unwrap_or_default()
        };
        self.forget_fact_ids(agent_id, ids)
    }

    fn forget_fact_ids(&self, agent_id: u32, ids: Vec<MemoryId>) -> io::Result<Vec<MemoryId>> {
        let mut deleted = Vec::with_capacity(ids.len());
        for id in ids {
            if self.delete_memory(agent_id, id)?.is_some() {
                deleted.push(id);
            }
        }
        // Always purge, even when this call deleted nothing: a previous attempt may
        // have deleted the facts and been interrupted before `purge_deleted` scrubbed
        // their bytes from disk.
        self.purge_deleted()?;
        Ok(deleted)
    }

    /// Returns the complete bitemporal and provenance history of `fact_key` across all scopes
    /// (newest version first).
    pub fn fact_history(&self, agent_id: u32, fact_key: &str) -> Vec<BlameReport> {
        let ids = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)
                .map(|idx| idx.fact_chain_ids(fact_key))
                .unwrap_or_default()
        };
        self.fact_history_ids(agent_id, ids)
    }

    /// Returns the bitemporal and provenance history of `fact_key` within one scope.
    pub fn fact_history_in_scope(
        &self,
        agent_id: u32,
        scope: &str,
        fact_key: &str,
    ) -> Vec<BlameReport> {
        let ids = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)
                .map(|idx| idx.fact_chain_ids_in_scope(fact_key, scope))
                .unwrap_or_default()
        };
        self.fact_history_ids(agent_id, ids)
    }

    fn fact_history_ids(&self, agent_id: u32, ids: Vec<MemoryId>) -> Vec<BlameReport> {
        ids.into_iter()
            .filter_map(|id| self.blame_memory(agent_id, id))
            .collect()
    }

    /// Exports all live cognitive records of `agent_id` with full embeddings, entities, scope,
    /// bitemporal coordinates, and `KPR1` provenance for `.kbn` archiving and IBLT sync.
    pub(crate) fn export_agent_records(&self, agent_id: u32) -> io::Result<Vec<BranchRecord>> {
        let lane = agent_id as usize % self.opts.num_lanes;
        let ids = {
            let cog = self.cognitive.read();
            cog.get(&agent_id)
                .map(AgentCognitiveIndex::live_ids_with_revisions)
                .unwrap_or_default()
        };
        let mut out = Vec::with_capacity(ids.len());
        for (id, revision) in ids {
            let key = CognitiveRecord::wal_key_of(agent_id, id, revision);
            let Some(raw_sidecar) = self.sidecar(lane, &key)? else {
                continue;
            };
            let Some((rec, extras)) = CognitiveRecord::decode_with(&raw_sidecar) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt cognitive sidecar during export",
                ));
            };
            let Some(raw_text) = self
                .get_id(id)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?
            else {
                continue;
            };
            let text = String::from_utf8(raw_text).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-utf8 cognitive text during export",
                )
            })?;
            out.push(BranchRecord {
                agent_id,
                memory_id: id,
                text,
                scope: extras.scope,
                fact_key: rec.fact_key,
                embedding: rec.embedding,
                entities: rec.entities,
                lambda: rec.lambda,
                s0: rec.s0,
                t0: rec.t0,
                bitemporal: rec.bitemporal,
                provenance: extras.provenance,
            });
        }
        Ok(out)
    }

    /// Exports a single live cognitive record by `MemoryId` (for `O(Δ)` IBLT sync delta fetch).
    pub(crate) fn export_agent_record(
        &self,
        agent_id: u32,
        id: MemoryId,
    ) -> io::Result<Option<BranchRecord>> {
        let lane = agent_id as usize % self.opts.num_lanes;
        let revision = {
            let cog = self.cognitive.read();
            cog.get(&agent_id).and_then(|idx| idx.revision(id))
        };
        let Some(revision) = revision else {
            return Ok(None);
        };
        let key = CognitiveRecord::wal_key_of(agent_id, id, revision);
        let Some(raw_sidecar) = self.sidecar(lane, &key)? else {
            return Ok(None);
        };
        let Some((rec, extras)) = CognitiveRecord::decode_with(&raw_sidecar) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt cognitive sidecar during export",
            ));
        };
        let Some(raw_text) = self
            .get_id(id)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?
        else {
            return Ok(None);
        };
        let text = String::from_utf8(raw_text).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "non-utf8 cognitive text during export",
            )
        })?;
        Ok(Some(BranchRecord {
            agent_id,
            memory_id: id,
            text,
            scope: extras.scope,
            fact_key: rec.fact_key,
            embedding: rec.embedding,
            entities: rec.entities,
            lambda: rec.lambda,
            s0: rec.s0,
            t0: rec.t0,
            bitemporal: rec.bitemporal,
            provenance: extras.provenance,
        }))
    }

    /// Returns `agent_id`'s incremental canonical `LtHash` in `O(1)` without cloning maps.
    pub(crate) fn sync_lthash_fast(
        &self,
        agent_id: u32,
        prime: impl FnOnce() -> io::Result<Vec<BranchRecord>>,
    ) -> io::Result<LtHash> {
        if let Some(existing) = self.sync_indexes.read().unwrap().get(&agent_id) {
            return Ok(existing.lthash().clone());
        }
        let records = prime()?;
        let built = AgentSyncIndex::from_records(&records);
        let lt = built.lthash().clone();
        self.sync_indexes.write().unwrap().entry(agent_id).or_insert(built);
        Ok(lt)
    }

    /// Returns a cloned snapshot of `agent_id`'s incremental sync index, priming it lazily once.
    pub(crate) fn sync_index_snapshot(
        &self,
        agent_id: u32,
        prime: impl FnOnce() -> io::Result<Vec<BranchRecord>>,
    ) -> io::Result<AgentSyncIndex> {
        if let Some(existing) = self.sync_indexes.read().unwrap().get(&agent_id) {
            return Ok(existing.clone());
        }
        let records = prime()?;
        let built = AgentSyncIndex::from_records(&records);
        let mut map = self.sync_indexes.write().unwrap();
        Ok(map.entry(agent_id).or_insert(built).clone())
    }

    pub(crate) fn signing_key(&self) -> Option<&SigningKey> {
        self.opts.signing_key.as_ref()
    }

    pub(crate) fn secret_guard_mode(&self) -> SecretGuardMode {
        self.opts.secret_guard
    }

    pub(crate) fn secrets(&self) -> &SecretRegistry {
        &self.secrets
    }
}

#[inline]
pub(crate) fn format_agent_prefix(agent_id: u32) -> [u8; 10] {
    let mut buf = *b"ag:000000:";
    // Legacy decimal prefixes remain byte-identical. For larger IDs the
    // first of six base64 digits is A..D, disjoint from decimal prefixes.
    let mut n = agent_id;
    if n >= 1_000_000 {
        for digit in buf[3..9].iter_mut().rev() {
            *digit = AGENT_DIGITS[(n & 63) as usize];
            n >>= 6;
        }
        return buf;
    }
    for i in (3..9).rev() {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf
}

#[inline]
pub(crate) fn format_agent_key(prefix: &[u8; 10], seq: u64) -> [u8; 21] {
    let mut buf = [b'0'; 21];
    buf[..10].copy_from_slice(prefix);
    buf[10] = b'm';
    let mut n = seq;
    for i in (11..21).rev() {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf
}

const AGENT_DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn parse_agent_id(key: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(key).ok()?;
    let rest = s.strip_prefix("ag:")?;
    let colon = rest.find(':')?;
    let digits = &rest.as_bytes()[..colon];
    if digits.len() == 6 && matches!(digits[0], b'A'..=b'D') {
        let mut id = 0u32;
        for digit in digits {
            id = (id << 6) | AGENT_DIGITS.iter().position(|d| d == digit)? as u32;
        }
        return (id >= 1_000_000).then_some(id);
    }
    rest[..colon].parse::<u32>().ok()
}

fn parse_agent_seq(key: &[u8]) -> Option<u64> {
    let s = std::str::from_utf8(key).ok()?;
    let rest = s.strip_prefix("ag:")?;
    let colon = rest.find(':')?;
    let tail = rest[colon + 1..].strip_prefix('m')?;
    tail.parse::<u64>().ok()
}

struct OrderedShardSnapshot {
    base: Arc<OrderedGeneration>,
    sealed: Vec<Arc<SealedDelta>>,
    active: Option<OrderedDelta>,
    next_gen_id: u64,
    live_count: usize,
    syndrome: SyndromeSketch<64>,
    live_ordered_lthash: LtHash,
}

struct HotShardSnapshot {
    core_id: u16,
    last_ns: u64,
    seq: u64,
    syndrome: SyndromeSketch<64>,
    crystals: Vec<(u32, [DecayTopKEntry; 10])>,
}

fn encode_lthash(lt: &LtHash) -> Vec<u8> {
    let mut out = Vec::with_capacity(lt.lanes.len() * 2);
    for &w in &lt.lanes {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn decode_lthash_exact(buf: &[u8]) -> Option<LtHash> {
    let mut lt = LtHash::zero();
    if buf.len() != lt.lanes.len() * 2 {
        return None;
    }
    for (dst, chunk) in lt.lanes.iter_mut().zip(buf.as_chunks::<2>().0) {
        *dst = u16::from_le_bytes(*chunk);
    }
    Some(lt)
}

fn encode_ordered_shard_snapshot(snap: &OrderedShardSnapshot) -> Vec<u8> {
    let has_deltas = !snap.sealed.is_empty() || snap.active.is_some();
    let merged_opt = if has_deltas {
        let mut combined: BTreeMap<&[u8], (&SharedBytes, &SharedBytes)> = BTreeMap::new();
        for delta in &snap.sealed {
            for (k, v) in &delta.entries {
                combined.insert(k.as_ref(), (k, v));
            }
        }
        if let Some(ref active) = snap.active {
            for (k, v) in active {
                combined.insert(k.as_ref(), (k, v));
            }
        }
        let len = combined.len();
        Some(merge_base_with_sorted(&snap.base.entries, combined.into_values(), len))
    } else {
        None
    };
    let entries: &[(SharedBytes, SharedBytes)] = merged_opt
        .as_deref()
        .unwrap_or(&snap.base.entries);
    let data_hint: usize = entries.iter().map(|(k, v)| 6 + k.len() + v.len()).sum();
    let mut out = Vec::with_capacity(16 + 2048 + 1024 + 8 + data_hint + if has_deltas { 1 } else { snap.base.transport.total_memory_bytes() + 64 });
    out.extend_from_slice(&snap.next_gen_id.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for &w in &snap.live_ordered_lthash.lanes {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in snap.syndrome.words() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (k, v) in entries {
        out.extend_from_slice(&(k.len() as u16).to_le_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(v);
    }
    if has_deltas {
        out.push(0);
    } else {
        out.push(1);
        snap.base.transport.encode_into(&mut out);
    }
    let _ = snap.live_count;
    out
}

fn decode_ordered_shard_snapshot(buf: &[u8], shard_count: usize) -> Option<OrderedShard> {
    let mut c = 0usize;
    let read_u8 = |c: &mut usize| -> Option<u8> {
        let v = *buf.get(*c)?;
        *c += 1;
        Some(v)
    };
    let read_u16 = |c: &mut usize| -> Option<u16> {
        let s = buf.get(*c..*c + 2)?;
        *c += 2;
        Some(u16::from_le_bytes(s.try_into().ok()?))
    };
    let read_u32 = |c: &mut usize| -> Option<u32> {
        let s = buf.get(*c..*c + 4)?;
        *c += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let read_u64 = |c: &mut usize| -> Option<u64> {
        let s = buf.get(*c..*c + 8)?;
        *c += 8;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };

    let next_gen_id = read_u64(&mut c)?;
    let live_count = read_u64(&mut c)? as usize;

    let mut live_ordered_lthash = LtHash::zero();
    let lt_bytes = live_ordered_lthash.lanes.len() * 2;
    let lt_slice = buf.get(c..c.checked_add(lt_bytes)?)?;
    for (dst, ch) in live_ordered_lthash.lanes.iter_mut().zip(lt_slice.as_chunks::<2>().0) {
        *dst = u16::from_le_bytes(*ch);
    }
    c += lt_bytes;

    let syn_bytes = 128 * 8;
    let syn_slice = buf.get(c..c.checked_add(syn_bytes)?)?;
    let mut syn_words = [0u64; 128];
    for (dst, ch) in syn_words.iter_mut().zip(syn_slice.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(*ch);
    }
    let syndrome = SyndromeSketch::<64>::from_words(&syn_words)?;
    c += syn_bytes;

    let entry_count = read_u64(&mut c)? as usize;
    if entry_count != live_count {
        return None;
    }
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let klen = read_u16(&mut c)? as usize;
        let vlen = read_u32(&mut c)? as usize;
        let kend = c.checked_add(klen)?;
        let vend = kend.checked_add(vlen)?;
        let kslice = buf.get(c..kend)?;
        let vslice = buf.get(kend..vend)?;
        entries.push((Arc::from(kslice), Arc::from(vslice)));
        c = vend;
    }
    let entries: Box<[(SharedBytes, SharedBytes)]> = entries.into_boxed_slice();

    let has_transport = read_u8(&mut c)?;
    let transport = match has_transport {
        0 => {
            let items: Vec<_> = entries
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.as_ref(), i as u32))
                .collect();
            TransportIndex::build(&items, 1)
        }
        1 => {
            let (t, used) = TransportIndex::decode_from(&buf[c..])?;
            c += used;
            if t.num_keys() != entries.len() {
                return None;
            }
            t
        }
        _ => return None,
    };
    if c != buf.len() {
        return None;
    }
    let key_block_crcs = compute_key_block_crcs(&entries);
    let gate_words = delta_gate_words_for_shards(shard_count);
    let gate_shift = shard_hash_shift(shard_count);
    Some(OrderedShard {
        base: Arc::new(OrderedGeneration {
            entries,
            transport,
            key_block_crcs,
            gen_id: next_gen_id.max(1),
        }),
        sealed: Vec::new(),
        active: OrderedDelta::with_hasher(FxBuildHasher),
        active_gate: DeltaGate::empty(gate_words, gate_shift),
        delta_order: Default::default(),
        sealed_gate: DeltaGate::empty(gate_words, gate_shift),
        live_count,
        next_gen_id: next_gen_id.max(1),
        merge_in_flight: false,
        syndrome,
        base_carried_lthash: live_ordered_lthash.clone(),
        live_ordered_lthash,
        verify_state: ShardVerifyState::idle(),
    })
}

fn encode_hot_shard_snapshot(snap: &HotShardSnapshot) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + 1024 + snap.crystals.len() * (4 + 10 * 40));
    out.extend_from_slice(&snap.core_id.to_le_bytes());
    out.extend_from_slice(&snap.last_ns.to_le_bytes());
    out.extend_from_slice(&snap.seq.to_le_bytes());
    for &w in snap.syndrome.words() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&(snap.crystals.len() as u32).to_le_bytes());
    for (agent_id, entries) in &snap.crystals {
        out.extend_from_slice(&agent_id.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.rank.0.to_le_bytes());
            out.extend_from_slice(&e.s0.to_bits().to_le_bytes());
            out.extend_from_slice(&e.t0.to_bits().to_le_bytes());
            out.extend_from_slice(&e.stamp.as_u64().to_le_bytes());
            out.extend_from_slice(&e.locator.0.to_le_bytes());
        }
    }
    out
}

fn decode_hot_shard_snapshot(buf: &[u8]) -> Option<HotAgentShard> {
    let mut c = 0usize;
    let read_u16 = |c: &mut usize| -> Option<u16> {
        let s = buf.get(*c..*c + 2)?;
        *c += 2;
        Some(u16::from_le_bytes(s.try_into().ok()?))
    };
    let read_u32 = |c: &mut usize| -> Option<u32> {
        let s = buf.get(*c..*c + 4)?;
        *c += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let read_u64 = |c: &mut usize| -> Option<u64> {
        let s = buf.get(*c..*c + 8)?;
        *c += 8;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };
    let core_id = read_u16(&mut c)?;
    let last_ns = read_u64(&mut c)?;
    let seq = read_u64(&mut c)?;
    let syn_bytes = 128 * 8;
    let syn_slice = buf.get(c..c.checked_add(syn_bytes)?)?;
    let mut syn_words = [0u64; 128];
    for (dst, ch) in syn_words.iter_mut().zip(syn_slice.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(*ch);
    }
    let syndrome = SyndromeSketch::<64>::from_words(&syn_words)?;
    c += syn_bytes;
    let count = read_u32(&mut c)? as usize;
    let mut top_memories = HashMap::with_capacity(count);
    for _ in 0..count {
        let agent_id = read_u32(&mut c)?;
        let mut entries = [DecayTopKEntry::EMPTY; 10];
        for e in &mut entries {
            let rank = crate::crystal::RankKey(read_u64(&mut c)?);
            let s0 = f64::from_bits(read_u64(&mut c)?);
            let t0 = f64::from_bits(read_u64(&mut c)?);
            let stamp = HlcStamp::from_u64(read_u64(&mut c)?);
            let locator = ValueLocator(read_u64(&mut c)?);
            *e = DecayTopKEntry {
                rank,
                s0,
                t0,
                stamp,
                locator,
            };
        }
        top_memories.insert(agent_id, TopMemories::from_ten(entries));
    }
    if c != buf.len() {
        return None;
    }
    Some(HotAgentShard {
        top_memories,
        syndrome,
        hlc: CoreHlc::from_parts(core_id, last_ns),
        seq,
    })
}

/// Seconds since 1970.
fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    use super::{Bitemporal, KibanOmega, KibanOmegaOptions, ProvenanceDraft, TrustTier};

    /// Only for what is stuck for good if it fails: whatever it waits behind is held until the
    /// test lets go. So a slow machine gets all the time it needs.
    const HANG: Duration = Duration::from_secs(60);
    use crate::algebra::JoinSemilattice;
    use crate::cognitive::HybridWeights;
    use crate::integrity::LtHash;
    use crate::manifold::MemoryId;
    use crate::retrieval::{AbstentionDecision, ConstraintSchema, Reason, TypedCoverageConfig};
    use crate::sim::SimBackend;
    use crate::wal::{CausalTokenVec, WalEngine};

    type CrashHook = Box<dyn FnMut(&mut dyn FnMut())>;
    thread_local! {
        /// Called at each crash point on this thread, with a function that syncs the log.
        static CRASH_HOOK: std::cell::RefCell<Option<CrashHook>> = const { std::cell::RefCell::new(None) };
        /// Makes the next merge on this thread fail at this step.
        pub(super) static FAIL_AT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn crash_point<B: crate::wal::StorageBackend>(wal: &crate::wal::WalEngine<B>) {
        CRASH_HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                for lane in 0..wal.num_lanes() as u16 {
                    wal.wait_written(wal.newest_token(lane)).unwrap();
                }
                hook(&mut || {
                    for lane in 0..wal.num_lanes() as u16 {
                        wal.flush_lane_for_commit(lane).unwrap();
                    }
                });
            }
        });
    }

    /// The results are right either way, but a rebuild reads all of the agent's memories. The
    /// index has a test like this; here it is the path from the database to it.
    #[test]
    fn a_write_does_not_wait_for_a_search_and_is_found_by_the_next() {
        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let put = |i: usize| {
            db.put_memory_cognitive(1, &format!("memory number{i}"), &[1.0, i as f32], &[], 0.0, 1.0, 0.0, None).unwrap().0
        };
        let found = |i: usize, id: MemoryId| {
            let hits = db.search_cognitive(1, &format!("number{i}"), &[], 0.0, 5, HybridWeights::default());
            hits.iter().any(|h| h.memory_id == id)
        };
        put(0);
        for i in 1..5 {
            let search = db.cognitive.map.read().unwrap();
            // Would never end if it waited.
            let id = std::thread::scope(|s| s.spawn(|| put(i)).join().unwrap());
            drop(search);
            if i % 2 == 0 {
                // Is not added after its deletion.
                assert!(db.delete_memory(1, id).unwrap().is_some());
                assert!(!found(i, id));
            }
            assert_eq!(found(i, id), i % 2 == 1);
        }
        // A full queue makes the next write wait, and takes nothing away.
        let search = db.cognitive.map.read().unwrap();
        let ids: Vec<_> = std::thread::scope(|s| {
            let writer = s.spawn(|| (0..super::AgentIndexes::QUEUE + 5).map(|i| put(100 + i)).collect());
            while db.cognitive.waiting.load(std::sync::atomic::Ordering::Acquire) < super::AgentIndexes::QUEUE {
                std::thread::yield_now();
            }
            drop(search);
            writer.join().unwrap()
        });
        assert!(ids.iter().enumerate().all(|(i, &id)| found(100 + i, id)));

        // A memory that waited is in its scope as well.
        let query = [1.0, 7.0];
        let find = || format!("{:?}", db.search_cognitive(2, "Boris", &query, 0.0, 5, HybridWeights::default()));
        let mut ways = [false, true].map(|waits| {
            for (scope, who) in [("atlas", "Alice"), ("borealis", "Boris")] {
                let search = waits.then(|| db.cognitive.map.read().unwrap());
                let put = || db.put_memory_scoped(
                    2, scope, "checklist", &query, &[who], 0.0, 1.0, 0.0, None, crate::cognitive::Bitemporal::point(0.0),
                );
                let id = std::thread::scope(|s| s.spawn(put).join().unwrap()).unwrap().0;
                drop(search);
                assert_eq!(db.cognitive.waiting.load(std::sync::atomic::Ordering::Acquire), usize::from(waits));
                assert!(find().contains(&format!("{id:?}")));
            }
            let map = db.cognitive.read();
            map[&2].scopes_of_slots()
        });
        ways[1].drain(..2);
        assert_eq!(ways[0], ways[1]);
    }

    #[test]
    fn memories_with_context_keep_the_session_and_abstention_caches() {
        use crate::retrieval::PredicateRule;

        let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(2)), KibanOmegaOptions {
            num_lanes: 2,
            ..Default::default()
        })
        .unwrap();
        // Without a constraint in the question, no anchors are needed.
        let mut schema = ConstraintSchema::with_default_stopwords();
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".into()],
            vec![vec!["reverted".into()]],
        ));
        db.set_cognitive_constraint_schema(1, schema);
        let embedding = [1.0, 0.0, 0.0, 0.0];
        let put = |i: usize, text: &str| {
            let when = 100.0 * i as f64;
            db.put_memory_cognitive_with_context(
                1, text, &embedding, &[], 1e-9, 1.0, when, None, "#eng", "slack", false,
                HashMap::new(), vec!["alice".into()],
            )
            .unwrap()
            .0
        };
        let (w, cov) = (HybridWeights::default(), TypedCoverageConfig::default());
        let sessions = |q: &str| {
            db.search_cognitive_sessions(1, q, &embedding, 6000.0, 30, w, &cov, true, 1000.0)
        };
        let ask = || {
            let q = "was alpha rollout reverted?";
            db.search_cognitive_with_abstention(1, q, &embedding, 6000.0, 5, w, 0.1).decision
        };
        let warm = || db.cognitive.read()[&1].caches_are_warm();
        put(1, "alpha rollout went fine");
        assert_eq!(warm(), [false; 2], "nothing has built them yet");
        sessions("alpha");
        assert_ne!(ask(), AbstentionDecision::Answer);
        assert_eq!(warm(), [true; 2]);
        for i in 2..20 {
            put(i, "beta rollout went fine");
            assert_eq!(warm(), [true; 2], "write {i} dropped a cache");
        }
        // And the caches know what was written since.
        let last = put(20, "alpha rollout was reverted");
        assert_eq!(warm(), [true; 2]);
        assert!(sessions("reverted").iter().any(|h| h.memory_id == last));
        assert_eq!(ask(), AbstentionDecision::Answer);
    }

    /// End-to-end 1,000-seed crash-recovery proof across the unified `KibanOmega` engine:
    /// Light-Cone `put_new` + `CausalTokenVec` + `output_gate` + `CrystalRegistry` +
    /// `DedupManifold` + `GF(2^8)` durable torn-sector healing + `LtHash` verification!
    #[test]
    fn e2e_1k_seeds_unified_kiban_omega_crash_healing_and_lthash() {
        for seed in 0..1_000u64 {
            let num_lanes = 2usize;
            let backend = Arc::new(SimBackend::new(num_lanes));
            let opts = KibanOmegaOptions {
                num_lanes,
                enable_parity: true,
                bg_flush_interval: Duration::from_millis(10),
                arena_capacity: 64 * 1024,
                enable_dedup: true,
                ..KibanOmegaOptions::default()
            };
            let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();

            let mut committed = Vec::new();
            let mut causal = CausalTokenVec::bottom();
            let mut expected_lt = LtHash::zero();

            for step in 0..6u32 {
                let agent = step % 2;
                let payload = format!("e2e_seed{seed}_agent{agent}_step{step}_memory").into_bytes();
                let (id, tok) = db
                    .put_new(agent, 1.0 + step as f64, 100.0 + step as f64, &payload)
                    .unwrap();
                causal.record_token(tok);
                // Sync lane so every frame is durable across multi-frame stripes
                db.wal().flush_and_sync_lane(tok.lane_id).unwrap();
                committed.push((id, payload.clone()));
                expected_lt.insert_kv(&id.to_le_bytes(), &payload);
            }

            // Release through unified `output_gate`
            let (released, stats) = db.output_gate(&causal, || true);
            assert!(released && stats.was_already_durable);

            // Verify live crystals & compaction proof before crash
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
            assert!(!db.top_important(0, 5).is_empty());
            assert!(!db.recent_for_agent(0, 5).is_empty());

            // Inject power loss + durable 512B sector tear on lane 0 frame 0!
            let crashed = backend.crash_and_reboot(seed ^ 0xE2E0_5EED);
            assert!(crashed.inject_durable_sector_tear(0, 0, (seed % 8) as usize, false));

            // Recover with GF(2^8) parity healing!
            let rec = WalEngine::recover(&crashed, num_lanes, 64 * 1024, true).unwrap();
            assert_eq!(rec.frames_healed_by_parity, 1);

            let mut recovered_lt = LtHash::zero();
            for (id, payload) in &committed {
                let got = rec.state.manifold.get(*id).unwrap().unwrap();
                assert_eq!(got, payload.as_slice(), "seed {seed}: payload mismatch");
                recovered_lt.insert_kv(&id.to_le_bytes(), got);
            }
            assert_eq!(recovered_lt, expected_lt, "seed {seed}: LtHash mismatch after recovery");
        }
    }

    /// Verifies `CompressionPolicy::HotRawColdRans`:
    /// 1. Hot writes are stored raw (`is_compressed == false`) and read back with zero rANS decode.
    /// 2. `compact()` compresses cold records with A5 `LangCodec` in-place + compacts on-disk WAL.
    /// 3. Subsequent hot writes append raw into the same engine (mixed cold-compressed + hot-raw).
    /// 4. Closing and reopening recovers 100% of both cold-compressed and hot-raw records bit-exact.
    #[test]
    fn mixed_hot_raw_and_cold_rans_compact_and_reopen() {
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_hot_cold_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!(
                    "Agent memory observation #{i}: the user prefers Rust storage engines with \
                     zero-copy reads, deterministic crash proofs, and sub-microsecond crystal queries."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));

        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let mut expected = Vec::new();
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            // Batch 1: hot-raw writes
            for (i, msg) in corpus.iter().enumerate() {
                let (id, _) = db
                    .put_new((i % 8) as u32, 1.0 + i as f64, 1_700_000_000.0 + i as f64, msg)
                    .unwrap();
                assert_eq!(db.get_id(id).unwrap().as_deref(), Some(msg.as_slice()));
                expected.push((id, msg.clone()));
            }
            // Verify batch 1 is stored uncompressed before compact()
            let was_comp = db
                .wal()
                .with_id_shard(expected[0].0, |st| {
                    st.manifold.get_with_flags(expected[0].0).unwrap().unwrap().1
                });
            assert!(!was_comp, "hot write must be raw before compact()");

            // Compact cold records to rANS + shrink on-disk WAL
            let rep = db.compact();
            assert!(rep.cold_compressed_records > 0, "compact() must compress cold records");
            assert!(rep.lthash_verified && rep.crc_combine_verified);

            // Batch 1 is now cold-compressed in place, still readable bit-exact
            let now_comp = db
                .wal()
                .with_id_shard(expected[0].0, |st| {
                    st.manifold.get_with_flags(expected[0].0).unwrap().unwrap().1
                });
            assert!(now_comp, "cold record must be flagged compressed after compact()");
            for (id, msg) in &expected {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(msg.as_slice()));
            }

            // Batch 2: new hot-raw writes appended AFTER compact() (mixed hot-raw + cold-compressed!)
            for i in 0..32usize {
                let msg = format!(
                    "Post-compact hot memory #{i}: freshly written raw value appended after cold rANS compaction."
                )
                .into_bytes();
                let (id, _) = db
                    .put_new((i % 8) as u32, 100.0 + i as f64, 1_700_001_000.0 + i as f64, &msg)
                    .unwrap();
                let hot_comp = db
                    .wal()
                    .with_id_shard(id, |st| st.manifold.get_with_flags(id).unwrap().unwrap().1);
                assert!(!hot_comp, "post-compact hot write must remain raw");
                assert_eq!(db.get_id(id).unwrap().as_deref(), Some(msg.as_slice()));
                expected.push((id, msg));
            }
            db.sync_all().unwrap();
        }

        // Reopen from disk and verify 100% of mixed cold-compressed + hot-raw records!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, msg) in &expected {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(msg.as_slice()),
                    "reopen mismatch for {id:?}"
                );
            }
            assert!(!db.top_important(0, 10).is_empty());
            assert!(!db.recent_for_agent(0, 10).is_empty());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 8-thread concurrent sharded stress test:
    /// Spawns 8 OS threads executing concurrent `put_new`, `get_id`, `recent_for_agent`,
    /// and `top_important` across disjoint agent sets, syncs, closes, and verifies 100%
    /// bit-exact recovery on reopen with zero data races.
    #[test]
    fn concurrent_8_threads_sharded_consistency_and_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_8t_stress_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let opts = KibanOmegaOptions {
            num_lanes: 8,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 512 * 1024,
            ..KibanOmegaOptions::default()
        };

        let all_written: Vec<(MemoryId, Vec<u8>)> = {
            let db = Arc::new(KibanOmega::open(&dir, opts.clone()).unwrap());
            let mut handles = Vec::new();
            for tid in 0..8u32 {
                let db_c = Arc::clone(&db);
                handles.push(std::thread::spawn(move || {
                    let mut mine: Vec<(MemoryId, Vec<u8>)> = Vec::with_capacity(200);
                    let mut causal = CausalTokenVec::bottom();
                    for step in 0..200u32 {
                        let agent = tid + (step % 8) * 8; // maps deterministically to shard `tid`
                        let val = format!("t{tid}_step{step}_agent{agent}_payload_data").into_bytes();
                        let (id, tok) = db_c
                            .put_new(agent, 1.0 + step as f64, 1000.0 + step as f64, &val)
                            .unwrap();
                        causal.record_token(tok);
                        assert_eq!(db_c.get_id(id).unwrap().as_deref(), Some(val.as_slice()));
                        assert!(!db_c.recent_for_agent(agent, 10).is_empty());
                        assert!(!db_c.top_important(agent, 10).is_empty());
                        mine.push((id, val));
                    }
                    let (ok, _) = db_c.output_gate(&causal, || true);
                    assert!(ok);
                    mine
                }));
            }
            let mut combined = Vec::with_capacity(1600);
            for h in handles {
                combined.extend(h.join().unwrap());
            }
            db.sync_all().unwrap();
            combined
        };

        // Reopen and verify all 1,600 concurrently written records bit-exact!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, expected) in &all_written {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "8-thread reopen mismatch for {id:?}"
                );
            }
            for agent in 0..64u32 {
                assert_eq!(db.recent_for_agent(agent, 10).len(), 10);
                assert_eq!(db.top_important(agent, 10).len(), 10);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Full public-API reopen equivalence test (regression for Bugs #1 & #2):
    /// Writes mixed `put_key` + `put_new` (with distinct `s0`, `t0`, `agent_id`, values),
    /// snapshots every public read field (`get_key`, `get_id`, `top_important` checking
    /// exact `s0.to_bits()`, `t0.to_bits()`, `rank`, `locator`, and `recent_for_agent`),
    /// syncs, drops, reopens, and asserts 100% field-for-field equality — then runs
    /// `compact()`, drops, reopens again, and asserts 100% equality a second time.
    #[test]
    fn reopen_preserves_every_public_read_field() {
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_reopen_equiv_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                format!(
                    "Observation #{i}: agent memory payload verifying exact reopen fidelity across put_key, put_new, and compact()."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let kv_pairs: Vec<(&[u8], &[u8])> = vec![
            (b"hello", b"world"),
            (b"agent:config:model", b"claude-opus"),
            (b"agent:config:temp", b"0.0"),
            (b"hello", b"world_overwritten"),
        ];

        let mut minted: Vec<(MemoryId, Vec<u8>)> = Vec::new();
        let (snap_top_0, snap_top_3, snap_rec_0, snap_rec_3);
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            for (i, &(k, v)) in kv_pairs.iter().enumerate() {
                db.put_key((i % 4) as u16, k, v).unwrap();
            }
            for i in 0..24u32 {
                let agent = if i % 2 == 0 { 0 } else { 3 };
                let s0 = 1.25 + (i as f64) * 3.75;
                let t0 = 1_700_000_000.5 + (i as f64) * 123.25;
                let val = corpus[i as usize].clone();
                let (id, _) = db.put_new(agent, s0, t0, &val).unwrap();
                minted.push((id, val));
            }
            db.sync_all().unwrap();

            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            snap_top_0 = db.top_important(0, 10);
            snap_top_3 = db.top_important(3, 10);
            snap_rec_0 = db.recent_for_agent(0, 10);
            snap_rec_3 = db.recent_for_agent(3, 10);
            assert_eq!(snap_top_0.len(), 10);
            assert_eq!(snap_top_3.len(), 10);
        }

        // Reopen #1 (pre-compact) + assert 100% field-for-field equality, then compact()!
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            assert_eq!(db.get_key(b"agent:config:temp").as_deref(), Some(b"0.0".as_slice()));

            for (id, val) in &minted {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(val.as_slice()));
            }

            let got_top_0 = db.top_important(0, 10);
            let got_top_3 = db.top_important(3, 10);
            assert_eq!(got_top_0.len(), snap_top_0.len());
            for (a, b) in got_top_0.iter().zip(snap_top_0.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted on reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted on reopen");
                assert_eq!(a.locator, b.locator);
            }
            for (a, b) in got_top_3.iter().zip(snap_top_3.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted on reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted on reopen");
                assert_eq!(a.locator, b.locator);
            }
            assert_eq!(db.recent_for_agent(0, 10), snap_rec_0);
            assert_eq!(db.recent_for_agent(3, 10), snap_rec_3);

            // Compact cold tier + verify real CompactionProof
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
            assert!(rep.cold_compressed_records > 0);
        }

        // Reopen #2 (post-compact!) + assert 100% field-for-field equality again!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            assert_eq!(db.get_key(b"hello").as_deref(), Some(b"world_overwritten".as_slice()));
            assert_eq!(
                db.get_key(b"agent:config:model").as_deref(),
                Some(b"claude-opus".as_slice())
            );
            assert_eq!(db.get_key(b"agent:config:temp").as_deref(), Some(b"0.0".as_slice()));

            for (id, val) in &minted {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(val.as_slice()));
            }
            let got_top_0 = db.top_important(0, 10);
            for (a, b) in got_top_0.iter().zip(snap_top_0.iter()) {
                assert_eq!(a.rank, b.rank);
                assert_eq!(a.s0.to_bits(), b.s0.to_bits(), "s0 corrupted post-compact reopen");
                assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "t0 corrupted post-compact reopen");
                assert_eq!(a.locator, b.locator);
            }
            assert_eq!(db.recent_for_agent(0, 10), snap_rec_0);
            assert_eq!(db.recent_for_agent(3, 10), snap_rec_3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Non-tautological `CompactionProof::verify` fault-injection test (regression for Bug #3):
    /// Flips 1 bit in an ordered record before `compact()` and proves `lthash_verified == false`.
    #[test]
    fn compaction_proof_detects_single_bit_corruption() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        db.put_key(0, b"k1", b"alpha_payload").unwrap();
        db.put_key(1, b"k2", b"beta_payload").unwrap();
        db.sync_all().unwrap();

        // Clean compaction must pass both LtHash and CRC32C-combine proofs.
        let clean = db.compact();
        assert!(clean.lthash_verified && clean.crc_combine_verified);

        // Inject a 1-bit silent corruption into the published immutable generation
        // without updating `live_ordered_lthash`.
        {
            let idx = crate::filter::monkey::hash_key_64(b"k1").max(1) as usize % db.ordered.len();
            let mut shard = db.ordered[idx].lock().unwrap();
            let pos = shard.base.get_index(b"k1").unwrap();
            let base = std::sync::Arc::make_mut(&mut shard.base);
            let mut flipped = base.entries[pos].1.to_vec();
            flipped[0] ^= 0x01;
            base.entries[pos].1 = std::sync::Arc::from(flipped);
        }
        let corrupted = db.compact();
        assert!(
            !corrupted.lthash_verified,
            "CompactionProof MUST reject single-bit corruption in published ordered generation"
        );
    }

    /// Multi-crash (`write → crash → reopen → write → crash → reopen → write`) regression test
    /// (regression for Bug #4): verifies strictly monotonic LSNs, epochs, arena IDs, and
    /// zero `MemoryId` collisions across 3 consecutive crash/reopen generations.
    #[test]
    fn multi_crash_monotonic_lsn_arena_and_memory_id() {
        use std::collections::HashSet;

        let num_lanes = 2usize;
        let opts = KibanOmegaOptions {
            num_lanes,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
            ..KibanOmegaOptions::default()
        };

        let mut backend = Arc::new(SimBackend::new(num_lanes));
        let mut seen_ids: HashSet<MemoryId> = HashSet::new();
        let mut committed_all: Vec<(MemoryId, Vec<u8>)> = Vec::new();
        let mut prev_max_lsn = [0u64; 2];
        let mut prev_max_epoch = 0u32;

        for epoch_gen in 0..3u64 {
            let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
            let mut gen_max_lsn = prev_max_lsn;
            let mut gen_max_epoch = prev_max_epoch;

            for step in 0..6u32 {
                let agent = step % 2;
                let val = format!("gen{epoch_gen}_step{step}_committed").into_bytes();
                let (id, tok) = db
                    .put_new(
                        agent,
                        5.0 + step as f64,
                        100.0 * (epoch_gen as f64 + 1.0) + step as f64,
                        &val,
                    )
                    .unwrap();
                db.wal().flush_and_sync_lane(tok.lane_id).unwrap();

                assert!(
                    seen_ids.insert(id),
                    "gen {epoch_gen}: MemoryId collision with earlier crash generation: {id:?}"
                );
                if epoch_gen > 0 {
                    assert!(
                        tok.lsn > prev_max_lsn[tok.lane_id as usize],
                        "gen {epoch_gen}: LSN {} did not strictly advance past {}",
                        tok.lsn,
                        prev_max_lsn[tok.lane_id as usize]
                    );
                    assert!(
                        id.epoch() > prev_max_epoch,
                        "gen {epoch_gen}: MemoryId epoch {} did not strictly advance past {}",
                        id.epoch(),
                        prev_max_epoch
                    );
                }
                gen_max_lsn[tok.lane_id as usize] = gen_max_lsn[tok.lane_id as usize].max(tok.lsn);
                gen_max_epoch = gen_max_epoch.max(id.epoch());
                committed_all.push((id, val));
            }

            // Also append an UNSYNCED write that will be lost in the simulated crash!
            let _ = db
                .put_new(
                    0,
                    1.0,
                    9999.0,
                    format!("gen{epoch_gen}_unsynced_dropped").as_bytes(),
                )
                .unwrap();

            prev_max_lsn = gen_max_lsn;
            prev_max_epoch = gen_max_epoch;

            // Simulate power loss dropping unsynced page-cache frames!
            backend = Arc::new(backend.crash_and_reboot(0xC4A5_0000 + epoch_gen));
        }

        // Final reopen: verify 100% of committed records across all 3 crash generations!
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        for (id, expected) in &committed_all {
            assert_eq!(
                db.get_id(*id).unwrap().as_deref(),
                Some(expected.as_slice()),
                "committed record lost across multi-crash reopen: {id:?}"
            );
        }
    }

    /// Superblock `num_lanes` validation test: reopening a real-file database with
    /// a different `num_lanes` must return `io::ErrorKind::InvalidInput`, never panic.
    #[test]
    fn reopen_with_mismatched_num_lanes_returns_error() {
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_superblock_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let opts4 = KibanOmegaOptions {
                num_lanes: 4,
                ..KibanOmegaOptions::default()
            };
            let db = KibanOmega::open(&dir, opts4).unwrap();
            db.put_new(1, 5.0, 100.0, b"hello").unwrap();
            db.sync_all().unwrap();
        }
        let opts8 = KibanOmegaOptions {
            num_lanes: 8,
            ..KibanOmegaOptions::default()
        };
        let err = match KibanOmega::open(&dir, opts8) {
            Ok(_) => panic!("expected InvalidInput on mismatched num_lanes"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bitemporal_version_chain_survives_crash_and_reopen() {
        use crate::cognitive::{Bitemporal, HybridWeights, TimeTravel};

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions { num_lanes: 2, ..KibanOmegaOptions::default() };
        let e = |i: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 16];
            v[i] = 1.0;
            v
        };
        let bt = |vf: f64, tx: f64| Bitemporal { valid_from: vf, valid_to: f64::INFINITY, tx_time: tx };
        let ids = {
            let db = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
            let mut ids = Vec::new();
            for (text, vf, tx) in [("Alice is CEO", 100.0, 100.0), ("Bob is CEO", 200.0, 250.0), ("Carol is CEO", 150.0, 300.0)] {
                let (id, _) = db
                    .put_memory_bitemporal(3, text, &e(0), &["CEO"], 1e-9, 1.0, tx, Some("ceo"), bt(vf, tx))
                    .unwrap();
                ids.push(id);
            }
            assert!(db
                .put_memory_bitemporal(3, "bad", &e(0), &[], 1e-9, 1.0, 1.0, None, Bitemporal { valid_from: 5.0, valid_to: 4.0, tx_time: 1.0 })
                .is_err(), "inverted validity interval must be rejected");
            db.sync_all().unwrap();
            ids
        };
        let rebooted = Arc::new(backend.crash_and_reboot(0xB17E_4E00));
        let db = KibanOmega::open_with_backend(rebooted, opts).unwrap();
        let current = |tt: TimeTravel| -> Vec<MemoryId> {
            db.search_cognitive_time_travel(3, "CEO", &e(0), 1000.0, 10, HybridWeights::default(), tt)
                .into_iter()
                .filter(|h| !h.superseded)
                .map(|h| h.memory_id)
                .collect()
        };
        assert_eq!(current(TimeTravel::default()), vec![ids[1]], "now: Bob");
        let at = |v: f64, t: Option<f64>| TimeTravel { as_of_valid: Some(v), as_of_tx: t, ..Default::default() };
        assert_eq!(current(at(170.0, None)), vec![ids[2]], "valid 170, full knowledge: Carol");
        assert_eq!(current(at(170.0, Some(260.0))), vec![ids[0]], "valid 170 as known at tx 260: Alice");
        assert_eq!(current(at(220.0, Some(230.0))), vec![ids[0]], "valid 220 as known at tx 230: Alice");
    }

    #[test]
    fn cognitive_reopen_and_crash_preserves_multihop_supersede_temporal_and_abstention() {
        use crate::cognitive::HybridWeights;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };

        // Orthogonal 16-dim semantic basis vectors for deterministic testing
        let basis = |idx: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 16];
            v[idx % 16] = 1.0;
            v
        };

        let (id_city_old, id_city_new, id_hop1, id_hop2) = {
            let db = KibanOmega::open_with_backend(backend.clone(), opts.clone()).unwrap();
            let (id_city_old, _) = db
                .put_memory_cognitive(
                    7,
                    "User currently lives in Tokyo near Shibuya.",
                    &basis(0),
                    &["Tokyo"],
                    1e-5,
                    10.0,
                    100.0,
                    Some("user:city"),
                )
                .unwrap();
            let (id_city_new, _) = db
                .put_memory_cognitive(
                    7,
                    "User relocated permanently to Zurich last week.",
                    &basis(0),
                    &["Zurich"],
                    1e-5,
                    10.0,
                    200.0,
                    Some("user:city"),
                )
                .unwrap();
            let (id_hop1, _) = db
                .put_memory_cognitive(
                    7,
                    "Alice leads engineering for Project Nebula.",
                    &basis(1),
                    &["Alice", "Project Nebula"],
                    1e-5,
                    5.0,
                    150.0,
                    None,
                )
                .unwrap();
            let (id_hop2, tok) = db
                .put_memory_cognitive(
                    7,
                    "Project Nebula deployed its primary cluster in Geneva.",
                    &basis(2),
                    &["Project Nebula", "Geneva"],
                    1e-5,
                    5.0,
                    160.0,
                    None,
                )
                .unwrap();
            let mut cv = CausalTokenVec::default();
            cv.record_token(tok);
            db.sync_all().unwrap();
            let _ = db.output_gate(&cv, || ());
            (id_city_old, id_city_new, id_hop1, id_hop2)
        };

        // Simulate abrupt power-loss crash and reopen from durable WAL frames
        let rebooted = Arc::new(backend.crash_and_reboot(0xC060_1234));
        let db = KibanOmega::open_with_backend(rebooted, opts).unwrap();

        // 1. Knowledge-update superseding: Zurich MUST outrank superseded Tokyo
        let city_hits = db.search_cognitive(
            7,
            "where does the user live city",
            &basis(0),
            250.0,
            5,
            HybridWeights::default(),
        );
        assert_eq!(city_hits[0].memory_id, id_city_new);
        assert!(!city_hits[0].superseded);
        let old_hit = city_hits
            .iter()
            .find(|h| h.memory_id == id_city_old)
            .expect("superseded fact still discoverable with penalty");
        assert!(old_hit.superseded);

        // 2. Multi-hop HippoRAG-2 PPR across reopen: querying "Alice" surfaces hop-2 Geneva
        let hop_hits = db.search_cognitive(
            7,
            "Alice",
            &basis(1),
            250.0,
            5,
            HybridWeights::default(),
        );
        assert_eq!(hop_hits[0].memory_id, id_hop1);
        assert!(
            hop_hits.iter().any(|h| h.memory_id == id_hop2),
            "2-hop memory must be recovered via PPR after crash/reopen: {hop_hits:?}"
        );

        // 3. Calibrated abstention: orthogonal out-of-domain query returns empty
        let w_abs = HybridWeights {
            abstention_threshold: 0.35,
            ..HybridWeights::default()
        };
        let abs_hits = db.search_cognitive(
            7,
            "quantum banana recipe mars",
            &basis(15),
            250.0,
            5,
            w_abs,
        );
        assert!(
            abs_hits.is_empty(),
            "out-of-domain query should abstain, got {abs_hits:?}"
        );
    }

    /// Right after a reopen, a search has to find memories two hops away.
    #[test]
    fn two_hop_memories_are_found_right_after_reopen() {
        use crate::cognitive::HybridWeights;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_cog_reopen_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let emb_a = vec![1.0, 0.0, 0.0, 0.0];
        let emb_b = vec![0.0, 1.0, 0.0, 0.0];
        let id_hop2 = {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            db.put_memory_cognitive(
                9,
                "Elena leads research on Project Solaris.",
                &emb_a,
                &["Elena", "Project Solaris"],
                1e-6,
                5.0,
                100.0,
                None,
            )
            .unwrap();
            let (id2, _) = db
                .put_memory_cognitive(
                    9,
                    "Project Solaris runs its telescope array in Atacama.",
                    &emb_b,
                    &["Project Solaris", "Atacama"],
                    1e-6,
                    5.0,
                    110.0,
                    None,
                )
                .unwrap();
            db.sync_all().unwrap();
            id2
        };

        let db2 = KibanOmega::open(&dir, opts).unwrap();
        let hits = db2.search_cognitive(9, "Elena", &emb_a, 120.0, 5, HybridWeights::default());
        assert!(
            hits.iter().any(|h| h.memory_id == id_hop2),
            "2-hop memory must be immediately retrievable after reopen: {hits:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test: 1,536-dim (6,144 B) and 3,072-dim (12,288 B) cognitive embeddings
    /// and multi-kilobyte raw values persist via multi-frame WAL continuation chunks,
    /// survive reopen bit-exact, support immediate cognitive search, heal torn chunks via
    /// GF(2^8) parity, and recover atomically (all-or-nothing) on truncated large-record tails.
    #[test]
    fn large_1536_and_3072_dim_embeddings_persist_and_reopen_atomically() {
        use crate::cognitive::HybridWeights;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_large_emb_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(5),
            arena_capacity: 512 * 1024,
            ..KibanOmegaOptions::default()
        };

        let make_emb = |dims: usize, hot_idx: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dims];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((i % 17) as f32) * 0.001;
            }
            v[hot_idx] = 10.0;
            v
        };
        let emb_1536_a = make_emb(1536, 42);
        let emb_1536_b = make_emb(1536, 999);
        let emb_3072_a = make_emb(3072, 123);
        let emb_3072_b = make_emb(3072, 2500);
        let large_blob: Vec<u8> = (0..32_768usize).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();

        let (id_1536_a, id_3072_a, id_blob) = {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            let mut causal = CausalTokenVec::bottom();

            let (id_1536_a, t1) = db
                .put_memory_cognitive(
                    1,
                    "OpenAI text-embedding-3-small 1536-dim architecture note for vector indexing.",
                    &emb_1536_a,
                    &["VectorIndex", "OpenAI"],
                    1e-6,
                    10.0,
                    100.0,
                    None,
                )
                .unwrap();
            causal.record_token(t1);
            let (_, t2) = db
                .put_memory_cognitive(
                    1,
                    "Unrelated gardening memo about tomatoes and basil.",
                    &emb_1536_b,
                    &["Garden"],
                    1e-6,
                    5.0,
                    101.0,
                    None,
                )
                .unwrap();
            causal.record_token(t2);

            let (id_3072_a, t3) = db
                .put_memory_cognitive(
                    2,
                    "OpenAI text-embedding-3-large 3072-dim storage engine durability specification.",
                    &emb_3072_a,
                    &["Durability", "WAL"],
                    1e-6,
                    10.0,
                    200.0,
                    None,
                )
                .unwrap();
            causal.record_token(t3);
            let (_, t4) = db
                .put_memory_cognitive(
                    2,
                    "Unrelated recipe for sourdough pancakes.",
                    &emb_3072_b,
                    &["Kitchen"],
                    1e-6,
                    5.0,
                    201.0,
                    None,
                )
                .unwrap();
            causal.record_token(t4);

            let (id_blob, t5) = db.put_new(3, 8.0, 300.0, &large_blob).unwrap();
            causal.record_token(t5);

            db.sync_all().unwrap();
            let (ok, _) = db.output_gate(&causal, || true);
            assert!(ok);
            (id_1536_a, id_3072_a, id_blob)
        };

        // Reopen from disk and verify exact round-trip + cognitive search!
        {
            let db = KibanOmega::open(&dir, opts.clone()).unwrap();
            assert_eq!(
                db.get_id(id_1536_a).unwrap().as_deref(),
                Some(b"OpenAI text-embedding-3-small 1536-dim architecture note for vector indexing.".as_slice())
            );
            assert_eq!(
                db.get_id(id_3072_a).unwrap().as_deref(),
                Some(b"OpenAI text-embedding-3-large 3072-dim storage engine durability specification.".as_slice())
            );
            assert_eq!(db.get_id(id_blob).unwrap().as_deref(), Some(large_blob.as_slice()));

            let hits_1536 = db.search_cognitive(
                1,
                "vector indexing architecture",
                &emb_1536_a,
                150.0,
                5,
                HybridWeights::default(),
            );
            assert!(!hits_1536.is_empty());
            assert_eq!(hits_1536[0].memory_id, id_1536_a);

            let hits_3072 = db.search_cognitive(
                2,
                "durability specification WAL",
                &emb_3072_a,
                250.0,
                5,
                HybridWeights::default(),
            );
            assert!(!hits_3072.is_empty());
            assert_eq!(hits_3072[0].memory_id, id_3072_a);
        }
        let _ = std::fs::remove_dir_all(&dir);

        // Also verify GF(2^8) parity healing + atomic all-or-nothing crash recovery
        // on a multi-frame large record over SimBackend.
        let sim = Arc::new(SimBackend::new(2));
        let sim_opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            ..KibanOmegaOptions::default()
        };
        let (small_id, large_id) = {
            let db = KibanOmega::open_with_backend(Arc::clone(&sim), sim_opts.clone()).unwrap();
            let (s_id, _) = db.put_new(0, 5.0, 10.0, b"baseline_before_large").unwrap();
            let (l_id, _) = db.put_new(0, 6.0, 20.0, &large_blob).unwrap();
            db.sync_all().unwrap();
            (s_id, l_id)
        };

        // 1. Corrupt a middle chunk of the large record -> parity heals it completely!
        let crashed_heal = Arc::new(sim.crash_and_reboot(0x1536_3072));
        assert!(crashed_heal.inject_durable_sector_tear(0, 2, 0, false));
        let db_healed = KibanOmega::open_with_backend(crashed_heal, sim_opts.clone()).unwrap();
        assert_eq!(db_healed.frames_healed_on_open(), 1);
        assert_eq!(db_healed.get_id(small_id).unwrap().as_deref(), Some(b"baseline_before_large".as_slice()));
        assert_eq!(db_healed.get_id(large_id).unwrap().as_deref(), Some(large_blob.as_slice()));

        // 2. Corrupt the final chunk WITHOUT parity healing -> large record is discarded
        //    atomically while the baseline record before it remains 100% intact!
        let crashed_atomic = Arc::new(sim.crash_and_reboot(0xA704_1C00));
        let last_idx = crate::wal::StorageBackend::lane_frame_count(crashed_atomic.as_ref(), 0).unwrap() - 1;
        assert!(crashed_atomic.inject_durable_sector_tear(0, last_idx, 0, false));
        let rec = WalEngine::recover(crashed_atomic.as_ref(), 2, 512 * 1024, false).unwrap();
        assert_eq!(
            rec.state.manifold.get(small_id).unwrap(),
            Some(b"baseline_before_large".as_slice())
        );
        assert_eq!(rec.state.live_count, 1, "only baseline record should survive incomplete large-record tail");
        assert!(
            !matches!(rec.state.manifold.get(large_id), Ok(Some(_))),
            "incomplete multi-frame record must be discarded atomically on recovery"
        );
    }

    /// Regression test: records exceeding `MAX_RECORD_BYTES` (16 MiB) return
    /// `Err(ErrorKind::InvalidInput)` cleanly with zero panic and zero state mutation.
    #[test]
    fn oversized_record_returns_clean_error_without_mutating_state() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();

        let (base_id, _) = db.put_new(0, 5.0, 100.0, b"baseline_value").unwrap();
        db.put_key(1, b"k0", b"v0").unwrap();
        db.sync_all().unwrap();

        let snap_before = db.snapshot();
        let frontier_before = db.wal().durable_frontier();
        let live_before = db.wal().total_live_count();

        let oversized = vec![0xABu8; super::MAX_RECORD_BYTES + 1024];

        let err_new = db.put_new(0, 10.0, 200.0, &oversized).unwrap_err();
        assert_eq!(err_new.kind(), std::io::ErrorKind::InvalidInput);

        let err_key = db.put_key(1, b"too_big", &oversized).unwrap_err();
        assert_eq!(err_key.kind(), std::io::ErrorKind::InvalidInput);

        // Verify ZERO state mutation after rejected oversized writes.
        let snap_after = db.snapshot();
        assert_eq!(db.wal().total_live_count(), live_before);
        assert_eq!(snap_after.live_keys, snap_before.live_keys);
        assert_eq!(snap_after.stamp, snap_before.stamp);
        assert_eq!(snap_after.lthash, snap_before.lthash);
        assert_eq!(snap_after.syndrome, snap_before.syndrome);
        assert_eq!(db.wal().durable_frontier(), frontier_before);
        assert!(db.get_key(b"too_big").is_none());
        assert_eq!(db.get_id(base_id).unwrap().as_deref(), Some(b"baseline_value".as_slice()));
    }

    /// Regression test: 4 concurrent foreground writer threads hammering `put_new` while a
    /// compactor thread repeatedly runs `compact_cold_records()` must NEVER lose a single
    /// acknowledged write (across compaction AND reopen) and must keep every durability
    /// position and token strictly monotonic!
    #[test]
    fn concurrent_writes_during_compact_cold_records_never_lose_acknowledged_writes_and_keep_tokens_monotonic() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_concurrent_compact_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let corpus: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                format!(
                    "Concurrent compaction stress record #{i}: validating RwLock compaction barrier \
                     and strictly monotonic durability positions across repeated atomic WAL swaps."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));

        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: 256 * 1024,
            enable_dedup: true,
            lang_codec: Some(codec.clone()),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let all_written: Vec<(MemoryId, Vec<u8>)> = {
            let db = Arc::new(KibanOmega::open(&dir, opts.clone()).unwrap());

            // Seed a pre-compaction token and verify it stays valid across all compactions.
            let mut pre_causal = CausalTokenVec::bottom();
            let mut initial_records = Vec::new();
            for lane in 0..4u32 {
                let val = format!(
                    "Pre-compaction seed record for lane {lane}: validating RwLock compaction barrier \
                     and strictly monotonic durability positions across repeated atomic WAL swaps."
                )
                .into_bytes();
                let (id, tok) = db.put_new(lane, 1.0, 10.0 + lane as f64, &val).unwrap();
                pre_causal.record_token(tok);
                initial_records.push((id, val));
            }
            let (ok, _) = db.output_gate(&pre_causal, || true);
            assert!(ok);

            let stop_compactor = Arc::new(AtomicBool::new(false));
            let db_comp = Arc::clone(&db);
            let stop_c = Arc::clone(&stop_compactor);
            let codec_c = codec.clone();
            let compactor = std::thread::spawn(move || {
                let mut prev_frontier = db_comp.wal().durable_frontier();
                let mut compactions = 0usize;
                while !stop_c.load(Ordering::Acquire) || compactions < 5 {
                    let _ = db_comp
                        .wal()
                        .compact_cold_records(Some(&codec_c), None)
                        .unwrap();
                    let cur_frontier = db_comp.wal().durable_frontier();
                    for lane in 0..cur_frontier.lane_lsns.len() {
                        assert!(
                            cur_frontier.lane_lsns[lane] >= prev_frontier.lane_lsns[lane],
                            "durable_lsn regressed on lane {lane}: {} < {}",
                            cur_frontier.lane_lsns[lane],
                            prev_frontier.lane_lsns[lane]
                        );
                    }
                    prev_frontier = cur_frontier;
                    compactions += 1;
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::yield_now();
                }
                compactions
            });

            let mut writer_handles = Vec::new();
            for tid in 0..4u32 {
                let db_w = Arc::clone(&db);
                writer_handles.push(std::thread::spawn(move || {
                    let mut mine: Vec<(MemoryId, Vec<u8>)> = Vec::with_capacity(150);
                    let mut prev_lsn = 0u64;
                    let mut causal = CausalTokenVec::bottom();
                    for step in 0..150u32 {
                        let val = format!(
                            "Writer {tid} step {step:03}: validating RwLock compaction barrier \
                             and strictly monotonic durability positions across repeated atomic WAL swaps."
                        )
                        .into_bytes();
                        let (id, tok) = db_w
                            .put_new(tid, 2.0 + step as f64, 100.0 + step as f64, &val)
                            .unwrap();
                        assert_eq!(tok.lane_id, tid as u16);
                        assert!(
                            tok.lsn > prev_lsn,
                            "non-monotonic token on lane {tid}: {} <= {}",
                            tok.lsn,
                            prev_lsn
                        );
                        prev_lsn = tok.lsn;
                        causal.record_token(tok);
                        mine.push((id, val));
                    }
                    let (ok, _) = db_w.output_gate(&causal, || true);
                    assert!(ok);
                    mine
                }));
            }

            let mut combined = initial_records;
            for h in writer_handles {
                combined.extend(h.join().unwrap());
            }
            stop_compactor.store(true, Ordering::Release);
            let compactions = compactor.join().unwrap();
            assert!(compactions >= 1, "compactor must have executed at least once");

            // Pre-compaction token MUST still satisfy output_gate immediately after compactions!
            let (pre_ok, pre_stats) = db.output_gate(&pre_causal, || true);
            assert!(pre_ok && pre_stats.was_already_durable);

            db.sync_all().unwrap();
            for (id, expected) in &combined {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "in-memory mismatch after concurrent compaction for {id:?}"
                );
            }
            combined
        };

        // Reopen from disk and assert EVERY SINGLE acknowledged write survived!
        {
            let db = KibanOmega::open(&dir, opts).unwrap();
            for (id, expected) in &all_written {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice()),
                    "reopen lost acknowledged write {id:?} after concurrent compaction"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_cognitive_kernel_feedback_improves_subsequent_recall() {
        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 7u32;

        let normalize = |mut v: Vec<f32>| -> Vec<f32> {
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 0.0 {
                for x in &mut v {
                    *x /= n;
                }
            }
            v
        };

        // Query points along axis 0; doc A leans slightly more along axis 0 + axis 1,
        // doc B leans along axis 0 + axis 2 with slightly lower initial cosine to q.
        let mut q = vec![0.0f32; 16];
        q[0] = 1.0;

        let mut vec_a = vec![0.0f32; 16];
        vec_a[0] = 0.85;
        vec_a[1] = 0.52;
        let vec_a = normalize(vec_a);

        let mut vec_b = vec![0.0f32; 16];
        vec_b[0] = 0.80;
        vec_b[2] = 0.60;
        let vec_b = normalize(vec_b);

        let mut vec_c = vec![0.0f32; 16];
        vec_c[3] = 1.0;

        let (id_a, _) = db
            .put_memory_cognitive(agent, "storage engine metrics alpha", &vec_a, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();
        let (id_b, _) = db
            .put_memory_cognitive(agent, "storage engine metrics beta", &vec_b, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();
        let (_id_c, _) = db
            .put_memory_cognitive(agent, "unrelated culinary recipe", &vec_c, &[], 1e-9, 1.0, 100.0, None)
            .unwrap();

        let sem_only = HybridWeights {
            semantic: 1.0,
            lexical: 0.0,
            graph: 0.0,
            temporal: 0.0,
            ..Default::default()
        };

        // Before feedback: doc A has higher cosine to q than doc B.
        let before = db.search_cognitive(agent, "", &q, 100.0, 3, sem_only);
        assert_eq!(before[0].memory_id, id_a, "expected doc A first before feedback");
        assert_eq!(before[1].memory_id, id_b, "expected doc B second before feedback");

        // Record contrastive feedback: user cited doc B and ignored doc A.
        assert!(db.record_cognitive_feedback(agent, 1, &q, &[id_b], &[id_a]));

        // After feedback: warped query shifts toward (vec_b - vec_a), promoting doc B to #1.
        let after = db.search_cognitive(agent, "", &q, 100.0, 3, sem_only);
        assert_eq!(
            after[0].memory_id, id_b,
            "expected kernel feedback to promote doc B above doc A: {after:?}"
        );
    }

    #[test]
    fn e2e_cognitive_session_burst_and_typed_coverage() {
        use crate::retrieval::session_burst::DEFAULT_SESSION_GAP_SECS;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 11u32;

        let make_typed = |people: &[&str]| -> HashMap<String, Vec<String>> {
            let mut m = HashMap::new();
            m.insert(
                "person".to_string(),
                people.iter().map(|s| s.to_string()).collect(),
            );
            m
        };

        let mut emb = vec![0.0f32; 16];
        emb[0] = 1.0;

        // Internal Slack burst (two messages 120s apart): msg1 matches query, msg2 is a
        // chronological follow-up that does NOT repeat the query term "compaction".
        let (burst_m1, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Internal compaction incident triaged on primary shard",
                &emb,
                &[],
                1e-9,
                1.0,
                1_000.0,
                None,
                "#eng-storage",
                "slack",
                false,
                make_typed(&["alice"]),
                vec!["alice".into()],
            )
            .unwrap();
        let (burst_m2, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Root cause confirmed: ring buffer watermark drifted by 4MB",
                &[0.0f32; 16],
                &[],
                1e-9,
                1.0,
                1_120.0,
                None,
                "#eng-storage",
                "slack",
                false,
                HashMap::new(),
                vec!["bob".into()],
            )
            .unwrap();

        // External decoy with strong lexical & semantic overlap to "compaction".
        let (ext_decoy, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "External vendor compaction compaction compaction announcement",
                &emb,
                &[],
                1e-9,
                1.0,
                1_050.0,
                None,
                "#vendor-ext",
                "slack",
                true,
                make_typed(&["mallory"]),
                vec!["mallory".into()],
            )
            .unwrap();

        // Additional internal records covering distinct typed person entities ("carol", "dave")
        // plus a duplicate-"alice" record to prove typed coverage prefers distinct entities.
        let (doc_alice_dup, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction tuning notes and compaction benchmarks by alice",
                &emb,
                &[],
                1e-9,
                1.0,
                1_200.0,
                None,
                "doc-1",
                "doc",
                false,
                make_typed(&["alice"]),
                vec!["alice".into()],
            )
            .unwrap();
        let (doc_carol, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction verification report signed off by carol",
                &emb,
                &[],
                1e-9,
                1.0,
                1_210.0,
                None,
                "doc-2",
                "doc",
                false,
                make_typed(&["carol"]),
                vec!["carol".into()],
            )
            .unwrap();
        let (doc_dave, _) = db
            .put_memory_cognitive_with_context(
                agent,
                "Compaction capacity projection prepared by dave",
                &emb,
                &[],
                1e-9,
                1.0,
                1_220.0,
                None,
                "doc-3",
                "doc",
                false,
                make_typed(&["dave"]),
                vec!["dave".into()],
            )
            .unwrap();

        let coverage_cfg = TypedCoverageConfig {
            pool_size: 20,
            prefix_k: 3,
            target_entity_type: Some("person".to_string()),
            ..Default::default()
        };

        let hits = db.search_cognitive_sessions(
            agent,
            "compaction",
            &emb,
            2_000.0,
            6,
            HybridWeights::default(),
            &coverage_cfg,
            false,
            DEFAULT_SESSION_GAP_SECS,
        );

        let ids: Vec<MemoryId> = hits.iter().map(|h| h.memory_id).collect();
        assert!(ids.len() >= 5, "expected at least 5 hits, got {ids:?}");

        // 1. External decoy must be demoted behind all internal hits.
        let ext_pos = ids.iter().position(|&id| id == ext_decoy);
        let internal_ids = [burst_m1, burst_m2, doc_alice_dup, doc_carol, doc_dave];
        for internal in internal_ids {
            let pos = ids
                .iter()
                .position(|&id| id == internal)
                .unwrap_or_else(|| panic!("missing internal hit {internal:?} in {ids:?}"));
            if let Some(ep) = ext_pos {
                assert!(
                    pos < ep,
                    "internal hit {internal:?} (pos {pos}) must rank before external decoy (pos {ep})"
                );
            }
        }

        // 2. Typed coverage prefix (top 3) must cover 3 distinct people: alice (via burst_m1 or doc_alice_dup), carol, and dave.
        let prefix = &ids[..3];
        assert!(prefix.contains(&doc_carol), "prefix {prefix:?} must cover carol");
        assert!(prefix.contains(&doc_dave), "prefix {prefix:?} must cover dave");
        assert!(
            prefix.contains(&burst_m1) || prefix.contains(&doc_alice_dup),
            "prefix {prefix:?} must cover alice"
        );

        // 3. Chronological burst follow-up (burst_m2) must be pulled in via session expansion!
        assert!(
            ids.contains(&burst_m2),
            "chronological burst follow-up {burst_m2:?} must be retrieved: {ids:?}"
        );
    }

    #[test]
    fn e2e_cognitive_anchor_verify_two_stage_abstention() {
        use crate::retrieval::PredicateRule;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 19u32;

        let mut schema = ConstraintSchema::with_default_stopwords();
        schema
            .role_directory
            .insert("alice".to_string(), "Staff Engineer".to_string());
        schema
            .role_directory
            .insert("bob".to_string(), "Engineering Lead".to_string());
        schema
            .role_directory
            .insert("carol".to_string(), "QA Specialist".to_string());
        schema
            .excluded_role_kinds
            .push("meeting_transcript".to_string());
        schema.predicates.push(PredicateRule::new(
            "reverted",
            vec!["reverted".to_string(), "rolled back".to_string()],
            vec![vec!["reverted".to_string(), "rollback".to_string()]],
        ));
        db.set_cognitive_constraint_schema(agent, schema);

        let mut review_emb = vec![0.0f32; 16];
        review_emb[0] = 1.0;

        // Code review: alice (opener) + bob (Engineering Lead reviewer). Carol did NOT review!
        db.put_memory_cognitive_with_context(
            agent,
            "Code review for storage compaction scheduler and WAL durability guarantees.",
            &review_emb,
            &[],
            1e-9,
            1.0,
            1_000.0,
            None,
            "pr-42",
            "code_review",
            false,
            HashMap::new(),
            vec!["alice".into(), "bob".into()],
        )
        .unwrap();

        // Meeting transcript mentioning carol — must be excluded from role verification!
        db.put_memory_cognitive_with_context(
            agent,
            "Weekly sync attendees alice bob carol discussed storage compaction scheduler.",
            &review_emb,
            &[],
            1e-9,
            1.0,
            1_050.0,
            None,
            "sync-1",
            "meeting_transcript",
            false,
            HashMap::new(),
            vec!["alice".into(), "bob".into(), "carol".into()],
        )
        .unwrap();

        // 1. Supported query (Engineering Lead = bob reviewed pr-42) -> Answer!
        let ok = db.search_cognitive_with_abstention(
            agent,
            "What did the Engineering Lead say about the compaction scheduler?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert_eq!(ok.decision, AbstentionDecision::Answer);
        assert!(ok.max_cosine >= 0.99, "expected high cosine, got {}", ok.max_cosine);
        assert!(ok.verification.as_ref().is_some_and(|v| v.supported));

        // 2. Role-swapped unanswerable (QA Specialist = carol only appeared in excluded meeting_transcript)
        //    Even with max_cosine ~= 1.0, Stage-2 MUST abstain with UnsatisfiedConstraint!
        let swapped = db.search_cognitive_with_abstention(
            agent,
            "What did the QA Specialist say about the compaction scheduler?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert!(swapped.max_cosine >= 0.99);
        assert_eq!(
            swapped.decision,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
        );

        // 3. Unsatisfied predicate ("reverted") with high cosine -> UnsatisfiedConstraint!
        let bad_pred = db.search_cognitive_with_abstention(
            agent,
            "Why was the compaction scheduler reverted?",
            &review_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert!(bad_pred.max_cosine >= 0.99);
        assert_eq!(
            bad_pred.decision,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint)
        );

        // 4. Cross-workspace OOD-A query (orthogonal embedding) -> LowSemanticSimilarity!
        let mut ood_emb = vec![0.0f32; 16];
        ood_emb[15] = 1.0;
        let ood = db.search_cognitive_with_abstention(
            agent,
            "What is the weather in Tokyo?",
            &ood_emb,
            2_000.0,
            5,
            HybridWeights::default(),
            0.5,
        );
        assert_eq!(
            ood.decision,
            AbstentionDecision::Abstain(Reason::LowSemanticSimilarity)
        );
    }

    #[test]
    fn e2e_cognitive_hyperbolic_insert_and_abstraction_zoom() {
        use crate::cognitive::Bitemporal;

        let backend = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: false,
            arena_capacity: 256 * 1024,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        let agent = 27u32;

        // Distinct unit tangent directions in R^16
        let mut dir_security = vec![0.0f32; 16];
        dir_security[0] = 1.0;
        let mut dir_storage = vec![0.0f32; 16];
        dir_storage[1] = 1.0;

        // Core abstract rules near the hyperboloid origin (radius ~0.35 - 0.45)
        let (core_sec, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Core Rule: Never expose raw credentials in logs or telemetry.",
                &dir_security,
                Some(0.35),
                &["security", "credentials"],
                1e-9,
                10.0,
                1_000.0,
                Some("rule:security:credentials"),
                Bitemporal::point(1_000.0),
            )
            .unwrap();
        let (core_stor, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Core Rule: Every WAL write must pass CRC32C and parity verification.",
                &dir_storage,
                Some(0.45),
                &["wal", "crc32c"],
                1e-9,
                10.0,
                1_005.0,
                Some("rule:storage:wal"),
                Bitemporal::point(1_005.0),
            )
            .unwrap();

        // Specific leaf episodes near the boundary (radius ~2.7 - 3.0)
        let mut dir_sec_leaf = vec![0.0f32; 16];
        dir_sec_leaf[0] = 0.96;
        dir_sec_leaf[2] = 0.28;
        let (leaf_sec, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Episode #412: Scrubbed leaked API token from staging ingress log on 2026-10-03.",
                &dir_sec_leaf,
                Some(2.8),
                &["security", "ingress"],
                1e-5,
                2.0,
                1_100.0,
                None,
                Bitemporal::point(1_100.0),
            )
            .unwrap();

        let mut dir_stor_leaf = vec![0.0f32; 16];
        dir_stor_leaf[1] = 0.96;
        dir_stor_leaf[3] = 0.28;
        let (leaf_stor, _) = db
            .put_memory_cognitive_hyperbolic(
                agent,
                "Episode #419: Recovered torn 512B sector in lane 1 frame 7 via GF(2^8) parity.",
                &dir_stor_leaf,
                Some(2.9),
                &["wal", "parity"],
                1e-5,
                2.0,
                1_120.0,
                None,
                Bitemporal::point(1_120.0),
            )
            .unwrap();

        // 1. Full nearest-neighbor hyperbolic recall near the security leaf
        let nn_leaf = db.search_cognitive_hyperbolic(
            agent,
            &dir_sec_leaf,
            Some(2.8),
            None,
            None,
            4,
            16,
        );
        assert_eq!(nn_leaf.len(), 4);
        assert_eq!(nn_leaf[0].memory_id, leaf_sec);
        assert!(nn_leaf[0].distance < 1e-2, "expected ~0 distance, got {}", nn_leaf[0].distance);
        assert!((nn_leaf[0].radius - 2.8).abs() < 1e-2);
        // Verify full 128-bit MemoryId round-trips through WAL storage
        let payload = db.get_id(nn_leaf[0].memory_id).unwrap().unwrap();
        assert!(std::str::from_utf8(&payload).unwrap().contains("Episode #412"));

        // 2. Abstraction zoom to CORE rules (min_radius=0.0, max_radius=1.0)
        //    Even when querying from the leaf's direction & radius, only core rules are returned
        //    and the security core rule ranks first!
        let core_only = db.search_cognitive_hyperbolic(
            agent,
            &dir_sec_leaf,
            Some(2.8),
            Some(0.0),
            Some(1.0),
            10,
            16,
        );
        assert_eq!(core_only.len(), 2, "expected only 2 core rules, got {core_only:?}");
        assert_eq!(core_only[0].memory_id, core_sec);
        assert_eq!(core_only[1].memory_id, core_stor);
        for h in &core_only {
            assert!(h.radius <= 1.0, "core hit radius out of band: {}", h.radius);
        }

        // 3. Abstraction zoom to LEAF episodes (min_radius=2.0, max_radius=4.0)
        //    Even when querying from the storage core direction & radius, only leaf episodes are
        //    returned and the storage leaf episode ranks first!
        let leaves_only = db.search_cognitive_hyperbolic(
            agent,
            &dir_storage,
            Some(0.4),
            Some(2.0),
            Some(4.0),
            10,
            16,
        );
        assert_eq!(leaves_only.len(), 2, "expected only 2 leaf episodes, got {leaves_only:?}");
        assert_eq!(leaves_only[0].memory_id, leaf_stor);
        assert_eq!(leaves_only[1].memory_id, leaf_sec);
        for h in &leaves_only {
            assert!(
                (2.0..=4.0).contains(&h.radius),
                "leaf hit radius out of band: {}",
                h.radius
            );
        }
    }

    struct DbFaultBackend {
        inner: Arc<SimBackend>,
        fail_sync: std::sync::atomic::AtomicBool,
        fail_truncate: std::sync::atomic::AtomicBool,
        fail_replace: std::sync::atomic::AtomicBool,
        pause_replace: std::sync::Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    }

    impl DbFaultBackend {
        fn new(inner: Arc<SimBackend>) -> Self {
            Self {
                inner,
                fail_sync: std::sync::atomic::AtomicBool::new(false),
                fail_truncate: std::sync::atomic::AtomicBool::new(false),
                fail_replace: std::sync::atomic::AtomicBool::new(false),
                pause_replace: std::sync::Mutex::new(None),
            }
        }
    }

    impl crate::wal::StorageBackend for DbFaultBackend {
        fn write_frame(
            &self,
            lane_id: u16,
            frame_idx: u64,
            frame: &[u8; crate::wal::FRAME_SIZE],
        ) -> std::io::Result<()> {
            self.inner.write_frame(lane_id, frame_idx, frame)
        }

        fn fdatasync_lane(&self, lane_id: u16) -> std::io::Result<()> {
            if self.fail_sync.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(std::io::Error::other(
                    "injected db fdatasync error",
                ));
            }
            self.inner.fdatasync_lane(lane_id)
        }

        fn read_frame(
            &self,
            lane_id: u16,
            frame_idx: u64,
            out: &mut [u8; crate::wal::FRAME_SIZE],
        ) -> std::io::Result<bool> {
            self.inner.read_frame(lane_id, frame_idx, out)
        }

        fn lane_frame_count(&self, lane_id: u16) -> std::io::Result<u64> {
            self.inner.lane_frame_count(lane_id)
        }

        fn write_parity_frame(
            &self,
            lane_id: u16,
            stripe_id: u64,
            frame: &[u8; crate::wal::FRAME_SIZE],
        ) -> std::io::Result<()> {
            self.inner.write_parity_frame(lane_id, stripe_id, frame)
        }

        fn fdatasync_parity(&self, lane_id: u16) -> std::io::Result<()> {
            self.inner.fdatasync_parity(lane_id)
        }

        fn read_parity_frame(
            &self,
            lane_id: u16,
            stripe_id: u64,
            out: &mut [u8; crate::wal::FRAME_SIZE],
        ) -> std::io::Result<bool> {
            self.inner.read_parity_frame(lane_id, stripe_id, out)
        }

        fn truncate_lane(
            &self,
            lane_id: u16,
            data_frames: u64,
            parity_frames: u64,
        ) -> std::io::Result<()> {
            if self.fail_truncate.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(std::io::Error::other(
                    "injected db truncate error",
                ));
            }
            self.inner.truncate_lane(lane_id, data_frames, parity_frames)
        }

        fn replace_lane_atomic(
            &self,
            lane_id: u16,
            data_frames: &[[u8; crate::wal::FRAME_SIZE]],
            parity_frames: &[[u8; crate::wal::FRAME_SIZE]],
        ) -> std::io::Result<()> {
            if let Some((entered_tx, release_rx)) = self.pause_replace.lock().unwrap().take() {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
            }
            if self.fail_replace.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(std::io::Error::other(
                    "injected replace_lane_atomic error",
                ));
            }
            self.inner
                .replace_lane_atomic(lane_id, data_frames, parity_frames)
        }
    }

    #[test]
    fn open_with_backend_propagates_repair_sync_and_truncate_errors() {
        use std::sync::atomic::Ordering;
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            arena_capacity: 64 * 1024,
            ..KibanOmegaOptions::default()
        };
        let sim = Arc::new(SimBackend::new(2));
        {
            let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
            for i in 0..4u32 {
                db.put_new(0, 1.0 + i as f64, 100.0 + i as f64, &[42u8; 128])
                    .unwrap();
            }
            db.sync_all().unwrap();
        }
        let crashed = Arc::new(sim.crash_and_reboot(0xBEEF));
        assert!(crashed.inject_durable_sector_tear(0, 0, 0, false));
        let pre = WalEngine::recover(crashed.as_ref(), 2, 64 * 1024, true).unwrap();
        assert_eq!(pre.repaired_frames.len(), 1);

        // 1. Repair fdatasync error must fail open_with_backend.
        let faulty_sync = Arc::new(DbFaultBackend::new(Arc::clone(&crashed)));
        faulty_sync.fail_sync.store(true, Ordering::SeqCst);
        let err = match KibanOmega::open_with_backend(faulty_sync, opts.clone()) {
            Ok(_) => panic!("expected repair fdatasync error on open_with_backend"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("fdatasync"), "unexpected error: {err}");

        // 2. Tail truncate error must fail open_with_backend.
        let faulty_trunc = Arc::new(DbFaultBackend::new(crashed));
        faulty_trunc.fail_truncate.store(true, Ordering::SeqCst);
        let err = match KibanOmega::open_with_backend(faulty_trunc, opts) {
            Ok(_) => panic!("expected tail truncate error on open_with_backend"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("truncate"), "unexpected error: {err}");
    }

    #[test]
    fn try_compact_propagates_sync_and_replace_errors() {
        use std::sync::atomic::Ordering;
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let corpus: Vec<Vec<u8>> = (0..16)
            .map(|i| {
                format!(
                    "Compaction failure test payload #{i}: highly compressible repeated text repeated text repeated text."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            arena_capacity: 64 * 1024,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let sim = Arc::new(SimBackend::new(2));
        let faulty = Arc::new(DbFaultBackend::new(Arc::clone(&sim)));
        let db = KibanOmega::open_with_backend(Arc::clone(&faulty), opts.clone()).unwrap();
        let mut minted = Vec::new();
        for (i, payload) in corpus.iter().enumerate() {
            let (id, _) = db
                .put_new((i % 2) as u32, 1.0 + i as f64, 100.0 + i as f64, payload)
                .unwrap();
            minted.push((id, payload.clone()));
        }

        // 1. Sync failure on dirty buffered frames in compact Phase 0 must return Err.
        faulty.fail_sync.store(true, Ordering::SeqCst);
        let err = db.try_compact().unwrap_err();
        assert!(err.to_string().contains("fdatasync"), "unexpected error: {err}");
        faulty.fail_sync.store(false, Ordering::SeqCst);
        db.sync_all().unwrap();

        // 2. replace_lane_atomic failure must return Err instead of swallowing to Ok(0).
        faulty.fail_replace.store(true, Ordering::SeqCst);
        let err = db.try_compact().unwrap_err();
        assert!(err.to_string().contains("replace_lane_atomic"), "unexpected error: {err}");
        faulty.fail_replace.store(false, Ordering::SeqCst);

        // Live reads stay intact, and reopening from the untouched on-disk WAL recovers every value.
        for (id, expected) in &minted {
            assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(expected.as_slice()));
        }
        let reopened = KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xFA11)), opts).unwrap();
        for (id, expected) in &minted {
            assert_eq!(
                reopened.get_id(*id).unwrap().as_deref(),
                Some(expected.as_slice())
            );
        }
    }

    #[test]
    fn ordered_and_id_reads_proceed_while_cold_compaction_blocks_in_wal_replace() {
        use std::sync::mpsc;
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let corpus: Vec<Vec<u8>> = (0..16)
            .map(|i| {
                format!(
                    "Foreground read stall regression #{i}: repeated compressible payload repeated compressible payload."
                )
                .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            enable_parity: true,
            arena_capacity: 64 * 1024,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let sim = Arc::new(SimBackend::new(2));
        let faulty = Arc::new(DbFaultBackend::new(sim));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&faulty), opts).unwrap());

        let mut ids = Vec::new();
        for (i, payload) in corpus.iter().enumerate() {
            let (id, _) = db
                .put_new((i % 2) as u32, 1.0 + i as f64, 100.0 + i as f64, payload)
                .unwrap();
            db.put_key((i % 2) as u16, format!("ord:{i:02}").as_bytes(), payload)
                .unwrap();
            ids.push((id, payload.clone()));
        }
        db.sync_all().unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *faulty.pause_replace.lock().unwrap() = Some((entered_tx, release_rx));

        let db_compact = Arc::clone(&db);
        let compact_handle = std::thread::spawn(move || db_compact.try_compact());

        // Wait until try_compact() is paused inside replace_lane_atomic.
        entered_rx
            .recv_timeout(HANG)
            .expect("compaction never entered replace_lane_atomic");

        // All ordered reads, batch reads, ID reads, and crystal reads must complete
        // immediately without blocking on compaction!
        let db_reader = Arc::clone(&db);
        let ids_copy = ids.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let reader_handle = std::thread::spawn(move || {
            for (i, (_, expected)) in ids_copy.iter().enumerate() {
                let k = format!("ord:{i:02}");
                assert_eq!(
                    db_reader.get_key(k.as_bytes()).as_deref(),
                    Some(expected.as_slice())
                );
            }
            let batch_keys: Vec<Vec<u8>> =
                (0..corpus.len()).map(|i| format!("ord:{i:02}").into_bytes()).collect();
            let batch_refs: Vec<&[u8]> = batch_keys.iter().map(Vec::as_slice).collect();
            let got_batch = db_reader.get_batch_pipelined(&batch_refs);
            for (i, got) in got_batch.iter().enumerate() {
                assert_eq!(got.as_deref(), Some(ids_copy[i].1.as_slice()));
            }
            for (id, expected) in &ids_copy {
                assert_eq!(
                    db_reader.get_id(*id).unwrap().as_deref(),
                    Some(expected.as_slice())
                );
            }
            assert!(!db_reader.top_important(0, 5).is_empty());
            assert!(!db_reader.recent_for_agent(0, 5).is_empty());
            done_tx.send(()).unwrap();
        });

        done_rx
            .recv_timeout(HANG)
            .expect("foreground reads stalled behind replace_lane_atomic");
        reader_handle.join().unwrap();

        release_tx.send(()).unwrap();
        let rep = compact_handle.join().unwrap().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert!(rep.cold_compressed_records > 0);
    }

    #[test]
    fn concurrent_put_key_during_unlocked_ordered_rebuild_preserves_latest_values() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use super::CompressionPolicy;
        use crate::compress::LangCodec;

        let corpus: Vec<Vec<u8>> = (0..16)
            .map(|i| {
                format!("Concurrent ordered rebuild payload #{i}: repeated compressible text.")
                    .into_bytes()
            })
            .collect();
        let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            enable_parity: true,
            arena_capacity: 256 * 1024,
            lang_codec: Some(codec),
            compression_policy: CompressionPolicy::HotRawColdRans,
            ..KibanOmegaOptions::default()
        };

        let sim = Arc::new(SimBackend::new(4));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap());

        // Seed keys that will be repeatedly overwritten during concurrent rebuilds.
        let base_keys = 256usize;
        for i in 0..base_keys {
            db.put_key(
                (i % 4) as u16,
                format!("hot:{i:04}").as_bytes(),
                b"v0000_compressible_baseline_text",
            )
            .unwrap();
        }
        db.sync_all().unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::new();
        for tid in 0..4usize {
            let db_w = Arc::clone(&db);
            let stop_w = Arc::clone(&stop);
            writers.push(std::thread::spawn(move || {
                let mut final_kv = Vec::new();
                for round in 1..=200usize {
                    let k = format!("hot:{:04}", (tid + round * 4) % base_keys);
                    let v = format!("t{tid}_r{round:04}_compressible_updated_text").into_bytes();
                    db_w.put_key(tid as u16, k.as_bytes(), &v).unwrap();
                    let new_k = format!("new:{tid}:{round:04}");
                    db_w.put_key(tid as u16, new_k.as_bytes(), &v).unwrap();
                    final_kv.push((new_k, v));
                }
                // Write a deterministic final value for every key owned by this thread.
                let mut owned_final = Vec::new();
                for i in (tid..base_keys).step_by(4) {
                    let k = format!("hot:{i:04}");
                    let v = format!("final_t{tid}_k{i:04}_compressible_value").into_bytes();
                    db_w.put_key(tid as u16, k.as_bytes(), &v).unwrap();
                    owned_final.push((k, v));
                }
                let _ = stop_w.load(Ordering::Relaxed);
                (owned_final, final_kv)
            }));
        }

        let db_c = Arc::clone(&db);
        let stop_c = Arc::clone(&stop);
        let compactor = std::thread::spawn(move || {
            let mut runs = 0usize;
            while !stop_c.load(Ordering::Acquire) || runs < 3 {
                let rep = db_c.try_compact().unwrap();
                assert!(
                    rep.lthash_verified && rep.crc_combine_verified,
                    "compaction proof failed under concurrent put_key: {rep:?}"
                );
                runs += 1;
                if stop_c.load(Ordering::Acquire) {
                    break;
                }
                std::thread::yield_now();
            }
            runs
        });

        let mut expected_all = Vec::new();
        for w in writers {
            let (owned_final, final_kv) = w.join().unwrap();
            expected_all.extend(owned_final);
            expected_all.extend(final_kv);
        }
        stop.store(true, Ordering::Release);
        assert!(compactor.join().unwrap() >= 1);

        // Final rebuild & verify every live lookup path matches exact latest values.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        let key_refs: Vec<&[u8]> = expected_all.iter().map(|(k, _)| k.as_bytes()).collect();
        let batch_vals = db.get_batch_pipelined(&key_refs);
        for ((k, expected), batch_v) in expected_all.iter().zip(batch_vals) {
            assert_eq!(
                db.get_key(k.as_bytes()).as_deref(),
                Some(expected.as_slice()),
                "stale get_key for {k}"
            );
            assert_eq!(
                batch_v.as_deref(),
                Some(expected.as_slice()),
                "stale get_batch_pipelined for {k}"
            );
        }

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xC04C)), opts).unwrap();
        for (k, expected) in &expected_all {
            assert_eq!(
                reopened.get_key(k.as_bytes()).as_deref(),
                Some(expected.as_slice()),
                "reopen mismatch for {k}"
            );
        }
    }

    fn keys_on_shard(num_shards: usize, target_shard: usize, count: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(count);
        let mut i = 0usize;
        while out.len() < count {
            let k = format!("genk:{i:05}").into_bytes();
            if crate::filter::monkey::hash_key_64(&k).max(1) as usize % num_shards == target_shard {
                out.push(k);
            }
            i += 1;
        }
        out
    }

    #[test]
    fn ordered_generations_single_copy_shared_payloads_and_sparse_delta() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 3);
        let (k_stay, k_ow, k_new) = (&keys[0], &keys[1], &keys[2]);

        db.put_key(0, k_stay, b"stay_payload_v0").unwrap();
        db.put_key(0, k_ow, b"overwrite_payload_v0").unwrap();

        let rep1 = db.try_compact().unwrap();
        assert!(rep1.lthash_verified && rep1.crc_combine_verified);

        let (base_v1, gen_v1, stay_k_ptr, stay_v_ptr, ow_k_arc) = {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty());
            assert!(shard.sealed.is_empty());
            assert_eq!(shard.base.len(), 2);
            assert_eq!(shard.live_count, 2);
            for (k, v) in shard.base.entries.iter() {
                assert_eq!(Arc::strong_count(k), 1, "committed key must be single-copy");
                assert_eq!(Arc::strong_count(v), 1, "committed value must be single-copy");
            }
            let (sk, sv) = shard.base.get_entry(k_stay).unwrap();
            let (ok, _) = shard.base.get_entry(k_ow).unwrap();
            (
                Arc::clone(&shard.base),
                shard.base.gen_id,
                sk.as_ptr(),
                sv.as_ptr(),
                Arc::clone(ok),
            )
        };

        // Overwrite an existing base key: sparse active delta reuses the base key Arc.
        db.put_key(1, k_ow, b"overwrite_payload_v1").unwrap();
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(Arc::ptr_eq(&shard.base, &base_v1));
            assert_eq!(shard.active.len(), 1);
            assert!(shard.sealed.is_empty());
            assert_eq!(shard.live_count, 2);
            let (active_k, _) = shard.active.get_key_value(k_ow.as_slice()).unwrap();
            assert!(Arc::ptr_eq(active_k, &ow_k_arc));
            assert_eq!(
                shard.base.get_value(k_ow).unwrap().as_ref(),
                b"overwrite_payload_v0"
            );
        }
        assert_eq!(
            db.get_key(k_ow).as_deref(),
            Some(b"overwrite_payload_v1".as_slice())
        );
        assert_eq!(
            db.get_batch_pipelined(&[k_stay, k_ow]),
            vec![
                Some(b"stay_payload_v0".to_vec()),
                Some(b"overwrite_payload_v1".to_vec()),
            ]
        );

        // Second overwrite in active reuses active's key Arc as well; brand-new key grows active to 2.
        db.put_key(0, k_ow, b"overwrite_payload_v2").unwrap();
        db.put_key(1, k_new, b"brand_new_payload_v1").unwrap();
        {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.active.len(), 2);
            assert_eq!(shard.live_count, 3);
            let (active_k, _) = shard.active.get_key_value(k_ow.as_slice()).unwrap();
            assert!(Arc::ptr_eq(active_k, &ow_k_arc));
        }
        drop(ow_k_arc);

        // Merge publishes a new immutable generation sharing unmodified key/value allocations.
        let rep2 = db.try_compact().unwrap();
        assert!(rep2.lthash_verified && rep2.crc_combine_verified);
        let (base_v2, gen_v2) = {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty());
            assert!(shard.sealed.is_empty());
            assert_eq!(shard.base.len(), 3);
            assert_eq!(shard.live_count, 3);
            assert!(!Arc::ptr_eq(&shard.base, &base_v1));
            assert!(shard.base.gen_id > gen_v1);
            let (sk, sv) = shard.base.get_entry(k_stay).unwrap();
            assert_eq!(sk.as_ptr(), stay_k_ptr, "unmodified key bytes were copied");
            assert_eq!(sv.as_ptr(), stay_v_ptr, "unmodified value bytes were copied");
            (Arc::clone(&shard.base), shard.base.gen_id)
        };
        drop(base_v1);
        {
            let shard = db.ordered[0].lock().unwrap();
            for (k, v) in shard.base.entries.iter() {
                assert_eq!(Arc::strong_count(k), 1, "merged key must remain single-copy");
                assert_eq!(Arc::strong_count(v), 1, "merged value must remain single-copy");
            }
        }
        assert_eq!(
            db.get_key(k_ow).as_deref(),
            Some(b"overwrite_payload_v2".as_slice())
        );
        assert_eq!(
            db.get_key(k_new).as_deref(),
            Some(b"brand_new_payload_v1".as_slice())
        );

        // Clean compaction with no deltas skips rebuilding base while still verifying proofs.
        let rep3 = db.try_compact().unwrap();
        assert!(rep3.lthash_verified && rep3.crc_combine_verified);
        let shard = db.ordered[0].lock().unwrap();
        assert!(Arc::ptr_eq(&shard.base, &base_v2));
        assert_eq!(shard.base.gen_id, gen_v2);
    }

    #[test]
    fn ordered_generations_multiple_sealed_deltas_and_shadowing() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let mut expected = std::collections::BTreeMap::<Vec<u8>, Vec<u8>>::new();

        // Base generation: 80 keys (triggers both <=64 tiled and >64 grouped batch paths).
        for i in 0..80usize {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("base_val_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);

        // Sealed delta 0: overwrite 0..30 + insert 80..90.
        for i in 0..30usize {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("sealed0_val_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 80..90usize {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("sealed0_new_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for s in db.ordered.iter() {
            s.lock().unwrap().seal_active();
        }

        // Sealed delta 1: overwrite some base keys (30..45), some sealed0 keys (10..20, 80..85), insert 90..100.
        for i in (10..20).chain(30..45).chain(80..85) {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("sealed1_val_{i:03}").into_bytes();
            db.put_key(((i + 1) % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 90..100usize {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("sealed1_new_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for s in db.ordered.iter() {
            s.lock().unwrap().seal_active();
        }

        // Active delta: overwrite across base (45..55), sealed0 (0..5), sealed1 (15..20, 90..95), insert 100..110.
        for i in (0..5).chain(15..20).chain(45..55).chain(90..95) {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("active_val_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 100..110usize {
            let k = format!("mkey:{i:03}").into_bytes();
            let v = format!("active_new_{i:03}").into_bytes();
            db.put_key((i % 2) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }

        // Verify live_count, point reads, <=64 batch reads (with dup + missing), and >64 grouped batch reads.
        let total_live: usize = db.ordered.iter().map(|s| s.lock().unwrap().live_count).sum();
        assert_eq!(total_live, expected.len());
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        let small_batch: Vec<&[u8]> = vec![
            b"mkey:000",
            b"mkey:012",
            b"mkey:017",
            b"mkey:040",
            b"mkey:050",
            b"mkey:070",
            b"mkey:082",
            b"mkey:092",
            b"mkey:105",
            b"mkey:017", // duplicate
            b"mkey:missing",
        ];
        let small_got = db.get_batch_pipelined(&small_batch);
        for (k, got) in small_batch.iter().zip(small_got) {
            assert_eq!(got.as_deref(), expected.get(*k).map(Vec::as_slice));
        }

        let mut large_batch: Vec<&[u8]> = expected.keys().map(Vec::as_slice).collect();
        large_batch.push(b"mkey:000");
        large_batch.push(b"mkey:082");
        large_batch.push(b"mkey:missing");
        let large_got = db.get_batch_pipelined(&large_batch);
        assert!(large_batch.len() > 64);
        for (k, got) in large_batch.iter().zip(large_got) {
            assert_eq!(got.as_deref(), expected.get(*k).map(Vec::as_slice));
        }

        // Compact merges base + sealed[0] + sealed[1] + active cleanly.
        let rep2 = db.try_compact().unwrap();
        assert!(rep2.lthash_verified && rep2.crc_combine_verified);
        for s in db.ordered.iter() {
            let g = s.lock().unwrap();
            assert!(g.active.is_empty());
            assert!(g.sealed.is_empty());
        }
        let large_got_after = db.get_batch_pipelined(&large_batch);
        for (k, got) in large_batch.iter().zip(large_got_after) {
            assert_eq!(got.as_deref(), expected.get(*k).map(Vec::as_slice));
        }

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0x6E4E)), opts).unwrap();
        for (k, v) in &expected {
            assert_eq!(reopened.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }

    #[test]
    fn ordered_generations_delta_sealed_during_merge_survives_publish() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 4);
        let (k_base, k_s0, k_s1, k_new) = (&keys[0], &keys[1], &keys[2], &keys[3]);

        // Initial base with k_base.
        db.put_key(0, k_base, b"base_v0").unwrap();
        assert!(db.try_compact().unwrap().lthash_verified);

        // Write k_s0 and k_s1 into active, then begin Phase 1 (seals them as sealed[0]).
        db.put_key(0, k_s0, b"sealed0_v0").unwrap();
        db.put_key(0, k_s1, b"sealed0_v0").unwrap();
        let (guard, input) = super::begin_ordered_merge(&db.ordered[0].state);
        assert_eq!(input.sealed_count, 1);

        // While Phase 2 runs off-lock: overwrite k_base, overwrite k_s0, insert k_new, seal as sealed[1],
        // and write one more overwrite into active!
        db.put_key(0, k_base, b"sealed1_base_v1").unwrap();
        db.put_key(0, k_s0, b"sealed1_s0_v1").unwrap();
        db.put_key(0, k_new, b"sealed1_new_v1").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        db.put_key(0, k_s0, b"active_s0_v2").unwrap();

        assert_eq!(db.get_key(k_base).as_deref(), Some(b"sealed1_base_v1".as_slice()));
        assert_eq!(db.get_key(k_s0).as_deref(), Some(b"active_s0_v2".as_slice()));
        assert_eq!(db.get_key(k_s1).as_deref(), Some(b"sealed0_v0".as_slice()));
        assert_eq!(db.get_key(k_new).as_deref(), Some(b"sealed1_new_v1".as_slice()));

        // Complete Phase 2 + Phase 3.
        let output = super::build_ordered_merge(&input);
        let (in_lt, out_lt, _, _, _, indexed_len) =
            super::publish_ordered_merge(&db.ordered[0].state, guard, input, output);
        assert_eq!(in_lt, out_lt);
        assert_eq!(indexed_len, 3);

        // Post-Phase-1 sealed[1] and active must BOTH survive publication!
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(!shard.merge_in_flight);
            assert_eq!(shard.sealed.len(), 1, "delta sealed during merge must survive publish");
            assert_eq!(shard.active.len(), 1, "active delta during merge must survive publish");
            assert_eq!(shard.base.len(), 3);
            assert_eq!(shard.live_count, 4);
        }
        assert_eq!(db.get_key(k_base).as_deref(), Some(b"sealed1_base_v1".as_slice()));
        assert_eq!(db.get_key(k_s0).as_deref(), Some(b"active_s0_v2".as_slice()));
        assert_eq!(db.get_key(k_s1).as_deref(), Some(b"sealed0_v0".as_slice()));
        assert_eq!(db.get_key(k_new).as_deref(), Some(b"sealed1_new_v1".as_slice()));
        assert_eq!(
            db.get_batch_pipelined(&[k_base, k_s0, k_s1, k_new]),
            vec![
                Some(b"sealed1_base_v1".to_vec()),
                Some(b"active_s0_v2".to_vec()),
                Some(b"sealed0_v0".to_vec()),
                Some(b"sealed1_new_v1".to_vec()),
            ]
        );

        // Subsequent compaction merges remaining sealed + active cleanly.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.sealed.is_empty());
            assert!(shard.active.is_empty());
            assert_eq!(shard.base.len(), 4);
            assert_eq!(shard.live_count, 4);
        }
        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0x5EA1)), opts).unwrap();
        assert_eq!(reopened.get_key(k_base).as_deref(), Some(b"sealed1_base_v1".as_slice()));
        assert_eq!(reopened.get_key(k_s0).as_deref(), Some(b"active_s0_v2".as_slice()));
        assert_eq!(reopened.get_key(k_s1).as_deref(), Some(b"sealed0_v0".as_slice()));
        assert_eq!(reopened.get_key(k_new).as_deref(), Some(b"sealed1_new_v1".as_slice()));
    }

    #[test]
    fn ordered_generations_corruption_in_delta_detected_by_compaction_proof() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 2);
        db.put_key(0, &keys[0], b"baseline_value").unwrap();
        assert!(db.try_compact().unwrap().lthash_verified);

        db.put_key(0, &keys[1], b"delta_value_clean").unwrap();
        {
            let mut shard = db.ordered[0].lock().unwrap();
            let slot = shard.active.get_mut(keys[1].as_slice()).unwrap();
            let mut flipped = slot.to_vec();
            flipped[0] ^= 0x01;
            *slot = Arc::from(flipped);
        }
        let rep = db.try_compact().unwrap();
        assert!(
            !rep.lthash_verified,
            "CompactionProof MUST reject single-bit corruption in sparse delta"
        );
    }

    #[test]
    fn ordered_generations_panic_during_merge_preserves_sealed_data_and_recovers() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 2);
        db.put_key(0, &keys[0], b"val_zero").unwrap();
        db.put_key(0, &keys[1], b"val_one").unwrap();

        // Begin merge (seals active -> sealed) and drop MergeGuard without publishing.
        let (guard, input) = super::begin_ordered_merge(&db.ordered[0].state);
        assert_eq!(input.sealed_count, 1);
        drop(input);
        drop(guard);

        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(!shard.merge_in_flight, "MergeGuard must clear merge_in_flight on drop");
            assert_eq!(shard.sealed.len(), 1);
            assert!(shard.active.is_empty());
        }
        assert_eq!(db.get_key(&keys[0]).as_deref(), Some(b"val_zero".as_slice()));
        assert_eq!(db.get_key(&keys[1]).as_deref(), Some(b"val_one".as_slice()));

        // Next compaction cleanly merges the retained sealed delta into base.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        let shard = db.ordered[0].lock().unwrap();
        assert!(shard.sealed.is_empty());
        assert_eq!(shard.base.len(), 2);
        assert_eq!(shard.live_count, 2);
    }

    #[test]
    fn delta_gate_bit_independence_and_no_false_negatives_across_shard_counts() {
        use crate::filter::monkey::hash_key_64;

        for shard_count in [4usize, 8, 12, 16, 32, 64] {
            let words = super::delta_gate_words_for_shards(shard_count);
            let shift = super::shard_hash_shift(shard_count);
            let mut gate = super::DeltaGate::empty(words, shift);
            let target_shard = 1 % shard_count;

            let mut in_hashes = Vec::with_capacity(500);
            let mut out_hashes = Vec::with_capacity(10_000);
            let mut i = 0u64;
            while in_hashes.len() < 500 || out_hashes.len() < 10_000 {
                let k = format!("dg:{shard_count}:{i:06}");
                let h = hash_key_64(k.as_bytes()).max(1);
                if h as usize % shard_count == target_shard {
                    if in_hashes.len() < 500 {
                        gate.insert_hash(h);
                        in_hashes.push(h);
                    } else if out_hashes.len() < 10_000 {
                        out_hashes.push(h);
                    }
                }
                i += 1;
            }
            for &h in &in_hashes {
                assert!(
                    gate.may_contain_hash(h),
                    "false negative for shard_count={shard_count}"
                );
            }
            let skipped = out_hashes.iter().filter(|&&h| !gate.may_contain_hash(h)).count();
            let skip_pct = 100.0 * skipped as f64 / out_hashes.len() as f64;
            assert!(
                skip_pct > 95.0,
                "shard_count={shard_count} skip_pct={skip_pct:.2}% unexpectedly low (words={words}, shift={shift})"
            );
        }
    }

    #[test]
    fn delta_gate_exact_fallback_on_forced_collision_and_wildcard() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 5);
        let (k_base, k_s0, k_s1, k_act, k_miss) = (&keys[0], &keys[1], &keys[2], &keys[3], &keys[4]);

        db.put_key(0, k_base, b"base_v0").unwrap();
        assert!(db.try_compact().unwrap().lthash_verified);

        db.put_key(0, k_s0, b"sealed0_v0").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        db.put_key(0, k_s1, b"sealed1_v0").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        db.put_key(0, k_act, b"active_v0").unwrap();

        // 1. Force all bits set (100% false-positive collision) across active, sealed, and union gates.
        {
            let mut shard = db.ordered[0].lock().unwrap();
            shard.active_gate.words.fill(u64::MAX);
            shard.sealed_gate.words.fill(u64::MAX);
            for d in &mut shard.sealed {
                let d_mut = Arc::get_mut(d).unwrap();
                d_mut.gate.words.fill(u64::MAX);
            }
        }
        assert_eq!(db.get_key(k_base).as_deref(), Some(b"base_v0".as_slice()));
        assert_eq!(db.get_key(k_s0).as_deref(), Some(b"sealed0_v0".as_slice()));
        assert_eq!(db.get_key(k_s1).as_deref(), Some(b"sealed1_v0".as_slice()));
        assert_eq!(db.get_key(k_act).as_deref(), Some(b"active_v0".as_slice()));
        assert_eq!(db.get_key(k_miss), None);

        // Overwrite existing sealed key under full collision and verify LtHash stays exact.
        db.put_key(0, k_s0, b"sealed0_v1").unwrap();
        assert_eq!(db.get_key(k_s0).as_deref(), Some(b"sealed0_v1".as_slice()));

        // 2. Clear gates to empty wildcard sentinel ("may contain any key") and verify union_with
        //    preserves wildcard semantics without dropping any sealed entry.
        let mut wildcard_union = {
            let mut shard = db.ordered[0].lock().unwrap();
            shard.active_gate.clear();
            let d0 = Arc::get_mut(&mut shard.sealed[0]).unwrap();
            d0.gate.clear();
            shard.rebuild_sealed_gate();
            assert!(
                shard.sealed_gate.is_empty(),
                "union containing a wildcard gate must remain wildcard"
            );
            shard.sealed_gate.clone()
        };
        let populated = {
            let shard = db.ordered[0].lock().unwrap();
            shard.sealed[1].gate.clone()
        };
        wildcard_union.union_with(&populated);
        assert!(wildcard_union.is_empty());

        let mut rev_union = populated;
        rev_union.union_with(&wildcard_union);
        assert!(rev_union.is_empty());

        let query: Vec<&[u8]> = vec![k_base, k_s0, k_s1, k_act, k_miss, k_s0, k_base];
        assert_eq!(
            db.get_batch_pipelined(&query),
            vec![
                Some(b"base_v0".to_vec()),
                Some(b"sealed0_v1".to_vec()),
                Some(b"sealed1_v0".to_vec()),
                Some(b"active_v0".to_vec()),
                None,
                Some(b"sealed0_v1".to_vec()),
                Some(b"base_v0".to_vec()),
            ]
        );

        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        let shard = db.ordered[0].lock().unwrap();
        assert!(shard.active_gate.is_empty() && shard.sealed_gate.is_empty());
    }

    #[test]
    fn delta_gate_lifecycle_active_sealed_concurrent_panic_and_recovery() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 6);
        let (k0, k1, k2, k3, k4, k_oversized) =
            (&keys[0], &keys[1], &keys[2], &keys[3], &keys[4], &keys[5]);

        // Initial state after open has empty gates.
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active_gate.is_empty());
            assert!(shard.sealed_gate.is_empty());
        }

        // Rejected oversized WAL write must not allocate or mutate active_gate / active.
        let oversized = vec![0xCDu8; super::MAX_RECORD_BYTES + 1024];
        assert_eq!(
            db.put_key(0, k_oversized, &oversized).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty());
            assert!(shard.active_gate.is_empty());
            assert_eq!(shard.live_count, 0);
        }

        // 0 -> 1 seal: sealed_gate stays empty (readers probe sealed[0].gate directly).
        db.put_key(0, k0, b"v0").unwrap();
        assert!(!db.ordered[0].lock().unwrap().active_gate.is_empty());
        assert!(db.ordered[0].lock().unwrap().seal_active());
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active_gate.is_empty());
            assert_eq!(shard.sealed.len(), 1);
            assert!(!shard.sealed[0].gate.is_empty());
            assert!(shard.sealed_gate.is_empty());
        }

        // 1 -> 2 -> 3 seals: sealed_gate materializes exact union.
        db.put_key(0, k1, b"v1").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.sealed.len(), 2);
            assert!(!shard.sealed_gate.is_empty());
            let h0 = crate::filter::monkey::hash_key_64(k0).max(1);
            let h1 = crate::filter::monkey::hash_key_64(k1).max(1);
            assert!(shard.sealed_gate.may_contain_hash(h0));
            assert!(shard.sealed_gate.may_contain_hash(h1));
        }
        db.put_key(0, k2, b"v2").unwrap();
        let (guard, input) = super::begin_ordered_merge(&db.ordered[0].state);
        assert_eq!(input.sealed_count, 3);

        // Concurrent post-Phase-1 sealed delta (k3) + active write (k4) + overwrite of k0.
        db.put_key(0, k3, b"v3_post_seal").unwrap();
        db.put_key(0, k0, b"v0_post_seal").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        db.put_key(0, k4, b"v4_active").unwrap();

        // Simulate panic/unwind by dropping MergeGuard without publishing.
        drop(input);
        drop(guard);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(!shard.merge_in_flight);
            assert_eq!(shard.sealed.len(), 4);
            assert!(!shard.sealed_gate.is_empty());
            assert!(!shard.active_gate.is_empty());
        }
        assert_eq!(db.get_key(k0).as_deref(), Some(b"v0_post_seal".as_slice()));
        assert_eq!(db.get_key(k1).as_deref(), Some(b"v1".as_slice()));
        assert_eq!(db.get_key(k2).as_deref(), Some(b"v2".as_slice()));
        assert_eq!(db.get_key(k3).as_deref(), Some(b"v3_post_seal".as_slice()));
        assert_eq!(db.get_key(k4).as_deref(), Some(b"v4_active".as_slice()));

        // Partial publish: capture first 4 sealed deltas, add 1 more sealed delta after Phase 1,
        // publish prefix, and confirm sealed_gate clears cleanly for the 1 remaining sealed delta.
        let (guard2, input2) = super::begin_ordered_merge(&db.ordered[0].state);
        assert_eq!(input2.sealed_count, 5); // previous 4 sealed + newly sealed active (k4)
        db.put_key(0, k1, b"v1_after_p1").unwrap();
        assert!(db.ordered[0].lock().unwrap().seal_active());
        let output2 = super::build_ordered_merge(&input2);
        let (in_lt, out_lt, _, _, _, _) =
            super::publish_ordered_merge(&db.ordered[0].state, guard2, input2, output2);
        assert_eq!(in_lt, out_lt);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.sealed.len(), 1);
            assert!(shard.sealed_gate.is_empty(), "single remaining sealed delta needs no union gate");
            assert!(!shard.sealed[0].gate.is_empty());
            assert!(shard.active_gate.is_empty());
        }
        assert_eq!(db.get_key(k1).as_deref(), Some(b"v1_after_p1".as_slice()));

        // Final compact drains everything and drops both gates to 0 bytes.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty() && shard.sealed.is_empty());
            assert!(shard.active_gate.is_empty() && shard.sealed_gate.is_empty());
        }

        // Recovery leaves both gates empty while preserving every value.
        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xDA7A)), opts).unwrap();
        for shard in reopened.ordered.iter() {
            let g = shard.lock().unwrap();
            assert!(g.active.is_empty() && g.sealed.is_empty());
            assert!(g.active_gate.is_empty() && g.sealed_gate.is_empty());
        }
        assert_eq!(reopened.get_key(k0).as_deref(), Some(b"v0_post_seal".as_slice()));
        assert_eq!(reopened.get_key(k1).as_deref(), Some(b"v1_after_p1".as_slice()));
        assert_eq!(reopened.get_key(k2).as_deref(), Some(b"v2".as_slice()));
        assert_eq!(reopened.get_key(k3).as_deref(), Some(b"v3_post_seal".as_slice()));
        assert_eq!(reopened.get_key(k4).as_deref(), Some(b"v4_active".as_slice()));
    }

    #[test]
    fn get_batch_pipelined_edge_sizes_and_atomic_duplicates_with_deltas() {
        let sim = Arc::new(SimBackend::new(4));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let mut expected = std::collections::BTreeMap::<Vec<u8>, Vec<u8>>::new();

        for i in 0..300usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("base_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        // Sealed delta 0: overwrite 0..60 + insert 300..320.
        for i in 0..60usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("s0_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 300..320usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("s0_new_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for s in db.ordered.iter() {
            s.lock().unwrap().seal_active();
        }

        // Sealed delta 1: overwrite 30..90 + insert 320..340.
        for i in 30..90usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("s1_{i:04}").into_bytes();
            db.put_key(((i + 1) % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 320..340usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("s1_new_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for s in db.ordered.iter() {
            s.lock().unwrap().seal_active();
        }

        // Active delta: overwrite 45..110 + insert 340..360.
        for i in 45..110usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("act_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        for i in 340..360usize {
            let k = format!("edge:{i:04}").into_bytes();
            let v = format!("act_new_{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }

        let pool: Vec<Vec<u8>> = (0..360usize)
            .map(|i| format!("edge:{i:04}").into_bytes())
            .chain((0..20usize).map(|i| format!("miss:{i:04}").into_bytes()))
            .collect();

        for len in [0usize, 1, 2, 15, 16, 17, 32, 63, 64, 65, 128, 256, 257, 513] {
            let query: Vec<&[u8]> = (0..len)
                .map(|i| {
                    // Force duplicate hot keys spanning base, sealed0, sealed1, active, and miss.
                    let idx = match i % 11 {
                        0 => 0,   // sealed0
                        3 => 35,  // sealed1
                        5 => 55,  // active
                        7 => 200, // base
                        9 => 365, // miss
                        _ => (i * 17) % pool.len(),
                    };
                    pool[idx].as_slice()
                })
                .collect();
            let got = db.get_batch_pipelined(&query);
            assert_eq!(got.len(), len, "len mismatch for batch size {len}");
            for (pos, (&k, v)) in query.iter().zip(got.iter()).enumerate() {
                assert_eq!(
                    v.as_deref(),
                    expected.get(k).map(Vec::as_slice),
                    "mismatch at batch size {len}, pos {pos}"
                );
            }
        }
    }

    #[test]
    fn delta_gate_concurrent_writes_reads_and_compaction_preserve_exactness() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let sim = Arc::new(SimBackend::new(4));
        let opts = KibanOmegaOptions {
            num_lanes: 4,
            ..KibanOmegaOptions::default()
        };
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap());
        let seeded: Vec<Vec<u8>> = (0..128usize)
            .map(|i| format!("conc:{i:04}").into_bytes())
            .collect();
        for (i, k) in seeded.iter().enumerate() {
            db.put_key((i % 4) as u16, k, b"v0000").unwrap();
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        let stop = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::new();
        for tid in 0..4usize {
            let db_w = Arc::clone(&db);
            writers.push(std::thread::spawn(move || {
                let mut owned = Vec::new();
                for round in 1..=200usize {
                    let i = (round * 4 + tid) % 128;
                    let k = format!("conc:{i:04}").into_bytes();
                    let v = format!("w{tid}r{round:03}").into_bytes();
                    db_w.put_key(tid as u16, &k, &v).unwrap();
                    if round % 25 == 0 {
                        let idx = crate::filter::monkey::hash_key_64(&k).max(1) as usize
                            % db_w.ordered.len();
                        db_w.ordered[idx].lock().unwrap().seal_active();
                    }
                }
                for i in (tid..128).step_by(4) {
                    let k = format!("conc:{i:04}").into_bytes();
                    let v = format!("fin{tid}_{i:03}").into_bytes();
                    db_w.put_key(tid as u16, &k, &v).unwrap();
                    owned.push((k, v));
                }
                owned
            }));
        }

        let mut readers = Vec::new();
        for rid in 0..2usize {
            let db_r = Arc::clone(&db);
            let stop_r = Arc::clone(&stop);
            let keys_r = seeded.clone();
            readers.push(std::thread::spawn(move || {
                let miss = b"conc:missing".to_vec();
                let sizes = [32usize, 65, 256, 300];
                let mut step = 0usize;
                while !stop_r.load(Ordering::Acquire) || step < 4 {
                    let len = sizes[(step + rid) % sizes.len()];
                    let q: Vec<&[u8]> = (0..len)
                        .map(|i| {
                            if i % 13 == 0 {
                                miss.as_slice()
                            } else if i % 4 == 0 {
                                keys_r[0].as_slice()
                            } else {
                                keys_r[(i * 7 + step) % keys_r.len()].as_slice()
                            }
                        })
                        .collect();
                    let res = db_r.get_batch_pipelined(&q);
                    assert_eq!(res.len(), len);
                    let mut first_seen = std::collections::HashMap::<&[u8], &Option<Vec<u8>>>::new();
                    for (&k, v) in q.iter().zip(res.iter()) {
                        if k == miss.as_slice() {
                            assert!(v.is_none());
                        } else {
                            assert!(v.is_some(), "seeded key vanished during race");
                        }
                        if let Some(prev) = first_seen.insert(k, v) {
                            assert_eq!(prev, v, "duplicate key diverged inside batch");
                        }
                    }
                    step += 1;
                }
            }));
        }

        let db_c = Arc::clone(&db);
        let stop_c = Arc::clone(&stop);
        let compactor = std::thread::spawn(move || {
            while !stop_c.load(Ordering::Acquire) {
                let rep = db_c.try_compact().unwrap();
                assert!(rep.lthash_verified && rep.crc_combine_verified, "{rep:?}");
                std::thread::yield_now();
            }
        });

        let mut expected = Vec::new();
        for w in writers {
            expected.extend(w.join().unwrap());
        }
        stop.store(true, Ordering::Release);
        compactor.join().unwrap();
        for r in readers {
            r.join().unwrap();
        }

        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        for s in db.ordered.iter() {
            let g = s.lock().unwrap();
            assert!(g.active.is_empty() && g.sealed.is_empty());
            assert!(g.active_gate.is_empty() && g.sealed_gate.is_empty());
        }

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xBEEF_6A7E)), opts)
                .unwrap();
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
            assert_eq!(reopened.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }

    #[test]
    fn inplace_overwrite_updates_base_without_delta_and_preserves_index() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let n = 500usize;
        let keys = keys_on_shard(db.ordered.len(), 0, n);

        for (i, k) in keys.iter().enumerate() {
            let v = format!("v0_{i:05}");
            db.put_key(0, k, v.as_bytes()).unwrap();
        }
        let init_rep = db.try_compact().unwrap();
        assert!(init_rep.lthash_verified && init_rep.crc_combine_verified);
        assert_eq!(init_rep.ordered_shards_rebuilt, 1);

        let (base_ptr_before, gen_id_before) = {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.base.len(), n);
            (Arc::as_ptr(&shard.base), shard.base.gen_id)
        };

        // Overwrite every key directly in `base`: zero delta entries, zero base replacement.
        for (i, k) in keys.iter().enumerate() {
            let v = format!("v1_inplace_{i:05}");
            db.put_key(1, k, v.as_bytes()).unwrap();
        }
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty(), "in-place overwrites must not create active delta entries");
            assert!(shard.sealed.is_empty(), "in-place overwrites must not create sealed deltas");
            assert_eq!(Arc::as_ptr(&shard.base), base_ptr_before);
            assert_eq!(shard.base.gen_id, gen_id_before);
        }

        // Subsequent compaction must NOT rebuild TransportIndex.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert_eq!(rep.ordered_shards_rebuilt, 0);
        assert_eq!(rep.ordered_keys_rebuilt, 0);
        assert_eq!(rep.ordered_overwrites_absorbed, 0);
        assert_eq!(rep.ordered_deltas_deferred, 0);

        let (checked, ok) = db.verify_all_ordered_shards();
        assert_eq!(checked, n);
        assert!(ok);

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0x1491_ACE0)), opts)
                .unwrap();
        for (i, k) in keys.iter().enumerate() {
            let expected = format!("v1_inplace_{i:05}");
            assert_eq!(db.get_key(k).as_deref(), Some(expected.as_bytes()));
            assert_eq!(reopened.get_key(k).as_deref(), Some(expected.as_bytes()));
        }
    }

    #[test]
    fn overwrite_only_delta_compaction_does_not_rebuild_index() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let n = 600usize;
        let keys = keys_on_shard(db.ordered.len(), 0, n);

        for (i, k) in keys.iter().enumerate() {
            db.put_key(0, k, format!("orig_{i:05}").as_bytes()).unwrap();
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        // Hold `base` Arc so overwrites are forced into deltas across multiple batches (> 256).
        let held_base = Arc::clone(&db.ordered[0].lock().unwrap().base);
        let base_ptr_before = Arc::as_ptr(&held_base);
        let gen_id_before = held_base.gen_id;
        let num_ow = 320usize;
        for (i, k) in keys.iter().take(num_ow).enumerate() {
            db.put_key(0, k, format!("ow_{i:05}").as_bytes()).unwrap();
            if i == 150 {
                assert!(db.ordered[0].lock().unwrap().seal_active());
            }
        }
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(!shard.active.is_empty() && !shard.sealed.is_empty());
        }
        // Held base snapshot must still contain original values.
        for (i, k) in keys.iter().take(num_ow).enumerate() {
            assert_eq!(
                held_base.get_value(k).map(|v| v.as_ref()),
                Some(format!("orig_{i:05}").as_bytes())
            );
        }

        // Release `held_base` so overwrite absorption can fold into `base` in place.
        drop(held_base);

        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert_eq!(rep.ordered_shards_rebuilt, 0, "overwrite-only compaction must not rebuild TransportIndex");
        assert_eq!(rep.ordered_keys_rebuilt, 0);
        assert_eq!(rep.ordered_overwrites_absorbed, num_ow);
        assert_eq!(rep.ordered_deltas_deferred, 0);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty() && shard.sealed.is_empty());
            assert!(shard.active_gate.is_empty() && shard.sealed_gate.is_empty());
            assert_eq!(Arc::as_ptr(&shard.base), base_ptr_before);
            assert_eq!(shard.base.gen_id, gen_id_before);
        }

        assert_eq!(db.verify_all_ordered_shards(), (n, true));
        for (i, k) in keys.iter().enumerate() {
            let expected = if i < num_ow {
                format!("ow_{i:05}")
            } else {
                format!("orig_{i:05}")
            };
            assert_eq!(db.get_key(k).as_deref(), Some(expected.as_bytes()));
        }
        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0x0FF0_0001)), opts)
                .unwrap();
        for (i, k) in keys.iter().enumerate() {
            let expected = if i < num_ow {
                format!("ow_{i:05}")
            } else {
                format!("orig_{i:05}")
            };
            assert_eq!(reopened.get_key(k).as_deref(), Some(expected.as_bytes()));
        }
    }

    #[test]
    fn overwrite_racing_merge_with_held_base_arc() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let keys = keys_on_shard(db.ordered.len(), 0, 320);
        for (i, k) in keys[..300].iter().enumerate() {
            db.put_key(0, k, format!("base_{i:04}").as_bytes()).unwrap();
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        // Hold an Arc clone of `base` across a merge AND concurrent overwrites.
        let held_base = Arc::clone(&db.ordered[0].lock().unwrap().base);
        for (i, k) in keys[300..320].iter().enumerate() {
            db.put_key(0, k, format!("new_{i:04}").as_bytes()).unwrap();
        }

        // Start merge (seals new keys into sealed[0]).
        let (guard, input) = super::begin_ordered_merge(&db.ordered[0].state);
        assert_eq!(input.sealed_count, 1);

        // Overwrite base keys while merge is in flight AND `held_base` is held.
        for (i, k) in keys[..40].iter().enumerate() {
            db.put_key(1, k, format!("race_ow_{i:04}").as_bytes()).unwrap();
        }
        {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.active.len(), 40, "overwrites must land in active while base Arc is held");
        }
        // Readers see new values; `held_base` snapshot is completely untouched.
        for (i, k) in keys[..40].iter().enumerate() {
            assert_eq!(
                db.get_key(k).as_deref(),
                Some(format!("race_ow_{i:04}").as_bytes())
            );
            assert_eq!(
                held_base.get_value(k).map(|v| v.as_ref()),
                Some(format!("base_{i:04}").as_bytes())
            );
        }

        // Finish merge and publish `new_base`.
        let output = super::build_ordered_merge(&input);
        let (in_lt, out_lt, _, _, _, indexed_len) =
            super::publish_ordered_merge(&db.ordered[0].state, guard, input, output);
        assert_eq!(in_lt, out_lt);
        assert_eq!(indexed_len, 320);

        // Even after publish, `held_base` is immutable and readers still see active overwrites.
        for (i, k) in keys[..40].iter().enumerate() {
            assert_eq!(
                held_base.get_value(k).map(|v| v.as_ref()),
                Some(format!("base_{i:04}").as_bytes())
            );
            assert_eq!(
                db.get_key(k).as_deref(),
                Some(format!("race_ow_{i:04}").as_bytes())
            );
        }

        // Compact folds the 40 overwrites into the new `base` without mutating `held_base`.
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert_eq!(rep.ordered_shards_rebuilt, 0);
        assert_eq!(rep.ordered_overwrites_absorbed, 40);
        assert_eq!(db.verify_all_ordered_shards(), (320, true));
        for (i, k) in keys[..40].iter().enumerate() {
            assert_eq!(
                held_base.get_value(k).map(|v| v.as_ref()),
                Some(format!("base_{i:04}").as_bytes())
            );
        }
    }

    #[test]
    fn corruption_of_unchanged_entry_detected_by_full_and_rotating_check() {
        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions {
            num_lanes: 1,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let n = 6_000usize; // > INCREMENTAL_VERIFY_BUDGET (4096)
        let keys = keys_on_shard(db.ordered.len(), 0, n);
        for (i, k) in keys.iter().enumerate() {
            db.put_key(0, k, format!("val_{i:05}").as_bytes()).unwrap();
        }
        // Compact until base is built and align verify cursor back to 0.
        let r0 = db.try_compact().unwrap();
        assert!(r0.lthash_verified && r0.crc_combine_verified);
        // Drain any partial rotating sweep so cursor starts cleanly at 0 on shard 0.
        for _ in 0..8 {
            let r = db.try_compact().unwrap();
            assert!(r.lthash_verified && r.crc_combine_verified);
            if db.aux.lock().unwrap().verify_cursor_shard == 0
                && !db.ordered[0].lock().unwrap().verify_state.active
            {
                break;
            }
        }

        // Flip 1 bit in an UNCHANGED entry's value in the second half of shard 0 (index 5500).
        let target_pos = 5_500usize;
        {
            let mut shard = db.ordered[0].lock().unwrap();
            assert!(!shard.verify_state.active);
            let base = Arc::make_mut(&mut shard.base);
            let mut bad = base.entries[target_pos].1.to_vec();
            bad[0] ^= 0x01;
            base.entries[target_pos].1 = Arc::from(bad);
        }

        // On-demand full verification MUST catch it immediately.
        let (checked, ok) = db.verify_ordered_shard(0);
        assert_eq!(checked, n);
        assert!(!ok, "full verification must detect single-bit value corruption in unchanged entry");

        // Rotating incremental check:
        // Compaction 1 scans [0..4096) — has NOT reached index 5500 yet.
        let rep1 = db.try_compact().unwrap();
        assert_eq!(rep1.lthash_entries_verified, super::INCREMENTAL_VERIFY_BUDGET);
        assert_eq!(rep1.lthash_shards_verified, 0);
        assert!(
            rep1.lthash_verified,
            "must not claim failure before the rotating scan reaches the corrupted range"
        );
        // Compaction 2 scans [4096..6000) — hits index 5500 and completes shard 0 sweep!
        let rep2 = db.try_compact().unwrap();
        assert_eq!(rep2.lthash_entries_verified, n - super::INCREMENTAL_VERIFY_BUDGET);
        assert_eq!(rep2.lthash_shards_verified, 1);
        assert!(
            !rep2.lthash_verified,
            "rotating incremental verification must catch corruption in unchanged entry"
        );

        // Also test a 1-bit flip in an UNCHANGED entry's key bytes -> caught by CRC32C-combine!
        {
            let mut shard = db.ordered[0].lock().unwrap();
            let base = Arc::make_mut(&mut shard.base);
            let mut bad_key = base.entries[10].0.to_vec();
            let last = bad_key.len() - 1;
            bad_key[last] ^= 0x01;
            base.entries[10].0 = Arc::from(bad_key);
        }
        assert!(!db.verify_ordered_shard(0).1);
        let rep3 = db.try_compact().unwrap();
        assert!(
            !rep3.crc_combine_verified,
            "key_block_crcs crc32c_combine must detect single-bit key corruption"
        );
    }

    #[test]
    fn insert_heavy_merges_cannot_starve_the_rotating_verifier() {
        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions {
            num_lanes: 1,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let shards = db.ordered.len();
        let n = 6_000usize; // needs two verifier steps
        let rounds = 6usize;
        let step = super::MAX_DELTA_NEW_KEYS;
        let keys = keys_on_shard(shards, 0, n + rounds * step);
        for k in &keys[..n] {
            db.put_key(0, k, b"base").unwrap();
        }
        let other = keys_on_shard(shards, 1, 300);
        for k in &other {
            db.put_key(0, k, b"other").unwrap();
        }
        assert!(db.try_compact().unwrap().lthash_verified);
        assert!(db.ordered[0].lock().unwrap().verify_state.active);

        // Corrupt an entry the sweep has not reached, then force a full merge
        // of the same shard before every verifier step.
        {
            let mut shard = db.ordered[0].lock().unwrap();
            let base = Arc::make_mut(&mut shard.base);
            base.entries[5_500].1 = Arc::from(b"bose".to_vec());
        }
        let mut caught = false;
        let mut swept = 0usize;
        for r in 0..rounds {
            for k in &keys[n + r * step..n + (r + 1) * step] {
                db.put_key(0, k, b"new").unwrap();
            }
            let rep = db.try_compact().unwrap();
            assert_eq!(rep.ordered_shards_rebuilt, 1, "{rep:?}");
            caught |= !rep.lthash_verified;
            swept += rep.lthash_shards_verified;
        }
        assert!(caught, "a merge before every step hid the corrupted entry");
        assert!(swept >= 2, "rotation must move past the busy shard, swept {swept}");
    }

    #[test]
    fn incremental_verifier_exact_under_concurrent_inplace_overwrites() {
        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions {
            num_lanes: 1,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let n = 5_000usize;
        let keys = keys_on_shard(db.ordered.len(), 0, n);
        for (i, k) in keys.iter().enumerate() {
            db.put_key(0, k, format!("init_{i:05}").as_bytes()).unwrap();
        }
        let r1 = db.try_compact().unwrap();
        assert!(r1.lthash_verified && r1.crc_combine_verified);
        assert_eq!(r1.lthash_entries_verified, super::INCREMENTAL_VERIFY_BUDGET);
        assert_eq!(r1.lthash_shards_verified, 0);
        let (below_key, above_key) = {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.verify_state.active);
            let cur = shard.verify_state.cursor;
            assert_eq!(cur, super::INCREMENTAL_VERIFY_BUDGET);
            (
                shard.base.entries[100].0.to_vec(),
                shard.base.entries[cur + 200].0.to_vec(),
            )
        };

        // Overwrite keys BOTH below cursor (already hashed) and above cursor (not yet hashed)
        // directly in place while the shard's incremental scan is active!
        db.put_key(0, &below_key, b"updated_below_cursor").unwrap();
        db.put_key(0, &above_key, b"updated_above_cursor").unwrap();
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.active.is_empty() && shard.sealed.is_empty());
            assert!(shard.verify_state.active);
        }

        // Complete the second half of the rotating scan: must match `base_carried_lthash` exactly.
        let r2 = db.try_compact().unwrap();
        assert!(
            r2.lthash_verified && r2.crc_combine_verified,
            "incremental verifier must stay exact under in-place writes: {r2:?}"
        );
        assert_eq!(r2.lthash_shards_verified, 1);
        assert_eq!(db.verify_all_ordered_shards(), (n, true));
    }

    #[test]
    fn deferred_merge_threshold_and_mixed_delta_coalescing() {
        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions {
            num_lanes: 1,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(sim, opts).unwrap();
        let base_n = 4_000usize;
        let thresh = super::ordered_merge_threshold(base_n); // 4000 / 16 = 250
        assert_eq!(thresh, 250);
        let keys = keys_on_shard(db.ordered.len(), 0, base_n + thresh);

        for (i, k) in keys[..base_n].iter().enumerate() {
            db.put_key(0, k, format!("b_{i:05}").as_bytes()).unwrap();
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        // Hold `base` Arc to force overwrites + 10 new keys into deltas, then release.
        let held = Arc::clone(&db.ordered[0].lock().unwrap().base);
        for (i, k) in keys[..300].iter().enumerate() {
            db.put_key(0, k, format!("ow_{i:05}").as_bytes()).unwrap();
        }
        for (i, k) in keys[base_n..base_n + 10].iter().enumerate() {
            db.put_key(0, k, format!("new_{i:05}").as_bytes()).unwrap();
        }
        drop(held);

        // Compaction absorbs 300 overwrites in place and keeps only 10 new keys in 1 compact delta.
        let rep1 = db.try_compact().unwrap();
        assert!(rep1.lthash_verified && rep1.crc_combine_verified);
        assert_eq!(rep1.ordered_shards_rebuilt, 0);
        assert_eq!(rep1.ordered_overwrites_absorbed, 300);
        assert_eq!(rep1.ordered_deltas_deferred, 1);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert_eq!(shard.sealed.len(), 1);
            assert_eq!(shard.sealed[0].entries.len(), 10);
            assert!(shard.active.is_empty());
            assert_eq!(shard.base.len(), base_n);
        }

        // Insert remaining new keys to reach `thresh` (250 total) -> triggers full rebuild.
        for (i, k) in keys[base_n + 10..base_n + thresh].iter().enumerate() {
            db.put_key(0, k, format!("new2_{i:05}").as_bytes()).unwrap();
        }
        let rep2 = db.try_compact().unwrap();
        assert!(rep2.lthash_verified && rep2.crc_combine_verified);
        assert_eq!(rep2.ordered_shards_rebuilt, 1);
        assert_eq!(rep2.ordered_keys_rebuilt, base_n + thresh);
        {
            let shard = db.ordered[0].lock().unwrap();
            assert!(shard.sealed.is_empty() && shard.active.is_empty());
            assert_eq!(shard.base.len(), base_n + thresh);
        }
        assert_eq!(db.verify_all_ordered_shards(), (base_n + thresh, true));
    }

    #[test]
    fn workloads_insert_heavy_overwrite_only_and_mixed() {
        let sim = Arc::new(SimBackend::new(2));
        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let mut model = std::collections::BTreeMap::<Vec<u8>, Vec<u8>>::new();
        let shards = db.ordered_shard_count();

        // Phase 1: Insert-heavy (seed > 256 keys per shard so shards enter steady state).
        let per_shard = 320usize;
        let mut all_keys = Vec::new();
        for s in 0..shards {
            let ks = keys_on_shard(shards, s, per_shard + 30);
            for (i, k) in ks[..per_shard].iter().enumerate() {
                let v = format!("ins_{s}_{i:04}").into_bytes();
                db.put_key((i % 2) as u16, k, &v).unwrap();
                model.insert(k.clone(), v);
            }
            all_keys.push(ks);
        }
        let r_ins = db.try_compact().unwrap();
        assert!(r_ins.lthash_verified && r_ins.crc_combine_verified);
        assert_eq!(r_ins.ordered_shards_rebuilt, shards);

        // Phase 2: Overwrite-only (must NEVER rebuild TransportIndex).
        for round in 0..3usize {
            for (s, ks) in all_keys.iter().enumerate() {
                for (i, k) in ks[..per_shard].iter().enumerate().step_by(2) {
                    let v = format!("ow_{round}_{s}_{i:04}").into_bytes();
                    db.put_key((round % 2) as u16, k, &v).unwrap();
                    model.insert(k.clone(), v);
                }
            }
            let r_ow = db.try_compact().unwrap();
            assert!(r_ow.lthash_verified && r_ow.crc_combine_verified);
            assert_eq!(r_ow.ordered_shards_rebuilt, 0, "round {round}: overwrite-only rebuilt index");
            assert_eq!(r_ow.ordered_keys_rebuilt, 0);
        }

        // Phase 3: Mixed (overwrites + small batch of new keys per shard).
        for (s, ks) in all_keys.iter().enumerate() {
            for (i, k) in ks[..50].iter().enumerate() {
                let v = format!("mix_ow_{s}_{i:04}").into_bytes();
                db.put_key(0, k, &v).unwrap();
                model.insert(k.clone(), v);
            }
            for (i, k) in ks[per_shard..per_shard + 30].iter().enumerate() {
                let v = format!("mix_new_{s}_{i:04}").into_bytes();
                db.put_key(1, k, &v).unwrap();
                model.insert(k.clone(), v);
            }
        }
        let r_mix = db.try_compact().unwrap();
        assert!(r_mix.lthash_verified && r_mix.crc_combine_verified);
        assert_eq!(db.verify_all_ordered_shards(), (model.len(), true));

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xABCD_1234)), opts)
                .unwrap();
        for (k, v) in &model {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
            assert_eq!(reopened.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }

    #[test]
    fn randomized_concurrent_model_with_readers_writers_and_compaction() {
        use crate::manifold::fast_crc32;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        let encode = |key_id: u64, ver: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(24);
            out.extend_from_slice(&key_id.to_le_bytes());
            out.extend_from_slice(&ver.to_le_bytes());
            let tag = fast_crc32(&out);
            out.extend_from_slice(&tag.to_le_bytes());
            out
        };
        let decode_verify = |key_id: u64, bytes: &[u8]| -> u64 {
            assert_eq!(bytes.len(), 20, "torn value length for key {key_id}");
            let got_k = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let got_v = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let got_tag = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
            assert_eq!(got_k, key_id, "torn/mismatched key payload");
            assert_eq!(got_tag, fast_crc32(&bytes[0..16]), "torn/corrupted value CRC for key {key_id}");
            got_v
        };

        let num_lanes = 4usize;
        let sim = Arc::new(SimBackend::new(num_lanes));
        let opts = KibanOmegaOptions {
            num_lanes,
            ..KibanOmegaOptions::default()
        };
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap());
        let num_keys = 400usize;
        let committed: Arc<Vec<AtomicU64>> =
            Arc::new((0..num_keys).map(|_| AtomicU64::new(0)).collect());

        // Pre-seed half the keys so writers mix in-place overwrites and new inserts.
        for k in 0..200usize {
            let kb = format!("rnd:{k:05}");
            db.put_key((k % num_lanes) as u16, kb.as_bytes(), &encode(k as u64, 1))
                .unwrap();
            committed[k].store(1, Ordering::Release);
        }
        assert!(db.try_compact().unwrap().lthash_verified);

        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for rid in 0..3usize {
            let db_r = Arc::clone(&db);
            let comm_r = Arc::clone(&committed);
            let stop_r = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut seen = vec![0u64; num_keys];
                let mut rng = 0x5EED_0001u64 ^ (rid as u64).wrapping_mul(0x9E37_79B9);
                let mut next_u64 = || {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
                };
                while !stop_r.load(Ordering::Acquire) {
                    let k = (next_u64() as usize) % num_keys;
                    let pre = comm_r[k].load(Ordering::Acquire);
                    let kb = format!("rnd:{k:05}");
                    let val = db_r.get_key(kb.as_bytes());
                    if pre > 0 {
                        let bytes = val.expect("committed key vanished");
                        let v = decode_verify(k as u64, &bytes);
                        assert!(v >= pre, "stale read for key {k}: got {v} < pre-committed {pre}");
                        assert!(v >= seen[k], "non-monotonic read for key {k}: got {v} < seen {}", seen[k]);
                        seen[k] = v;
                    } else if let Some(bytes) = val {
                        let v = decode_verify(k as u64, &bytes);
                        assert!(v >= seen[k]);
                        seen[k] = v;
                    }
                    // Also exercise pipelined batch reads.
                    if (next_u64() & 7) == 0 {
                        let batch_ids: Vec<usize> =
                            (0..12).map(|_| (next_u64() as usize) % num_keys).collect();
                        let batch_keys: Vec<Vec<u8>> =
                            batch_ids.iter().map(|i| format!("rnd:{i:05}").into_bytes()).collect();
                        let batch_pres: Vec<u64> =
                            batch_ids.iter().map(|&i| comm_r[i].load(Ordering::Acquire)).collect();
                        let refs: Vec<&[u8]> = batch_keys.iter().map(Vec::as_slice).collect();
                        let res = db_r.get_batch_pipelined(&refs);
                        for ((&kid, &bpre), item) in batch_ids.iter().zip(&batch_pres).zip(res) {
                            if bpre > 0 {
                                let bytes = item.expect("committed key vanished in batch");
                                let v = decode_verify(kid as u64, &bytes);
                                assert!(v >= bpre, "stale batch read for key {kid}: {v} < {bpre}");
                                assert!(v >= seen[kid]);
                                seen[kid] = v;
                            } else if let Some(bytes) = item {
                                let v = decode_verify(kid as u64, &bytes);
                                assert!(v >= seen[kid]);
                                seen[kid] = v;
                            }
                        }
                    }
                }
            }));
        }

        let db_c = Arc::clone(&db);
        let stop_c = Arc::clone(&stop);
        let compactor = std::thread::spawn(move || {
            let mut runs = 0usize;
            loop {
                let rep = db_c.try_compact().unwrap();
                assert!(rep.lthash_verified && rep.crc_combine_verified, "{rep:?}");
                if runs.is_multiple_of(4) {
                    assert!(db_c.verify_all_ordered_shards().1);
                }
                runs += 1;
                if stop_c.load(Ordering::Acquire) && runs >= 2 {
                    break;
                }
            }
        });

        let mut writers = Vec::new();
        for wid in 0..4usize {
            let db_w = Arc::clone(&db);
            let comm_w = Arc::clone(&committed);
            writers.push(std::thread::spawn(move || {
                let mut rng = 0xCAFE_BABEu64 ^ (wid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let mut next_u64 = || {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
                };
                for _ in 0..600usize {
                    let k = wid + ((next_u64() as usize) % (num_keys / 4)) * 4;
                    let next_v = comm_w[k].load(Ordering::Relaxed) + 1;
                    let kb = format!("rnd:{k:05}");
                    let lane = (next_u64() as u16) % (num_lanes as u16);
                    db_w.put_key(lane, kb.as_bytes(), &encode(k as u64, next_v))
                        .unwrap();
                    comm_w[k].store(next_v, Ordering::Release);
                }
            }));
        }

        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        compactor.join().unwrap();
        for r in readers {
            r.join().unwrap();
        }

        let final_rep = db.try_compact().unwrap();
        assert!(final_rep.lthash_verified && final_rep.crc_combine_verified);
        assert!(db.verify_all_ordered_shards().1);

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(0xC0DE_0042)), opts)
                .unwrap();
        for (k, slot) in committed.iter().enumerate() {
            let expected_v = slot.load(Ordering::Acquire);
            let kb = format!("rnd:{k:05}");
            if expected_v == 0 {
                assert_eq!(db.get_key(kb.as_bytes()), None);
                assert_eq!(reopened.get_key(kb.as_bytes()), None);
            } else {
                let got_live = db.get_key(kb.as_bytes()).expect("missing live key");
                let got_reopen = reopened.get_key(kb.as_bytes()).expect("missing reopened key");
                assert_eq!(decode_verify(k as u64, &got_live), expected_v);
                assert_eq!(decode_verify(k as u64, &got_reopen), expected_v);
            }
        }
    }

    /// A write must not throw away the order of the delta's keys: the next scan would pay
    /// for sorting all of them again.
    #[test]
    fn writes_keep_the_delta_order() {
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(1)), opts).unwrap();
        let rebuilds = || -> Vec<_> {
            db.ordered.iter().map(|s| s.state.read().unwrap().delta_order.read().unwrap().rebuilds).collect()
        };
        let held = || -> usize {
            db.ordered.iter().map(|s| s.state.read().unwrap().delta_order.read().unwrap().sorted.len()).sum()
        };
        let key = |i: u32| i.wrapping_mul(0x9e37_79b9).to_be_bytes();
        for i in 0..2000 {
            db.put(&key(i), b"v").unwrap();
        }
        assert_eq!(held(), 0, "stores that never scan do not pay");
        assert_eq!(db.scan(b"", None, usize::MAX).len(), 2000);
        assert_eq!(rebuilds(), [1; 4]);
        for i in 2000..2500 {
            db.put(&key(i), b"v").unwrap();
            db.delete(&key(i - 2000)).unwrap();
            db.put(&key(i - 1), b"over").unwrap();
            assert_eq!(db.scan(b"", None, usize::MAX).len(), 2000);
        }
        assert_eq!(rebuilds(), [1; 4]);
        assert_eq!(held(), 2000, "deleted keys are let go");
        // Once the deltas are merged, there is nothing to keep.
        assert!(db.compact().lthash_verified);
        assert_eq!(db.scan(b"", None, usize::MAX).len(), 2000);
        assert_eq!(held(), 0);
        // Nor does it grow for ever if nobody scans any more.
        for i in 10_000..30_000 {
            db.put(&key(i), b"v").unwrap();
        }
        let fresh: usize = (db.ordered.iter())
            .map(|s| s.state.read().unwrap().delta_order.read().unwrap().fresh.len())
            .sum();
        assert!(fresh <= 4 * 1025, "{fresh}");
        assert_eq!(db.scan(b"", None, usize::MAX).len(), 22_000);
    }

    #[test]
    fn btx_crash_recovery_preserves_old_on_rollback_and_replays_deletes_on_commit() {
        use super::{Bitemporal, Extras, ValueLocator, btx_del_key, btx_ok_key};

        let sim = Arc::new(SimBackend::new(1));
        let opts = KibanOmegaOptions {
            num_lanes: 1,
            ..Default::default()
        };
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let agent = 7u32;
        let loc_of = |id: MemoryId| ValueLocator::new(id.arena_id(), id.offset());

        // 1. Seed a durable baseline record that a simulated branch merge wants to supersede.
        let (old_id, _) = db
            .put_memory_cognitive(
                agent,
                "baseline fact v1",
                &[1.0, 0.0],
                &[],
                0.0,
                1.0,
                0.0,
                Some("fact:city"),
            )
            .unwrap();

        // 2. Simulate an UNCOMMITTED merge crash: new record + btx:m + btx:d on disk, NO btx:ok.
        let tx_uncommitted = 0xDEAD_BEEFu64;
        let log = |tx_id| super::MergeLog {
            tx_id,
            lane: 0,
            markers: Default::default(),
            new_ids: Default::default(),
        };
        let (uncommitted_new_id, tok_new, _) = db
            .persist_indexed(
                None,
                Some(&log(tx_uncommitted)),
                agent,
                "uncommitted hallucination v2",
                &[0.0, 1.0],
                &[],
                0.0,
                1.0,
                1.0,
                Some("fact:city"),
                Bitemporal::point(1.0),
                Extras::default(),
                None,
                |idx, id, text, _| {
                    idx.insert_bitemporal(
                        id,
                        text,
                        &[0.0, 1.0],
                        &[],
                        0.0,
                        1.0,
                        1.0,
                        Some("fact:city"),
                        Bitemporal::point(1.0),
                    );
                },
                None,
            )
            .unwrap();
        let del_key = btx_del_key(tx_uncommitted, agent, old_id);
        let tok_del = db.put_sidecar(0, &del_key, &[]).unwrap();
        db.wal.wait_durable(tok_new);
        db.wal.wait_durable(tok_del);

        // Reboot after crash before btx:ok: old_id MUST survive, uncommitted_new_id MUST vanish
        // from cognitive search, get_id, recent_for_agent, and top_important.
        let sim2 = Arc::new(sim.crash_and_reboot(0xBEEF_0001));
        let db2 = KibanOmega::open_with_backend(Arc::clone(&sim2), opts.clone()).unwrap();
        assert_eq!(
            db2.get_id(old_id).unwrap().as_deref(),
            Some(b"baseline fact v1".as_slice())
        );
        assert_eq!(db2.get_id(uncommitted_new_id).unwrap(), None);
        let recent = db2.recent_for_agent(agent, 16);
        assert!(recent.iter().any(|item| item.locator == loc_of(old_id)));
        assert!(!recent.iter().any(|item| item.locator == loc_of(uncommitted_new_id)));
        let top = db2.top_important(agent, 16);
        assert!(top.iter().any(|item| item.locator == loc_of(old_id)));
        assert!(!top.iter().any(|item| item.locator == loc_of(uncommitted_new_id)));
        let hits = db2.search_cognitive(
            agent,
            "uncommitted hallucination",
            &[0.0, 1.0],
            2.0,
            8,
            HybridWeights::default(),
        );
        assert!(!hits.iter().any(|h| h.memory_id == uncommitted_new_id));

        // 3. Simulate a COMMITTED merge crash right after btx:ok (before pending_deletes ran).
        let tx_committed = 0xCAFE_BABEu64;
        let (committed_new_id, _, _) = db2
            .persist_indexed(
                None,
                Some(&log(tx_committed)),
                agent,
                "committed fact v2",
                &[0.0, 1.0],
                &[],
                0.0,
                1.0,
                2.0,
                Some("fact:city"),
                Bitemporal::point(2.0),
                Extras::default(),
                None,
                |idx, id, text, _| {
                    idx.insert_bitemporal(
                        id,
                        text,
                        &[0.0, 1.0],
                        &[],
                        0.0,
                        1.0,
                        2.0,
                        Some("fact:city"),
                        Bitemporal::point(2.0),
                    );
                },
                None,
            )
            .unwrap();
        let del_key2 = btx_del_key(tx_committed, agent, old_id);
        let _ = db2.put_sidecar(0, &del_key2, &[]).unwrap();
        let ok_tok = db2.put_sidecar(0, &btx_ok_key(tx_committed), &[]).unwrap();
        db2.wal.wait_durable(ok_tok);

        // Reboot after crash post-btx:ok: committed_new_id MUST survive and old_id MUST be gone.
        let sim3 = Arc::new(sim2.crash_and_reboot(0xBEEF_0002));
        let db3 = KibanOmega::open_with_backend(sim3, opts).unwrap();
        assert_eq!(db3.get_id(old_id).unwrap(), None);
        assert_eq!(
            db3.get_id(committed_new_id).unwrap().as_deref(),
            Some(b"committed fact v2".as_slice())
        );
    }

    /// Every memory of `agent` by its text, the way a reader sees them.
    fn texts(db: &KibanOmega<SimBackend>, agent: u32) -> Vec<String> {
        let ids = db.embedding_dims().into_iter().filter(|e| e.0 == agent).map(|e| e.1);
        let mut texts: Vec<_> =
            ids.map(|id| String::from_utf8(db.get_id(id).unwrap().unwrap()).unwrap()).collect();
        texts.sort();
        // Nothing without a search record either, which is what half a write looks like.
        assert_eq!(db.recent_for_agent(agent, 64).len(), texts.len().min(64));
        texts
    }

    fn put_on<B: crate::wal::StorageBackend>(db: &KibanOmega<B>, branch: u64, text: &str, fact: Option<&str>) {
        db.put_memory_on_branch(
            branch, "", text, &[1.0, 0.0], &[], 0.0, 1.0, 1.0, fact, Bitemporal::point(1.0),
            ProvenanceDraft::new(TrustTier::VerifiedAgent, "test"),
        )
        .unwrap();
    }

    /// The disks that crashes at each crash point of `run` would leave: with everything up to it
    /// synced, and with that part lost or torn which was written since the last sync.
    fn disks_after_crashes(sim: &Arc<SimBackend>, run: impl FnOnce()) -> Vec<Arc<SimBackend>> {
        let disks = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let (sim, seen) = (Arc::clone(sim), std::rc::Rc::clone(&disks));
        CRASH_HOOK.set(Some(Box::new(move |sync| {
            let mut disks = seen.borrow_mut();
            for torn in 0..2 {
                let seed = disks.len() as u64 * 7 + torn;
                disks.push(Arc::new(sim.crash_and_reboot(seed)));
            }
            // Every other time only, for more than one record to be lost.
            if disks.len() % 4 == 0 {
                sync();
                disks.push(Arc::new(sim.crash_and_reboot(0)));
                disks.push(Arc::new(sim.kill()));
            }
        })));
        run();
        CRASH_HOOK.set(None);
        disks.take()
    }

    /// Four branches which add, replace and delete memories, and what main has after each.
    fn batch_of_four<B: crate::wal::StorageBackend>(db: &KibanOmega<B>, agent: u32) -> (Vec<u64>, Vec<Vec<String>>) {
        let put = |text: &str| db.put_memory_cognitive(agent, text, &[1.0, 0.0], &[], 0.0, 1.0, 0.0, None);
        let [first, second] = ["old one", "old two"].map(|text| put(text).unwrap().0);
        db.sync_all().unwrap();
        let ids = db.fork_memory_branches(agent, "winner", 4).unwrap();
        put_on(db, ids[0], "a1", Some("shared"));
        put_on(db, ids[0], "a2", None);
        db.delete_memory_on_branch(ids[1], first).unwrap();
        put_on(db, ids[1], "b1", None);
        // Replaces a1, whose record goes.
        put_on(db, ids[2], "c1", Some("shared"));
        put_on(db, ids[2], "c2", None);
        db.delete_memory_on_branch(ids[3], second).unwrap();
        let states = [
            &["old one", "old two"][..],
            &["a1", "a2", "old one", "old two"],
            &["a1", "a2", "b1", "old two"],
            &["a2", "b1", "c1", "c2", "old two"],
            &["a2", "b1", "c1", "c2"],
        ];
        (ids, states.iter().map(|s| s.iter().map(|t| t.to_string()).collect()).collect())
    }

    #[test]
    fn a_crash_anywhere_in_a_batch_merge_leaves_whole_branches() {
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let (ids, states) = batch_of_four(&db, agent);
        let disks = disks_after_crashes(&sim, || {
            assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
        });
        assert_eq!(texts(&db, agent), states[4]);
        // Durable once the call has returned.
        let after = Arc::new(sim.crash_and_reboot(3));
        assert!(disks.len() > 100, "{}", disks.len());

        let mut reached = [0; 5];
        for (i, disk) in disks.into_iter().chain([after]).enumerate() {
            let db = KibanOmega::open_with_backend(Arc::clone(&disk), opts.clone()).unwrap();
            let found = texts(&db, agent);
            let state = states.iter().position(|s| *s == found);
            reached[state.unwrap_or_else(|| panic!("crash {i} left {found:?}"))] += 1;
            // What recovery did stays, and it keeps its hands off what comes later.
            db.put_new(agent, 1.0, 9.0, b"plain").unwrap();
            db.sync_all().unwrap();
            drop(db);
            let again = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(1)), opts.clone()).unwrap();
            assert_eq!(again.recent_for_agent(agent, 64).len(), found.len() + 1, "crash {i}");
            let kept = again.embedding_dims().len();
            assert_eq!(kept, found.len(), "crash {i}");
        }
        assert!(reached.iter().all(|&n| n > 0), "{reached:?}");
    }

    /// The first branches of a batch may be durable long before the last.
    #[test]
    fn a_batch_merge_waits_for_its_last_branch_too() {
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let (ids, states) = batch_of_four(&db, agent);
        let mut points = 0;
        CRASH_HOOK.set(Some(Box::new(move |sync| {
            points += 1;
            // The first branch has six of these.
            if points == 8 {
                sync();
            }
        })));
        assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
        CRASH_HOOK.set(None);
        let db = KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(2)), opts).unwrap();
        assert_eq!(texts(&db, agent), states[4]);
    }

    /// Whether a crash left whole branches, none of a merge's own half-written records, and every
    /// write of others which was `acked`. `others` may be there. Then writes one more.
    fn check_after_crash<B: crate::wal::StorageBackend>(
        db: &KibanOmega<B>,
        agent: u32,
        states: &[Vec<String>],
        acked: &[MemoryId],
        others: &[MemoryId],
        what: &str,
    ) -> MemoryId {
        let mut found = Vec::new();
        let mut plain = std::collections::BTreeSet::new();
        let searchable: Vec<_> = db.embedding_dims().into_iter().map(|e| e.1).collect();
        for e in db.wal.agent_memories(agent) {
            let id = db.wal.with_shard(0, |st| {
                st.manifold.get_at_locator(e.locator.arena_id(), e.locator.offset()).unwrap().0
            });
            if searchable.contains(&id) {
                found.push(String::from_utf8(db.get_id(id).unwrap().unwrap()).unwrap());
            } else {
                assert!(others.contains(&id), "{what}: half of a merge is still there");
                plain.insert(id);
            }
        }
        found.sort();
        assert!(states.contains(&found), "{what} left {found:?}");
        for id in acked {
            assert!(plain.contains(id), "{what} lost a confirmed write");
        }
        db.put_new(agent, 1.0, 1.0, b"a1").unwrap().0
    }

    /// `put_new` does not wait for a merge of the same agent, so its records can be anywhere
    /// between those of the merge, and look just like them.
    #[test]
    fn a_crash_in_a_merge_keeps_what_others_wrote_meanwhile() {
        type Seen = (Arc<SimBackend>, Vec<MemoryId>, Vec<MemoryId>);
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap());
        let (ids, states) = batch_of_four(&db, agent);
        let disks = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Seen>::new()));
        let (seen, writer, disk) = (std::rc::Rc::clone(&disks), Arc::clone(&db), Arc::clone(&sim));
        let (mut others, mut acked, mut point) = (Vec::new(), Vec::new(), 0u64);
        CRASH_HOOK.set(Some(Box::new(move |sync| {
            point += 1;
            let image = |acked: &Vec<_>, others: &Vec<_>, seed| {
                seen.borrow_mut().push((Arc::new(disk.crash_and_reboot(seed)), acked.clone(), others.clone()));
            };
            image(&acked, &others, point * 2);
            // Between a marker and its record nobody else can write.
            if writer.hot_shards[0].try_write().is_ok() {
                let text: &[u8] = if point % 2 == 0 { b"a1" } else { b"a2" };
                let write = || writer.put_new(agent, 1.0, 1.0, text).unwrap();
                let (id, token) = std::thread::scope(|s| s.spawn(write).join().unwrap());
                others.push(id);
                if point % 3 != 0 {
                    writer.wait_durable(token).unwrap();
                    acked.clone_from(&others);
                }
            } else if point % 4 == 0 {
                sync();
                acked.clone_from(&others);
            }
            image(&acked, &others, point * 2 + 1);
        })));
        assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
        CRASH_HOOK.set(None);
        drop(db);
        let disks = disks.take();
        assert!(disks.len() > 60, "{}", disks.len());

        for (i, (disk, acked, others)) in disks.into_iter().enumerate() {
            // Recovery itself can be hit as well.
            let again = if i % 3 == 0 {
                let first = Arc::new(disk.crash_and_reboot(0));
                disks_after_crashes(&first, || {
                    KibanOmega::open_with_backend(Arc::clone(&first), opts.clone()).unwrap();
                })
            } else {
                Vec::new()
            };
            for (j, disk) in [disk].into_iter().chain(again).enumerate() {
                let what = format!("crash {i}, crash {j} of recovery");
                let db = KibanOmega::open_with_backend(Arc::clone(&disk), opts.clone()).unwrap();
                let new = check_after_crash(&db, agent, &states, &acked, &others, &what);
                db.sync_all().unwrap();
                let disk = Arc::new(disk.crash_and_reboot(4));
                drop(db);
                let db = KibanOmega::open_with_backend(disk, opts.clone()).unwrap();
                let both = |ids: &[MemoryId]| [ids, &[new]].concat();
                check_after_crash(&db, agent, &states, &both(&acked), &both(&others), &format!("{what}, reopened"));
            }
        }
    }

    /// The same with compactions, purges and checkpoints at every step they can come at, the one
    /// between a marker and its record included.
    #[test]
    fn a_crash_in_a_merge_during_upkeep_keeps_what_others_wrote() {
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let root = std::env::temp_dir().join(format!("kiban_merge_upkeep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // On an empty store, a checkpoint can have a merge's marker and no search record at all.
        for (run, empty) in [false, true, false, true].into_iter().enumerate() {
            let dir = root.join(format!("run{run}"));
            std::fs::create_dir_all(&dir).unwrap();
            let db = Arc::new(KibanOmega::open(&dir, opts.clone()).unwrap());
            let (ids, states) = if empty {
                let id = db.fork_memory_branch(agent, "first");
                put_on(&db, id, "a1", None);
                (vec![id], vec![vec![], vec!["a1".to_owned()]])
            } else {
                batch_of_four(&db, agent)
            };
            let images = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let (seen, writer, from, to) = (images.clone(), Arc::clone(&db), dir.clone(), root.clone());
            let (mut others, mut point) = (Vec::new(), 0usize);
            CRASH_HOOK.set(Some(Box::new(move |_| {
                point += 1;
                std::thread::scope(|s| {
                    let upkeep = || {
                        let can_write = writer.hot_shards[0].try_write().is_ok();
                        let mut new = None;
                        if can_write {
                            new = Some(writer.put_new(agent, 1.0, 1.0, b"a1").unwrap().0);
                        }
                        // Part of the merge holds this one, which keeps all three out.
                        if writer.aux.try_lock().is_ok() {
                            if can_write {
                                let trash = writer.put_new(agent + 1, 1.0, 1.0, b"trash").unwrap().0;
                                assert!(writer.delete_memory(agent + 1, trash).unwrap().is_some());
                            }
                            match (point + run / 2) % 3 {
                                0 if can_write || writer.wal.can_purge() => drop(writer.purge_deleted().unwrap()),
                                2 if can_write => assert!(writer.flush_checkpoint().unwrap().is_some()),
                                _ => drop(writer.try_compact().unwrap()),
                            }
                        }
                        writer.wal.flush_lane_for_commit(0).unwrap();
                        new
                    };
                    others.extend(s.spawn(upkeep).join().unwrap());
                });
                let image = to.join(format!("run{run}-{point}"));
                std::fs::create_dir(&image).unwrap();
                for file in std::fs::read_dir(&from).unwrap().map(Result::unwrap) {
                    std::fs::copy(file.path(), image.join(file.file_name())).unwrap();
                }
                seen.borrow_mut().push((image, others.clone()));
            })));
            assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
            CRASH_HOOK.set(None);
            drop(db);
            let images = images.take();
            assert!(images.len() > if empty { 5 } else { 30 }, "{}", images.len());
            for (image, mut others) in images {
                for open in ["first", "second"] {
                    let what = format!("{}, {open} open", image.display());
                    let db = KibanOmega::open(&image, opts.clone()).unwrap();
                    others.push(check_after_crash(&db, agent, &states, &others, &others, &what));
                    db.sync_all().unwrap();
                }
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// If `btx:ok` went first, the next open would take a finished merge for an unfinished one.
    #[test]
    fn a_crash_during_recovery_does_not_undo_a_merge() {
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let (ids, states) = batch_of_four(&db, agent);
        for &id in &ids {
            db.merge_memory_branch_async(id).unwrap();
        }
        db.sync_all().unwrap();
        let markers = |db: &KibanOmega<SimBackend>| {
            db.wal.with_shard(0, |st| {
                st.live_keys.iter().filter(|(k, e)| k.starts_with(super::BTX_PREFIX) && !e.is_delete).count()
            })
        };
        assert!(markers(&db) >= 12);
        let sim = Arc::new(sim.crash_and_reboot(1));
        let disks = disks_after_crashes(&sim, || {
            let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
            assert_eq!(markers(&db), 0);
        });
        assert!(disks.len() > 20, "{}", disks.len());
        for (i, disk) in disks.into_iter().enumerate() {
            let db = KibanOmega::open_with_backend(disk, opts.clone()).unwrap();
            assert_eq!(texts(&db, agent), states[4], "crash {i}");
        }
    }

    #[test]
    fn a_merge_that_fails_halfway_leaves_nothing_behind() {
        let agent = 7;
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let (ids, states) = batch_of_four(&db, agent);
        let diff = db.diff_memory_branch(ids[0]).unwrap();
        for step in ["memory", "search record", "commit"] {
            let disks = disks_after_crashes(&sim, || {
                FAIL_AT.set(Some(step));
                let results = db.merge_memory_branches(&ids[..1]);
                let error = results[0].as_ref().unwrap_err().to_string();
                assert_eq!(error, format!("{step} failed for a test"));
            });
            assert_eq!(texts(&db, agent), states[0], "{step}");
            assert_eq!(db.diff_memory_branch(ids[0]).unwrap(), diff);
            assert!(!disks.is_empty());
            for disk in disks {
                let db = KibanOmega::open_with_backend(disk, opts.clone()).unwrap();
                assert_eq!(texts(&db, agent), states[0], "{step}");
            }
            // No marker is left.
            db.sync_all().unwrap();
            db.wal.with_shard(0, |st| {
                assert!(st.live_keys.iter().all(|(k, e)| e.is_delete || !k.starts_with(super::BTX_PREFIX)));
            });
        }
        // What others write now is not part of it.
        db.put_new(agent, 1.0, 9.0, b"plain").unwrap();
        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(5)), opts.clone()).unwrap();
        assert_eq!(reopened.recent_for_agent(agent, 64).len(), 3);
        assert_eq!(reopened.embedding_dims().len(), 2);

        // The branch is still there, and merges as if nothing had happened. So do the others,
        // while one in the middle of a batch fails.
        assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok));
        let reopened = KibanOmega::open_with_backend(Arc::new(sim.crash_and_reboot(6)), opts).unwrap();
        assert_eq!(reopened.embedding_dims().len(), states[4].len());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn open_and_drop_does_not_leak_threads_or_fds() {
        let base = std::env::temp_dir().join(format!(
            "kiban_fd_leak_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // Only this test's own files: others open stores in the same process at the same time.
        let open_here = || {
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|fd| std::fs::read_link(fd.ok()?.path()).ok())
                .filter(|target| target.starts_with(&base))
                .count()
        };

        for i in 0..24 {
            let dir = base.join(format!("s{i}"));
            let opts = KibanOmegaOptions {
                num_lanes: 2,
                ..Default::default()
            };
            let db = KibanOmega::open(&dir, opts).unwrap();
            db.put_memory_cognitive(1, "hello", &[], &[], 0.0, 1.0, 1.0, None)
                .unwrap();
            assert_ne!(open_here(), 0, "the check does not see an open store");
        }

        let left = open_here();
        let _ = std::fs::remove_dir_all(&base);
        // A background thread that is not stopped keeps its store, and all 8 to 9 of its files.
        assert_eq!(left, 0, "files still open after 24 stores were dropped");
    }

    #[test]
    fn audit_round2_btx_key_reservation_ghost_put_new_and_metadata_guard() {
        use super::{
            Bitemporal, ProvenanceDraft, SecretGuardMode, TrustTier, btx_item_key,
        };
        use std::io;

        let sim = Arc::new(SimBackend::new(1));
        let mut opts = KibanOmegaOptions {
            num_lanes: 1,
            ..Default::default()
        };
        opts.secret_guard = SecretGuardMode::Reject;
        let db = KibanOmega::open_with_backend(Arc::clone(&sim), opts.clone()).unwrap();
        let agent = 9u32;

        // 1. User-forged \x00btx: keys must be rejected by put_key and put.
        let (victim_id, _) = db
            .put_memory_cognitive(agent, "precious victim", &[], &[], 0.0, 1.0, 1.0, None)
            .unwrap();
        let forged = btx_item_key(0, agent, 1);
        assert_eq!(
            db.put_key(0, &forged, b"").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            db.put(&forged, b"").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );

        // 2. Metadata secret guard in Reject mode rejects secrets in scope, fact_key, entities,
        //    and provenance.source BEFORE any WAL write.
        let secret = concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz");
        assert_eq!(
            db.put_memory_scoped(
                agent,
                secret,
                "benign text",
                &[],
                &[],
                0.0,
                1.0,
                2.0,
                None,
                Bitemporal::point(2.0),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            db.put_memory_scoped(
                agent,
                "ops",
                "benign text",
                &[],
                &[secret],
                0.0,
                1.0,
                2.0,
                None,
                Bitemporal::point(2.0),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            db.put_memory_with_provenance(
                agent,
                "ops",
                "benign text",
                &[],
                &[],
                0.0,
                1.0,
                2.0,
                Some(secret),
                Bitemporal::point(2.0),
                ProvenanceDraft::new(TrustTier::VerifiedAgent, "ok"),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            db.put_memory_with_provenance(
                agent,
                "ops",
                "benign text",
                &[],
                &[],
                0.0,
                1.0,
                2.0,
                None,
                Bitemporal::point(2.0),
                ProvenanceDraft::new(TrustTier::VerifiedAgent, secret),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::PermissionDenied
        );

        // 3. Crash between btx:m + put_new and the search record must roll back the ghost mem:
        //    record, leave alone what somebody else wrote right after it, and NEVER expose \x00btx:* markers in the ordered KV map after reopen.
        let tx_crash = 0x1122_3344u64;
        let mark = |seq| db.put_sidecar(0, &btx_item_key(tx_crash, agent, seq), &[]).map(drop);
        let (ghost_id, _) = db.put_new_after(agent, 1.0, 3.0, b"speculative ghost", mark, None).unwrap();
        let (plain_id, tok) = db.put_new(agent, 1.0, 3.0, b"speculative ghost").unwrap();
        db.wal.wait_durable(tok);

        let sim2 = Arc::new(sim.crash_and_reboot(0xA0D1_0001));
        let db2 = KibanOmega::open_with_backend(sim2, opts).unwrap();
        assert_eq!(
            db2.get_id(victim_id).unwrap().as_deref(),
            Some(b"precious victim".as_slice())
        );
        assert_eq!(db2.get_id(ghost_id).unwrap(), None);
        assert!(db2.get_id(plain_id).unwrap().is_some());
        assert!(db2.scan(b"\x00btx:", None, 16).is_empty());
    }

    /// Nothing retries a failed write while a store is being opened, so the error has to come out.
    #[test]
    fn a_disk_error_while_a_delete_is_finished_fails_the_open() {
        let opts = KibanOmegaOptions { num_lanes: 1, ..Default::default() };
        let sim = Arc::new(SimBackend::new(1));
        let db = KibanOmega::open_with_backend(sim.clone(), opts.clone()).unwrap();
        let (id, _) = db.put_memory_cognitive(1, "note", &[1.0, 2.0], &[], 0.0, 1.0, 1.0, None).unwrap();
        db.sync_all().unwrap();
        let key = crate::cognitive::CognitiveRecord::wal_key(1, id);
        db.erase_sidecar(&db.aux.lock().unwrap(), &key).unwrap();
        db.sync_all().unwrap();

        let disk = Arc::new(DbFaultBackend::new(Arc::new(sim.crash_and_reboot(0xDE1F))));
        disk.fail_sync.store(true, std::sync::atomic::Ordering::SeqCst);
        let error = KibanOmega::open_with_backend(disk.clone(), opts.clone()).err().expect("the disk fails");
        assert!(error.to_string().contains("injected db fdatasync error"), "{error}");
        disk.fail_sync.store(false, std::sync::atomic::Ordering::SeqCst);
        let db = KibanOmega::open_with_backend(disk, opts).unwrap();
        assert_eq!(db.get_id(id).unwrap(), None);
    }

    /// A delete erases the search record, then the text. The next open finishes one that a crash cut
    /// in between.
    #[test]
    fn a_crash_leaves_no_half_deleted_memory() {
        let dir = std::env::temp_dir().join(format!("kiban_half_deleted_{}", std::process::id()));
        for checkpoint in [false, true] {
            let _ = std::fs::remove_dir_all(&dir);
            let (store, crashed) = (dir.join("store"), dir.join("crashed"));
            let opts = KibanOmegaOptions { num_lanes: 2, ..Default::default() };
            let db = KibanOmega::open(&store, opts.clone()).unwrap();
            let save = |i| db.put_memory_cognitive(1, &format!("note {i}"), &[1.0, 2.0], &[], 0.0, 1.0, i as f64, None);
            let ids = [0, 1, 2].map(|i| save(i).unwrap().0);
            // The first search record of this one is deleted as well, but it has a newer one.
            db.set_embeddings(1, &[(ids[0], &[2.0, 1.0])]).unwrap();
            db.sync_all().unwrap();
            if checkpoint {
                db.flush_checkpoint().unwrap();
            }
            let key = crate::cognitive::CognitiveRecord::wal_key(1, ids[1]);
            db.erase_sidecar(&db.aux.lock().unwrap(), &key).unwrap();
            db.sync_all().unwrap();
            std::fs::create_dir_all(&crashed).unwrap();
            for file in std::fs::read_dir(&store).unwrap().map(|f| f.unwrap()) {
                if file.file_type().unwrap().is_file() {
                    std::fs::copy(file.path(), crashed.join(file.file_name())).unwrap();
                }
            }

            for reopened in [false, true] {
                let db = KibanOmega::open(&crashed, opts.clone()).unwrap();
                assert_eq!(db.loaded_from_checkpoint(), checkpoint || reopened);
                assert_eq!(db.get_id(ids[1]).unwrap(), None);
                assert_eq!((db.recent_for_agent(1, 10).len(), db.top_important(1, 10).len()), (2, 2));
                let mut found: Vec<_> = db.embedding_dims().into_iter().map(|(_, id, _)| id).collect();
                found.sort();
                assert_eq!(found, [ids[0], ids[2]]);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reject_guard_checks_every_metadata_field_for_builtin_and_known_secrets() {
        use super::{KnownSecret, SecretGuardMode};
        use std::io;

        let builtin = concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz");
        let raw_known = "internal:0123456789ab";
        for count in [0usize, 83, 500] {
            let known: Vec<KnownSecret> = (0..count)
                .map(|i| {
                    let raw = if i + 1 == count {
                        raw_known.to_owned()
                    } else {
                        format!("internal:{i:012}")
                    };
                    KnownSecret::new(format!("known-{i}"), raw.into_bytes())
                })
                .collect();
            let opts = KibanOmegaOptions {
                num_lanes: 1,
                secret_guard: SecretGuardMode::Reject,
                known_secrets: known,
                ..Default::default()
            };
            let db =
                KibanOmega::open_with_backend(Arc::new(SimBackend::new(1)), opts).unwrap();
            let agent = 11u32;
            let bt = Bitemporal::point(2.0);
            let mut rejected = 0usize;
            for secret in std::iter::once(builtin).chain((count > 0).then_some(raw_known)) {
                for field in ["scope", "fact_key", "entities", "source"] {
                    let result: io::Result<()> = match field {
                        "scope" => db
                            .put_memory_scoped(
                                agent, secret, "benign", &[], &[], 0., 1., 2., None, bt,
                            )
                            .map(|_| ()),
                        "fact_key" => db
                            .put_memory_scoped(
                                agent, "ops", "benign", &[], &[], 0., 1., 2., Some(secret), bt,
                            )
                            .map(|_| ()),
                        "entities" => db
                            .put_memory_scoped(
                                agent, "ops", "benign", &[], &[secret], 0., 1., 2., None, bt,
                            )
                            .map(|_| ()),
                        "source" => db
                            .put_memory_with_provenance(
                                agent,
                                "ops",
                                "benign",
                                &[],
                                &[],
                                0.,
                                1.,
                                2.,
                                None,
                                bt,
                                ProvenanceDraft::new(TrustTier::VerifiedAgent, secret),
                            )
                            .map(|_| ()),
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        result.unwrap_err().kind(),
                        io::ErrorKind::PermissionDenied,
                        "{count} known secrets, {field} with {secret:?}"
                    );
                    rejected += 1;
                }
            }
            let expected = if count > 0 { 8 } else { 4 };
            assert_eq!(rejected, expected);
            db.put_memory_with_provenance(
                agent,
                "ops",
                "benign",
                &[],
                &[],
                0.,
                1.,
                2.,
                None,
                bt,
                ProvenanceDraft::new(TrustTier::VerifiedAgent, "clean-source"),
            )
            .unwrap();
        }
    }
}

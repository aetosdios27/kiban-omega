//! A1a + A1c — Multi-Lane WAL Engine with Light-Cone Commit (`DurabilityToken`,
//! `CausalTokenVec`, `durable_frontier`, `wait_durable`, `output_gate`),
//! double-buffered lock-free background flushing, wired directly to
//! `ValueManifold` and `CrystalRegistry`, with `GF(2^8)` torn-sector parity
//! self-healing on recovery.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::algebra::{HlcStamp, JoinSemilattice, ValueLocator};
use crate::compress::LangCodec;
use crate::crystal::{BaseEntry, CrystalRegistry, CrystalWrite};
use crate::integrity::LtHash;
use crate::manifold::{DedupManifold, MemoryId, ValueManifold};
use crate::simd::gf256::{ldc_encode_parity, ldc_reconstruct_stripe};
use crate::wal::backend::{ColdExtentMeta, StorageBackend};
use crate::wal::live_keys::LiveKeyMap;
use crate::wal::frame::{
    FLAG_DATA, FLAG_LARGE_CONT, FLAG_LARGE_START, FRAME_HEADER_LEN,
    FRAME_MAX_PAYLOAD, FRAME_SIZE, LARGE_CHUNK_HEADER_LEN, LARGE_CHUNK_MAX_DATA, MAX_RECORD_BYTES,
    PARITY_STRIPE_K, WalOp, WalRecord, chain_hash, compute_frame_crc, durable_mark,
    DecodedFramePayload, decode_frame, encode_frame_with_flags,
    missing_next,
};

/// Wire magic matching `src/wal/frame.rs` (`"KWAL"`).
mod segments;
pub(crate) use segments::in_parallel;
use segments::{SegmentAccounting, SupersededLog, replay_segment};

const WAL_FRAME_MAGIC: u32 = 0x4B57_414C;
/// Threshold above which intra-lane parity/verification/LtHash work uses bounded threads.
const PARALLEL_COMPACT_ITEMS: usize = 2048;
/// Maximum worker threads spawned for intra-lane parallel compaction stages.
const MAX_LANE_WORKERS: usize = 8;
/// Minimum stripe count to fan out parity encode/verify across workers.
const PARALLEL_PARITY_STRIPES: usize = 64;
/// Minimum frame count to fan out frame verification across workers.
const PARALLEL_VERIFY_FRAMES: usize = 128;
/// Minimum live record count on a lane to fan out compacted frame building across workers.
const PARALLEL_BUILD_KEYS: usize = 8192;
/// Number of compressed records installed per brief shard write-lock slice.
const INSTALL_SLICE_SIZE: usize = 16;

/// Maximum lanes tracked in a fixed-size stack `CausalTokenVec`.
pub const MAX_CAUSAL_LANES: usize = 16;
/// Lane number of tokens for writes to the pocket L0 tier, which has a journal of its own:
/// their `lsn` is an epoch. Only `KibanOmega` can wait for them, not the `WalEngine`.
pub const L0_LANE: u16 = MAX_CAUSAL_LANES as u16;

/// Opaque durability handle returned immediately by `WalEngine::put()` / `delete()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DurabilityToken {
    pub lane_id: u16,
    pub lsn: u64,
}

/// Multi-lane causal dependency vector (`[u64; MAX_CAUSAL_LANES]`, `JoinSemilattice`
/// under elementwise `max`).
///
/// Tracks transitive cross-lane causal dependencies: if Core A writes unsynced
/// on lane 0 (`tok_a`), and Core B reads it and writes on lane 1 (`tok_b`),
/// `CausalTokenVec::from_token(tok_a).join(&CausalTokenVec::from_token(tok_b))`
/// ensures `output_gate_causal` waits until BOTH lanes are durable!
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausalTokenVec {
    /// One per WAL lane, and the last one ([`L0_LANE`]) for the pocket L0 tier.
    pub lsns: [u64; MAX_CAUSAL_LANES + 1],
}

impl CausalTokenVec {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            lsns: [0u64; MAX_CAUSAL_LANES + 1],
        }
    }

    #[inline]
    pub const fn from_token(token: DurabilityToken) -> Self {
        let mut lsns = [0u64; MAX_CAUSAL_LANES + 1];
        let idx = token.lane_id as usize;
        if idx <= MAX_CAUSAL_LANES {
            lsns[idx] = token.lsn;
        }
        Self { lsns }
    }

    #[inline]
    pub fn record_token(&mut self, token: DurabilityToken) {
        let idx = token.lane_id as usize;
        debug_assert!(idx <= MAX_CAUSAL_LANES);
        if idx <= MAX_CAUSAL_LANES && token.lsn > self.lsns[idx] {
            self.lsns[idx] = token.lsn;
        }
    }
}

impl JoinSemilattice for CausalTokenVec {
    #[inline]
    fn bottom() -> Self {
        Self::empty()
    }

    #[inline]
    fn join(&self, other: &Self) -> Self {
        let mut out = [0u64; MAX_CAUSAL_LANES + 1];
        for i in 0..=MAX_CAUSAL_LANES {
            out[i] = self.lsns[i].max(other.lsns[i]);
        }
        Self { lsns: out }
    }

    #[inline]
    fn join_assign(&mut self, other: &Self) {
        for i in 0..=MAX_CAUSAL_LANES {
            if other.lsns[i] > self.lsns[i] {
                self.lsns[i] = other.lsns[i];
            }
        }
    }
}

/// Snapshot of the durable LSN across every WAL lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurableFrontier {
    pub lane_lsns: Vec<u64>,
}

impl DurableFrontier {
    #[inline]
    pub fn satisfies(&self, token: DurabilityToken) -> bool {
        self.lane_lsns
            .get(token.lane_id as usize)
            .is_some_and(|&d| d >= token.lsn)
    }

    #[inline]
    pub fn satisfies_causal(&self, causal: &CausalTokenVec) -> bool {
        for (lane_id, &req_lsn) in causal.lsns.iter().enumerate() {
            if req_lsn > 0 {
                let dur = self.lane_lsns.get(lane_id).copied().unwrap_or(0);
                if dur < req_lsn {
                    return false;
                }
            }
        }
        true
    }
}

/// Telemetry returned by `output_gate()` / `output_gate_causal()`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateWaitStats {
    pub was_already_durable: bool,
    pub wait_duration: Duration,
    pub fsync_to_release: Duration,
}

/// Configuration for `WalEngine`.
#[derive(Clone, Copy, Debug)]
pub struct WalConfig {
    pub num_lanes: usize,
    pub enable_parity: bool,
    pub bg_flush_interval: Duration,
    pub arena_capacity: usize,
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            num_lanes: 4,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(2),
            arena_capacity: ValueManifold::DEFAULT_ARENA_CAPACITY,
        }
    }
}

/// What a write has to survive before its caller goes on. The names are those of SQLite's
/// `synchronous` setting in WAL mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Durability {
    /// The death of the process, `SIGKILL` included. The record is in the log and the kernel has
    /// it, but a power cut or a crash of the system can take back what was written since the last
    /// `fdatasync`. The background flusher syncs every [`WalConfig::bg_flush_interval`].
    Normal,
    /// A power cut too: the log is synced.
    #[default]
    Full,
}

#[repr(C, align(64))]
struct LaneDurability {
    durable_lsn: AtomicU64,
    /// Up to where the log is written, though maybe not synced. See [`Self::written`].
    written_lsn: AtomicU64,
    last_fsync_done_ns: AtomicU64,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

impl LaneDurability {
    fn new() -> Self {
        Self {
            durable_lsn: AtomicU64::new(0),
            written_lsn: AtomicU64::new(0),
            last_fsync_done_ns: AtomicU64::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    /// Up to where a killed process loses nothing.
    #[inline]
    fn written(&self) -> u64 {
        self.written_lsn.load(Ordering::Acquire).max(self.durable_lsn.load(Ordering::Acquire))
    }
}

/// Durability tokens address individual records, not frames: `(frame_lsn << 16) | records`.
/// A frame that is still filling can be made durable several times as it grows, and a
/// token is durable exactly when the frame version on disk already holds its record.
const REC_SHIFT: u32 = 16;

#[inline]
const fn token_pos(frame_lsn: u64, records: u32) -> u64 {
    (frame_lsn << REC_SHIFT) | records as u64
}

/// A full or sealed payload batch ready to be encoded and written to disk
/// completely outside the foreground `LaneBuffer` lock!
struct ReadyBatch {
    lsn: u64,
    max_stamp: HlcStamp,
    record_count: u32,
    payload: Vec<u8>,
    /// `false` for a snapshot of the still-filling frame (rewritten later as it grows).
    sealed: bool,
    /// Frame flag (`FLAG_DATA`, `FLAG_LARGE_START`, or `FLAG_LARGE_CONT`).
    flags: u16,
}

/// Makes a record that belongs to the memory with this id, and hands its key and value over.
pub(crate) type NextRecord<'a> = dyn FnMut(MemoryId, &mut dyn FnMut(&[u8], &[u8])) + 'a;

/// Foreground double-buffered append state for a single lane.
///
/// Foreground `put()` ONLY touches this tiny lock (pure RAM append, zero syscalls!).
/// Background flusher swaps out `ready_batches` + `pending_payload` in ~50 ns and
/// performs all framing, `pwrite`, parity encoding, and `fdatasync` under `LaneIoState`.
struct LaneFront {
    lane_id: u16,
    scan_debt: u64,
    tombstones: BTreeMap<Vec<u8>, WalRecord>,
    next_lsn: u64,
    pending_payload: Vec<u8>,
    spare_payload: Vec<u8>,
    pending_records: u32,
    pending_max_stamp: HlcStamp,
    buffered_lsn: u64,
    ready_batches: Vec<ReadyBatch>,
}

impl LaneFront {
    fn new(lane_id: u16) -> Self {
        Self {
            lane_id,
            scan_debt: 0,
            tombstones: BTreeMap::new(),
            next_lsn: 1,
            pending_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            spare_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            pending_records: 0,
            pending_max_stamp: HlcStamp::ZERO,
            buffered_lsn: 0,
            ready_batches: Vec::new(),
        }
    }

    /// Marks the record appended last, of `enc_len` bytes, as one that needs the next one.
    fn last_needs_next(&mut self, enc_len: usize) {
        if enc_len <= FRAME_MAX_PAYLOAD {
            let at = self.pending_payload.len() - enc_len;
            crate::wal::frame::set_needs_next(&mut self.pending_payload[at..]);
        } else {
            let first = self.ready_batches.iter_mut().rfind(|b| b.flags == FLAG_LARGE_START);
            let first = first.expect("a large record was just appended");
            crate::wal::frame::set_needs_next(&mut first.payload[LARGE_CHUNK_HEADER_LEN..]);
        }
    }

    fn seal_pending(&mut self) {
        if self.pending_records == 0 {
            return;
        }
        let mut payload = if self.spare_payload.capacity() >= FRAME_MAX_PAYLOAD {
            let mut buf = Vec::new();
            std::mem::swap(&mut buf, &mut self.spare_payload);
            buf.clear();
            buf
        } else {
            Vec::with_capacity(FRAME_MAX_PAYLOAD)
        };
        std::mem::swap(&mut payload, &mut self.pending_payload);

        let lsn = self.next_lsn;
        self.ready_batches.push(ReadyBatch {
            lsn,
            max_stamp: self.pending_max_stamp,
            record_count: self.pending_records,
            payload,
            sealed: true,
            flags: FLAG_DATA,
        });
        self.next_lsn += 1;
        self.pending_records = 0;
        self.pending_max_stamp = HlcStamp::ZERO;
    }

    /// Copy of the still-filling frame, so a commit can make it durable without sealing it.
    fn snapshot_open(&self) -> Option<ReadyBatch> {
        (self.pending_records > 0).then(|| ReadyBatch {
            lsn: self.next_lsn,
            max_stamp: self.pending_max_stamp,
            record_count: self.pending_records,
            payload: self.pending_payload.clone(),
            sealed: false,
            flags: FLAG_DATA,
        })
    }
}

/// How many file positions the versions of one frame can take up. While one holds the last durable
/// version and another the one being synced, there is a third to write to.
const FRAME_SLOTS: usize = 3;

/// The frame that is still filling. A new version of it never goes where the last durable one is
/// or where one is being synced, so a torn write cannot damage either. Recovery keeps the valid
/// copy with the most records: see [`next_frame`]. When every write is synced before the next one,
/// versions alternate between file positions `base` and `base + 1`.
#[derive(Clone, Copy, Debug)]
struct OpenFrame {
    lsn: u64,
    base: u64,
    latest: u64,
    /// The position after the last one used.
    end: u64,
    /// Where the last durable version is, and the one a running `fdatasync` makes durable.
    durable: Option<u64>,
    syncing: Option<u64>,
    records: u32,
    hash_after: u64,
    crc: u32,
}

impl OpenFrame {
    /// Where to write the next version.
    fn next_slot(&self) -> u64 {
        let keep = |pos: u64| self.durable == Some(pos) || self.syncing == Some(pos);
        if !keep(self.latest) {
            return self.latest;
        }
        (self.base..).find(|&pos| !keep(pos)).unwrap()
    }

    /// Where the frame after this one goes, if the latest version is the final one.
    fn next_base(&self) -> u64 {
        if self.durable == Some(self.latest) && self.syncing.is_none() {
            self.latest + 1
        } else {
            self.end
        }
    }
}

/// Finds the next frame of a lane's chain at or after `pos`: the version with the most records.
/// `fits` gives the number of records of the frame at a position if it continues the chain.
fn next_frame(pos: usize, frames: usize, fits: impl Fn(usize) -> Option<u32>) -> Option<usize> {
    (pos..frames.min(pos + FRAME_SLOTS))
        .filter_map(|at| Some((fits(at)?, std::cmp::Reverse(at))))
        .max()
        .map(|(_, at)| at.0)
}

/// Recovery has followed the log up to `end`, the last record it has is at `durable`, and `left` are
/// the valid frames that it has no use for. A power cut leaves some: the frames that were written
/// together can get to the disk in any order. But if one of them says that more than that was
/// durable before it was written, then the log does not end there. It is damaged, and cutting it
/// off would destroy every save that comes after.
fn check_not_damaged<'a>(
    lane_id: u16,
    is_sealed: bool,
    end: u64,
    durable: u64,
    left: impl Iterator<Item = &'a crate::wal::frame::FrameHeader>,
) -> io::Result<()> {
    let known = left.filter(|h| h.lane_id == lane_id).map(|h| h.durable_before()).max().unwrap_or(0);
    if known <= durable {
        return Ok(());
    }
    let seal = if is_sealed { ".seal" } else { "" };
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "wal_lane_{lane_id:02}{seal}.log is damaged at byte {} and cannot be repaired. There are \
             saved records after that, so the store was not opened and nothing in it was changed",
            end * FRAME_SIZE as u64
        ),
    ))
}

/// Contents of the last two parity stripes, keyed by stripe id (frame position / K).
#[derive(Default)]
struct StripeCache {
    stripes: Vec<(u64, Box<[[u8; FRAME_SIZE]; PARITY_STRIPE_K]>)>,
}

impl StripeCache {
    fn put(&mut self, pos: u64, frame: &[u8; FRAME_SIZE]) -> u64 {
        let id = pos / PARITY_STRIPE_K as u64;
        let slot = (pos % PARITY_STRIPE_K as u64) as usize;
        if let Some(e) = self.stripes.iter_mut().find(|e| e.0 == id) {
            e.1[slot] = *frame;
        } else {
            let mut blk = Box::new([[0u8; FRAME_SIZE]; PARITY_STRIPE_K]);
            blk[slot] = *frame;
            self.stripes.push((id, blk));
            if self.stripes.len() > 2 {
                let min = self.stripes.iter().map(|e| e.0).min().unwrap_or(0);
                self.stripes.retain(|e| e.0 != min);
            }
        }
        id
    }

    fn parity(&self, id: u64) -> Option<[u8; FRAME_SIZE]> {
        let e = self.stripes.iter().find(|e| e.0 == id)?;
        let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|i| e.1[i].as_slice());
        let mut parity = [0u8; FRAME_SIZE];
        ldc_encode_parity(&refs, &mut parity);
        Some(parity)
    }

    fn seed(&mut self, first_pos: u64, frames: &[[u8; FRAME_SIZE]]) {
        self.stripes.clear();
        for (i, f) in frames.iter().enumerate() {
            self.put(first_pos + i as u64, f);
        }
    }

    fn partial_frames(&self, frame_count: u64) -> Vec<[u8; FRAME_SIZE]> {
        let rem = (frame_count % PARITY_STRIPE_K as u64) as usize;
        if rem == 0 {
            return Vec::new();
        }
        let stripe_id = frame_count / PARITY_STRIPE_K as u64;
        let Some(entry) = self.stripes.iter().find(|e| e.0 == stripe_id) else {
            return Vec::new();
        };
        entry.1[..rem].to_vec()
    }
}

/// Per-lane immutable cold-extent tracking state (only populated when the
/// storage backend reports `supports_cold_extents() == true`).
#[derive(Clone, Debug)]
struct ColdExtentState {
    generation: u64,
    data_frames: u64,
    last_lsn: u64,
    chain_hash: u64,
    total_records: u64,
    /// Upper-bound HLC tick (`stamp.hlc_ns()`) durably covered by this cold extent.
    /// Zero means no watermark yet (next compaction performs a full major GC).
    cut_stamp_ns: u64,
    /// Trailing `data_frames % PARITY_STRIPE_K` frames for boundary stripe parity updates.
    partial_frames: Vec<[u8; FRAME_SIZE]>,
}

impl ColdExtentState {
    fn new(lane_id: u16) -> Self {
        Self {
            generation: 0,
            data_frames: 0,
            last_lsn: 0,
            chain_hash: initial_lane_hash(lane_id),
            total_records: 0,
            cut_stamp_ns: 0,
            partial_frames: Vec::new(),
        }
    }

    /// State of a lane whose cold data is segmented. Segments are never appended to, so the
    /// append position (chain, partial stripe) does not apply.
    fn from_manifest(lane_id: u16, m: &crate::wal::cold_segments::ColdManifest) -> Self {
        Self {
            generation: m.generation,
            data_frames: m.data_frames(),
            last_lsn: m.last_lsn,
            total_records: m.segments.iter().map(|s| s.records).sum(),
            cut_stamp_ns: HlcStamp::from_u64(m.cut_put_stamp).hlc_ns(),
            ..Self::new(lane_id)
        }
    }
}

#[inline]
pub(crate) const fn initial_lane_hash(lane_id: u16) -> u64 {
    0x517C_C1B7_2722_0A95 ^ (lane_id as u64)
}

/// Background-only I/O state for a single lane (never touched by foreground `put()`!).
struct LaneIoState {
    /// File position of the next new frame (the open frame's `base` while one is open).
    next_frame_idx: u64,
    /// Chain hash after the last sealed frame (the open frame's `prev_chain_hash`).
    chain_hash: u64,
    /// Exact anchor of the last sealed frame `(pos, lsn, crc)` for checkpoint verification.
    anchor_pos: u64,
    anchor_lsn: u64,
    anchor_crc: u32,
    open: Option<OpenFrame>,
    stripes: StripeCache,
    /// What was written since the last `fdatasync` began, to write it again if that fails.
    unsynced: Vec<(u64, Box<[u8; FRAME_SIZE]>)>,
    /// An `fdatasync` has failed, so the kernel may have dropped what is in `unsynced`.
    rewrite: bool,
    /// Parity frames written since the last parity `fdatasync` (parity is synced off the
    /// commit path: it guards against media errors, not against losing acknowledged commits).
    parity_dirty: bool,
    /// Parity frames written since the last successful parity sync, to write again if a sync fails.
    parity_pending: BTreeSet<u64>,
    /// A parity `fdatasync` has failed, so the kernel may have dropped what is in `parity_pending`.
    parity_rewrite: bool,
    /// Immutable cold-extent state (used when `backend.supports_cold_extents()`).
    cold: ColdExtentState,
    /// Position of the last durable record in the sealed hot segment, or 0 if unknown
    /// (no sealed segment, or one left by an earlier process). Compaction must read at
    /// least this far before it may retire the segment.
    sealed_end: u64,
    /// Position of the last record that is known to be durable in the active segment. Every frame
    /// carries it, so that recovery can tell damage from a torn end.
    synced: Option<u64>,
}

impl LaneIoState {
    fn new(lane_id: u16) -> Self {
        Self {
            next_frame_idx: 0,
            chain_hash: initial_lane_hash(lane_id),
            anchor_pos: 0,
            anchor_lsn: 0,
            anchor_crc: 0,
            open: None,
            stripes: StripeCache::default(),
            unsynced: Vec::new(),
            rewrite: false,
            parity_dirty: false,
            parity_pending: BTreeSet::new(),
            parity_rewrite: false,
            cold: ColdExtentState::new(lane_id),
            sealed_end: 0,
            synced: None,
        }
    }

    fn mark_parity(&mut self, id: u64) {
        self.parity_dirty = true;
        self.parity_pending.insert(id);
    }

    fn clear_parity(&mut self) {
        self.parity_dirty = false;
        self.parity_pending.clear();
        self.parity_rewrite = false;
    }
}

/// Compact `Copy` descriptor for a minted `put_new()` record stored in a flat
/// per-shard `Vec<MintedMeta>` (bypassing `BTreeMap` and per-write heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct MintedMeta {
    pub memory_id: MemoryId,
    pub stamp: HlcStamp,
    pub agent_id: u32,
    pub global_seq: u64,
    pub rank_metric: u64,
    pub s0_bits: u64,
    pub t0_bits: u64,
}

impl MintedMeta {
    fn to_entry(self) -> BaseEntry {
        let prefix = crate::db::format_agent_prefix(self.agent_id);
        BaseEntry {
            key: crate::db::format_agent_key(&prefix, self.global_seq).to_vec(),
            stamp: self.stamp,
            locator: ValueLocator::new(self.memory_id.arena_id(), self.memory_id.offset()),
            is_delete: false,
            rank_metric: Some(self.rank_metric),
            field: Some(b"mem".to_vec()),
            decay_meta: Some((self.s0_bits, self.t0_bits)),
        }
    }
}

/// Everything live under `prefix`, as input for rebuilding its crystals. Fresh memories are only
/// in `minted_log`; the index gets them on a full replay.
fn live_entries(live_keys: &LiveKeyMap, minted_log: &[MintedMeta], prefix: &[u8]) -> Vec<BaseEntry> {
    let indexed = live_keys.values().filter(|e| e.key.starts_with(prefix)).cloned();
    let minted = minted_log
        .iter()
        .filter(|m| crate::db::format_agent_prefix(m.agent_id) == prefix)
        .map(|m| m.to_entry());
    indexed.chain(minted).collect()
}

/// In-memory engine state wired directly to the WAL (rebuilt identically on recovery).
pub struct WiredState {
    pub manifold: ValueManifold,
    pub crystals: CrystalRegistry,
    pub live_keys: LiveKeyMap,
    pub minted_log: Vec<MintedMeta>,
    pub live_count: usize,
    pub superseded: SupersededLog,
}

/// Recovered metadata for one lane's immutable cold-extent file.
#[derive(Clone, Debug, Default)]
pub struct RecoveredColdExtent {
    pub generation: u64,
    pub data_frames: u64,
    pub parity_frames: u64,
    pub last_lsn: u64,
    pub chain_hash: u64,
    pub total_records: u64,
    pub cut_stamp_ns: u64,
    pub partial_frames: Vec<[u8; FRAME_SIZE]>,
    /// The lane's cold data is segmented; the append position above does not apply.
    pub segmented: bool,
}

/// Result of WAL recovery from durable storage.
pub struct RecoveredState {
    pub state: WiredState,
    pub durable_lsns: Vec<u64>,
    pub lane_chain_hashes: Vec<u64>,
    pub lane_frame_counts: Vec<u64>,
    pub lane_partial_stripes: Vec<Vec<[u8; FRAME_SIZE]>>,
    pub lane_cold_extents: Vec<RecoveredColdExtent>,
    pub frames_replayed: usize,
    pub records_replayed: usize,
    pub tombstones: BTreeMap<Vec<u8>, WalRecord>,
    /// Erasing deletes of keys that another lane has a newer delete of. Their own lane may still
    /// hold the payload.
    pub shadowed_erases: Vec<WalRecord>,
    /// Keys of memories whose search record a crash kept from the log.
    pub half_saved: Vec<Vec<u8>>,
    pub frames_healed_by_parity: usize,
    /// Chain frames that exist only because parity rebuilt them: `(lane, position, frame)`.
    /// `from_recovered` writes them back durably before appending, so the recovered chain never
    /// depends on parity healing succeeding a second time.
    pub repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
    /// Cold-extent chain frames rebuilt by parity healing: `(lane, position, frame)`.
    pub repaired_cold_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
    /// Cold-segment frames rebuilt by parity healing: `(lane, segment, position, frame)`.
    pub repaired_segment_frames:
        Vec<(u16, crate::wal::cold_segments::ColdSegment, u64, [u8; FRAME_SIZE])>,
    /// Sealed hot-segment chain frames rebuilt by parity healing: `(lane, position, frame)`.
    pub repaired_sealed_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
}

/// Result of verified cold-tier compaction over live `ValueManifold` records.
#[derive(Clone, Debug)]
pub struct ColdCompactStats {
    pub compressed_records: usize,
    pub in_lthash: LtHash,
    pub out_lthash: LtHash,
}

impl ColdCompactStats {
    #[inline]
    pub fn empty() -> Self {
        Self {
            compressed_records: 0,
            in_lthash: LtHash::zero(),
            out_lthash: LtHash::zero(),
        }
    }
}

const NOT_OURS: &str = "a token of the pocket L0 tier: wait through KibanOmega, not its WAL";

/// Multi-lane WAL engine implementing Light-Cone Commit (A1a) + `GF(2^8)` parity (A1c).
pub struct WalEngine<B: StorageBackend> {
    backend: Arc<B>,
    config: WalConfig,
    epoch_start: Instant,
    last_tick: AtomicU64,
    fronts: Vec<Mutex<LaneFront>>,
    io_states: Vec<Mutex<LaneIoState>>,
    /// Held during an `fdatasync` of a lane, which leaves `io_states` free for writes that do not
    /// wait for it. Whoever moves a lane to other files or positions holds both.
    syncs: Vec<Mutex<()>>,
    durability: Arc<Vec<LaneDurability>>,
    /// Per-lane sharded `ValueManifold` + `CrystalRegistry` + `live_keys` under `RwLock`
    /// so concurrent threads across lanes never contend on a global lock.
    shards: Vec<RwLock<WiredState>>,
    /// Serializes concurrent cold compactions so only one compactor coordinates
    /// per-lane barriers and verification at a time (never taken by foreground ops).
    compaction_mu: Mutex<Option<crate::maintenance::MaintenanceScheduler>>,
    /// Per-lane reader-writer barriers between foreground writes (`read()`) and
    /// cold-tier WAL compaction (`write()`). Holding one lane's write barrier lets
    /// writers on independent lanes keep progressing during slow WAL replacement.
    ///
    /// Global lock order (strict DAG):
    /// `compaction_mu` -> `lane_compaction_locks[0..N]` (ascending) -> `shards[i]`
    /// -> `syncs[i]` -> `io_states[i]` -> `fronts[i]` -> `durability[i].wait_lock`.
    lane_compaction_locks: Vec<RwLock<()>>,
    /// Foreground writers blocked on each shard lock. The sliced installer waits for this to
    /// reach zero between slices: `RwLock` lets a thread that relocks at once overtake
    /// sleeping waiters, which otherwise stalls a put for the whole install.
    shard_writers_waiting: Box<[AtomicUsize]>,
    segment_accounting: Box<[Mutex<SegmentAccounting>]>,
    /// Lanes whose hot log has a delete that must still erase its payload from disk. Set for
    /// longer than needed after a reopen, which costs one more compaction.
    erase_pending: Box<[AtomicBool]>,
    stop_flag: Arc<AtomicBool>,
    bg_thread: Mutex<Option<JoinHandle<()>>>,
}

impl<B: StorageBackend> WalEngine<B> {
    pub fn new(backend: Arc<B>, config: WalConfig) -> Self {
        assert!(config.num_lanes > 0 && config.num_lanes <= MAX_CAUSAL_LANES);
        let fronts = (0..config.num_lanes)
            .map(|i| Mutex::new(LaneFront::new(i as u16)))
            .collect();
        let io_states = (0..config.num_lanes)
            .map(|i| Mutex::new(LaneIoState::new(i as u16)))
            .collect();
        let durability = Arc::new(
            (0..config.num_lanes)
                .map(|_| LaneDurability::new())
                .collect(),
        );
        let shards = (0..config.num_lanes)
            .map(|i| {
                RwLock::new(WiredState {
                    manifold: ValueManifold::with_shard(
                        i as u32,
                        config.num_lanes as u32,
                        config.arena_capacity,
                    ),
                    crystals: CrystalRegistry::new(),
                    live_keys: LiveKeyMap::new(),
                    minted_log: Vec::new(),
                    live_count: 0,
                    superseded: SupersededLog::enabled(backend.supports_cold_segments()),
                })
            })
            .collect();
        Self {
            backend,
            config,
            epoch_start: Instant::now(),
            last_tick: AtomicU64::new(0),
            erase_pending: (0..config.num_lanes).map(|_| AtomicBool::new(false)).collect(),
            fronts,
            io_states,
            syncs: (0..config.num_lanes).map(|_| Mutex::new(())).collect(),
            durability,
            shards,
            compaction_mu: Mutex::new(None),
            lane_compaction_locks: (0..config.num_lanes).map(|_| RwLock::new(())).collect(),
            shard_writers_waiting: (0..config.num_lanes).map(|_| AtomicUsize::new(0)).collect(),
            segment_accounting: Self::new_segment_accounting(config.num_lanes),
            stop_flag: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
        }
    }

    /// Constructs a live sharded `WalEngine` seeded with previously recovered durable state
    /// so reopened databases serve all prior records and continue appending seamlessly.
    ///
    /// Panics if persisting parity-repaired frames, syncing them, or truncating corrupt tails
    /// fails. Prefer [`Self::try_from_recovered`] to handle I/O errors explicitly.
    pub fn from_recovered(backend: Arc<B>, config: WalConfig, recovered: RecoveredState) -> Self {
        Self::try_from_recovered(backend, config, recovered)
            .expect("WalEngine::from_recovered failed to persist repaired frames or truncate tail")
    }

    /// Fallible variant of [`Self::from_recovered`].
    ///
    /// Propagates any backend error encountered while persisting parity-healed chain frames,
    /// syncing repaired lanes, or truncating corrupt/torn tails beyond the recovered prefix.
    pub fn try_from_recovered(
        backend: Arc<B>,
        config: WalConfig,
        recovered: RecoveredState,
    ) -> io::Result<Self> {
        assert!(config.num_lanes > 0 && config.num_lanes <= MAX_CAUSAL_LANES);
        // Persist parity-healed cold-extent frames and trim any uncommitted tail.
        let mut repaired_cold_lanes: Vec<u16> = Vec::new();
        for (lane, pos, frame) in &recovered.repaired_cold_frames {
            backend.write_cold_frame(*lane, *pos, frame)?;
            if !repaired_cold_lanes.contains(lane) {
                repaired_cold_lanes.push(*lane);
            }
        }
        for lane in repaired_cold_lanes {
            backend.fdatasync_cold_extent(lane)?;
        }
        for (lane, segment, pos, frame) in &recovered.repaired_segment_frames {
            backend.repair_cold_segment_frame(*lane, segment, *pos, frame)?;
        }
        // Persist parity-healed sealed hot-segment frames if a crash left one on disk.
        let mut repaired_sealed_lanes: Vec<u16> = Vec::new();
        for (lane, pos, frame) in &recovered.repaired_sealed_frames {
            backend.write_sealed_frame(*lane, *pos, frame)?;
            if !repaired_sealed_lanes.contains(lane) {
                repaired_sealed_lanes.push(*lane);
            }
        }
        for lane in repaired_sealed_lanes {
            backend.fdatasync_sealed_hot(lane)?;
        }
        // Persist parity-healed chain frames before any append can overwrite a neighbouring slot.
        let mut repaired_lanes: Vec<u16> = Vec::new();
        for (lane, pos, frame) in &recovered.repaired_frames {
            backend.write_frame(*lane, *pos, frame)?;
            if !repaired_lanes.contains(lane) {
                repaired_lanes.push(*lane);
            }
        }
        for lane in repaired_lanes {
            backend.fdatasync_lane(lane)?;
        }
        // Every lane must advance past the newest recovered event (including deletes and cold cuts).
        let mut floor = recovered
            .state
            .live_keys
            .values()
            .map(|e| e.stamp.hlc_ns())
            .max()
            .unwrap_or(0);
        for cold in &recovered.lane_cold_extents {
            floor = floor.max(cold.cut_stamp_ns);
        }
        let fronts = (0..config.num_lanes)
            .map(|i| {
                let mut f = LaneFront::new(i as u16);
                let d_lsn = recovered.durable_lsns.get(i).copied().unwrap_or(0);
                f.next_lsn = (d_lsn >> REC_SHIFT) + 1;
                f.buffered_lsn = d_lsn;
                Mutex::new(f)
            })
            .collect();
        let mut fronts: Vec<Mutex<LaneFront>> = fronts;
        let mut erased = Vec::new();
        let shadowed = recovered.shadowed_erases.into_iter().map(|rec| (rec.key.clone(), rec));
        for (key, rec) in recovered.tombstones.into_iter().chain(shadowed) {
            if rec.erases().is_some() {
                erased.push(rec.memory_id);
            }
            let lane = rec.stamp.core_id() as usize;
            let front = fronts.get_mut(lane).ok_or_else(|| io::Error::new(
                io::ErrorKind::InvalidData, "invalid tombstone lane"))?;
            front.get_mut().unwrap().tombstones.insert(key, rec);
        }
        let mut io_states = Vec::with_capacity(config.num_lanes);
        for i in 0..config.num_lanes {
            let mut io_st = LaneIoState::new(i as u16);
            let fc = recovered.lane_frame_counts.get(i).copied().unwrap_or(0);
            io_st.next_frame_idx = fc;
            if let Some(&ch) = recovered.lane_chain_hashes.get(i) {
                io_st.chain_hash = ch;
            }
            if let Some(partial) = recovered.lane_partial_stripes.get(i) {
                io_st.stripes.seed(fc - partial.len() as u64, partial);
            }
            // Recover exact sealed anchor `(pos, lsn, crc)` for future checkpoints.
            if fc > 0 {
                let mut probe_buf = [0u8; FRAME_SIZE];
                for back in 1..=2u64.min(fc) {
                    let pos = fc - back;
                    if backend.read_frame(i as u16, pos, &mut probe_buf).ok() == Some(true)
                        && let Some((hdr, _)) = decode_frame(&probe_buf)
                        && hdr.lane_id == i as u16
                        && chain_hash(hdr.prev_chain_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc)
                            == io_st.chain_hash
                    {
                        io_st.anchor_pos = pos;
                        io_st.anchor_lsn = hdr.lsn;
                        io_st.anchor_crc = hdr.frame_crc;
                        break;
                    }
                }
            }
            // Truncate any corrupt/torn tail frames beyond the last valid frame so
            // future appends maintain strict LSN monotonicity across multi-crash cycles.
            let parity_frames = if config.enable_parity {
                fc.div_ceil(PARITY_STRIPE_K as u64)
            } else {
                0
            };
            backend.truncate_lane(i as u16, fc, parity_frames)?;
            // That has synced what was recovered.
            io_st.synced = (fc > 0).then(|| recovered.durable_lsns.get(i).copied()).flatten();
            if let Some(cold) = recovered.lane_cold_extents.get(i)
                && cold.data_frames > 0
            {
                if !cold.segmented {
                let cold_par = if config.enable_parity {
                    cold.data_frames.div_ceil(PARITY_STRIPE_K as u64)
                } else {
                    cold.parity_frames
                };
                backend.truncate_cold_extent(i as u16, cold.data_frames, cold_par)?;
                }
                io_st.cold = ColdExtentState {
                    generation: cold.generation,
                    data_frames: cold.data_frames,
                    last_lsn: cold.last_lsn,
                    chain_hash: cold.chain_hash,
                    total_records: cold.total_records,
                    cut_stamp_ns: cold.cut_stamp_ns,
                    partial_frames: cold.partial_frames.clone(),
                };
            }
            io_states.push(Mutex::new(io_st));
        }
        let durability = Arc::new(
            (0..config.num_lanes)
                .map(|i| {
                    let d = LaneDurability::new();
                    let d_lsn = recovered.durable_lsns.get(i).copied().unwrap_or(0);
                    d.durable_lsn.store(d_lsn, Ordering::Release);
                    d
                })
                .collect(),
        );

        let num_lanes = config.num_lanes;
        // Partition recovered live entries into owning shards first so each shard's
        // manifold, BTreeMap, and CrystalRegistry are rebuilt in parallel.
        let mut shard_buckets: Vec<Vec<BaseEntry>> = (0..num_lanes).map(|_| Vec::new()).collect();
        let mut total_live = 0usize;
        for entry in recovered.state.live_keys.into_values() {
            if !entry.is_delete {
                let shard = (entry.locator.arena_id() as usize) % num_lanes;
                shard_buckets[shard].push(entry);
                total_live += 1;
            }
        }
        let rec_manifold = &recovered.state.manifold;
        let arena_cap = config.arena_capacity;
        let track_superseded = backend.supports_cold_segments();
        let build_shard = |shard_idx: usize, mut entries: Vec<BaseEntry>| -> WiredState {
            entries.sort_by_key(|e| e.stamp);
            let mut st = WiredState {
                manifold: ValueManifold::with_scratch(
                    shard_idx as u32,
                    num_lanes as u32,
                    arena_cap,
                    rec_manifold.scratch().cloned(),
                ),
                crystals: CrystalRegistry::new(),
                live_keys: LiveKeyMap::with_capacity(entries.len()),
                minted_log: Vec::new(),
                live_count: 0,
                superseded: SupersededLog::enabled(track_superseded),
            };
            for entry in entries {
                if let Some((mem_id, bytes, is_comp)) = rec_manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                {
                    st.manifold.replay_put_with_id_flagged(mem_id, bytes, is_comp);
                    let prefix = infer_prefix_bytes(&entry.key).to_vec();
                    let cw = CrystalWrite {
                        key: &entry.key,
                        prefix: &prefix,
                        value: &[],
                        stamp: entry.stamp,
                        locator: entry.locator,
                        is_delete: false,
                        rank_metric: entry.rank_metric,
                        field: entry.field.as_deref(),
                    };
                    st.live_keys.insert(entry.key.clone(), entry.clone());
                    st.live_count += 1;
                    // Nothing is ever taken out here, so no list can run short.
                    st.crystals.replay_write(&cw, false);
                }
            }
            st
        };
        let mut shard_states: Vec<WiredState> = if num_lanes > 1 && total_live >= 8192 {
            thread::scope(|scope| {
                let handles: Vec<_> = shard_buckets
                    .into_iter()
                    .enumerate()
                    .map(|(i, bucket)| scope.spawn(move || build_shard(i, bucket)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        } else {
            shard_buckets
                .into_iter()
                .enumerate()
                .map(|(i, bucket)| build_shard(i, bucket))
                .collect()
        };

        // Ids of erased memories read as deleted and are never given out again.
        for id in erased {
            shard_states[id.arena_id() as usize % num_lanes].manifold.replay_tombstone_with_id(id);
        }

        // Seal recovered manifolds so new writes after crash/reopen strictly advance
        // epoch and arena_id and never collide with previously minted MemoryIds.
        if recovered.records_replayed > 0 {
            for st in &mut shard_states {
                st.manifold.seal_after_recovery();
            }
        }

        let shards = shard_states.into_iter().map(RwLock::new).collect();
        Ok(Self {
            backend,
            config,
            epoch_start: Instant::now(),
            last_tick: AtomicU64::new(floor),
            erase_pending: Self::erases_in(&fronts),
            fronts,
            io_states,
            syncs: (0..config.num_lanes).map(|_| Mutex::new(())).collect(),
            durability,
            shards,
            compaction_mu: Mutex::new(None),
            lane_compaction_locks: (0..config.num_lanes).map(|_| RwLock::new(())).collect(),
            shard_writers_waiting: (0..config.num_lanes).map(|_| AtomicUsize::new(0)).collect(),
            segment_accounting: Self::new_segment_accounting(config.num_lanes),
            stop_flag: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
        })
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    pub fn num_lanes(&self) -> usize {
        self.config.num_lanes
    }

    /// Acquires a shared read lock on a single shard (`lane_id % num_lanes`).
    #[inline]
    pub fn with_shard<R>(&self, shard_id: usize, f: impl FnOnce(&WiredState) -> R) -> R {
        let guard = self.shards[shard_id % self.config.num_lanes].read().unwrap();
        f(&guard)
    }

    /// Acquires a shared read lock on the exact shard owning `id` (zero global lock).
    #[inline]
    /// Which lanes have erasing deletes among their tombstones.
    fn erases_in(fronts: &[Mutex<LaneFront>]) -> Box<[AtomicBool]> {
        fronts
            .iter()
            .map(|f| {
                let front = f.lock().unwrap();
                AtomicBool::new(front.tombstones.values().any(|t| t.erases().is_some()))
            })
            .collect()
    }

    pub(crate) fn has_pending_erase(&self) -> bool {
        self.erase_pending.iter().any(|p| p.load(Ordering::Acquire))
    }

    /// The key and rank data of a live memory of `agent_id`, if `id` is one.
    pub(crate) fn find_memory(&self, agent_id: u32, id: MemoryId) -> Option<Vec<u8>> {
        let prefix = crate::db::format_agent_prefix(agent_id);
        self.with_id_shard(id, |st| {
            if !matches!(st.manifold.get_with_flags(id), Ok(Some(_))) {
                return None;
            }
            if let Ok(i) = st.minted_log.binary_search_by_key(&id, |m| m.memory_id) {
                let m = &st.minted_log[i];
                return (m.agent_id == agent_id)
                    .then(|| crate::db::format_agent_key(&prefix, m.global_seq).to_vec());
            }
            let loc = ValueLocator::new(id.arena_id(), id.offset());
            st.live_keys
                .values()
                .find(|e| e.locator == loc && !e.is_delete)
                .filter(|e| e.rank_metric.is_some() && e.key.starts_with(&prefix))
                .map(|e| e.key.clone())
        })
    }

    /// Everything live of one agent.
    pub(crate) fn agent_memories(&self, agent_id: u32) -> Vec<BaseEntry> {
        let prefix = crate::db::format_agent_prefix(agent_id);
        let mut all = self.with_shard(agent_id as usize % self.config.num_lanes, |st| {
            live_entries(&st.live_keys, &st.minted_log, &prefix)
        });
        all.retain(|e| !e.is_delete && e.rank_metric.is_some());
        all
    }

    /// Whether a delete of `id` is on record that also erases it.
    pub(crate) fn is_erased(&self, id: MemoryId) -> bool {
        self.fronts.iter().any(|f| {
            f.lock().unwrap().tombstones.values().any(|t| t.memory_id == id && t.erases().is_some())
        })
    }

    /// The deleted keys with this prefix that the log still has the deletes of.
    pub(crate) fn deleted_keys(&self, prefix: &[u8]) -> Vec<Vec<u8>> {
        let lane = |f: &Mutex<LaneFront>| -> Vec<Vec<u8>> {
            let front = f.lock().unwrap();
            let from = front.tombstones.range(prefix.to_vec()..);
            from.map(|(key, _)| key).take_while(|key| key.starts_with(prefix)).cloned().collect()
        };
        self.fronts.iter().flat_map(lane).collect()
    }

    pub fn with_id_shard<R>(&self, id: MemoryId, f: impl FnOnce(&WiredState) -> R) -> R {
        let shard = (id.arena_id() as usize) % self.config.num_lanes;
        let guard = self.shards[shard].read().unwrap();
        f(&guard)
    }

    fn next_stamp(&self, lane: u16) -> io::Result<HlcStamp> {
        // Leave half the tick range for logical advancement on long-lived processes.
        let now = (self.epoch_start.elapsed().as_nanos() as u64).min(HlcStamp::MAX_NS / 2);
        let mut old = self.last_tick.load(Ordering::Relaxed);
        loop {
            if old == HlcStamp::MAX_NS {
                return Err(io::Error::other("WAL timestamp exhausted"));
            }
            let next = (old + 1).max(now);
            match self.last_tick.compare_exchange_weak(
                old, next, Ordering::Relaxed, Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(HlcStamp::new(next, lane)),
                Err(actual) => old = actual,
            }
        }
    }

    /// Count each logical key once, resolving competing lanes just like recovery.
    pub fn total_live_count(&self) -> usize {
        let guards: Vec<_> = self.shards.iter().map(|s| s.read().unwrap()).collect();
        let mut latest = HashMap::<&[u8], &BaseEntry>::new();
        let mut minted = 0;
        for st in &guards {
            minted += st.minted_log.len();
            for (key, entry) in &st.live_keys {
                let winner = latest.entry(key).or_insert(entry);
                if entry.stamp > winner.stamp {
                    *winner = entry;
                }
            }
        }
        minted + latest.values().filter(|e| !e.is_delete).count()
    }

    // Work estimates include stale physical copies on different lanes.
    fn physical_record_count(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().live_count).sum()
    }

    /// Computes the exact logical `LtHash` over all live `(MemoryId, logical_value)`
    /// records across all shards (decoding compressed cold records when `codec` is present).
    pub fn compute_logical_lthash(&self, codec: Option<&LangCodec>) -> LtHash {
        let digest = |shard: &RwLock<WiredState>| {
            let mut lt = LtHash::zero();
            let st = shard.read().unwrap();
            for entry in st.live_keys.values() {
                if entry.is_delete {
                    continue;
                }
                if let Some((mem_id, bytes, is_comp)) = st
                    .manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                {
                    if is_comp {
                        if let Some(c) = codec
                            && let Some(dec) = c.decode(bytes)
                        {
                            lt.insert_kv(&mem_id.to_le_bytes(), &dec);
                        }
                    } else {
                        lt.insert_kv(&mem_id.to_le_bytes(), bytes);
                    }
                }
            }
            for meta in &st.minted_log {
                if let Some((mem_id, bytes, is_comp)) = st
                    .manifold
                    .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                {
                    if is_comp {
                        if let Some(c) = codec
                            && let Some(dec) = c.decode(bytes)
                        {
                            lt.insert_kv(&mem_id.to_le_bytes(), &dec);
                        }
                    } else {
                        lt.insert_kv(&mem_id.to_le_bytes(), bytes);
                    }
                }
            }
            lt
        };
        let mut lt = LtHash::zero();
        if self.shards.len() > 1 && self.physical_record_count() >= 8192 {
            thread::scope(|scope| {
                let workers: Vec<_> = self
                    .shards
                    .iter()
                    .map(|shard| scope.spawn(move || digest(shard)))
                    .collect();
                for worker in workers {
                    lt.add_assign(&worker.join().unwrap());
                }
            });
        } else {
            for shard in &self.shards {
                lt.add_assign(&digest(shard));
            }
        }
        lt
    }

    pub fn start_background_flusher(self: &Arc<Self>) {
        let mut slot = self.bg_thread.lock().unwrap();
        if slot.is_some() {
            return;
        }
        let engine = Arc::clone(self);
        let interval = self.config.bg_flush_interval;
        *slot = Some(thread::spawn(move || {
            while !engine.stop_flag.load(Ordering::Acquire) {
                for lane_id in 0..engine.config.num_lanes {
                    let _ = engine.flush_and_sync_lane(lane_id as u16);
                }
                if engine.stop_flag.load(Ordering::Acquire) {
                    break;
                }
                thread::park_timeout(interval);
            }
        }));
    }

    pub fn stop_background_flusher(&self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.bg_thread.lock().unwrap().take() {
            handle.thread().unpark();
            if thread::current().id() != handle.thread().id() {
                let _ = handle.join();
            }
        }
    }

    /// Light-cone `put()`: pure in-memory append (zero syscalls, never blocks on
    /// background `write()`/`fdatasync()`), returns `(MemoryId, DurabilityToken)`.
    pub fn put(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        value: &[u8],
        rank_metric: Option<u64>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_hashed(
            lane_id,
            prefix,
            key,
            crate::filter::monkey::hash_key_64(key).max(1),
            value,
            rank_metric,
            field,
        )
    }

    /// Same as [`Self::put`], accepting a precomputed key hash (`hash_key_64(key).max(1)`)
    /// so callers that already routed the key avoid hashing it twice.
    #[allow(clippy::too_many_arguments)]
    pub fn put_hashed(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        key_hash: u64,
        value: &[u8],
        rank_metric: Option<u64>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_flagged_hashed(
            lane_id,
            prefix,
            key,
            key_hash,
            value,
            false,
            None,
            rank_metric,
            None,
            field,
        )
    }

    /// Light-cone `put_flagged()`: same as `put()`, with explicit `compressed` flag,
    /// optional `logical_crc` (CRC32C of uncompressed payload), and optional
    /// `decay_meta` (`(s0.to_bits(), t0.to_bits())`) for exact `DecayTopK` reopen fidelity.
    #[allow(clippy::too_many_arguments)]
    pub fn put_flagged(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        value: &[u8],
        compressed: bool,
        logical_crc: Option<u32>,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        self.put_flagged_hashed(
            lane_id,
            prefix,
            key,
            crate::filter::monkey::hash_key_64(key).max(1),
            value,
            compressed,
            logical_crc,
            rank_metric,
            decay_meta,
            field,
        )
    }

    /// Same as [`Self::put_flagged`], accepting a precomputed key hash.
    #[allow(clippy::too_many_arguments)]
    pub fn put_flagged_hashed(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        key_hash: u64,
        value: &[u8],
        compressed: bool,
        logical_crc: Option<u32>,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        // Validate record size BEFORE acquiring locks or mutating any shard/index state.
        let enc_len = WalRecord::validate_slices(decay_meta, prefix, key, field, value)?;
        let _compact_guard = self.lane_compaction_locks[lane_id as usize].read().unwrap();

        // 1+2. Apply to shard-local ValueManifold + CrystalRegistry AND append WAL record
        // while holding `shards[lane_id]` write lock (lock order: shards -> fronts;
        // `flush_and_sync_lane` never touches `shards`, so zero deadlock and zero window
        // where a reader can observe a write before it enters the WAL!).
        let (memory_id, token) = {
            let mut st = self.lock_shard_foreground(lane_id as usize);
            let stamp = self.next_stamp(lane_id)?;
            let id = Self::apply_put(
                &mut st, lane_id, stamp, prefix, key, key_hash, value, compressed, logical_crc, rank_metric,
                decay_meta, field,
            );
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let tok = Self::append_slices_front_with_len(
                &mut front,
                enc_len,
                WalOp::Put,
                stamp,
                id,
                rank_metric,
                decay_meta,
                prefix,
                key,
                field,
                value,
                compressed,
            );
            (id, tok)
        };
        Ok((memory_id, token))
    }

    /// The part of [`Self::put_flagged_hashed`] in memory. The caller holds the shard's lock and
    /// logs the record before it lets go of it.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn apply_put(
        st: &mut WiredState,
        lane_id: u16,
        stamp: HlcStamp,
        prefix: &[u8],
        key: &[u8],
        key_hash: u64,
        value: &[u8],
        compressed: bool,
        logical_crc: Option<u32>,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        field: Option<&[u8]>,
    ) -> MemoryId {
        let id = st.manifold.put_new_flagged(value, compressed, logical_crc);
        let loc = ValueLocator::new(id.arena_id(), id.offset());
        let WiredState {
            ref mut live_keys,
            ref mut superseded,
            ..
        } = *st;
        let existed = live_keys
            .upsert_hashed(
                key,
                key_hash,
                |slot| {
                    let was_live = !slot.is_delete;
                    superseded.push(slot.stamp, lane_id as usize);
                    slot.stamp = stamp;
                    slot.locator = loc;
                    slot.is_delete = false;
                    slot.rank_metric = rank_metric;
                    match (&mut slot.field, field) {
                        (Some(dst), Some(src)) => {
                            dst.clear();
                            dst.extend_from_slice(src);
                        }
                        (dst, src) => *dst = src.map(|f| f.to_vec()),
                    }
                    slot.decay_meta = decay_meta;
                    was_live
                },
                || BaseEntry {
                    key: key.to_vec(),
                    stamp,
                    locator: loc,
                    is_delete: false,
                    rank_metric,
                    field: field.map(|f| f.to_vec()),
                    decay_meta,
                },
            )
            .unwrap_or(false);
        if !existed {
            st.live_count += 1;
        }

        let cw = CrystalWrite {
            key,
            prefix,
            value,
            stamp,
            locator: loc,
            is_delete: false,
            rank_metric,
            field,
        };
        let WiredState {
            ref mut crystals,
            ref live_keys,
            ref minted_log,
            ..
        } = *st;
        crystals.apply_counted(&cw, existed, || {
            live_entries(live_keys, minted_log, prefix)
        });
        id
    }

    /// Zero-allocation hot path for `KibanOmega::put_new`:
    /// - Bypasses `BTreeMap<Vec<u8>, BaseEntry>` (records compact `Copy` `MintedMeta` in flat `Vec`)
    /// - Updates `ValueManifold` + `CrystalRegistry` (zero-alloc `InlineKey`)
    /// - Serializes `WalRecord` directly from borrowed slices into `LaneFront::pending_payload`
    ///   with **zero heap allocations**.
    ///
    /// `next` makes a record that belongs to this one, from its id: a key and a value, under the
    /// prefix `kv:`. The two follow each other in the log and become visible together. If a crash
    /// leaves only the first, recovery reports its key in `half_saved`.
    /// Nobody checks the size of that second record here. The caller has to.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn put_minted_zero_alloc(
        &self,
        lane_id: u16,
        agent_id: u32,
        global_seq: u64,
        prefix: &[u8; 10],
        key: &[u8; 21],
        value: &[u8],
        compressed: bool,
        logical_crc: Option<u32>,
        rank_metric: u64,
        decay_meta: (u64, u64),
        next: Option<&mut NextRecord<'_>>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        // Validate record size BEFORE acquiring locks or mutating any shard/index state.
        let enc_len = WalRecord::validate_slices(Some(decay_meta), prefix, key, Some(b"mem"), value)?;
        let _compact_guard = self.lane_compaction_locks[lane_id as usize].read().unwrap();
        let (memory_id, token) = {
            let mut st = self.lock_shard_foreground(lane_id as usize);
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let stamp = self.next_stamp(lane_id)?;
            let next = next.map(|make| io::Result::Ok((make, self.next_stamp(lane_id)?))).transpose()?;

            let id = st.manifold.put_new_flagged(value, compressed, logical_crc);
            let loc = ValueLocator::new(id.arena_id(), id.offset());
            st.minted_log.push(MintedMeta {
                memory_id: id,
                stamp,
                agent_id,
                global_seq,
                rank_metric,
                s0_bits: decay_meta.0,
                t0_bits: decay_meta.1,
            });
            st.live_count += 1;

            let cw = CrystalWrite {
                key,
                prefix,
                value,
                stamp,
                locator: loc,
                is_delete: false,
                rank_metric: Some(rank_metric),
                field: Some(b"mem"),
            };
            let WiredState {
                ref mut crystals,
                ref live_keys,
                ref minted_log,
                ..
            } = *st;
            crystals.apply_counted(&cw, false, || live_entries(live_keys, minted_log, prefix));

            let mut tok = Self::append_slices_front_with_len(
                &mut front,
                enc_len,
                WalOp::Put,
                stamp,
                id,
                Some(rank_metric),
                Some(decay_meta),
                prefix,
                key,
                Some(b"mem"),
                value,
                compressed,
            );
            if let Some((make, stamp)) = next {
                front.last_needs_next(enc_len);
                make(id, &mut |key, value| {
                    let hash = crate::filter::monkey::hash_key_64(key).max(1);
                    let next_id = Self::apply_put(
                        &mut st, lane_id, stamp, b"kv:", key, hash, value, false, None, None, None, None,
                    );
                    tok = Self::append_slices_front_with_len(
                        &mut front,
                        WalRecord::encoded_len_slices(None, b"kv:", key, None, value),
                        WalOp::Put,
                        stamp,
                        next_id,
                        None,
                        None,
                        b"kv:",
                        key,
                        None,
                        value,
                        false,
                    );
                });
            }
            (id, tok)
        };
        Ok((memory_id, token))
    }

    pub fn put_durable(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        value: &[u8],
        rank_metric: Option<u64>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let (id, tok) = self.put(lane_id, prefix, key, value, rank_metric, field)?;
        self.flush_and_sync_lane(lane_id)?;
        Ok((id, tok))
    }

    pub fn delete(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        memory_id: MemoryId,
        field: Option<&[u8]>,
    ) -> io::Result<DurabilityToken> {
        self.delete_record(lane_id, prefix, key, memory_id, field, false)
    }

    /// Like [`Self::delete`], and has the next compaction remove the payload from disk, not
    /// just hide it. Costs that compaction a rewrite of the cold segment holding it.
    pub fn erase(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        memory_id: MemoryId,
        field: Option<&[u8]>,
    ) -> io::Result<DurabilityToken> {
        self.delete_record(lane_id, prefix, key, memory_id, field, true)
    }

    fn delete_record(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        memory_id: MemoryId,
        field: Option<&[u8]>,
        erase: bool,
    ) -> io::Result<DurabilityToken> {
        let enc_len =
            WalRecord::validate_slices(erase.then_some((0, 0)), prefix, key, field, &[])?;
        let lane = lane_id as usize;
        let shard = (memory_id.arena_id() as usize) % self.config.num_lanes;
        let (first_lock, second_lock) = if lane <= shard {
            (lane, shard)
        } else {
            (shard, lane)
        };
        let _compact_guard_a = self.lane_compaction_locks[first_lock].read().unwrap();
        let _compact_guard_b = if second_lock != first_lock {
            Some(self.lane_compaction_locks[second_lock].read().unwrap())
        } else {
            None
        };

        // The shard lock is held until the record is in the log, as for puts: compaction relies
        // on a shard's records reaching the log in stamp order.
        let mut st = self.lock_shard_foreground(shard);
        let stamp = self.next_stamp(lane_id)?;
        let mut old_stamp = HlcStamp::ZERO;
        {
            let _ = if erase {
                st.manifold.erase(memory_id)
            } else {
                st.manifold.delete(memory_id)
            };
            let WiredState {
                ref mut live_keys,
                ref mut superseded,
                ref mut minted_log,
                ..
            } = *st;
            let mut in_index = false;
            let mut existed = live_keys
                .upsert_hashed(
                    key,
                    crate::filter::monkey::hash_key_64(key).max(1),
                    |slot| {
                        let was_live = !slot.is_delete;
                        in_index = true;
                        superseded.push(slot.stamp, shard);
                        old_stamp = slot.stamp;
                        slot.stamp = stamp;
                        slot.locator = ValueLocator::NONE;
                        slot.is_delete = true;
                        slot.rank_metric = None;
                        match (&mut slot.field, field) {
                            (Some(dst), Some(src)) => {
                                dst.clear();
                                dst.extend_from_slice(src);
                            }
                            (dst, src) => *dst = src.map(|f| f.to_vec()),
                        }
                        slot.decay_meta = None;
                        was_live
                    },
                    || BaseEntry {
                        key: key.to_vec(),
                        stamp,
                        locator: ValueLocator::NONE,
                        is_delete: true,
                        rank_metric: None,
                        field: field.map(|f| f.to_vec()),
                        decay_meta: None,
                    },
                )
                .unwrap_or(false);
            // Minted records are not in the index. They are logged in id order.
            if !in_index
                && let Ok(i) = minted_log.binary_search_by_key(&memory_id, |m| m.memory_id)
            {
                old_stamp = minted_log.remove(i).stamp;
                superseded.push(old_stamp, shard);
                existed = true;
            }
            if existed {
                st.live_count = st.live_count.saturating_sub(1);
            }

            let cw = CrystalWrite {
                key,
                prefix,
                value: &[],
                stamp,
                locator: ValueLocator::NONE,
                is_delete: true,
                rank_metric: None,
                field,
            };
            let WiredState {
                ref mut crystals,
                ref live_keys,
                ref minted_log,
                ..
            } = *st;
            crystals.apply_counted(&cw, existed, || {
                live_entries(live_keys, minted_log, prefix)
            });
        }

        let erases = erase.then_some((old_stamp.as_u64(), 0));
        let key_vec = key.to_vec();
        let rec = WalRecord {
            op: WalOp::Delete,
            stamp,
            memory_id,
            rank_metric: None,
            decay_meta: erases,
            prefix: prefix.to_vec(),
            key: key_vec.clone(),
            field: field.map(|f| f.to_vec()),
            value: Vec::new(),
            compressed: false,
        };
        let mut front = self.fronts[lane_id as usize].lock().unwrap();
        let token = Self::append_slices_front_with_len(
            &mut front,
            enc_len,
            WalOp::Delete,
            stamp,
            memory_id,
            None,
            erases,
            prefix,
            key,
            field,
            &[],
            false,
        );
        // Retain deletes until a generation-wide cut can retire older lane copies.
        // Never let a newer non-erasing delete discard an earlier erasing tombstone's mark.
        let mut rec = rec;
        if rec.erases().is_none()
            && let Some(prev) = front.tombstones.get(&key_vec)
            && prev.erases().is_some()
        {
            rec.decay_meta = prev.decay_meta;
        }
        front.tombstones.insert(key_vec, rec);
        if erase {
            self.erase_pending[lane].store(true, Ordering::Release);
            let mem_lane = (memory_id.arena_id() as usize) % self.config.num_lanes;
            self.erase_pending[mem_lane].store(true, Ordering::Release);
        }
        drop(front);
        drop(st);
        Ok(token)
    }

    #[cfg(test)]
    #[inline]
    fn append_record_front(front: &mut LaneFront, rec: &WalRecord) -> DurabilityToken {
        Self::append_slices_front(
            front,
            rec.op,
            rec.stamp,
            rec.memory_id,
            rec.rank_metric,
            rec.decay_meta,
            &rec.prefix,
            &rec.key,
            rec.field.as_deref(),
            &rec.value,
            rec.compressed,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn append_slices_front(
        front: &mut LaneFront,
        op: WalOp,
        stamp: HlcStamp,
        memory_id: MemoryId,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
        compressed: bool,
    ) -> DurabilityToken {
        let enc_len = WalRecord::encoded_len_slices(decay_meta, prefix, key, field, value);
        Self::append_slices_front_with_len(
            front,
            enc_len,
            op,
            stamp,
            memory_id,
            rank_metric,
            decay_meta,
            prefix,
            key,
            field,
            value,
            compressed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn append_slices_front_with_len(
        front: &mut LaneFront,
        enc_len: usize,
        op: WalOp,
        stamp: HlcStamp,
        memory_id: MemoryId,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
        compressed: bool,
    ) -> DurabilityToken {
        front.scan_debt = front.scan_debt.saturating_add(enc_len as u64);
        if enc_len <= FRAME_MAX_PAYLOAD {
            if !front.pending_payload.is_empty()
                && front.pending_payload.len() + enc_len > FRAME_MAX_PAYLOAD
            {
                front.seal_pending();
            }
            WalRecord::encode_slices_into(
                &mut front.pending_payload,
                op,
                stamp,
                memory_id,
                rank_metric,
                decay_meta,
                prefix,
                key,
                field,
                value,
                compressed,
            );
            front.pending_records += 1;
            if stamp > front.pending_max_stamp {
                front.pending_max_stamp = stamp;
            }
            let lsn = token_pos(front.next_lsn, front.pending_records);
            front.buffered_lsn = lsn;
            return DurabilityToken {
                lane_id: front.lane_id,
                lsn,
            };
        }

        // Large record (> FRAME_MAX_PAYLOAD): seal any pending small records first,
        // then split into sealed multi-frame continuation chunks (`FLAG_LARGE_START`
        // followed by `FLAG_LARGE_CONT`), each protected by its own CRC32C, chain hash,
        // and GF(2^8) parity stripe. Recovery commits the record atomically only when
        // every chunk up to `total_len` is intact.
        if front.pending_records > 0 {
            front.seal_pending();
        }
        let mut raw = Vec::with_capacity(enc_len);
        WalRecord::encode_slices_into(
            &mut raw,
            op,
            stamp,
            memory_id,
            rank_metric,
            decay_meta,
            prefix,
            key,
            field,
            value,
            compressed,
        );
        let total_len = raw.len() as u32;
        let mut offset = 0usize;
        let mut last_lsn = front.next_lsn;
        while offset < raw.len() {
            let chunk_end = (offset + LARGE_CHUNK_MAX_DATA).min(raw.len());
            let is_start = offset == 0;
            let is_last = chunk_end == raw.len();
            let mut payload = Vec::with_capacity(LARGE_CHUNK_HEADER_LEN + (chunk_end - offset));
            payload.extend_from_slice(&total_len.to_le_bytes());
            payload.extend_from_slice(&(offset as u32).to_le_bytes());
            payload.extend_from_slice(&raw[offset..chunk_end]);

            let lsn = front.next_lsn;
            front.next_lsn += 1;
            last_lsn = lsn;
            front.ready_batches.push(ReadyBatch {
                lsn,
                max_stamp: stamp,
                record_count: if is_last { 1 } else { 0 },
                payload,
                sealed: true,
                flags: if is_start {
                    FLAG_LARGE_START
                } else {
                    FLAG_LARGE_CONT
                },
            });
            offset = chunk_end;
        }
        let lsn = token_pos(last_lsn, 1);
        front.buffered_lsn = lsn;
        DurabilityToken {
            lane_id: front.lane_id,
            lsn,
        }
    }

    /// Writes every buffered record of `lane_id` and makes it durable, data and parity.
    pub fn flush_and_sync_lane(&self, lane_id: u16) -> io::Result<u64> {
        self.flush_lane(lane_id, true)
    }

    /// Commit-path flush: one `fdatasync` on the data file. Parity is written but synced later
    /// by the background flusher or `sync_all`.
    pub fn flush_lane_for_commit(&self, lane_id: u16) -> io::Result<u64> {
        self.flush_lane(lane_id, false)
    }

    /// Double-buffered flush: takes sealed batches plus a copy of the still-filling frame under
    /// a short front lock, then frames, writes and syncs them without blocking foreground `put()`,
    /// and without blocking [`Self::wait_written`] while it syncs.
    fn flush_lane(&self, lane_id: u16, sync_parity: bool) -> io::Result<u64> {
        // One flush of a lane at a time. A waiter that blocks here joins the next group commit.
        let syncs = self.syncs[lane_id as usize].lock().unwrap();
        self.flush_lane_locked(lane_id, sync_parity, &syncs)
    }

    /// Flushes unless a flush that this one waited for has covered `token` already.
    fn flush_lane_up_to(&self, token: DurabilityToken) -> io::Result<()> {
        let lane = token.lane_id as usize;
        let syncs = self.syncs[lane].lock().unwrap();
        if self.durability[lane].durable_lsn.load(Ordering::Acquire) < token.lsn {
            self.flush_lane_locked(token.lane_id, false, &syncs)?;
        }
        Ok(())
    }

    fn flush_lane_locked(
        &self,
        lane_id: u16,
        sync_parity: bool,
        _syncs: &std::sync::MutexGuard<'_, ()>,
    ) -> io::Result<u64> {
        let lane = lane_id as usize;
        let mut io_st = self.io_states[lane].lock().unwrap();
        let written = self.write_lane(lane_id, &mut io_st)?;
        if !io_st.unsynced.is_empty() {
            let going = std::mem::take(&mut io_st.unsynced);
            if let Some(o) = &mut io_st.open {
                o.syncing = Some(o.latest);
            }
            drop(io_st);
            let result = self.backend.fdatasync_lane(lane_id);
            io_st = self.io_states[lane].lock().unwrap();
            self.synced(lane_id, &mut io_st, going, written, result)?;
        }
        if sync_parity && io_st.parity_dirty {
            io_st.parity_dirty = false;
            let rewrite = io_st.parity_rewrite;
            let pending: Vec<u64> =
                if rewrite { io_st.parity_pending.iter().copied().collect() } else { Vec::new() };
            drop(io_st);
            let result = (|| {
                if !pending.is_empty() {
                    self.rewrite_parity(lane_id, &pending)?;
                }
                self.backend.fdatasync_parity(lane_id)
            })();
            io_st = self.io_states[lane].lock().unwrap();
            if let Err(e) = result {
                io_st.parity_dirty = true;
                io_st.parity_rewrite = true;
                return Err(e);
            }
            io_st.parity_pending.clear();
            io_st.parity_rewrite = false;
        }
        Ok(written)
    }

    /// Writes the parity frames of `pending` stripes again, taken from the durable data file.
    /// A failed `fdatasync` leaves the kernel with pages it takes for clean, so a later sync
    /// of them writes nothing.
    fn rewrite_parity(&self, lane_id: u16, pending: &[u64]) -> io::Result<()> {
        let empty = [0u8; FRAME_SIZE];
        for &id in pending {
            let start = id * PARITY_STRIPE_K as u64;
            let frames = self.backend.read_frames_batch(lane_id, start, PARITY_STRIPE_K)?;
            let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|i| {
                frames.get(i).map_or(empty.as_slice(), |frame| frame.as_slice())
            });
            let mut parity = [0u8; FRAME_SIZE];
            ldc_encode_parity(&refs, &mut parity);
            self.backend.write_parity_frame(lane_id, id, &parity)?;
        }
        Ok(())
    }

    /// Makes what is written to `lane_id` durable without letting go of its state, for callers
    /// that hold `syncs[lane_id]` too.
    fn sync_written(&self, lane_id: u16, io_st: &mut LaneIoState) -> io::Result<()> {
        if io_st.unsynced.is_empty() {
            return Ok(());
        }
        if io_st.rewrite {
            self.write_again(lane_id, io_st)?;
        }
        let going = std::mem::take(&mut io_st.unsynced);
        if let Some(o) = &mut io_st.open {
            o.syncing = Some(o.latest);
        }
        let written = self.durability[lane_id as usize].written();
        let result = self.backend.fdatasync_lane(lane_id);
        self.synced(lane_id, io_st, going, written, result)
    }

    /// Takes note of how an `fdatasync` of the frames in `going` ended. They are all there is up to
    /// `written`.
    fn synced(
        &self,
        lane_id: u16,
        io_st: &mut LaneIoState,
        mut going: Vec<(u64, Box<[u8; FRAME_SIZE]>)>,
        written: u64,
        result: io::Result<()>,
    ) -> io::Result<()> {
        // While one is under way the open frame can only be replaced by a later one, which has
        // nothing in it that was being synced.
        let syncing = io_st.open.as_mut().and_then(|o| o.syncing.take());
        if let Err(e) = result {
            going.append(&mut io_st.unsynced);
            io_st.unsynced = going;
            io_st.rewrite = true;
            return Err(e);
        }
        if let Some(o) = &mut io_st.open
            && syncing.is_some()
        {
            o.durable = syncing;
        }
        io_st.synced = Some(written);
        let dur = &self.durability[lane_id as usize];
        let done_ns = self.epoch_start.elapsed().as_nanos() as u64;
        dur.last_fsync_done_ns.store(done_ns, Ordering::Release);
        let _g = dur.wait_lock.lock().unwrap();
        dur.durable_lsn.fetch_max(written, Ordering::Release);
        dur.wait_cv.notify_all();
        Ok(())
    }

    fn write_again(&self, lane_id: u16, io_st: &mut LaneIoState) -> io::Result<()> {
        for (pos, frame) in &io_st.unsynced {
            self.backend.write_frame(lane_id, *pos, frame)?;
        }
        io_st.rewrite = false;
        Ok(())
    }

    /// Hands everything buffered in `lane_id` to the backend, for the next `fdatasync`. Returns
    /// the position of the last record that is written now.
    fn write_lane(&self, lane_id: u16, io_st: &mut LaneIoState) -> io::Result<u64> {
        self.write_lane_until(lane_id, io_st, false)
    }

    /// [`Self::write_lane`]. With `end_frame` nothing is added to the last frame any more: what is
    /// logged from now on is in frames of its own.
    fn write_lane_until(&self, lane_id: u16, io_st: &mut LaneIoState, end_frame: bool) -> io::Result<u64> {
        let dur = &self.durability[lane_id as usize];
        if io_st.rewrite {
            self.write_again(lane_id, io_st)?;
        }
        let already_written = dur.written();
        let (batches, written_lsn) = {
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            if end_frame {
                front.seal_pending();
            }
            if front.buffered_lsn <= already_written && front.ready_batches.is_empty() {
                return Ok(already_written);
            }
            let mut batches = std::mem::take(&mut front.ready_batches);
            if token_pos(front.next_lsn, front.pending_records) > already_written
                && let Some(open) = front.snapshot_open()
            {
                batches.push(open);
            }
            (batches, front.buffered_lsn)
        };

        // Work on a copy of the I/O state and publish it only after every write succeeds, so that
        // a failed attempt is made again in the same place.
        let mut next_idx = io_st.next_frame_idx;
        let mut chain = io_st.chain_hash;
        let mut anchor_pos = io_st.anchor_pos;
        let mut anchor_lsn = io_st.anchor_lsn;
        let mut anchor_crc = io_st.anchor_crc;
        let mut open = io_st.open;
        let mut unsynced: Vec<(u64, Box<[u8; FRAME_SIZE]>)> = Vec::with_capacity(batches.len());
        let mut touched = [0u64; 2];
        let mut touched_len = 0usize;
        let mut written_parity: Vec<u64> = Vec::new();
        let result: io::Result<()> = (|| {
            for batch in &batches {
                if let Some(o) = open
                    && (o.lsn != batch.lsn || batch.sealed && o.records == batch.record_count)
                {
                    // Sealing adds nothing the written copy lacks: finalize it where it is. (A
                    // frame that is still open when the next one comes is not supposed to happen.)
                    chain = o.hash_after;
                    anchor_pos = o.latest;
                    anchor_lsn = o.lsn;
                    anchor_crc = o.crc;
                    next_idx = o.next_base();
                    open = None;
                    if o.lsn == batch.lsn {
                        continue;
                    }
                }
                let (base, pos) = open.map_or((next_idx, next_idx), |o| (o.base, o.next_slot()));
                let end = open.map_or(0, |o| o.end).max(pos + 1);
                if pos == base + 2 {
                    self.backend.use_third_slot()?;
                }
                let (frame, next_hash) = encode_frame_with_flags(
                    lane_id,
                    batch.flags,
                    batch.lsn,
                    batch.max_stamp,
                    chain,
                    batch.record_count,
                    durable_mark(batch.lsn, io_st.synced, (pos / PARITY_STRIPE_K as u64) as u32),
                    &batch.payload,
                );
                let frame_crc = u32::from_le_bytes(frame[44..48].try_into().unwrap());
                self.backend.write_frame(lane_id, pos, &frame)?;
                match unsynced.last_mut() {
                    Some(last) if last.0 == pos => *last.1 = frame,
                    _ => unsynced.push((pos, Box::new(frame))),
                }
                if self.config.enable_parity {
                    let new_id = pos / PARITY_STRIPE_K as u64;
                    // Flush any completed stripe that would be evicted by inserting `new_id`
                    // (StripeCache retains the last 2 stripes).
                    let mut keep = 0usize;
                    for i in 0..touched_len {
                        let old_id = touched[i];
                        if old_id + 1 < new_id {
                            if let Some(parity) = io_st.stripes.parity(old_id) {
                                self.backend.write_parity_frame(lane_id, old_id, &parity)?;
                                written_parity.push(old_id);
                            }
                        } else {
                            touched[keep] = old_id;
                            keep += 1;
                        }
                    }
                    touched_len = keep;
                    let id = io_st.stripes.put(pos, &frame);
                    if !touched[..touched_len].contains(&id) {
                        touched[touched_len] = id;
                        touched_len += 1;
                    }
                }
                if batch.sealed {
                    chain = next_hash;
                    anchor_pos = pos;
                    anchor_lsn = batch.lsn;
                    anchor_crc = frame_crc;
                    // A rewritten frame owns all its slots until this one is durable: one of the
                    // others may hold its last durable version, so the next frame skips them.
                    next_idx = end;
                    open = None;
                } else {
                    open = Some(OpenFrame {
                        lsn: batch.lsn,
                        base,
                        latest: pos,
                        end,
                        durable: open.and_then(|o| o.durable),
                        syncing: open.and_then(|o| o.syncing),
                        records: batch.record_count,
                        hash_after: next_hash,
                        crc: frame_crc,
                    });
                }
            }
            for &id in &touched[..touched_len] {
                if let Some(parity) = io_st.stripes.parity(id) {
                    self.backend.write_parity_frame(lane_id, id, &parity)?;
                    written_parity.push(id);
                }
            }
            Ok(())
        })();

        if let Err(e) = result {
            // Nothing was published: hand the sealed batches back, in order, ahead of newer ones.
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let mut remaining: Vec<ReadyBatch> = batches.into_iter().filter(|b| b.sealed).collect();
            remaining.append(&mut front.ready_batches);
            front.ready_batches = remaining;
            io_st.rewrite = true;
            return Err(e);
        }
        if let Some(spare) = batches
            .into_iter()
            .rev()
            .find(|b| b.sealed && b.payload.capacity() >= FRAME_MAX_PAYLOAD)
            .map(|mut b| {
                b.payload.clear();
                b.payload
            })
        {
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            if front.spare_payload.capacity() < FRAME_MAX_PAYLOAD {
                front.spare_payload = spare;
            }
        }
        io_st.next_frame_idx = next_idx;
        io_st.chain_hash = chain;
        io_st.anchor_pos = anchor_pos;
        io_st.anchor_lsn = anchor_lsn;
        io_st.anchor_crc = anchor_crc;
        io_st.open = open;
        for id in written_parity {
            io_st.mark_parity(id);
        }
        // Only the last version of a slot matters, and that is what a rewrite in place replaces.
        if let (Some(last), Some(new)) = (io_st.unsynced.last(), unsynced.first())
            && last.0 == new.0
        {
            io_st.unsynced.pop();
        }
        io_st.unsynced.append(&mut unsynced);
        dur.written_lsn.fetch_max(written_lsn, Ordering::Release);
        Ok(written_lsn)
    }

    /// Returns once the record behind `token` is written to the log, but maybe not yet synced:
    /// killing the process no longer loses it, while a power cut or a crash of the system may.
    /// The next `fdatasync` of the lane covers it, and never makes this wait.
    pub fn wait_written(&self, token: DurabilityToken) -> io::Result<()> {
        assert_ne!(token.lane_id, L0_LANE, "{NOT_OURS}");
        let lane = token.lane_id as usize;
        if self.durability[lane].written() < token.lsn {
            self.write_lane(token.lane_id, &mut self.io_states[lane].lock().unwrap())?;
        }
        Ok(())
    }

    /// Token of the newest record buffered in `lane_id`.
    pub(crate) fn newest_token(&self, lane_id: u16) -> DurabilityToken {
        DurabilityToken { lane_id, lsn: self.fronts[lane_id as usize].lock().unwrap().buffered_lsn }
    }

    pub fn sync_all(&self) -> io::Result<DurableFrontier> {
        for lane_id in 0..self.config.num_lanes {
            self.flush_and_sync_lane(lane_id as u16)?;
            if self.backend.has_sealed_hot_segment(lane_id as u16)? {
                self.backend.fdatasync_sealed_hot(lane_id as u16)?;
            }
        }
        Ok(self.durable_frontier())
    }

    /// `(frame_count, chain_hash)` that recovery of each active lane log must produce.
    /// Used when a clean close records the state of the store.
    pub(crate) fn clean_lane_state(&self) -> Vec<(u64, u64)> {
        (0..self.config.num_lanes)
            .map(|lane| {
                let st = self.io_states[lane].lock().unwrap();
                match &st.open {
                    Some(o) => (o.latest + 1, o.hash_after),
                    None => (st.next_frame_idx, st.chain_hash),
                }
            })
            .collect()
    }

    #[inline]
    pub fn durable_frontier(&self) -> DurableFrontier {
        let lane_lsns = self
            .durability
            .iter()
            .map(|d| d.durable_lsn.load(Ordering::Acquire))
            .collect();
        DurableFrontier { lane_lsns }
    }

    #[inline]
    pub fn is_durable(&self, token: DurabilityToken) -> bool {
        assert_ne!(token.lane_id, L0_LANE, "{NOT_OURS}");
        self.durability[token.lane_id as usize]
            .durable_lsn
            .load(Ordering::Acquire)
            >= token.lsn
    }

    pub fn wait_durable(&self, token: DurabilityToken) -> GateWaitStats {
        assert_ne!(token.lane_id, L0_LANE, "{NOT_OURS}");
        let dur = &self.durability[token.lane_id as usize];
        if dur.durable_lsn.load(Ordering::Acquire) >= token.lsn {
            return GateWaitStats {
                was_already_durable: true,
                wait_duration: Duration::ZERO,
                fsync_to_release: Duration::ZERO,
            };
        }

        let t_start = Instant::now();
        // Leader-follower group commit: the waiter flushes the lane itself instead of sleeping
        // until the background flusher's next round. Waiters that arrive while a flush is in
        // flight queue on the lane's I/O lock and are covered by the next flush together.
        while dur.durable_lsn.load(Ordering::Acquire) < token.lsn {
            if self.flush_lane_up_to(token).is_err() {
                // I/O error: fall back to the background flusher, which retries.
                let mut guard = dur.wait_lock.lock().unwrap();
                while dur.durable_lsn.load(Ordering::Acquire) < token.lsn {
                    guard = dur.wait_cv.wait(guard).unwrap();
                }
                break;
            }
        }

        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let fsync_ns = dur.last_fsync_done_ns.load(Ordering::Acquire);
        GateWaitStats {
            was_already_durable: false,
            wait_duration: t_start.elapsed(),
            fsync_to_release: Duration::from_nanos(now_ns.saturating_sub(fsync_ns)),
        }
    }

    /// Blocks until every lane in `causal` reaches its required LSN.
    pub fn wait_durable_causal(&self, causal: &CausalTokenVec) -> GateWaitStats {
        // Skipping it silently would release output that a crash can still take back.
        assert_eq!(causal.lsns[L0_LANE as usize], 0, "{NOT_OURS}");
        let t_start = Instant::now();
        let mut all_already_durable = true;
        let mut last_fsync_to_release = Duration::ZERO;

        for (lane_id, &req_lsn) in causal.lsns.iter().enumerate() {
            if req_lsn > 0 && lane_id < self.config.num_lanes {
                let st = self.wait_durable(DurabilityToken {
                    lane_id: lane_id as u16,
                    lsn: req_lsn,
                });
                if !st.was_already_durable {
                    all_already_durable = false;
                    last_fsync_to_release = st.fsync_to_release;
                }
            }
        }

        GateWaitStats {
            was_already_durable: all_already_durable,
            wait_duration: if all_already_durable {
                Duration::ZERO
            } else {
                t_start.elapsed()
            },
            fsync_to_release: last_fsync_to_release,
        }
    }

    #[inline]
    pub fn output_gate<T, F: FnOnce() -> T>(
        &self,
        token: DurabilityToken,
        emit_output: F,
    ) -> (T, GateWaitStats) {
        let stats = self.wait_durable(token);
        let result = emit_output();
        (result, stats)
    }

    /// Cross-lane external-synchrony gate: blocks until all transitive causal
    /// writes across all lanes in `causal` are durable before releasing output.
    #[inline]
    pub fn output_gate_causal<T, F: FnOnce() -> T>(
        &self,
        causal: &CausalTokenVec,
        emit_output: F,
    ) -> (T, GateWaitStats) {
        let stats = self.wait_durable_causal(causal);
        let result = emit_output();
        (result, stats)
    }

    fn feed_dedup_read_only(&self, dedup: &mut DedupManifold) {
        for shard in &self.shards {
            let st = shard.read().unwrap();
            let mut sorted_live: Vec<&BaseEntry> = st
                .live_keys
                .values()
                .filter(|entry| !entry.is_delete)
                .collect();
            sorted_live.sort_unstable_by(|a, b| a.key.as_slice().cmp(b.key.as_slice()));
            for entry in sorted_live {
                if let Some((_, bytes, _)) = st
                    .manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                {
                    let _ = dedup.put(bytes);
                }
            }
            for meta in &st.minted_log {
                if let Some((_, bytes, _)) = st
                    .manifold
                    .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                {
                    let _ = dedup.put(bytes);
                }
            }
        }
    }

    /// Cold-tier compaction for `CompressionPolicy::HotRawColdRans`:
    /// compresses hot-raw live records with A5 `LangCodec` (Order-1 rANS) in-place
    /// in `ValueManifold` (preserving all 128-bit `MemoryId`s), feeds them into A6
    /// `DedupManifold`, and rewrites compacted on-disk WAL + `GF(2^8)` parity files
    /// so disk footprint shrinks to ~16 MB while subsequent hot writes stay raw.
    pub fn compact_cold_records(
        &self,
        codec: Option<&LangCodec>,
        dedup: Option<&mut DedupManifold>,
    ) -> io::Result<usize> {
        Ok(self
            .compact_cold_records_verified(codec, dedup)?
            .compressed_records)
    }

    /// Same as [`Self::compact_cold_records`], additionally returning the paired
    /// pre-/post-compaction `LtHash` delta over all records modified in place so
    /// callers can verify cold-tier compaction without re-decoding unchanged records
    /// or racing concurrent foreground writers.
    ///
    /// Per-lane barrier and verify-before-publication flow:
    /// - Serializes concurrent compactors on `compaction_mu` (never acquired by foreground ops).
    /// - Phase 0 (`sync_all`) runs outside all lane barriers and shard locks.
    /// - Phase 1 snapshots uncompressed candidate bytes under brief `shards[i].read()`
    ///   locks and runs rANS `encode()` + round-trip `decode()` outside ALL locks.
    /// - Phase 2 compacts one lane at a time under `lane_compaction_locks[i].write()`,
    ///   keeping writers on all other lanes progressing during slow WAL replacement.
    ///   Each lane's compacted WAL + parity image is built and verified *before*
    ///   `replace_lane_atomic`, and `ValueManifold` / `LaneIoState` / `LaneFront` /
    ///   `durable_lsn` are mutated *only after* `replace_lane_atomic` succeeds so a
    ///   failed replacement leaves memory uncompressed and immediately retryable.
    ///   Shard and front locks are released across `replace_lane_atomic` so readers
    ///   on the compacting lane also proceed unblocked.
    /// - Phase 3 feeds `dedup`, if the caller passes one, after releasing `compaction_mu` and all lane barriers,
    ///   and only after all lane swaps succeed.
    pub fn compact_cold_records_verified(
        &self,
        codec: Option<&LangCodec>,
        dedup: Option<&mut DedupManifold>,
    ) -> io::Result<ColdCompactStats> {
        // Serialize concurrent compactors without blocking foreground reads or writes.
        let compactor_guard = self.compaction_mu.lock().unwrap();

        let num_lanes = self.config.num_lanes;
        let use_rotating =
            self.backend.supports_cold_extents() && self.backend.supports_hot_rotation();
        if use_rotating {
            // Without a codec there is nothing to compress, but deletes may have to erase.
            if codec.is_none() && !self.has_pending_erase() {
                drop(compactor_guard);
                let _ = self.sync_all()?;
                if let Some(d) = dedup {
                    self.feed_dedup_read_only(d);
                }
                return Ok(ColdCompactStats::empty());
            }
            let compact_lane = |lane_idx: usize| {
                if codec.is_none() && !self.erase_pending[lane_idx].load(Ordering::Acquire) {
                    self.flush_and_sync_lane(lane_idx as u16)?;
                    return Ok((0, LtHash::zero(), LtHash::zero()));
                }
                self.compact_single_lane_rotating(lane_idx, codec)
            };
            let lanes: Vec<usize> = (0..num_lanes).collect();
            let results: Vec<io::Result<(usize, LtHash, LtHash)>> = in_parallel(&lanes, |&lane| compact_lane(lane));

            drop(compactor_guard);

            let mut compressed_count = 0usize;
            let mut in_lthash = LtHash::zero();
            let mut out_lthash = LtHash::zero();
            let mut first_err: Option<io::Error> = None;
            for res in results {
                match res {
                    Ok((cnt, li, lo)) => {
                        compressed_count += cnt;
                        in_lthash.add_assign(&li);
                        out_lthash.add_assign(&lo);
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            if let Some(d) = dedup {
                self.feed_dedup_read_only(d);
            }
            return Ok(ColdCompactStats {
                compressed_records: compressed_count,
                in_lthash,
                out_lthash,
            });
        }

        // Phase 0: flush buffered frames outside all lane compaction write barriers.
        let _ = self.sync_all()?;

        let Some(c) = codec else {
            drop(compactor_guard);
            if let Some(d) = dedup {
                self.feed_dedup_read_only(d);
            }
            return Ok(ColdCompactStats::empty());
        };

        let parallel = num_lanes > 1 && self.physical_record_count() >= 8192;

        // Phase 1: snapshot uncompressed live values under brief shared read locks,
        // then run rANS encode + round-trip verification completely outside all locks.
        let encode_shard = |lane| self.encode_cold_lane(lane, c);

        let mut phase1: Vec<(PackedEnc, LtHash)> = if parallel {
            thread::scope(|scope| {
                let workers: Vec<_> = (0..num_lanes)
                    .map(|lane| scope.spawn(move || encode_shard(lane)))
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            })
        } else {
            (0..num_lanes).map(encode_shard).collect()
        };

        let mut failed_in_lt = LtHash::zero();
        let mut any_candidate = false;
        for (enc_map, f_lt) in &mut phase1 {
            if !enc_map.is_empty() {
                any_candidate = true;
            }
            failed_in_lt.add_assign(f_lt);
        }
        if !any_candidate && failed_in_lt == LtHash::zero() {
            drop(compactor_guard);
            if let Some(d) = dedup {
                self.feed_dedup_read_only(d);
            }
            return Ok(ColdCompactStats::empty());
        }

        // Phase 2: compact one lane at a time under its own barrier, verifying the
        // compacted WAL + parity image before replacement and mutating in-memory
        // state only after `replace_lane_atomic` succeeds.
        let mut compressed_count = 0usize;
        let mut in_lthash = failed_in_lt;
        let mut out_lthash = LtHash::zero();

        for (lane_idx, (mut enc_map, _)) in phase1.into_iter().enumerate() {
            if enc_map.is_empty() {
                continue;
            }
            let (lane_compressed, lane_in, lane_out) =
                self.compact_single_lane(lane_idx, &mut enc_map)?;
            compressed_count += lane_compressed;
            in_lthash.add_assign(&lane_in);
            out_lthash.add_assign(&lane_out);
        }

        drop(compactor_guard);

        // Phase 3: feed dedup deterministically outside all compaction locks,
        // and only after all lane swaps succeeded.
        if let Some(d) = dedup {
            self.feed_dedup_read_only(d);
        }

        Ok(ColdCompactStats {
            compressed_records: compressed_count,
            in_lthash,
            out_lthash,
        })
    }

    fn encode_cold_lane(&self, shard_idx: usize, c: &LangCodec) -> (PackedEnc, LtHash) {
        struct EncodeCandidate {
            mem_id: MemoryId,
            arena_id: u32,
            offset: u64,
            raw_off: usize,
            raw_len: u32,
        }
        let (raw_buf, candidates): (Vec<u8>, Vec<EncodeCandidate>) = {
            let st = self.shards[shard_idx].read().unwrap();
            let mut raw_buf = Vec::new();
            let mut out = Vec::new();
            for entry in st.live_keys.values() {
                if entry.is_delete {
                    continue;
                }
                if let Some((mem_id, cur_bytes, false)) = st
                    .manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                {
                    let off = raw_buf.len();
                    raw_buf.extend_from_slice(cur_bytes);
                    out.push(EncodeCandidate {
                        mem_id,
                        arena_id: entry.locator.arena_id(),
                        offset: entry.locator.offset(),
                        raw_off: off,
                        raw_len: cur_bytes.len() as u32,
                    });
                }
            }
            for meta in &st.minted_log {
                if let Some((mem_id, cur_bytes, false)) = st
                    .manifold
                    .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                {
                    let off = raw_buf.len();
                    raw_buf.extend_from_slice(cur_bytes);
                    out.push(EncodeCandidate {
                        mem_id,
                        arena_id: meta.memory_id.arena_id(),
                        offset: meta.memory_id.offset(),
                        raw_off: off,
                        raw_len: cur_bytes.len() as u32,
                    });
                }
            }
            (raw_buf, out)
        };
        let mut encoded = PackedEnc::with_capacity(candidates.len(), raw_buf.len() / 2 + 64);
        let mut failed_in_lt = LtHash::zero();
        for cand in candidates {
            let raw = &raw_buf[cand.raw_off..cand.raw_off + cand.raw_len as usize];
            let enc = c.encode(raw);
            if enc.len() < raw.len() {
                if c.decode(&enc).is_some_and(|dec| dec == raw) {
                    if fits_in_place_slack(raw.len(), enc.len()) {
                        encoded.insert_with_locator(cand.mem_id, cand.arena_id, cand.offset, &enc);
                    }
                } else {
                    // Do not overwrite live data with a non-round-tripping encoding;
                    // surface the mismatch via the returned LtHash delta.
                    failed_in_lt.insert_kv(&cand.mem_id.to_le_bytes(), raw);
                }
            }
        }
        (encoded, failed_in_lt)
    }

    /// Opt-in maintenance for writes since opening. One tick scans at most one
    /// lane. Debt measures newly appended bytes, not physical rewrite bytes.
    /// A full lane is indivisible, so this is not a wall-clock or I/O bound.
    pub fn compact_next_dirty_lane(&self, codec: &LangCodec) -> io::Result<Option<(usize, ColdCompactStats)>> {
        use crate::maintenance::{FailureKind, MaintenanceConfig, MaintenanceScheduler};
        let mut guard = self.compaction_mu.lock().unwrap();
        if guard.is_none() {
            *guard = Some(MaintenanceScheduler::new(MaintenanceConfig::new_uniform(self.num_lanes()))
                .map_err(|_| io::Error::other("invalid maintenance configuration"))?);
        }
        let scheduler = guard.as_mut().unwrap();
        let tick = scheduler.current_tick().saturating_add(1);
        let invalid = |_| io::Error::other("maintenance accounting failure");
        for (lane, front) in self.fronts.iter().enumerate() {
            let mut front = front.lock().unwrap();
            if front.scan_debt > 0 {
                scheduler.record_dirty_unbounded(lane, front.scan_debt, tick).map_err(invalid)?;
                front.scan_debt = 0;
            }
        }
        let Some(ticket) = scheduler.schedule_next(tick) else { return Ok(None) };
        let lane = ticket.lane_id();
        let use_rotating =
            self.backend.supports_cold_extents() && self.backend.supports_hot_rotation();
        let result = (|| {
            if use_rotating {
                let (compressed_records, in_lthash, out_lthash) =
                    self.compact_single_lane_rotating(lane, Some(codec))?;
                if in_lthash != out_lthash {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "cold install mismatch",
                    ));
                }
                return Ok(ColdCompactStats {
                    compressed_records,
                    in_lthash,
                    out_lthash,
                });
            }
            self.flush_and_sync_lane(lane as u16)?;
            let (mut enc, failed) = self.encode_cold_lane(lane, codec);
            if failed != LtHash::zero() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "cold codec round-trip mismatch"));
            }
            if enc.is_empty() { return Ok(ColdCompactStats::empty()); }
            let (compressed_records, in_lthash, out_lthash) = self.compact_single_lane(lane, &mut enc)?;
            if in_lthash != out_lthash {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "cold install mismatch"));
            }
            Ok(ColdCompactStats { compressed_records, in_lthash, out_lthash })
        })();
        match result {
            Ok(stats) => {
                let claimed = ticket.accounted_bytes();
                scheduler.complete_success(ticket, claimed, tick).map_err(invalid)?;
                // The scan covered all work observed before selection. Concurrent
                // appends stay on the front until the next tick.
                let rest = scheduler.lane_snapshot(lane).map_err(invalid)?.unclaimed_bytes;
                scheduler.retire_unclaimed(lane, rest, tick).map_err(invalid)?;
                Ok(Some((lane, stats)))
            }
            Err(err) => {
                scheduler.complete_failure(ticket, FailureKind::IoError, tick).map_err(invalid)?;
                Err(err)
            }
        }
    }

    fn compact_single_lane(
        &self,
        lane_idx: usize,
        enc_map: &mut PackedEnc,
    ) -> io::Result<(usize, LtHash, LtHash)> {
        #[derive(Clone, Copy)]
        struct PlannedInstall {
            memory_id: MemoryId,
            arena_id: u32,
            offset: u64,
            enc_off: usize,
            enc_len: u32,
            raw_off: usize,
            raw_len: u32,
        }

        struct BuiltChunk {
            frames: Vec<[u8; FRAME_SIZE]>,
            metas: Vec<CompactedFrameMeta>,
            records: usize,
            planned: Vec<PlannedInstall>,
            raw_buf: Vec<u8>,
        }

        let encode_live_slice = |manifold: &ValueManifold,
                                 entries: &[&BaseEntry],
                                 enc_ro: &PackedEnc|
         -> BuiltChunk {
            let mut builder = CompactedFrameBuilder::new();
            let mut planned = Vec::new();
            let mut raw_buf = Vec::new();
            for &entry in entries {
                let Some((mem_id, cur_bytes, was_compressed)) = manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                else {
                    continue;
                };
                let (final_bytes, is_compressed) = if !was_compressed
                    && let Some((enc_off, enc_len)) = enc_ro.get(&mem_id)
                {
                    let enc = enc_ro.slice(enc_off, enc_len);
                    if enc.len() < cur_bytes.len() && fits_in_place_slack(cur_bytes.len(), enc.len())
                    {
                        let raw_off = raw_buf.len();
                        raw_buf.extend_from_slice(cur_bytes);
                        planned.push(PlannedInstall {
                            memory_id: mem_id,
                            arena_id: entry.locator.arena_id(),
                            offset: entry.locator.offset(),
                            enc_off,
                            enc_len,
                            raw_off,
                            raw_len: cur_bytes.len() as u32,
                        });
                        (enc, true)
                    } else {
                        (cur_bytes, false)
                    }
                } else {
                    (cur_bytes, was_compressed)
                };

                let prefix = infer_prefix_bytes(&entry.key);
                builder.push_slices(
                    WalOp::Put,
                    entry.stamp,
                    mem_id,
                    entry.rank_metric,
                    entry.decay_meta,
                    prefix,
                    &entry.key,
                    entry.field.as_deref(),
                    final_bytes,
                    is_compressed,
                );
            }
            let (frames, metas, records) = builder.finish();
            BuiltChunk {
                frames,
                metas,
                records,
                planned,
                raw_buf,
            }
        };

        let encode_minted_slice = |manifold: &ValueManifold,
                                   minted: &[MintedMeta],
                                   enc_ro: &PackedEnc|
         -> BuiltChunk {
            let mut builder = CompactedFrameBuilder::new();
            let mut planned = Vec::new();
            let mut raw_buf = Vec::new();
            for meta in minted {
                let Some((mem_id, cur_bytes, was_compressed)) = manifold
                    .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                else {
                    continue;
                };
                let (final_bytes, is_compressed) = if !was_compressed
                    && let Some((enc_off, enc_len)) = enc_ro.get(&mem_id)
                {
                    let enc = enc_ro.slice(enc_off, enc_len);
                    if enc.len() < cur_bytes.len() && fits_in_place_slack(cur_bytes.len(), enc.len())
                    {
                        let raw_off = raw_buf.len();
                        raw_buf.extend_from_slice(cur_bytes);
                        planned.push(PlannedInstall {
                            memory_id: mem_id,
                            arena_id: meta.memory_id.arena_id(),
                            offset: meta.memory_id.offset(),
                            enc_off,
                            enc_len,
                            raw_off,
                            raw_len: cur_bytes.len() as u32,
                        });
                        (enc, true)
                    } else {
                        (cur_bytes, false)
                    }
                } else {
                    (cur_bytes, was_compressed)
                };

                let prefix = format_minted_prefix(meta.agent_id);
                let key = format_minted_key(&prefix, meta.global_seq);
                builder.push_slices(
                    WalOp::Put,
                    meta.stamp,
                    mem_id,
                    Some(meta.rank_metric),
                    Some((meta.s0_bits, meta.t0_bits)),
                    &prefix,
                    &key,
                    Some(b"mem"),
                    final_bytes,
                    is_compressed,
                );
            }
            let (frames, metas, records) = builder.finish();
            BuiltChunk {
                frames,
                metas,
                records,
                planned,
                raw_buf,
            }
        };

        let lane_id = lane_idx as u16;
        let supports_extents = self.backend.supports_cold_extents();
        // Exclusive barrier on this lane only; independent lanes continue writing.
        let _lane_guard = self.lane_compaction_locks[lane_idx].write().unwrap();

        // Snapshot cold-extent metadata before taking `shards[lane_idx]` to preserve
        // strict lock ordering (`shards -> io_states`) and avoid blocking `flush_lane`.
        // Safe without holding `io_states` across shard read because only this
        // function (under `lane_compaction_locks[lane_idx].write()`) mutates `io_st.cold`.
        let cold_snap = if supports_extents {
            self.io_states[lane_idx].lock().unwrap().cold.clone()
        } else {
            ColdExtentState::new(lane_id)
        };

        // Stream live records directly into frame payloads under a brief shard read
        // lock without allocating `WalRecord`s or mutating `ValueManifold` yet.
        // In delta mode (X-Engine immutable cold-extent reuse), skip unchanged cold
        // records whose `stamp.hlc_ns() <= cut_stamp_ns` and that are not in `enc_ro`.
        let (
            use_delta,
            new_cut_stamp_ns,
            mut compacted_data,
            mut metas,
            mut expected_record_count,
            chunks,
        ) = {
            let st = self.shards[lane_idx].read().unwrap();
            let new_cut_stamp_ns = self.last_tick.load(Ordering::Acquire);
            let live_est = (st.live_count + st.minted_log.len()) as u64;
            let num_lanes = self.config.num_lanes.max(1) as u64;
            // Stagger GC thresholds across lanes ([2.0x, 2.875x] live records) so
            // at most ~1 lane pays a full major rewrite per compaction epoch.
            let gc_limit = live_est
                .saturating_mul(2)
                .saturating_add((lane_idx as u64).saturating_mul(live_est / num_lanes));
            let use_delta = supports_extents
                && cold_snap.cut_stamp_ns > 0
                && cold_snap.data_frames > 0
                && cold_snap.total_records < gc_limit;
            let skip_before_ns = if use_delta {
                cold_snap.cut_stamp_ns
            } else {
                0
            };

            let enc_ro: &PackedEnc = enc_map;
            let total_entries = if use_delta {
                enc_ro.len() + st.minted_log.len().min(enc_ro.len())
            } else {
                st.live_keys.len() + st.minted_log.len()
            };
            let mut chunks: Vec<BuiltChunk> = if total_entries >= PARALLEL_BUILD_KEYS {
                let live_refs: Vec<&BaseEntry> = st
                    .live_keys
                    .values()
                    .filter(|e| {
                        !e.is_delete
                            && (skip_before_ns == 0
                                || e.stamp.hlc_ns() > skip_before_ns
                                || enc_ro.contains_locator(e.locator.arena_id(), e.locator.offset()))
                    })
                    .collect();
                let minted_refs: Vec<MintedMeta> = if skip_before_ns == 0 {
                    Vec::new()
                } else {
                    st.minted_log
                        .iter()
                        .copied()
                        .filter(|m| {
                            m.stamp.hlc_ns() > skip_before_ns || enc_ro.get(&m.memory_id).is_some()
                        })
                        .collect()
                };
                let manifold = &st.manifold;
                let minted_all = &st.minted_log;
                let minted_slice = if skip_before_ns == 0 {
                    minted_all.as_slice()
                } else {
                    minted_refs.as_slice()
                };
                thread::scope(|scope| {
                    let mut handles = Vec::new();
                    if !live_refs.is_empty() {
                        let chunk_len = live_refs.len().div_ceil(MAX_LANE_WORKERS).max(1);
                        for slice in live_refs.chunks(chunk_len) {
                            handles.push(
                                scope.spawn(move || encode_live_slice(manifold, slice, enc_ro)),
                            );
                        }
                    }
                    if !minted_slice.is_empty() {
                        let chunk_len = minted_slice.len().div_ceil(MAX_LANE_WORKERS).max(1);
                        for slice in minted_slice.chunks(chunk_len) {
                            handles.push(
                                scope.spawn(move || encode_minted_slice(manifold, slice, enc_ro)),
                            );
                        }
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            } else {
                let mut builder = CompactedFrameBuilder::new();
                let mut planned: Vec<PlannedInstall> = Vec::with_capacity(enc_ro.len());
                let mut raw_buf = Vec::new();
                for entry in st.live_keys.values() {
                    if entry.is_delete {
                        continue;
                    }
                    if skip_before_ns > 0
                        && entry.stamp.hlc_ns() <= skip_before_ns
                        && !enc_ro.contains_locator(entry.locator.arena_id(), entry.locator.offset())
                    {
                        continue;
                    }
                    let Some((mem_id, cur_bytes, was_compressed)) = st
                        .manifold
                        .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                    else {
                        continue;
                    };
                    let (final_bytes, is_compressed) = if !was_compressed
                        && let Some((enc_off, enc_len)) = enc_ro.get(&mem_id)
                    {
                        let enc = enc_ro.slice(enc_off, enc_len);
                        if enc.len() < cur_bytes.len()
                            && fits_in_place_slack(cur_bytes.len(), enc.len())
                        {
                            let raw_off = raw_buf.len();
                            raw_buf.extend_from_slice(cur_bytes);
                            planned.push(PlannedInstall {
                                memory_id: mem_id,
                                arena_id: entry.locator.arena_id(),
                                offset: entry.locator.offset(),
                                enc_off,
                                enc_len,
                                raw_off,
                                raw_len: cur_bytes.len() as u32,
                            });
                            (enc, true)
                        } else {
                            (cur_bytes, false)
                        }
                    } else {
                        (cur_bytes, was_compressed)
                    };
                    let prefix = infer_prefix_bytes(&entry.key);
                    builder.push_slices(
                        WalOp::Put,
                        entry.stamp,
                        mem_id,
                        entry.rank_metric,
                        entry.decay_meta,
                        prefix,
                        &entry.key,
                        entry.field.as_deref(),
                        final_bytes,
                        is_compressed,
                    );
                }
                for meta in &st.minted_log {
                    if skip_before_ns > 0
                        && meta.stamp.hlc_ns() <= skip_before_ns
                        && enc_ro.get(&meta.memory_id).is_none()
                    {
                        continue;
                    }
                    let Some((mem_id, cur_bytes, was_compressed)) = st
                        .manifold
                        .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                    else {
                        continue;
                    };
                    let (final_bytes, is_compressed) = if !was_compressed
                        && let Some((enc_off, enc_len)) = enc_ro.get(&mem_id)
                    {
                        let enc = enc_ro.slice(enc_off, enc_len);
                        if enc.len() < cur_bytes.len()
                            && fits_in_place_slack(cur_bytes.len(), enc.len())
                        {
                            let raw_off = raw_buf.len();
                            raw_buf.extend_from_slice(cur_bytes);
                            planned.push(PlannedInstall {
                                memory_id: mem_id,
                                arena_id: meta.memory_id.arena_id(),
                                offset: meta.memory_id.offset(),
                                enc_off,
                                enc_len,
                                raw_off,
                                raw_len: cur_bytes.len() as u32,
                            });
                            (enc, true)
                        } else {
                            (cur_bytes, false)
                        }
                    } else {
                        (cur_bytes, was_compressed)
                    };
                    let prefix = format_minted_prefix(meta.agent_id);
                    let key = format_minted_key(&prefix, meta.global_seq);
                    builder.push_slices(
                        WalOp::Put,
                        meta.stamp,
                        mem_id,
                        Some(meta.rank_metric),
                        Some((meta.s0_bits, meta.t0_bits)),
                        &prefix,
                        &key,
                        Some(b"mem"),
                        final_bytes,
                        is_compressed,
                    );
                }
                let (frames, metas, records) = builder.finish();
                vec![BuiltChunk {
                    frames,
                    metas,
                    records,
                    planned,
                    raw_buf,
                }]
            };

            let total_frames: usize = chunks.iter().map(|c| c.frames.len()).sum();
            let mut frames = Vec::with_capacity(total_frames);
            let mut metas = Vec::with_capacity(total_frames);
            let mut total_recs = 0usize;
            for c in &mut chunks {
                frames.append(&mut c.frames);
                metas.append(&mut c.metas);
                total_recs += c.records;
            }
            (use_delta, new_cut_stamp_ns, frames, metas, total_recs, chunks)
        };

        let total_planned: usize = chunks.iter().map(|c| c.planned.len()).sum();
        if total_planned == 0 {
            return Ok((0, LtHash::zero(), LtHash::zero()));
        }

        // Hold `io_states[lane_idx]` to serialize with `flush_lane(lane_idx)`.
        // `shards[lane_idx]` and `fronts[lane_idx]` are NOT held across disk replacement.
        let _syncs = self.syncs[lane_idx].lock().unwrap();
        let mut io_st = self.io_states[lane_idx].lock().unwrap();
        self.sync_written(lane_id, &mut io_st)?;
        let dur = &self.durability[lane_idx];
        let tomb_skip_ns = if use_delta {
            cold_snap.cut_stamp_ns
        } else {
            0
        };
        let (old_durable, old_frame_lsn, old_buffered_lsn): (u64, u64, u64) = {
            let front = self.fronts[lane_idx].lock().unwrap();
            let old_durable = dur.durable_lsn.load(Ordering::Acquire);
            // Preserve strict LSN / durability-position monotonicity across compaction:
            // start strictly after the highest prior durable, buffered, or cold-extent LSN.
            let old_frame_lsn = (old_durable >> REC_SHIFT)
                .max(front.buffered_lsn >> REC_SHIFT)
                .max(front.next_lsn.saturating_sub(1))
                .max(cold_snap.last_lsn);
            if !front.tombstones.is_empty() {
                let mut tb = CompactedFrameBuilder::new();
                for rec in front.tombstones.values() {
                    if tomb_skip_ns > 0 && rec.stamp.hlc_ns() <= tomb_skip_ns {
                        continue;
                    }
                    tb.push_slices(
                        rec.op,
                        rec.stamp,
                        rec.memory_id,
                        rec.rank_metric,
                        rec.decay_meta,
                        &rec.prefix,
                        &rec.key,
                        rec.field.as_deref(),
                        &rec.value,
                        rec.compressed,
                    );
                }
                let (mut t_frames, mut t_metas, t_recs) = tb.finish();
                if t_recs > 0 {
                    compacted_data.append(&mut t_frames);
                    metas.append(&mut t_metas);
                    expected_record_count += t_recs;
                }
            }
            (old_durable, old_frame_lsn, front.buffered_lsn)
        };

        let base_frames = if use_delta { cold_snap.data_frames } else { 0 };
        let init_chain = if use_delta {
            cold_snap.chain_hash
        } else {
            initial_lane_hash(lane_id)
        };
        let base_partial: &[[u8; FRAME_SIZE]] = if use_delta {
            &cold_snap.partial_frames
        } else {
            &[]
        };

        let (new_chain_hash, last_lsn, last_count) = Self::finalize_compacted_lane_frames_from(
            lane_id,
            old_frame_lsn,
            init_chain,
            base_frames,
            &mut compacted_data,
            &metas,
        )?;
        let compacted_parity = if self.config.enable_parity {
            Self::encode_delta_parity_frames(base_frames, base_partial, &compacted_data)
        } else {
            Vec::new()
        };

        // Verify the entire new WAL + parity image before replacing on disk or
        // publishing any in-memory/durability state.
        Self::verify_compacted_lane_image_from(
            lane_id,
            old_frame_lsn,
            init_chain,
            base_frames,
            base_partial,
            expected_record_count,
            &compacted_data,
            &compacted_parity,
            new_chain_hash,
            self.config.enable_parity,
        )?;

        // Atomic on-disk commit: if this fails, disk, `ValueManifold`, `LaneIoState`,
        // `LaneFront`, and `durable_lsn` remain untouched so retry converges cleanly.
        let committed_cold_state = if supports_extents {
            let new_total_frames = base_frames + compacted_data.len() as u64;
            let new_parity_frames = if self.config.enable_parity {
                new_total_frames.div_ceil(PARITY_STRIPE_K as u64)
            } else {
                0
            };
            let new_partial_rem = (new_total_frames % PARITY_STRIPE_K as u64) as usize;
            let new_partial_frames: Vec<[u8; FRAME_SIZE]> = if new_partial_rem == 0 {
                Vec::new()
            } else if compacted_data.len() >= new_partial_rem {
                compacted_data[compacted_data.len() - new_partial_rem..].to_vec()
            } else {
                let need_from_base = new_partial_rem - compacted_data.len();
                let mut combined = Vec::with_capacity(new_partial_rem);
                combined.extend_from_slice(&base_partial[base_partial.len() - need_from_base..]);
                combined.extend_from_slice(&compacted_data);
                combined
            };
            let new_tail_parity = if self.config.enable_parity && new_partial_rem > 0 {
                compacted_parity.last().copied()
            } else {
                None
            };
            let new_total_records = if use_delta {
                cold_snap.total_records + expected_record_count as u64
            } else {
                expected_record_count as u64
            };
            let new_gen = if use_delta {
                cold_snap.generation
            } else {
                cold_snap.generation.wrapping_add(1)
            };
            let new_meta = ColdExtentMeta {
                generation: new_gen,
                data_frames: new_total_frames,
                parity_frames: new_parity_frames,
                cut_stamp_ns: new_cut_stamp_ns,
                total_records: new_total_records,
                tail_parity: new_tail_parity,
            };
            if use_delta {
                self.backend.commit_cold_delta(
                    lane_id,
                    base_frames,
                    &compacted_data,
                    base_frames / PARITY_STRIPE_K as u64,
                    &compacted_parity,
                    &new_meta,
                )?;
            } else {
                self.backend.replace_cold_extent_atomic(
                    lane_id,
                    &compacted_data,
                    &compacted_parity,
                    &new_meta,
                )?;
            }
            Some(ColdExtentState {
                generation: new_gen,
                data_frames: new_total_frames,
                last_lsn,
                chain_hash: new_chain_hash,
                total_records: new_total_records,
                cut_stamp_ns: new_cut_stamp_ns,
                partial_frames: new_partial_frames,
            })
        } else {
            self.backend
                .replace_lane_atomic(lane_id, &compacted_data, &compacted_parity)?;
            None
        };

        // Publish compressed payloads into `ValueManifold` only after durable replacement.
        // Uses the raw bytes already captured during build (no extra pre-overwrite read/copy),
        // hashes each installed item once, and reduces LtHash in parallel outside the shard lock.
        let mut compressed_count = 0usize;
        let (in_lt, out_lt) = if total_planned >= PARALLEL_COMPACT_ITEMS {
            type VerifiedChunk = (Vec<(MemoryId, usize, u32, bool)>, Vec<u8>);
            let mut verified_chunks: Vec<VerifiedChunk> =
                Vec::with_capacity(chunks.len());
            {
                let mut st = self.shards[lane_idx].write().unwrap();
                for chunk in chunks {
                    if chunk.planned.is_empty() {
                        continue;
                    }
                    let mut verified = Vec::with_capacity(chunk.planned.len());
                    for item in chunk.planned {
                        let enc_slice = enc_map.slice(item.enc_off, item.enc_len);
                        if st
                            .manifold
                            .overwrite_compressed_in_place(item.memory_id, enc_slice)
                        {
                            compressed_count += 1;
                            let ok = st
                                .manifold
                                .get_at_locator(item.arena_id, item.offset)
                                .is_some_and(|(sid, b, comp)| {
                                    sid == item.memory_id && comp && b == enc_slice
                                });
                            verified.push((item.memory_id, item.raw_off, item.raw_len, ok));
                        }
                    }
                    verified_chunks.push((verified, chunk.raw_buf));
                }
            }
            let mut total_in = LtHash::zero();
            let mut total_out = LtHash::zero();
            thread::scope(|scope| {
                let handles: Vec<_> = verified_chunks
                    .iter()
                    .map(|(v, rb)| scope.spawn(move || Self::reduce_verified_lthash(v, rb)))
                    .collect();
                for h in handles {
                    let (ci, co) = h.join().unwrap();
                    total_in.add_assign(&ci);
                    total_out.add_assign(&co);
                }
            });
            (total_in, total_out)
        } else {
            let mut in_lt = LtHash::zero();
            let mut out_lt = LtHash::zero();
            let mut st = self.shards[lane_idx].write().unwrap();
            for chunk in chunks {
                for item in chunk.planned {
                    let enc_slice = enc_map.slice(item.enc_off, item.enc_len);
                    if st
                        .manifold
                        .overwrite_compressed_in_place(item.memory_id, enc_slice)
                    {
                        compressed_count += 1;
                        let raw = &chunk.raw_buf[item.raw_off..item.raw_off + item.raw_len as usize];
                        let elem = LtHash::from_kv(&item.memory_id.to_le_bytes(), raw);
                        in_lt.add_assign(&elem);
                        if st
                            .manifold
                            .get_at_locator(item.arena_id, item.offset)
                            .is_some_and(|(sid, b, comp)| {
                                sid == item.memory_id && comp && b == enc_slice
                            })
                        {
                            out_lt.add_assign(&elem);
                        }
                    }
                }
            }
            (in_lt, out_lt)
        };

        io_st.synced = None;
        if let Some(new_cold) = committed_cold_state {
            // Cold-extent commit truncated the active hot WAL to zero frames, so there is no
            // sealed hot frame to anchor a checkpoint to: a checkpoint taken before this point
            // no longer matches the lane and is rejected in favour of full replay.
            io_st.next_frame_idx = 0;
            io_st.chain_hash = initial_lane_hash(lane_id);
            io_st.anchor_pos = 0;
            io_st.anchor_lsn = 0;
            io_st.anchor_crc = 0;
            io_st.open = None;
            io_st.clear_parity();
            io_st.stripes.seed(0, &[]);
            io_st.cold = new_cold;
        } else {
            let new_next_stripe_id = (compacted_data.len() / PARITY_STRIPE_K) as u64;
            let partial_rem = compacted_data.len() % PARITY_STRIPE_K;
            let partial_start = compacted_data.len() - partial_rem;
            io_st.next_frame_idx = compacted_data.len() as u64;
            io_st.chain_hash = new_chain_hash;
            if let Some(last_frame) = compacted_data.last() {
                io_st.anchor_pos = (compacted_data.len() - 1) as u64;
                io_st.anchor_lsn = last_lsn;
                io_st.anchor_crc = u32::from_le_bytes(last_frame[44..48].try_into().unwrap());
            } else {
                io_st.anchor_pos = 0;
                io_st.anchor_lsn = 0;
                io_st.anchor_crc = 0;
            }
            io_st.open = None;
            io_st.clear_parity();
            io_st.stripes.seed(
                new_next_stripe_id * PARITY_STRIPE_K as u64,
                &compacted_data[partial_start..],
            );
        }

        let new_durable = if compacted_data.is_empty() {
            old_durable.max(old_buffered_lsn)
        } else {
            token_pos(last_lsn, last_count).max(old_durable)
        };

        {
            let mut front = self.fronts[lane_idx].lock().unwrap();
            front.pending_payload.clear();
            front.pending_records = 0;
            front.pending_max_stamp = HlcStamp::ZERO;
            front.ready_batches.clear();
            front.next_lsn = last_lsn + 1;
            front.buffered_lsn = new_durable;
        }

        dur.durable_lsn.fetch_max(new_durable, Ordering::Release);
        let _g = dur.wait_lock.lock().unwrap();
        dur.wait_cv.notify_all();

        Ok((compressed_count, in_lt, out_lt))
    }

    /// Takes a shard write lock ahead of a running compaction install.
    #[inline]
    fn lock_shard_foreground(&self, lane_idx: usize) -> std::sync::RwLockWriteGuard<'_, WiredState> {
        if let Ok(guard) = self.shards[lane_idx].try_write() {
            return guard;
        }
        let waiting = &self.shard_writers_waiting[lane_idx];
        waiting.fetch_add(1, Ordering::Release);
        let guard = self.shards[lane_idx].write().unwrap();
        waiting.fetch_sub(1, Ordering::Release);
        guard
    }

    /// Flushes `lane_id` outside foreground `put()` locks, briefly acquires
    /// `io_states[lane_id] -> fronts[lane_id]` to seal any open frame cleanly,
    /// releases `fronts[lane_id]` immediately, rotates the active hot WAL into
    /// an immutable sealed segment, and resets `io_st` for fresh active appends.
    ///
    /// Returns `Ok(false)` when there is nothing to rotate and no existing sealed
    /// segment is awaiting compaction.
    ///
    /// With `sync_later` the new names are not durable yet, and neither is the parity: see
    /// [`StorageBackend::rotate_hot_lane_sync_later`].
    fn rotate_lane_for_compaction(&self, lane_idx: usize, sync_later: bool) -> io::Result<bool> {
        let lane_id = lane_idx as u16;
        if self.backend.has_sealed_hot_segment(lane_id)? {
            return Ok(true);
        }

        // Flush buffered records to the active hot segment outside any lock `put()` needs.
        // Parity only repairs damage, and every commit goes without syncing it. A segment that is
        // about to be replaced is not worth a wait for it.
        self.flush_lane(lane_id, !sync_later)?;

        let _syncs = self.syncs[lane_idx].lock().unwrap();
        let mut io_st = self.io_states[lane_idx].lock().unwrap();
        if self.backend.has_sealed_hot_segment(lane_id)? {
            return Ok(true);
        }
        // Records may have come since. If one is in the last frame, all of that would be written
        // again, to the new segment. A record in it that was deleted would then outlive the purge
        // that this is for.
        self.write_lane_until(lane_id, &mut io_st, true)?;
        self.sync_written(lane_id, &mut io_st)?;
        if io_st.next_frame_idx == 0 {
            return Ok(false);
        }
        if io_st.parity_dirty && !sync_later {
            let rewrite = io_st.parity_rewrite;
            let pending: Vec<u64> =
                if rewrite { io_st.parity_pending.iter().copied().collect() } else { Vec::new() };
            let result = (|| {
                if !pending.is_empty() {
                    self.rewrite_parity(lane_id, &pending)?;
                }
                self.backend.fdatasync_parity(lane_id)
            })();
            if let Err(e) = result {
                io_st.parity_dirty = true;
                io_st.parity_rewrite = true;
                return Err(e);
            }
            io_st.clear_parity();
        }

        // Change no engine state until the backend has swapped files: if it fails before
        // the swap, the lane keeps appending to the old segment exactly where it was. If it
        // fails after the swap, the state must still move to the new segment.
        let rotated = if sync_later {
            self.backend.rotate_hot_lane_sync_later(lane_id)
        } else {
            self.backend.rotate_hot_lane(lane_id)
        };
        if rotated.is_err() && !self.backend.has_sealed_hot_segment(lane_id)? {
            return rotated.map(|()| false);
        }
        // The new parity file is empty.
        io_st.clear_parity();

        // Its position is one in the old segment. Used in the new one it would leave a hole there.
        debug_assert!(io_st.open.is_none(), "every frame was ended above");
        io_st.sealed_end = token_pos(io_st.anchor_lsn, 0);
        io_st.synced = None;

        // Reset active-segment I/O state for the fresh empty hot WAL.
        // `io_st.cold` stays untouched until the cold-extent commit succeeds.
        io_st.next_frame_idx = 0;
        io_st.chain_hash = initial_lane_hash(lane_id);
        io_st.anchor_pos = 0;
        io_st.anchor_lsn = 0;
        io_st.anchor_crc = 0;
        io_st.stripes.seed(0, &[]);
        rotated?;
        Ok(true)
    }

    /// Non-blocking cold-extent compaction for one lane on backends supporting
    /// `supports_cold_extents() && supports_hot_rotation()`.
    ///
    /// Never acquires `lane_compaction_locks[lane_idx].write()`.
    /// Builds, encodes, verifies, commits to the cold extent, and retires the sealed
    /// segment with zero foreground write or commit-flush locks held, then installs
    /// compressed payloads in memory in small slices (`INSTALL_SLICE_SIZE`).
    fn compact_single_lane_rotating(
        &self,
        lane_idx: usize,
        codec: Option<&LangCodec>,
    ) -> io::Result<(usize, LtHash, LtHash)> {
        // Cleared first: a delete that comes later may miss this compaction.
        let erasing = self.erase_pending[lane_idx].swap(false, Ordering::AcqRel);
        let result = (|| {
            // A segment left behind by a failed compaction goes first and does not include
            // what was logged since.
            if erasing && self.backend.has_sealed_hot_segment(lane_idx as u16)? {
                self.fold_hot_lane(lane_idx, codec)?;
            }
            let done = self.fold_hot_lane(lane_idx, codec)?;
            if erasing {
                self.backend.wipe_free_cold_space(lane_idx as u16)?;
            }
            Ok(done)
        })();
        if erasing && result.is_err() {
            self.erase_pending[lane_idx].store(true, Ordering::Release);
        }
        result
    }

    /// A scan stops at the first frame it cannot read or repair. Retiring the segment after a
    /// short scan would destroy acknowledged records nobody has copied.
    fn check_sealed_scan(&self, lane_id: u16, scan: &HotSegmentScanOut, sealed_end: u64) -> io::Result<()> {
        if scan.durable_lsn < sealed_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "sealed hot segment on lane {lane_id} is readable only up to LSN {} of {}",
                    scan.durable_lsn >> REC_SHIFT,
                    sealed_end >> REC_SHIFT
                ),
            ));
        }
        if scan.records_replayed == 0
            && scan.frames_replayed == 0
            && self.backend.sealed_frame_count(lane_id)? > 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sealed hot segment on lane {lane_id} is non-empty but unreadable"),
            ));
        }
        Ok(())
    }

    fn fold_hot_lane(
        &self,
        lane_idx: usize,
        codec: Option<&LangCodec>,
    ) -> io::Result<(usize, LtHash, LtHash)> {
        let lane_id = lane_idx as u16;
        if !self.rotate_lane_for_compaction(lane_idx, false)? {
            return Ok((0, LtHash::zero(), LtHash::zero()));
        }

        if self.backend.supports_cold_segments() {
            return self.compact_into_segments(lane_idx, codec);
        }

        // Snapshot cold-extent metadata under a brief `io_states` lock (~100 ns).
        let (cold_snap, sealed_end) = {
            let io_st = self.io_states[lane_idx].lock().unwrap();
            (io_st.cold.clone(), io_st.sealed_end)
        };

        // Read & decode all records from the immutable sealed hot segment.
        let mut latest: HashMap<Vec<u8>, (WalRecord, bool)> = HashMap::new();
        let mut tombstones: HashMap<Vec<u8>, WalRecord> = HashMap::new();
        let mut delete_mem_ids: Vec<(HlcStamp, MemoryId)> = Vec::new();
        let (seal_out, _) = Self::scan_hot_segment(
            self.backend.as_ref(),
            lane_id,
            true,
            self.config.enable_parity,
            &mut latest,
            &mut tombstones,
            None,
            &mut delete_mem_ids,
        )?;
        self.check_sealed_scan(lane_id, &seal_out, sealed_end)?;

        if latest.is_empty() {
            self.backend.retire_sealed_hot_segment(lane_id)?;
            return Ok((0, LtHash::zero(), LtHash::zero()));
        }

        let sealed_max_stamp_ns = latest
            .values()
            .map(|(r, _)| r.stamp.hlc_ns())
            .max()
            .unwrap_or(0);

        // Brief shared read to estimate live keys for staggered GC threshold.
        let live_est = {
            let st = self.shards[lane_idx].read().unwrap();
            (st.live_count + st.minted_log.len()) as u64
        };
        let num_lanes = self.config.num_lanes.max(1) as u64;
        let gc_limit = live_est
            .saturating_mul(2)
            .saturating_add((lane_idx as u64).saturating_mul(live_est / num_lanes));
        let use_delta = cold_snap.cut_stamp_ns > 0
            && cold_snap.data_frames > 0
            && cold_snap.total_records < gc_limit;

        // For major GC, merge existing cold-extent records with the sealed segment
        // by newest HLC stamp (preserving winning tombstones and avoiding resurrection).
        if !use_delta && cold_snap.data_frames > 0 {
            self.merge_cold_extent(lane_id, cold_snap.data_frames, &mut latest)?;
        }

        // Encode raw records with `codec` and build compacted frames completely outside all locks.
        let mut records: Vec<(WalRecord, bool)> = latest.into_values().collect();
        records.sort_by_key(|(r, _)| r.stamp);

        let mut builder = CompactedFrameBuilder::new();
        let mut encoder = ColdEncoder::default();
        for (rec, _from_cold) in &records {
            let encoded = encoder.encode(codec, rec);
            let (value, compressed) = match &encoded {
                Some(enc) => (enc.as_slice(), true),
                None => (rec.value.as_slice(), rec.compressed),
            };
            builder.push_slices(
                rec.op,
                rec.stamp,
                rec.memory_id,
                rec.rank_metric,
                rec.decay_meta,
                &rec.prefix,
                &rec.key,
                rec.field.as_deref(),
                value,
                compressed,
            );
        }

        let (mut compacted_data, metas, expected_record_count) = builder.finish();
        if compacted_data.is_empty() {
            self.backend.retire_sealed_hot_segment(lane_id)?;
            return Ok((0, encoder.failed_in_lt, LtHash::zero()));
        }

        let base_frames = if use_delta { cold_snap.data_frames } else { 0 };
        let init_chain = if use_delta {
            cold_snap.chain_hash
        } else {
            initial_lane_hash(lane_id)
        };
        let base_partial: &[[u8; FRAME_SIZE]] = if use_delta {
            &cold_snap.partial_frames
        } else {
            &[]
        };
        let old_cold_lsn = cold_snap.last_lsn.max(seal_out.max_lsn);
        let new_cut_stamp_ns = sealed_max_stamp_ns.max(cold_snap.cut_stamp_ns);

        let (new_chain_hash, last_lsn, _last_count) = Self::finalize_compacted_lane_frames_from(
            lane_id,
            old_cold_lsn,
            init_chain,
            base_frames,
            &mut compacted_data,
            &metas,
        )?;
        let compacted_parity = if self.config.enable_parity {
            Self::encode_delta_parity_frames(base_frames, base_partial, &compacted_data)
        } else {
            Vec::new()
        };

        // Full verification before committing to the cold extent.
        Self::verify_compacted_lane_image_from(
            lane_id,
            old_cold_lsn,
            init_chain,
            base_frames,
            base_partial,
            expected_record_count,
            &compacted_data,
            &compacted_parity,
            new_chain_hash,
            self.config.enable_parity,
        )?;

        let new_total_frames = base_frames + compacted_data.len() as u64;
        let new_parity_frames = if self.config.enable_parity {
            new_total_frames.div_ceil(PARITY_STRIPE_K as u64)
        } else {
            0
        };
        let new_partial_rem = (new_total_frames % PARITY_STRIPE_K as u64) as usize;
        let new_partial_frames: Vec<[u8; FRAME_SIZE]> = if new_partial_rem == 0 {
            Vec::new()
        } else if compacted_data.len() >= new_partial_rem {
            compacted_data[compacted_data.len() - new_partial_rem..].to_vec()
        } else {
            let need_from_base = new_partial_rem - compacted_data.len();
            let mut combined = Vec::with_capacity(new_partial_rem);
            combined.extend_from_slice(&base_partial[base_partial.len() - need_from_base..]);
            combined.extend_from_slice(&compacted_data);
            combined
        };
        let new_tail_parity = if self.config.enable_parity && new_partial_rem > 0 {
            compacted_parity.last().copied()
        } else {
            None
        };
        let new_total_records = if use_delta {
            cold_snap.total_records + expected_record_count as u64
        } else {
            expected_record_count as u64
        };
        let new_gen = if use_delta {
            cold_snap.generation
        } else {
            cold_snap.generation.wrapping_add(1)
        };
        let new_meta = ColdExtentMeta {
            generation: new_gen,
            data_frames: new_total_frames,
            parity_frames: new_parity_frames,
            cut_stamp_ns: new_cut_stamp_ns,
            total_records: new_total_records,
            tail_parity: new_tail_parity,
        };

        // Durable cold-extent commit WITHOUT touching the active hot WAL.
        if use_delta {
            self.backend.commit_cold_delta_no_truncate(
                lane_id,
                base_frames,
                &compacted_data,
                base_frames / PARITY_STRIPE_K as u64,
                &compacted_parity,
                &new_meta,
            )?;
        } else {
            self.backend.replace_cold_extent_atomic_no_truncate(
                lane_id,
                &compacted_data,
                &compacted_parity,
                &new_meta,
            )?;
        }

        // Publish updated cold metadata immediately after durable commit.
        {
            let mut io_st = self.io_states[lane_idx].lock().unwrap();
            io_st.cold = ColdExtentState {
                generation: new_gen,
                data_frames: new_total_frames,
                last_lsn,
                chain_hash: new_chain_hash,
                total_records: new_total_records,
                cut_stamp_ns: new_cut_stamp_ns,
                partial_frames: new_partial_frames,
            };
        }

        // Only after the cold commit is durable, retire the sealed segment.
        self.backend.retire_sealed_hot_segment(lane_id)?;

        Ok(self.install_compressed(lane_idx, encoder))
    }

    /// Install compressed payloads in memory in small slices, skipping any
    /// record that has been superseded, deleted, or already compressed.
    /// Do NOT touch `dur.durable_lsn`: compaction never makes new active writes durable.
    fn install_compressed(&self, lane_idx: usize, enc: ColdEncoder) -> (usize, LtHash, LtHash) {
        let mut compressed_count = 0usize;
        let mut verified: Vec<(MemoryId, usize, u32, bool)> = Vec::with_capacity(enc.planned.len());
        for slice in enc.planned.chunks(INSTALL_SLICE_SIZE) {
            let mut st = self.shards[lane_idx].write().unwrap();
            for item in slice {
                let loc = ValueLocator::new(item.memory_id.arena_id(), item.memory_id.offset());
                let superseded = st
                    .live_keys
                    .get(&item.key)
                    .is_some_and(|e| e.is_delete || e.locator != loc);
                if superseded {
                    continue;
                }
                let live_and_raw = st
                    .manifold
                    .get_at_locator(item.memory_id.arena_id(), item.memory_id.offset())
                    .is_some_and(|(sid, _, was_comp)| sid == item.memory_id && !was_comp);
                if !live_and_raw {
                    continue;
                }
                let enc_slice = &enc.enc_buf[item.enc_off..item.enc_off + item.enc_len as usize];
                if st
                    .manifold
                    .overwrite_compressed_in_place(item.memory_id, enc_slice)
                {
                    compressed_count += 1;
                    let ok = st
                        .manifold
                        .get_at_locator(item.memory_id.arena_id(), item.memory_id.offset())
                        .is_some_and(|(sid, b, comp)| {
                            sid == item.memory_id && comp && b == enc_slice
                        });
                    verified.push((item.memory_id, item.raw_off, item.raw_len, ok));
                }
            }
            drop(st);
            while self.shard_writers_waiting[lane_idx].load(Ordering::Acquire) > 0 {
                thread::yield_now();
            }
        }

        let (mut in_lt, out_lt) = Self::reduce_verified_lthash(&verified, &enc.raw_buf);
        in_lt.add_assign(&enc.failed_in_lt);
        (compressed_count, in_lt, out_lt)
    }

    /// Replays all `data_frames` frames of a lane's unsegmented cold extent into `latest`.
    fn merge_cold_extent(
        &self,
        lane_id: u16,
        data_frames: u64,
        latest: &mut HashMap<Vec<u8>, (WalRecord, bool)>,
    ) -> io::Result<()> {
        if data_frames == 0 {
            return Ok(());
        }
        let mut sink = LatestRecords {
            from_cold: true,
            latest,
            tombstones: &mut HashMap::new(),
            hot_superseded_puts: None,
            delete_mem_ids: &mut Vec::new(),
        };
        self.read_cold_extent(lane_id, data_frames, &mut sink).map(drop)
    }

    /// Hands every record of a lane's unsegmented cold extent to `sink`. Returns its frames.
    fn read_cold_extent(
        &self,
        lane_id: u16,
        data_frames: u64,
        sink: &mut impl RecordSink,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        let mut raw_frames =
            self.backend
                .read_cold_frames_batch(lane_id, 0, data_frames as usize)?;
        let mut headers: Vec<Option<crate::wal::frame::FrameHeader>> = raw_frames
            .iter()
            .map(validate_frame_header_and_body)
            .collect();
        Self::heal_stripe_frames(
            &mut raw_frames,
            &mut headers,
            self.config.enable_parity,
            |stripe, out| self.backend.read_cold_parity_frame(lane_id, stripe, out),
        )?;
        let intact = raw_frames.len() as u64 == data_frames
            && replay_cold_chain(lane_id, &raw_frames, &headers, sink).is_some();
        if !intact {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupt cold extent on lane {lane_id} during major GC"),
            ));
        }
        Ok(raw_frames)
    }

    #[cfg(test)]
    fn finalize_compacted_lane_frames(
        lane_id: u16,
        old_frame_lsn: u64,
        frames: &mut [[u8; FRAME_SIZE]],
        metas: &[CompactedFrameMeta],
    ) -> io::Result<(u64, u64, u32)> {
        Self::finalize_compacted_lane_frames_from(
            lane_id,
            old_frame_lsn,
            initial_lane_hash(lane_id),
            0,
            frames,
            metas,
        )
    }

    fn finalize_compacted_lane_frames_from(
        lane_id: u16,
        old_frame_lsn: u64,
        initial_chain: u64,
        base_frame_idx: u64,
        frames: &mut [[u8; FRAME_SIZE]],
        metas: &[CompactedFrameMeta],
    ) -> io::Result<(u64, u64, u32)> {
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
        let mut chain = initial_chain;
        let mut last_lsn = old_frame_lsn;
        let mut last_count = 0u32;
        for (idx, (frame, meta)) in frames.iter_mut().zip(metas.iter()).enumerate() {
            let lsn = last_lsn
                .checked_add(1)
                .ok_or_else(|| invalid("compacted lane LSN overflow"))?;
            let stripe_id = ((base_frame_idx + idx as u64) / PARITY_STRIPE_K as u64) as u32;
            frame[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
            frame[4..6].copy_from_slice(&lane_id.to_le_bytes());
            frame[6..8].copy_from_slice(&meta.flags.to_le_bytes());
            frame[8..16].copy_from_slice(&lsn.to_le_bytes());
            frame[16..24].copy_from_slice(&meta.max_stamp.as_u64().to_le_bytes());
            frame[24..32].copy_from_slice(&chain.to_le_bytes());
            frame[32..36].copy_from_slice(&meta.record_count.to_le_bytes());
            frame[36..40].copy_from_slice(&meta.used_bytes.to_le_bytes());
            frame[40..44].copy_from_slice(&stripe_id.to_le_bytes());
            frame[44..48].fill(0);
            let crc = compute_frame_crc(frame);
            frame[44..48].copy_from_slice(&crc.to_le_bytes());
            chain = chain_hash(chain, lane_id, lsn, crc);
            last_lsn = lsn;
            last_count = meta.record_count;
        }
        Ok((chain, last_lsn, last_count))
    }

    #[cfg(test)]
    fn encode_parity_frames(data_frames: &[[u8; FRAME_SIZE]]) -> Vec<[u8; FRAME_SIZE]> {
        Self::encode_delta_parity_frames(0, &[], data_frames)
    }

    /// Computes `GF(2^8)` parity frames for all stripes touched when appending
    /// `delta_frames` starting at `base_frame_idx`, using `partial_frames` for
    /// the `base_frame_idx % PARITY_STRIPE_K` prefix of the first touched stripe.
    fn encode_delta_parity_frames(
        base_frame_idx: u64,
        partial_frames: &[[u8; FRAME_SIZE]],
        delta_frames: &[[u8; FRAME_SIZE]],
    ) -> Vec<[u8; FRAME_SIZE]> {
        if delta_frames.is_empty() {
            return Vec::new();
        }
        let prefix_len = (base_frame_idx % PARITY_STRIPE_K as u64) as usize;
        debug_assert_eq!(partial_frames.len(), prefix_len);
        let combined_len = prefix_len + delta_frames.len();
        let num_stripes = combined_len.div_ceil(PARITY_STRIPE_K);
        let mut parity_frames = vec![[0u8; FRAME_SIZE]; num_stripes];
        let zero_frame = [0u8; FRAME_SIZE];
        let get_frame = |combined_idx: usize| -> &[u8] {
            if combined_idx < prefix_len {
                partial_frames[combined_idx].as_slice()
            } else if let Some(f) = delta_frames.get(combined_idx - prefix_len) {
                f.as_slice()
            } else {
                zero_frame.as_slice()
            }
        };
        let encode_chunk = |base_stripe: usize, out: &mut [[u8; FRAME_SIZE]]| {
            for (local_s, dst) in out.iter_mut().enumerate() {
                let start = (base_stripe + local_s) * PARITY_STRIPE_K;
                let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|local| get_frame(start + local));
                ldc_encode_parity(&refs, dst);
            }
        };
        if num_stripes >= PARALLEL_PARITY_STRIPES {
            let chunk_stripes = num_stripes.div_ceil(MAX_LANE_WORKERS);
            thread::scope(|scope| {
                for (ci, chunk) in parity_frames.chunks_mut(chunk_stripes).enumerate() {
                    let base = ci * chunk_stripes;
                    scope.spawn(move || encode_chunk(base, chunk));
                }
            });
        } else {
            encode_chunk(0, &mut parity_frames);
        }
        parity_frames
    }

    fn reduce_verified_lthash(
        verified: &[(MemoryId, usize, u32, bool)],
        raw_buf: &[u8],
    ) -> (LtHash, LtHash) {
        // The caller already runs one worker per chunk. Nested fan-out here
        // oversubscribes the foreground workers while the lane is blocked.
        let mut in_lt = LtHash::zero();
        let mut out_lt = LtHash::zero();
        for &(mem_id, raw_off, raw_len, ok) in verified {
            let raw = &raw_buf[raw_off..raw_off + raw_len as usize];
            let elem = LtHash::from_kv(&mem_id.to_le_bytes(), raw);
            in_lt.add_assign(&elem);
            if ok {
                out_lt.add_assign(&elem);
            }
        }
        (in_lt, out_lt)
    }

    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    fn build_compacted_lane_frames(
        lane_id: u16,
        old_frame_lsn: u64,
        records: &[WalRecord],
        tombstones: &[WalRecord],
        enable_parity: bool,
    ) -> (
        Vec<[u8; FRAME_SIZE]>,
        Vec<[u8; FRAME_SIZE]>,
        u64,
        Vec<[u8; FRAME_SIZE]>,
        u64,
        u64,
        u32,
    ) {
        let mut new_chain_hash = 0x517C_C1B7_2722_0A95 ^ (lane_id as u64);
        let mut new_stripe_frames: Vec<[u8; FRAME_SIZE]> = Vec::with_capacity(PARITY_STRIPE_K);
        let mut new_next_stripe_id = 0u64;
        let mut last_count = 0u32;

        let mut staging_front = LaneFront::new(lane_id);
        staging_front.next_lsn = old_frame_lsn + 1;
        for rec in records.iter().chain(tombstones.iter()) {
            Self::append_record_front(&mut staging_front, rec);
        }
        if staging_front.pending_records > 0 {
            staging_front.seal_pending();
        }

        let batches = std::mem::take(&mut staging_front.ready_batches);
        let mut compacted_data: Vec<[u8; FRAME_SIZE]> = Vec::with_capacity(batches.len());
        let mut compacted_parity: Vec<[u8; FRAME_SIZE]> = Vec::new();
        let mut last_lsn = old_frame_lsn;

        for batch in batches {
            let (frame, next_hash) = encode_frame_with_flags(
                lane_id,
                batch.flags,
                batch.lsn,
                batch.max_stamp,
                new_chain_hash,
                batch.record_count,
                (compacted_data.len() / PARITY_STRIPE_K) as u32,
                &batch.payload,
            );
            compacted_data.push(frame);
            new_chain_hash = next_hash;
            last_lsn = batch.lsn;
            last_count = batch.record_count;

            if enable_parity {
                new_stripe_frames.push(frame);
                if new_stripe_frames.len() == PARITY_STRIPE_K {
                    let mut parity = [0u8; FRAME_SIZE];
                    let refs: [&[u8]; PARITY_STRIPE_K] =
                        std::array::from_fn(|i| new_stripe_frames[i].as_slice());
                    ldc_encode_parity(&refs, &mut parity);
                    compacted_parity.push(parity);
                    new_stripe_frames.clear();
                    new_next_stripe_id += 1;
                }
            }
        }
        if enable_parity && !new_stripe_frames.is_empty() {
            let zero_frame = [0u8; FRAME_SIZE];
            let mut refs: [&[u8]; PARITY_STRIPE_K] = [&zero_frame; PARITY_STRIPE_K];
            for (i, f) in new_stripe_frames.iter().enumerate() {
                refs[i] = f.as_slice();
            }
            let mut parity = [0u8; FRAME_SIZE];
            ldc_encode_parity(&refs, &mut parity);
            compacted_parity.push(parity);
        }

        (
            compacted_data,
            compacted_parity,
            new_chain_hash,
            new_stripe_frames,
            new_next_stripe_id,
            last_lsn,
            last_count,
        )
    }

    #[cfg(test)]
    fn verify_compacted_lane_image(
        lane_id: u16,
        old_frame_lsn: u64,
        expected_record_count: usize,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        expected_chain_hash: u64,
        enable_parity: bool,
    ) -> io::Result<()> {
        Self::verify_compacted_lane_image_from(
            lane_id,
            old_frame_lsn,
            initial_lane_hash(lane_id),
            0,
            &[],
            expected_record_count,
            data_frames,
            parity_frames,
            expected_chain_hash,
            enable_parity,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_compacted_lane_image_from(
        lane_id: u16,
        old_frame_lsn: u64,
        initial_hash: u64,
        base_frame_idx: u64,
        partial_frames: &[[u8; FRAME_SIZE]],
        expected_record_count: usize,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        expected_chain_hash: u64,
        enable_parity: bool,
    ) -> io::Result<()> {
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
        let start_lsn = old_frame_lsn
            .checked_add(1)
            .ok_or_else(|| invalid("compacted lane LSN overflow"))?;
        let prefix_len = (base_frame_idx % PARITY_STRIPE_K as u64) as usize;
        if partial_frames.len() != prefix_len {
            return Err(invalid("compacted lane partial stripe prefix length mismatch"));
        }
        let first_stripe = base_frame_idx / PARITY_STRIPE_K as u64;
        let combined_len = prefix_len + data_frames.len();
        let expected_stripes = if data_frames.is_empty() {
            0
        } else {
            combined_len.div_ceil(PARITY_STRIPE_K)
        };

        if enable_parity {
            if parity_frames.len() != expected_stripes {
                return Err(invalid("compacted lane parity stripe count mismatch"));
            }
        } else if !parity_frames.is_empty() {
            return Err(invalid(
                "compacted lane produced unexpected parity frames when disabled",
            ));
        }

        let zero_frame = [0u8; FRAME_SIZE];
        let verify_chunk =
            |base_idx: usize, chunk_frames: &[[u8; FRAME_SIZE]]| -> io::Result<(u64, u64, usize, bool)> {
                let mut first_prev_hash = 0u64;
                let mut expected_hash = 0u64;
                let mut decoded_records = 0usize;
                let mut any_large = false;

                for (local_idx, frame) in chunk_frames.iter().enumerate() {
                    let idx = base_idx + local_idx;
                    let expected_lsn = start_lsn
                        .checked_add(idx as u64)
                        .ok_or_else(|| invalid("compacted lane LSN overflow"))?;
                    let expected_stripe_id =
                        ((base_frame_idx + idx as u64) / PARITY_STRIPE_K as u64) as u32;
                    let (prev_hash, flags, record_count, frame_crc) =
                        verify_frame_in_place(frame, lane_id, expected_lsn, expected_stripe_id)?;
                    if local_idx == 0 {
                        first_prev_hash = prev_hash;
                        expected_hash = prev_hash;
                    } else if prev_hash != expected_hash {
                        return Err(invalid("compacted lane frame chain hash mismatch"));
                    }
                    expected_hash = chain_hash(expected_hash, lane_id, expected_lsn, frame_crc);
                    if flags == FLAG_DATA {
                        decoded_records += record_count as usize;
                    } else {
                        any_large = true;
                    }
                }

                if enable_parity && !chunk_frames.is_empty() {
                    let start_abs_stripe = (base_frame_idx + base_idx as u64) / PARITY_STRIPE_K as u64;
                    let end_abs_stripe =
                        (base_frame_idx + (base_idx + chunk_frames.len()) as u64)
                            .div_ceil(PARITY_STRIPE_K as u64);
                    for abs_stripe in start_abs_stripe..end_abs_stripe {
                        let rel_stripe = (abs_stripe - first_stripe) as usize;
                        let combined_start = rel_stripe * PARITY_STRIPE_K;
                        let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|local| {
                            let ci = combined_start + local;
                            if ci < prefix_len {
                                partial_frames[ci].as_slice()
                            } else if let Some(f) = data_frames.get(ci - prefix_len) {
                                f.as_slice()
                            } else {
                                zero_frame.as_slice()
                            }
                        });
                        let mut actual_parity = [0u8; FRAME_SIZE];
                        ldc_encode_parity(&refs, &mut actual_parity);
                        if actual_parity != parity_frames[rel_stripe] {
                            return Err(invalid("compacted lane parity verification failed"));
                        }
                    }
                }

                Ok((first_prev_hash, expected_hash, decoded_records, any_large))
            };

        let (end_hash, mut decoded_records, any_large) = if data_frames.is_empty() {
            (initial_hash, 0usize, false)
        } else if data_frames.len() >= PARALLEL_VERIFY_FRAMES {
            // Stripe-aligned chunks so each worker verifies data frames and their parity together.
            let chunk_stripes = expected_stripes.div_ceil(MAX_LANE_WORKERS).max(1);
            let mut ranges = Vec::new();
            let mut cursor = 0usize;
            while cursor < data_frames.len() {
                let first_chunk_len = if cursor == 0 {
                    (chunk_stripes * PARITY_STRIPE_K).saturating_sub(prefix_len).max(1)
                } else {
                    chunk_stripes * PARITY_STRIPE_K
                };
                let end = (cursor + first_chunk_len).min(data_frames.len());
                ranges.push((cursor, end));
                cursor = end;
            }
            let results: Vec<io::Result<(u64, u64, usize, bool)>> = thread::scope(|scope| {
                let handles: Vec<_> = ranges
                    .iter()
                    .map(|&(start, end)| {
                        let slice = &data_frames[start..end];
                        scope.spawn(move || verify_chunk(start, slice))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut running_hash = initial_hash;
            let mut total_recs = 0usize;
            let mut seen_large = false;
            for res in results {
                let (first_prev, end_h, recs, has_large) = res?;
                if first_prev != running_hash {
                    return Err(invalid("compacted lane frame chain hash mismatch"));
                }
                running_hash = end_h;
                total_recs += recs;
                seen_large |= has_large;
            }
            (running_hash, total_recs, seen_large)
        } else {
            let (first_prev, end_h, recs, has_large) = verify_chunk(0, data_frames)?;
            if first_prev != initial_hash {
                return Err(invalid("compacted lane frame chain hash mismatch"));
            }
            (end_h, recs, has_large)
        };

        if end_hash != expected_chain_hash {
            return Err(invalid("compacted lane final chain hash mismatch"));
        }

        // Only run sequential large-record reassembly when at least one chunk frame exists.
        if any_large {
            let mut in_progress: Option<(usize, Vec<u8>)> = None;
            for frame in data_frames {
                let flags = u16::from_le_bytes([frame[6], frame[7]]);
                let record_count = u32::from_le_bytes([frame[32], frame[33], frame[34], frame[35]]);
                let used_bytes =
                    u32::from_le_bytes([frame[36], frame[37], frame[38], frame[39]]) as usize;
                let payload = &frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + used_bytes];
                if flags == FLAG_DATA {
                    if in_progress.is_some() {
                        return Err(invalid(
                            "compacted lane data frame interleaved inside large record",
                        ));
                    }
                    continue;
                }
                let is_start = flags == FLAG_LARGE_START;
                let total_len =
                    u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                let chunk_offset =
                    u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                let data = &payload[LARGE_CHUNK_HEADER_LEN..];
                if is_start {
                    if in_progress.is_some() || chunk_offset != 0 {
                        return Err(invalid("compacted lane invalid large-record start chunk"));
                    }
                    let mut buf = Vec::with_capacity(total_len);
                    buf.extend_from_slice(data);
                    if buf.len() == total_len {
                        if record_count != 1 {
                            return Err(invalid(
                                "compacted lane completed large chunk must have record_count=1",
                            ));
                        }
                        match WalRecord::decode_from(&buf) {
                            Some((_, used)) if used == buf.len() => decoded_records += 1,
                            _ => {
                                return Err(invalid("compacted lane large record failed decode"));
                            }
                        }
                    } else {
                        if record_count != 0 {
                            return Err(invalid(
                                "compacted lane partial large chunk must have record_count=0",
                            ));
                        }
                        in_progress = Some((total_len, buf));
                    }
                } else {
                    let Some((exp_total, ref mut buf)) = in_progress else {
                        return Err(invalid(
                            "compacted lane unexpected large-record continuation",
                        ));
                    };
                    if exp_total != total_len
                        || buf.len() != chunk_offset
                        || buf.len() + data.len() > exp_total
                    {
                        return Err(invalid("compacted lane large-record chunk bounds error"));
                    }
                    buf.extend_from_slice(data);
                    if buf.len() == exp_total {
                        if record_count != 1 {
                            return Err(invalid(
                                "compacted lane final large chunk must have record_count=1",
                            ));
                        }
                        let (_, completed) = in_progress.take().unwrap();
                        match WalRecord::decode_from(&completed) {
                            Some((_, used)) if used == completed.len() => decoded_records += 1,
                            _ => {
                                return Err(invalid(
                                    "compacted lane reassembled large record failed decode",
                                ));
                            }
                        }
                    } else if record_count != 0 {
                        return Err(invalid(
                            "compacted lane intermediate large chunk must have record_count=0",
                        ));
                    }
                }
            }
            if in_progress.is_some() {
                return Err(invalid("compacted lane ends with incomplete large record"));
            }
        }

        if decoded_records != expected_record_count {
            return Err(invalid("compacted lane record count mismatch"));
        }

        Ok(())
    }

    /// Rebuilds the damaged frame of every parity stripe that has exactly one.
    /// `read_parity(stripe, out)` returns whether that stripe has a parity frame.
    fn heal_stripe_frames(
        raw_frames: &mut [[u8; FRAME_SIZE]],
        headers: &mut [Option<crate::wal::frame::FrameHeader>],
        enable_parity_healing: bool,
        mut read_parity: impl FnMut(u64, &mut [u8; FRAME_SIZE]) -> io::Result<bool>,
    ) -> io::Result<Vec<usize>> {
        let mut healed_pos = Vec::new();
        if !enable_parity_healing {
            return Ok(healed_pos);
        }
        let num_stripes = raw_frames.len().div_ceil(PARITY_STRIPE_K);
        let zero_frame = [0u8; FRAME_SIZE];
        for stripe_id in 0..num_stripes {
            let start = stripe_id * PARITY_STRIPE_K;
            let end = (start + PARITY_STRIPE_K).min(raw_frames.len());
            let mut bad_count = 0usize;
            let mut bad_global = 0usize;
            for (i, hdr) in headers.iter().enumerate().take(end).skip(start) {
                if hdr.is_none() {
                    bad_count += 1;
                    bad_global = i;
                }
            }
            if bad_count != 1 {
                continue;
            }
            let bad_local = bad_global - start;
            let mut parity = [0u8; FRAME_SIZE];
            let has_par = read_parity(stripe_id as u64, &mut parity)?;
            if !has_par {
                continue;
            }
            let mut surviving: Vec<(usize, &[u8])> = Vec::with_capacity(PARITY_STRIPE_K - 1);
            for local in 0..PARITY_STRIPE_K {
                if local == bad_local {
                    continue;
                }
                let g = start + local;
                if g < raw_frames.len() {
                    surviving.push((local, raw_frames[g].as_slice()));
                } else {
                    surviving.push((local, zero_frame.as_slice()));
                }
            }
            let mut healed = [0u8; FRAME_SIZE];
            ldc_reconstruct_stripe(bad_local, &surviving, &parity, &mut healed);
            if let Some(hdr) = validate_frame_header_and_body(&healed) {
                raw_frames[bad_global] = healed;
                headers[bad_global] = Some(hdr);
                healed_pos.push(bad_global);
            }
        }
        Ok(healed_pos)
    }

    /// Rewrites the parity frame of every complete stripe in `frames` whose stored parity is
    /// missing or differs from the parity of the recovered data. Returns whether any was written.
    fn rebuild_full_stripe_parity(
        frames: &[[u8; FRAME_SIZE]],
        first_frame: u64,
        mut read_parity: impl FnMut(u64, &mut [u8; FRAME_SIZE]) -> io::Result<bool>,
        mut write_parity: impl FnMut(u64, &[u8; FRAME_SIZE]) -> io::Result<()>,
    ) -> io::Result<bool> {
        let k = PARITY_STRIPE_K as u64;
        let end = first_frame + frames.len() as u64;
        let first_stripe = first_frame.div_ceil(k);
        let end_stripe = end / k;
        let mut rebuilt = false;
        for stripe_id in first_stripe..end_stripe {
            let local = (stripe_id * k - first_frame) as usize;
            let stripe = &frames[local..local + PARITY_STRIPE_K];
            let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|i| stripe[i].as_slice());
            let mut expected = [0u8; FRAME_SIZE];
            ldc_encode_parity(&refs, &mut expected);
            let mut stored = [0u8; FRAME_SIZE];
            if read_parity(stripe_id, &mut stored)? && stored == expected {
                continue;
            }
            write_parity(stripe_id, &expected)?;
            rebuilt = true;
        }
        Ok(rebuilt)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_hot_segment(
        backend: &B,
        lane_id: u16,
        is_sealed: bool,
        enable_parity_healing: bool,
        latest: &mut HashMap<Vec<u8>, (WalRecord, bool)>,
        tombstones: &mut HashMap<Vec<u8>, WalRecord>,
        hot_superseded_puts: Option<&mut Vec<(MemoryId, Vec<u8>, bool)>>,
        delete_mem_ids: &mut Vec<(HlcStamp, MemoryId)>,
    ) -> io::Result<(HotSegmentScanOut, Vec<[u8; FRAME_SIZE]>)> {
        let mut sink =
            LatestRecords { from_cold: false, latest, tombstones, hot_superseded_puts, delete_mem_ids };
        Self::walk_hot_segment(backend, lane_id, is_sealed, enable_parity_healing, &mut sink)
    }

    /// Follows the chain of a hot segment and hands every record in it to `sink`. Also returns
    /// the frames, repaired where parity could.
    fn walk_hot_segment(
        backend: &B,
        lane_id: u16,
        is_sealed: bool,
        enable_parity_healing: bool,
        sink: &mut impl RecordSink,
    ) -> io::Result<(HotSegmentScanOut, Vec<[u8; FRAME_SIZE]>)> {
        let mut out = HotSegmentScanOut {
            durable_lsn: 0,
            chain_hash: initial_lane_hash(lane_id),
            frame_count: 0,
            missing_next: None,
            partial_stripe: Vec::new(),
            max_lsn: 0,
            frames_replayed: 0,
            records_replayed: 0,
            frames_healed: 0,
            repaired_frames: Vec::new(),
        };
        let count = if is_sealed {
            backend.sealed_frame_count(lane_id)?
        } else {
            backend.lane_frame_count(lane_id)?
        };
        if count == 0 {
            return Ok((out, Vec::new()));
        }
        let mut raw_frames = if is_sealed {
            backend.read_sealed_frames_batch(lane_id, 0, count as usize)?
        } else {
            backend.read_frames_batch(lane_id, 0, count as usize)?
        };
        let mut headers = validate_frames(&raw_frames);
        let healed_pos = Self::heal_stripe_frames(
            &mut raw_frames,
            &mut headers,
            enable_parity_healing,
            |stripe, out| {
                if is_sealed {
                    backend.read_sealed_parity_frame(lane_id, stripe, out)
                } else {
                    backend.read_parity_frame(lane_id, stripe, out)
                }
            },
        )?;
        out.frames_healed = healed_pos.len();

        let mut expected_hash = initial_lane_hash(lane_id);
        let mut expected_lsn: Option<u64> = None;
        let mut pos = 0usize;
        let mut next_pos = 0usize;
        let mut in_progress: Option<(usize, Vec<u8>)> = None;
        let mut committed_hash = expected_hash;
        let mut committed_next_pos = 0usize;
        let mut committed_durable_lsn = 0u64;
        let mut committed_max_lsn = 0u64;
        let mut committed_frames_replayed = 0usize;
        let mut committed_repaired_len = 0usize;
        let mut aborted_large = false;

        let matches = |d: &Option<crate::wal::frame::FrameHeader>, lsn: Option<u64>, prev: u64| {
            d.is_some_and(|h| {
                h.lane_id == lane_id
                    && h.prev_chain_hash == prev
                    && match lsn {
                        Some(exp) => h.lsn == exp,
                        None => h.lsn >= 1,
                    }
            })
        };
        while pos < headers.len() {
            if let Some(exp) = expected_lsn
                && exp > 1
                && headers[pos].is_some_and(|h| h.lane_id == lane_id && h.lsn == exp - 1)
            {
                pos += 1;
                continue;
            }
            let fits = |at: usize| {
                let fits = matches(&headers[at], expected_lsn, expected_hash);
                headers[at].filter(|_| fits).map(|h| h.record_count)
            };
            let Some(sel) = next_frame(pos, headers.len(), fits) else { break };
            if healed_pos.contains(&sel) {
                out.repaired_frames
                    .push((lane_id, sel as u64, raw_frames[sel]));
            }
            let hdr = headers[sel].take().expect("matched frame");
            expected_hash = chain_hash(expected_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
            expected_lsn = Some(hdr.lsn + 1);
            out.max_lsn = out.max_lsn.max(hdr.lsn);
            out.frames_replayed += 1;
            next_pos = sel + 1;
            pos = sel + 1;

            let payload =
                &raw_frames[sel][FRAME_HEADER_LEN..FRAME_HEADER_LEN + hdr.used_bytes as usize];
            match hdr.flags {
                FLAG_DATA => {
                    if in_progress.is_some() {
                        aborted_large = true;
                        break;
                    }
                    out.records_replayed += sink.data_frame(sel, payload, hdr.record_count);
                    out.durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                    committed_hash = expected_hash;
                    committed_next_pos = next_pos;
                    committed_durable_lsn = out.durable_lsn;
                    committed_max_lsn = out.max_lsn;
                    committed_frames_replayed = out.frames_replayed;
                    committed_repaired_len = out.repaired_frames.len();
                }
                FLAG_LARGE_START | FLAG_LARGE_CONT => {
                    let total_len =
                        u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                    let chunk_offset =
                        u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
                    let data = &payload[LARGE_CHUNK_HEADER_LEN..];
                    let is_start = hdr.flags == FLAG_LARGE_START;
                    if is_start {
                        if in_progress.is_some() || chunk_offset != 0 {
                            aborted_large = true;
                            break;
                        }
                        let mut buf = Vec::with_capacity(total_len);
                        buf.extend_from_slice(data);
                        if buf.len() == total_len {
                            if sink.large_record(buf) {
                                out.records_replayed += 1;
                                out.durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                committed_hash = expected_hash;
                                committed_next_pos = next_pos;
                                committed_durable_lsn = out.durable_lsn;
                                committed_max_lsn = out.max_lsn;
                                committed_frames_replayed = out.frames_replayed;
                                committed_repaired_len = out.repaired_frames.len();
                            } else {
                                aborted_large = true;
                                break;
                            }
                        } else {
                            in_progress = Some((total_len, buf));
                        }
                    } else {
                        let Some((exp_total, ref mut buf)) = in_progress else {
                            aborted_large = true;
                            break;
                        };
                        if exp_total != total_len
                            || buf.len() != chunk_offset
                            || buf.len() + data.len() > exp_total
                        {
                            aborted_large = true;
                            break;
                        }
                        buf.extend_from_slice(data);
                        if buf.len() == exp_total {
                            let (_, completed) = in_progress.take().unwrap();
                            if sink.large_record(completed) {
                                out.records_replayed += 1;
                                out.durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                committed_hash = expected_hash;
                                committed_next_pos = next_pos;
                                committed_durable_lsn = out.durable_lsn;
                                committed_max_lsn = out.max_lsn;
                                committed_frames_replayed = out.frames_replayed;
                                committed_repaired_len = out.repaired_frames.len();
                            } else {
                                aborted_large = true;
                                break;
                            }
                        }
                    }
                }
                _ => break,
            }
        }
        if aborted_large || in_progress.is_some() {
            expected_hash = committed_hash;
            next_pos = committed_next_pos;
            out.durable_lsn = committed_durable_lsn;
            out.max_lsn = committed_max_lsn;
            out.frames_replayed = committed_frames_replayed;
            out.repaired_frames.truncate(committed_repaired_len);
        }
        check_not_damaged(lane_id, is_sealed, next_pos as u64, out.durable_lsn, headers.iter().flatten())?;
        out.chain_hash = expected_hash;
        out.frame_count = next_pos as u64;
        out.missing_next = missing_next(&raw_frames[..next_pos]);
        let partial_rem = next_pos % PARITY_STRIPE_K;
        if partial_rem > 0 {
            out.partial_stripe = raw_frames[next_pos - partial_rem..next_pos].to_vec();
        }
        Ok((out, raw_frames))
    }

    pub fn recover(
        backend: &B,
        num_lanes: usize,
        arena_capacity: usize,
        enable_parity_healing: bool,
    ) -> io::Result<RecoveredState> {
        let manifold = ValueManifold::with_arena_capacity(arena_capacity);
        Self::recover_into(manifold, backend, num_lanes, enable_parity_healing)
    }

    /// Like [`Self::recover`], into an empty manifold. That of the engine will be like it.
    pub(crate) fn recover_into(
        mut manifold: ValueManifold,
        backend: &B,
        num_lanes: usize,
        enable_parity_healing: bool,
    ) -> io::Result<RecoveredState> {
        struct LaneRecoveryOut {
            lane_id: usize,
            durable_lsn: u64,
            chain_hash: u64,
            frame_count: u64,
            partial_stripe: Vec<[u8; FRAME_SIZE]>,
            cold_extent: RecoveredColdExtent,
            frames_replayed: usize,
            records_replayed: usize,
            frames_healed: usize,
            repaired_hot: Vec<(u16, u64, [u8; FRAME_SIZE])>,
            repaired_cold: Vec<(u16, u64, [u8; FRAME_SIZE])>,
            repaired_segments:
                Vec<(u16, crate::wal::cold_segments::ColdSegment, u64, [u8; FRAME_SIZE])>,
            repaired_sealed: Vec<(u16, u64, [u8; FRAME_SIZE])>,
            latest: HashMap<Vec<u8>, (WalRecord, bool)>,
            tombstones: HashMap<Vec<u8>, WalRecord>,
            hot_superseded_puts: Vec<(MemoryId, Vec<u8>, bool)>,
            delete_mem_ids: Vec<(HlcStamp, MemoryId)>,
            half_saved: Option<Vec<u8>>,
        }

        let recover_lane = |lane_id: usize| -> io::Result<LaneRecoveryOut> {
            let mut frames_replayed = 0usize;
            let mut records_replayed = 0usize;
            let mut frames_healed = 0usize;
            let mut repaired_cold: Vec<(u16, u64, [u8; FRAME_SIZE])> = Vec::new();
            let mut latest: HashMap<Vec<u8>, (WalRecord, bool)> = HashMap::new();
            let mut tombstones: HashMap<Vec<u8>, WalRecord> = HashMap::new();
            let mut hot_superseded_puts: Vec<(MemoryId, Vec<u8>, bool)> = Vec::new();
            let mut delete_mem_ids: Vec<(HlcStamp, MemoryId)> = Vec::new();

            // 0. Recover any immutable sealed hot segment left by an interrupted compaction.
            let (sealed_out, sealed_frames) = Self::scan_hot_segment(
                backend,
                lane_id as u16,
                true,
                enable_parity_healing,
                &mut latest,
                &mut tombstones,
                Some(&mut hot_superseded_puts),
                &mut delete_mem_ids,
            )?;
            frames_replayed += sealed_out.frames_replayed;
            records_replayed += sealed_out.records_replayed;
            frames_healed += sealed_out.frames_healed;
            if enable_parity_healing {
                let recovered = &sealed_frames[..sealed_out.frame_count as usize];
                let rebuilt = Self::rebuild_full_stripe_parity(
                    recovered,
                    0,
                    |stripe, out| backend.read_sealed_parity_frame(lane_id as u16, stripe, out),
                    |stripe, frame| backend.write_sealed_parity_frame(lane_id as u16, stripe, frame),
                )?;
                if rebuilt {
                    backend.fdatasync_sealed_parity(lane_id as u16)?;
                }
            }
            let sealed_durable_lsn = sealed_out.durable_lsn;
            // The log goes on in the active segment, if that has anything.
            let mut half_saved = sealed_out.missing_next;
            let repaired_sealed = sealed_out.repaired_frames;

            // 1. Recover active hot WAL (`is_cold = false`) so cold records
            //    win equal-stamp ties while strictly newer hot writes always win.
            let (hot_out, hot_frames) = Self::scan_hot_segment(
                backend,
                lane_id as u16,
                false,
                enable_parity_healing,
                &mut latest,
                &mut tombstones,
                Some(&mut hot_superseded_puts),
                &mut delete_mem_ids,
            )?;
            frames_replayed += hot_out.frames_replayed;
            records_replayed += hot_out.records_replayed;
            frames_healed += hot_out.frames_healed;
            if enable_parity_healing {
                let recovered = &hot_frames[..hot_out.frame_count as usize];
                let rebuilt = Self::rebuild_full_stripe_parity(
                    recovered,
                    0,
                    |stripe, out| backend.read_parity_frame(lane_id as u16, stripe, out),
                    |stripe, frame| backend.write_parity_frame(lane_id as u16, stripe, frame),
                )?;
                if rebuilt {
                    backend.fdatasync_parity(lane_id as u16)?;
                }
            }
            let hot_durable_lsn = hot_out.durable_lsn;
            if hot_out.frame_count > 0 {
                half_saved = hot_out.missing_next;
            }
            let hot_chain_hash = hot_out.chain_hash;
            let hot_frame_count = hot_out.frame_count;
            let hot_partial_stripe = hot_out.partial_stripe;
            let repaired_hot = hot_out.repaired_frames;

            // 2. Recover committed immutable cold extent (`is_cold = true`), skipping
            //    heap allocations for any record already superseded by a newer timestamp.
            let mut cold_durable_lsn = 0u64;
            let mut cold_extent = RecoveredColdExtent {
                chain_hash: initial_lane_hash(lane_id as u16),
                ..Default::default()
            };
            if let Some(meta) = backend.read_cold_extent_meta(lane_id as u16)?
                && meta.data_frames > 0
            {
                let mut raw_frames =
                    backend.read_cold_frames_batch(lane_id as u16, 0, meta.data_frames as usize)?;
                let mut headers: Vec<Option<crate::wal::frame::FrameHeader>> = raw_frames
                    .iter()
                    .map(validate_frame_header_and_body)
                    .collect();
                let healed_pos = Self::heal_stripe_frames(
                    &mut raw_frames,
                    &mut headers,
                    enable_parity_healing,
                    |stripe, out| backend.read_cold_parity_frame(lane_id as u16, stripe, out),
                )?;
                frames_healed += healed_pos.len();

                let mut expected_hash = initial_lane_hash(lane_id as u16);
                let mut prev_lsn = 0u64;
                let mut next_pos = 0usize;
                let mut in_progress: Option<(usize, Vec<u8>)> = None;
                let mut committed_hash = expected_hash;
                let mut committed_next_pos = 0usize;
                let mut committed_last_lsn = 0u64;
                let mut committed_durable_lsn = 0u64;
                let mut committed_frames_replayed = frames_replayed;
                let mut committed_repaired_len = repaired_cold.len();
                let mut aborted_large = false;

                for (pos, slot) in headers.into_iter().enumerate() {
                    let Some(hdr) = slot else {
                        break;
                    };
                    if hdr.lane_id != lane_id as u16
                        || hdr.prev_chain_hash != expected_hash
                        || hdr.lsn <= prev_lsn
                    {
                        break;
                    }
                    if healed_pos.contains(&pos) {
                        repaired_cold.push((lane_id as u16, pos as u64, raw_frames[pos]));
                    }
                    expected_hash = chain_hash(expected_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
                    prev_lsn = hdr.lsn;
                    frames_replayed += 1;
                    next_pos = pos + 1;

                    let payload = &raw_frames[pos]
                        [FRAME_HEADER_LEN..FRAME_HEADER_LEN + hdr.used_bytes as usize];
                    match hdr.flags {
                        FLAG_DATA => {
                            if in_progress.is_some() {
                                aborted_large = true;
                                break;
                            }
                            records_replayed += apply_data_frame_dedup(
                                payload,
                                hdr.record_count,
                                true,
                                &mut latest,
                                &mut tombstones,
                                None,
                                &mut delete_mem_ids,
                            );
                            cold_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                            committed_hash = expected_hash;
                            committed_next_pos = next_pos;
                            committed_last_lsn = prev_lsn;
                            committed_durable_lsn = cold_durable_lsn;
                            committed_frames_replayed = frames_replayed;
                            committed_repaired_len = repaired_cold.len();
                        }
                        FLAG_LARGE_START | FLAG_LARGE_CONT => {
                            let total_len =
                                u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                            let chunk_offset =
                                u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
                            let data = &payload[LARGE_CHUNK_HEADER_LEN..];
                            let is_start = hdr.flags == FLAG_LARGE_START;
                            if is_start {
                                if in_progress.is_some() || chunk_offset != 0 {
                                    aborted_large = true;
                                    break;
                                }
                                let mut buf = Vec::with_capacity(total_len);
                                buf.extend_from_slice(data);
                                if buf.len() == total_len {
                                    if apply_single_record_dedup(
                                        &buf,
                                        true,
                                        &mut latest,
                                        &mut tombstones,
                                        None,
                                        &mut delete_mem_ids,
                                    ) {
                                        records_replayed += 1;
                                        cold_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_last_lsn = prev_lsn;
                                        committed_durable_lsn = cold_durable_lsn;
                                        committed_frames_replayed = frames_replayed;
                                        committed_repaired_len = repaired_cold.len();
                                    } else {
                                        aborted_large = true;
                                        break;
                                    }
                                } else {
                                    in_progress = Some((total_len, buf));
                                }
                            } else {
                                let Some((exp_total, ref mut buf)) = in_progress else {
                                    aborted_large = true;
                                    break;
                                };
                                if exp_total != total_len
                                    || buf.len() != chunk_offset
                                    || buf.len() + data.len() > exp_total
                                {
                                    aborted_large = true;
                                    break;
                                }
                                buf.extend_from_slice(data);
                                if buf.len() == exp_total {
                                    let (_, completed) = in_progress.take().unwrap();
                                    if apply_single_record_dedup(
                                        &completed,
                                        true,
                                        &mut latest,
                                        &mut tombstones,
                                        None,
                                        &mut delete_mem_ids,
                                    ) {
                                        records_replayed += 1;
                                        cold_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_last_lsn = prev_lsn;
                                        committed_durable_lsn = cold_durable_lsn;
                                        committed_frames_replayed = frames_replayed;
                                        committed_repaired_len = repaired_cold.len();
                                    } else {
                                        aborted_large = true;
                                        break;
                                    }
                                }
                            }
                        }
                        _ => break,
                    }
                }
                if aborted_large || in_progress.is_some() {
                    expected_hash = committed_hash;
                    next_pos = committed_next_pos;
                    prev_lsn = committed_last_lsn;
                    cold_durable_lsn = committed_durable_lsn;
                    frames_replayed = committed_frames_replayed;
                    repaired_cold.truncate(committed_repaired_len);
                }
                let partial_rem = next_pos % PARITY_STRIPE_K;
                let partial_frames = if partial_rem > 0 {
                    raw_frames[next_pos - partial_rem..next_pos].to_vec()
                } else {
                    Vec::new()
                };
                let intact = next_pos as u64 == meta.data_frames;
                cold_extent = RecoveredColdExtent {
                    generation: meta.generation,
                    data_frames: next_pos as u64,
                    parity_frames: meta.parity_frames,
                    last_lsn: prev_lsn,
                    chain_hash: expected_hash,
                    total_records: meta.total_records,
                    cut_stamp_ns: if intact { meta.cut_stamp_ns } else { 0 },
                    partial_frames,
                    segmented: false,
                };
            }
            let mut repaired_segments = Vec::new();
            if let Some(manifest) = backend.read_cold_manifest(lane_id as u16)? {
                // Newest first, so that superseded records are skipped without copying them.
                for seg in manifest.segments.iter().rev() {
                    let healed = replay_segment(
                        backend,
                        lane_id as u16,
                        seg,
                        enable_parity_healing,
                        &mut latest,
                        &mut tombstones,
                        &mut delete_mem_ids,
                    )?;
                    frames_healed += healed.len();
                    repaired_segments
                        .extend(healed.into_iter().map(|(p, f)| (lane_id as u16, *seg, p, f)));
                    frames_replayed += seg.data_frames as usize;
                    records_replayed += seg.records as usize;
                }
                cold_durable_lsn = token_pos(manifest.last_lsn, 0);
                let state = ColdExtentState::from_manifest(lane_id as u16, &manifest);
                cold_extent = RecoveredColdExtent {
                    generation: state.generation,
                    data_frames: state.data_frames,
                    parity_frames: manifest.segments.iter().map(|s| s.parity_frames).sum(),
                    last_lsn: state.last_lsn,
                    chain_hash: state.chain_hash,
                    total_records: state.total_records,
                    cut_stamp_ns: state.cut_stamp_ns,
                    partial_frames: Vec::new(),
                    segmented: true,
                };
            }

            Ok(LaneRecoveryOut {
                lane_id,
                // New frames continue the active segment's chain, which requires consecutive
                // LSNs. Cold frames are numbered separately and can run ahead of it, so they
                // (and the sealed segment) only decide the position when it is empty.
                durable_lsn: if hot_durable_lsn > 0 {
                    hot_durable_lsn
                } else {
                    sealed_durable_lsn.max(cold_durable_lsn)
                },
                chain_hash: hot_chain_hash,
                frame_count: hot_frame_count,
                partial_stripe: hot_partial_stripe,
                cold_extent,
                frames_replayed,
                records_replayed,
                frames_healed,
                repaired_hot,
                repaired_cold,
                repaired_segments,
                repaired_sealed,
                latest,
                tombstones,
                hot_superseded_puts,
                delete_mem_ids,
                half_saved,
            })
        };

        // Recover all lanes in parallel (each lane owns independent files and maps).
        let lane_outs: Vec<io::Result<LaneRecoveryOut>> = if num_lanes > 1 {
            thread::scope(|scope| {
                let handles: Vec<_> = (0..num_lanes)
                    .map(|l| scope.spawn(move || recover_lane(l)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        } else {
            (0..num_lanes).map(recover_lane).collect()
        };

        let mut durable_lsns = vec![0u64; num_lanes];
        let mut lane_chain_hashes = vec![0u64; num_lanes];
        let mut lane_frame_counts = vec![0u64; num_lanes];
        let mut lane_partial_stripes = vec![Vec::new(); num_lanes];
        let mut lane_cold_extents: Vec<RecoveredColdExtent> = (0..num_lanes)
            .map(|i| RecoveredColdExtent {
                chain_hash: initial_lane_hash(i as u16),
                ..Default::default()
            })
            .collect();
        let mut frames_replayed = 0usize;
        let mut records_replayed = 0usize;
        let mut frames_healed_by_parity = 0usize;
        let mut repaired_frames = Vec::new();
        let mut repaired_cold_frames = Vec::new();
        let mut repaired_segment_frames = Vec::new();
        let mut repaired_sealed_frames = Vec::new();
        let mut global_latest: HashMap<Vec<u8>, (WalRecord, bool)> = HashMap::new();
        let mut tombstones = BTreeMap::new();
        let mut shadowed_erases = Vec::new();
        let mut half_saved = Vec::new();
        let mut all_hot_superseded_puts: Vec<(MemoryId, Vec<u8>, bool)> = Vec::new();
        let mut all_delete_mem_ids: Vec<(HlcStamp, MemoryId)> = Vec::new();

        for res in lane_outs {
            let out = res?;
            let l = out.lane_id;
            durable_lsns[l] = out.durable_lsn;
            lane_chain_hashes[l] = out.chain_hash;
            lane_frame_counts[l] = out.frame_count;
            lane_partial_stripes[l] = out.partial_stripe;
            lane_cold_extents[l] = out.cold_extent;
            frames_replayed += out.frames_replayed;
            records_replayed += out.records_replayed;
            frames_healed_by_parity += out.frames_healed;
            repaired_frames.extend(out.repaired_hot);
            repaired_cold_frames.extend(out.repaired_cold);
            repaired_segment_frames.extend(out.repaired_segments);
            repaired_sealed_frames.extend(out.repaired_sealed);
            all_hot_superseded_puts.extend(out.hot_superseded_puts);
            all_delete_mem_ids.extend(out.delete_mem_ids);
            half_saved.extend(out.half_saved);

            global_latest.reserve(out.latest.len());
            for (k, (rec, from_cold)) in out.latest {
                match global_latest.get_mut(&k) {
                    None => {
                        global_latest.insert(k, (rec, from_cold));
                    }
                    Some((prev, prev_cold)) => {
                        let replace = rec.stamp > prev.stamp
                            || (rec.stamp == prev.stamp && (from_cold || !*prev_cold));
                        if replace {
                            let old = std::mem::replace(prev, rec);
                            let was_cold = std::mem::replace(prev_cold, from_cold);
                            if !was_cold && old.op == WalOp::Put {
                                all_hot_superseded_puts.push((
                                    old.memory_id,
                                    old.value,
                                    old.compressed,
                                ));
                            }
                        } else if !from_cold && rec.op == WalOp::Put {
                            all_hot_superseded_puts.push((
                                rec.memory_id,
                                rec.value,
                                rec.compressed,
                            ));
                        }
                    }
                }
            }
            for (k, rec) in out.tombstones {
                let replace = tombstones
                    .get(&k)
                    .is_none_or(|prev: &WalRecord| rec.stamp >= prev.stamp);
                let shadowed = if replace { tombstones.insert(k, rec) } else { Some(rec) };
                shadowed_erases.extend(shadowed.filter(|t| t.erases().is_some()));
            }
        }

        // Insert only the winning record per key into manifold, live_keys, and crystals
        // (eliminating arena churn & allocations for superseded historical versions).
        let mut live_keys: LiveKeyMap = LiveKeyMap::with_capacity(global_latest.len());
        let mut final_entries: Vec<(Vec<u8>, BaseEntry)> = Vec::with_capacity(global_latest.len());

        // Insert superseded hot-WAL Puts so direct `RecoveredState.state.manifold.get(old_mid)`
        // callers (e.g. crash-sim checks for earlier synced MemoryIds) stay intact, while
        // superseded cold-extent records are still skipped completely.
        for (mid, val, comp) in all_hot_superseded_puts {
            manifold.replay_put_with_id_flagged(mid, &val, comp);
        }
        // One after the other in the arenas.
        let mut in_place: Vec<_> = global_latest.into_iter().map(|(key, (rec, _))| (key, rec)).collect();
        in_place.sort_unstable_by_key(|(_, rec)| (rec.memory_id.arena_id(), rec.memory_id.offset()));
        for (key, rec) in in_place {
            let prefix = rec.prefix;
            let entry = match rec.op {
                WalOp::Put => {
                    manifold.replay_put_with_id_flagged(rec.memory_id, &rec.value, rec.compressed);
                    let loc = ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset());
                    BaseEntry {
                        key: key.clone(),
                        stamp: rec.stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: rec.rank_metric,
                        field: rec.field,
                        decay_meta: rec.decay_meta,
                    }
                }
                WalOp::Delete => BaseEntry {
                    key: key.clone(),
                    stamp: rec.stamp,
                    locator: ValueLocator::NONE,
                    is_delete: true,
                    rank_metric: None,
                    field: rec.field,
                    decay_meta: None,
                },
            };
            final_entries.push((prefix, entry.clone()));
            live_keys.insert(key, entry);
        }
        // Apply `manifold.delete(mid)` for every recovered Delete record so orphan
        // sidecar checks see deleted MemoryIds even when deleted under a different key.
        for (_, mid) in all_delete_mem_ids {
            let _ = manifold.delete(mid);
        }
        final_entries.sort_by_key(|(_, e)| e.stamp);

        let mut crystals = CrystalRegistry::new();
        for (prefix, entry) in &final_entries {
            let cw = CrystalWrite {
                key: &entry.key,
                prefix,
                value: &[],
                stamp: entry.stamp,
                locator: entry.locator,
                is_delete: entry.is_delete,
                rank_metric: entry.rank_metric,
                field: entry.field.as_deref(),
            };
            // Every key comes once, so nothing is taken out and no list can run short.
            crystals.replay_write(&cw, false);
        }

        let recovered_live_count = live_keys.values().filter(|e| !e.is_delete).count();
        Ok(RecoveredState {
            state: WiredState {
                manifold,
                crystals,
                live_keys,
                minted_log: Vec::new(),
                live_count: recovered_live_count,
                superseded: SupersededLog::default(),
            },
            durable_lsns,
            lane_chain_hashes,
            lane_frame_counts,
            lane_partial_stripes,
            lane_cold_extents,
            frames_replayed,
            records_replayed,
            tombstones,
            shadowed_erases,
            half_saved,
            frames_healed_by_parity,
            repaired_frames,
            repaired_cold_frames,
            repaired_segment_frames,
            repaired_sealed_frames,
        })
    }

    /// Acquires write barriers on all lanes in ascending order for a linearizable checkpoint cut.
    pub(crate) fn lock_all_compaction_write(&self) -> Vec<std::sync::RwLockWriteGuard<'_, ()>> {
        self.lane_compaction_locks
            .iter()
            .map(|l| l.write().unwrap())
            .collect()
    }

    /// Current monotonic WAL timestamp floor (`last_tick`).
    #[inline]
    pub(crate) fn last_tick_ns(&self) -> u64 {
        self.last_tick.load(Ordering::Acquire)
    }

    /// Seals any open frame on `lane_id`, flushes data+parity durably, and encodes its
    /// [`crate::wal::checkpoint::LaneCheckpointMeta`] section payload.
    pub(crate) fn encode_lane_meta_and_seal(&self, lane_id: usize) -> io::Result<Vec<u8>> {
        {
            let mut front = self.fronts[lane_id].lock().unwrap();
            if front.pending_records > 0 {
                front.seal_pending();
            }
        }
        let _ = self.flush_and_sync_lane(lane_id as u16)?;
        let _syncs = self.syncs[lane_id].lock().unwrap();
        let mut io_st = self.io_states[lane_id].lock().unwrap();
        self.sync_written(lane_id as u16, &mut io_st)?;
        if let Some(o) = io_st.open.take() {
            io_st.chain_hash = o.hash_after;
            io_st.anchor_pos = o.latest;
            io_st.anchor_lsn = o.lsn;
            io_st.anchor_crc = o.crc;
            io_st.next_frame_idx = o.latest + 1;
        }
        let durable_lsn = self.durability[lane_id].durable_lsn.load(Ordering::Acquire);
        let tombstones: Vec<(Vec<u8>, WalRecord)> = {
            let front = self.fronts[lane_id].lock().unwrap();
            front
                .tombstones
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        // From memory rather than the backend, whose lock is held while a compaction syncs.
        let cold_meta = (io_st.cold.generation, io_st.cold.data_frames);
        let meta = crate::wal::checkpoint::LaneCheckpointMeta {
            lane_id: lane_id as u16,
            durable_lsn,
            chain_hash: io_st.chain_hash,
            frame_count: io_st.next_frame_idx,
            anchor_pos: io_st.anchor_pos,
            anchor_lsn: io_st.anchor_lsn,
            anchor_crc: io_st.anchor_crc,
            partial_stripe: io_st.stripes.partial_frames(io_st.next_frame_idx),
            tombstones,
            cold_meta: Some(cold_meta),
        };
        let mut out = Vec::with_capacity(128 + meta.partial_stripe.len() * FRAME_SIZE);
        meta.encode_into(&mut out);
        Ok(out)
    }

    /// Serializes a single WAL shard's `ValueManifold`, `live_keys`, `minted_log`, and
    /// `CrystalRegistry` into a contiguous buffer under a shared read lock.
    ///
    /// Uses compact live-record encoding (`mode = 0`) when no GC remaps are present so
    /// checkpoint size stays `O(live_data)` even after millions of overwrites, falling
    /// back to full arena snapshot (`mode = 1`) when `GranuleRankRemap` entries exist.
    pub(crate) fn encode_shard_snapshot(&self, shard_id: usize) -> Vec<u8> {
        let st = self.shards[shard_id].read().unwrap();
        let use_full_arena = st.manifold.has_remaps();
        // Sort explicitly so checkpoint bytes stay deterministic and identical to the BTreeMap format.
        let mut sorted_entries: Vec<&BaseEntry> = st.live_keys.values().collect();
        sorted_entries.sort_unstable_by(|a, b| a.key.as_slice().cmp(b.key.as_slice()));
        let mut out = Vec::with_capacity(64 + st.live_keys.len() * 96 + st.minted_log.len() * 96);
        if use_full_arena {
            out.push(1u8);
            st.manifold.encode_snapshot_into(&mut out);
        } else {
            out.push(0u8);
            let (s_id, num_shards, arena_cap) = st.manifold.shard_params();
            out.extend_from_slice(&st.manifold.epoch().to_le_bytes());
            out.extend_from_slice(&s_id.to_le_bytes());
            out.extend_from_slice(&num_shards.to_le_bytes());
            out.extend_from_slice(&(arena_cap as u64).to_le_bytes());
            // Count + emit only live manifold payloads (zero dead overwritten bytes!).
            let count_pos = out.len();
            out.extend_from_slice(&0u64.to_le_bytes());
            let mut rec_count = 0u64;
            for &entry in &sorted_entries {
                if entry.is_delete {
                    continue;
                }
                if let Some((mem_id, bytes, is_comp)) = st
                    .manifold
                    .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                {
                    out.extend_from_slice(&mem_id.to_le_bytes());
                    out.push(u8::from(is_comp));
                    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(bytes);
                    rec_count += 1;
                }
            }
            for meta in &st.minted_log {
                if let Some((mem_id, bytes, is_comp)) = st
                    .manifold
                    .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                {
                    out.extend_from_slice(&mem_id.to_le_bytes());
                    out.push(u8::from(is_comp));
                    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(bytes);
                    rec_count += 1;
                }
            }
            out[count_pos..count_pos + 8].copy_from_slice(&rec_count.to_le_bytes());
        }
        out.extend_from_slice(&(st.live_count as u64).to_le_bytes());

        // BaseEntry list (explicitly sorted by key for stable checkpoint format).
        out.extend_from_slice(&(sorted_entries.len() as u64).to_le_bytes());
        for &entry in &sorted_entries {
            let mut flags = 0u8;
            if entry.is_delete {
                flags |= 1 << 0;
            }
            if entry.rank_metric.is_some() {
                flags |= 1 << 1;
            }
            if entry.field.is_some() {
                flags |= 1 << 2;
            }
            if entry.decay_meta.is_some() {
                flags |= 1 << 3;
            }
            out.push(flags);
            out.extend_from_slice(&entry.stamp.as_u64().to_le_bytes());
            out.extend_from_slice(&entry.locator.0.to_le_bytes());
            if let Some(rm) = entry.rank_metric {
                out.extend_from_slice(&rm.to_le_bytes());
            }
            if let Some((s0, t0)) = entry.decay_meta {
                out.extend_from_slice(&s0.to_le_bytes());
                out.extend_from_slice(&t0.to_le_bytes());
            }
            if let Some(ref f) = entry.field {
                out.extend_from_slice(&(f.len() as u16).to_le_bytes());
                out.extend_from_slice(f);
            }
            out.extend_from_slice(&(entry.key.len() as u16).to_le_bytes());
            out.extend_from_slice(&entry.key);
        }

        // Compact MintedMeta log (60 bytes per entry).
        out.extend_from_slice(&(st.minted_log.len() as u64).to_le_bytes());
        for m in &st.minted_log {
            out.extend_from_slice(&m.memory_id.to_le_bytes());
            out.extend_from_slice(&m.stamp.as_u64().to_le_bytes());
            out.extend_from_slice(&m.agent_id.to_le_bytes());
            out.extend_from_slice(&m.global_seq.to_le_bytes());
            out.extend_from_slice(&m.rank_metric.to_le_bytes());
            out.extend_from_slice(&m.s0_bits.to_le_bytes());
            out.extend_from_slice(&m.t0_bits.to_le_bytes());
        }

        st.crystals.encode_snapshot_into(&mut out);
        out
    }

    /// Deserializes a single WAL shard snapshot previously written by [`Self::encode_shard_snapshot`].
    pub(crate) fn decode_shard_snapshot(buf: &[u8]) -> Option<WiredState> {
        let mode = *buf.first()?;
        let (manifold, mut c) = match mode {
            1 => {
                let (m, used) = ValueManifold::decode_snapshot(&buf[1..])?;
                (m, 1 + used)
            }
            0 => {
                let mut c = 1usize;
                let read_u8 = |c: &mut usize| -> Option<u8> {
                    let v = *buf.get(*c)?;
                    *c += 1;
                    Some(v)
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
                let epoch = read_u32(&mut c)?;
                let s_id = read_u32(&mut c)?;
                let num_shards = read_u32(&mut c)?;
                let arena_cap = read_u64(&mut c)? as usize;
                if arena_cap < 256 || num_shards == 0 || s_id >= num_shards {
                    return None;
                }
                let mut m = ValueManifold::with_shard(s_id, num_shards, arena_cap);
                let rec_count = read_u64(&mut c)?;
                for _ in 0..rec_count {
                    let id_bytes: [u8; 16] = buf.get(c..c.checked_add(16)?)?.try_into().ok()?;
                    c += 16;
                    let is_comp = match read_u8(&mut c)? {
                        0 => false,
                        1 => true,
                        _ => return None,
                    };
                    let vlen = read_u32(&mut c)? as usize;
                    let val = buf.get(c..c.checked_add(vlen)?)?;
                    c += vlen;
                    m.replay_put_with_id_flagged(MemoryId::from_le_bytes(id_bytes), val, is_comp);
                }
                m.set_min_epoch(epoch);
                (m, c)
            }
            _ => return None,
        };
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

        let live_count = read_u64(&mut c)? as usize;
        let num_entries = read_u64(&mut c)? as usize;
        // Never size an allocation from a stored count alone: every entry takes at least one
        // byte, so the buffer length bounds how many can really follow.
        let mut live_keys = LiveKeyMap::with_capacity(num_entries.min(buf.len()));
        for _ in 0..num_entries {
            let flags = read_u8(&mut c)?;
            let is_delete = (flags & (1 << 0)) != 0;
            let stamp = HlcStamp::from_u64(read_u64(&mut c)?);
            let locator = ValueLocator(read_u64(&mut c)?);
            let rank_metric = if (flags & (1 << 1)) != 0 {
                Some(read_u64(&mut c)?)
            } else {
                None
            };
            let decay_meta = if (flags & (1 << 3)) != 0 {
                let s0 = read_u64(&mut c)?;
                let t0 = read_u64(&mut c)?;
                Some((s0, t0))
            } else {
                None
            };
            let field = if (flags & (1 << 2)) != 0 {
                let flen = read_u16(&mut c)? as usize;
                let f = buf.get(c..c.checked_add(flen)?)?.to_vec();
                c += flen;
                Some(f)
            } else {
                None
            };
            let klen = read_u16(&mut c)? as usize;
            let key = buf.get(c..c.checked_add(klen)?)?.to_vec();
            c += klen;
            live_keys.insert_entry(BaseEntry {
                key,
                stamp,
                locator,
                is_delete,
                rank_metric,
                field,
                decay_meta,
            });
        }

        let num_minted = read_u64(&mut c)? as usize;
        let mut minted_log = Vec::with_capacity(num_minted);
        for _ in 0..num_minted {
            let id_bytes: [u8; 16] = buf.get(c..c.checked_add(16)?)?.try_into().ok()?;
            c += 16;
            let stamp = HlcStamp::from_u64(read_u64(&mut c)?);
            let agent_id = read_u32(&mut c)?;
            let global_seq = read_u64(&mut c)?;
            let rank_metric = read_u64(&mut c)?;
            let s0_bits = read_u64(&mut c)?;
            let t0_bits = read_u64(&mut c)?;
            minted_log.push(MintedMeta {
                memory_id: MemoryId::from_le_bytes(id_bytes),
                stamp,
                agent_id,
                global_seq,
                rank_metric,
                s0_bits,
                t0_bits,
            });
        }

        let (crystals, used) = CrystalRegistry::decode_snapshot(&buf[c..])?;
        c += used;
        if c != buf.len() {
            return None;
        }
        Some(WiredState {
            manifold,
            crystals,
            live_keys,
            minted_log,
            live_count,
            superseded: SupersededLog::default(),
        })
    }

    /// Replays only WAL frames strictly newer than the checkpoint's per-lane cursors.
    ///
    /// Assumes every lane's anchor frame has already been verified via
    /// [`crate::wal::checkpoint::verify_lane_anchor`]. Preserves exact hash-chain
    /// validation, multi-frame large record atomicity, and `GF(2^8)` parity healing
    /// (including across a partial stripe straddling the checkpoint boundary).
    pub(crate) fn recover_tail_from_checkpoint(
        backend: &B,
        num_lanes: usize,
        enable_parity_healing: bool,
        lanes: &[crate::wal::checkpoint::LaneCheckpointMeta],
    ) -> io::Result<TailRecovery> {
        let mut durable_lsns: Vec<u64> = lanes.iter().map(|m| m.durable_lsn).collect();
        let mut lane_chain_hashes: Vec<u64> = lanes.iter().map(|m| m.chain_hash).collect();
        let mut lane_frame_counts: Vec<u64> = lanes.iter().map(|m| m.frame_count).collect();
        let mut lane_anchors: Vec<(u64, u64, u32)> = lanes
            .iter()
            .map(|m| (m.anchor_pos, m.anchor_lsn, m.anchor_crc))
            .collect();
        let mut lane_partial_stripes: Vec<Vec<[u8; FRAME_SIZE]>> =
            lanes.iter().map(|m| m.partial_stripe.clone()).collect();

        // Parallel per-lane tail scan when multiple lanes have frames past the checkpoint.
        let scan_lane = |lane_id: usize,
                         meta: &crate::wal::checkpoint::LaneCheckpointMeta|
         -> io::Result<LaneTailResult> {
            let count = backend.lane_frame_count(lane_id as u16)?;
            if count <= meta.frame_count {
                return Ok(LaneTailResult {
                    half_saved: None, // A checkpoint has both records or none.
                    records: Vec::new(),
                    durable_lsn: meta.durable_lsn,
                    chain_hash: meta.chain_hash,
                    frame_count: meta.frame_count,
                    anchor: (meta.anchor_pos, meta.anchor_lsn, meta.anchor_crc),
                    partial_stripe: meta.partial_stripe.clone(),
                    frames_replayed: 0,
                    frames_healed: 0,
                    repaired_frames: Vec::new(),
                });
            }

            let base_pos = meta.frame_count - meta.partial_stripe.len() as u64;
            let partial_len = meta.partial_stripe.len();
            let tail_count = (count - meta.frame_count) as usize;
            let total_win = partial_len + tail_count;
            let mut raw_frames: Vec<[u8; FRAME_SIZE]> = Vec::with_capacity(total_win);
            let mut decoded: Vec<
                Option<(crate::wal::frame::FrameHeader, DecodedFramePayload)>,
            > = Vec::with_capacity(total_win);
            let mut healed_pos: Vec<usize> = Vec::new();

            // Seed prefix with the checkpoint's verified partial stripe frames so parity
            // healing can reconstruct a torn frame immediately following the checkpoint.
            for f in &meta.partial_stripe {
                raw_frames.push(*f);
                decoded.push(decode_frame(f));
            }
            for idx in meta.frame_count..count {
                let mut buf = [0u8; FRAME_SIZE];
                if !backend.read_frame(lane_id as u16, idx, &mut buf)? {
                    break;
                }
                let dec = decode_frame(&buf);
                raw_frames.push(buf);
                decoded.push(dec);
            }

            let mut frames_healed = 0usize;
            if enable_parity_healing && raw_frames.len() > partial_len {
                let first_stripe = (base_pos / PARITY_STRIPE_K as u64) as usize;
                let end_pos = base_pos + raw_frames.len() as u64;
                let num_stripes = end_pos.div_ceil(PARITY_STRIPE_K as u64) as usize;
                let zero_frame = [0u8; FRAME_SIZE];
                for stripe_id in first_stripe..num_stripes {
                    let stripe_global_start = stripe_id * PARITY_STRIPE_K;
                    let win_start = stripe_global_start.saturating_sub(base_pos as usize);
                    let win_end = (stripe_global_start + PARITY_STRIPE_K)
                        .saturating_sub(base_pos as usize)
                        .min(raw_frames.len());
                    if win_end <= partial_len || win_start >= win_end {
                        continue;
                    }
                    let bad_indices: Vec<usize> = (win_start..win_end)
                        .filter(|&i| decoded[i].is_none())
                        .collect();
                    if bad_indices.len() == 1 {
                        let bad_win = bad_indices[0];
                        if bad_win < partial_len {
                            continue;
                        }
                        let bad_global = base_pos as usize + bad_win;
                        let bad_local = bad_global - stripe_global_start;
                        let mut parity = [0u8; FRAME_SIZE];
                        if backend.read_parity_frame(
                            lane_id as u16,
                            stripe_id as u64,
                            &mut parity,
                        )? {
                            let mut surviving: Vec<(usize, &[u8])> =
                                Vec::with_capacity(PARITY_STRIPE_K - 1);
                            for local in 0..PARITY_STRIPE_K {
                                if local == bad_local {
                                    continue;
                                }
                                let g = stripe_global_start + local;
                                if g >= base_pos as usize && (g - base_pos as usize) < raw_frames.len()
                                {
                                    surviving.push((local, raw_frames[g - base_pos as usize].as_slice()));
                                } else {
                                    surviving.push((local, zero_frame.as_slice()));
                                }
                            }
                            let mut healed = [0u8; FRAME_SIZE];
                            ldc_reconstruct_stripe(bad_local, &surviving, &parity, &mut healed);
                            if let Some(dec) = decode_frame(&healed) {
                                raw_frames[bad_win] = healed;
                                decoded[bad_win] = Some(dec);
                                frames_healed += 1;
                                healed_pos.push(bad_win);
                            }
                        }
                    }
                }
            }

            let mut expected_hash = meta.chain_hash;
            let mut expected_lsn: Option<u64> = if meta.frame_count == 0 {
                None
            } else {
                Some((meta.durable_lsn >> REC_SHIFT) + 1)
            };
            let mut pos = partial_len;
            let mut next_pos = partial_len;
            let mut lane_durable = meta.durable_lsn;
            let mut lane_anchor = (meta.anchor_pos, meta.anchor_lsn, meta.anchor_crc);
            let mut records = Vec::new();
            let mut repaired_frames = Vec::new();
            let mut frames_replayed = 0usize;

            struct LargeReassembly {
                total_len: usize,
                buf: Vec<u8>,
            }
            let mut in_progress: Option<LargeReassembly> = None;
            let mut committed_hash = expected_hash;
            let mut committed_next_pos = next_pos;
            let mut committed_durable_lsn = lane_durable;
            let mut committed_anchor = lane_anchor;
            let mut committed_frames_replayed = frames_replayed;
            let mut committed_repaired_len = repaired_frames.len();
            let mut aborted_large = false;

            let matches = |d: &Option<(crate::wal::frame::FrameHeader, DecodedFramePayload)>,
                           lsn: Option<u64>,
                           prev: u64| {
                d.as_ref().is_some_and(|(h, _)| {
                    h.lane_id == lane_id as u16
                        && h.prev_chain_hash == prev
                        && match lsn {
                            Some(exp) => h.lsn == exp,
                            None => h.lsn >= 1,
                        }
                })
            };
            while pos < decoded.len() {
                if let Some(exp) = expected_lsn
                    && exp > 1
                    && decoded[pos]
                        .as_ref()
                        .is_some_and(|(h, _)| h.lane_id == lane_id as u16 && h.lsn == exp - 1)
                {
                    pos += 1;
                    continue;
                }
                let fits = |at: usize| {
                    let fits = matches(&decoded[at], expected_lsn, expected_hash);
                    decoded[at].as_ref().filter(|_| fits).map(|(h, _)| h.record_count)
                };
                let Some(sel) = next_frame(pos, decoded.len(), fits) else { break };
                if healed_pos.contains(&sel) {
                    repaired_frames.push((lane_id as u16, base_pos + sel as u64, raw_frames[sel]));
                }
                let (hdr, payload) = decoded[sel].take().expect("matched frame");
                expected_hash = chain_hash(expected_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
                expected_lsn = Some(hdr.lsn + 1);
                lane_anchor = (base_pos + sel as u64, hdr.lsn, hdr.frame_crc);
                frames_replayed += 1;
                next_pos = sel + 1;
                pos = sel + 1;

                match payload {
                    DecodedFramePayload::Records(recs) => {
                        if in_progress.is_some() {
                            aborted_large = true;
                            break;
                        }
                        lane_durable = token_pos(hdr.lsn, hdr.record_count);
                        records.extend(recs);
                        committed_hash = expected_hash;
                        committed_next_pos = next_pos;
                        committed_durable_lsn = lane_durable;
                        committed_anchor = lane_anchor;
                        committed_frames_replayed = frames_replayed;
                        committed_repaired_len = repaired_frames.len();
                    }
                    DecodedFramePayload::LargeChunk {
                        is_start,
                        total_len,
                        chunk_offset,
                        data,
                    } => {
                        if is_start {
                            if in_progress.is_some() || chunk_offset != 0 {
                                aborted_large = true;
                                break;
                            }
                            let mut buf = Vec::with_capacity(total_len as usize);
                            buf.extend_from_slice(&data);
                            if buf.len() == total_len as usize {
                                match WalRecord::decode_from(&buf) {
                                    Some((rec, used)) if used == buf.len() => {
                                        lane_durable = token_pos(hdr.lsn, hdr.record_count);
                                        records.push(rec);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_durable_lsn = lane_durable;
                                        committed_anchor = lane_anchor;
                                        committed_frames_replayed = frames_replayed;
                                        committed_repaired_len = repaired_frames.len();
                                    }
                                    _ => {
                                        aborted_large = true;
                                        break;
                                    }
                                }
                            } else {
                                in_progress = Some(LargeReassembly {
                                    total_len: total_len as usize,
                                    buf,
                                });
                            }
                        } else {
                            let Some(ref mut reasm) = in_progress else {
                                aborted_large = true;
                                break;
                            };
                            if reasm.total_len != total_len as usize
                                || reasm.buf.len() != chunk_offset as usize
                                || reasm.buf.len() + data.len() > reasm.total_len
                            {
                                aborted_large = true;
                                break;
                            }
                            reasm.buf.extend_from_slice(&data);
                            if reasm.buf.len() == reasm.total_len {
                                let completed = in_progress.take().unwrap();
                                match WalRecord::decode_from(&completed.buf) {
                                    Some((rec, used)) if used == completed.buf.len() => {
                                        lane_durable = token_pos(hdr.lsn, hdr.record_count);
                                        records.push(rec);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_durable_lsn = lane_durable;
                                        committed_anchor = lane_anchor;
                                        committed_frames_replayed = frames_replayed;
                                        committed_repaired_len = repaired_frames.len();
                                    }
                                    _ => {
                                        aborted_large = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if aborted_large || in_progress.is_some() {
                expected_hash = committed_hash;
                next_pos = committed_next_pos;
                lane_durable = committed_durable_lsn;
                lane_anchor = committed_anchor;
                frames_replayed = committed_frames_replayed;
                repaired_frames.truncate(committed_repaired_len);
            }
            let global_frame_count = base_pos + next_pos as u64;
            let left = decoded.iter().flatten().map(|(h, _)| h);
            check_not_damaged(lane_id as u16, false, global_frame_count, lane_durable, left)?;
            if enable_parity_healing {
                let rebuilt = Self::rebuild_full_stripe_parity(
                    &raw_frames[..next_pos],
                    base_pos,
                    |stripe, out| backend.read_parity_frame(lane_id as u16, stripe, out),
                    |stripe, frame| backend.write_parity_frame(lane_id as u16, stripe, frame),
                )?;
                if rebuilt {
                    backend.fdatasync_parity(lane_id as u16)?;
                }
            }
            let partial_rem = (global_frame_count % PARITY_STRIPE_K as u64) as usize;
            // Without parity a checkpoint has no frames of the stripe it ends in, and none are needed.
            let partial_stripe = if partial_rem > 0 && partial_rem <= next_pos {
                raw_frames[next_pos - partial_rem..next_pos].to_vec()
            } else {
                Vec::new()
            };
            Ok(LaneTailResult {
                half_saved: missing_next(&raw_frames[partial_len..next_pos.max(partial_len)]),
                records,
                durable_lsn: lane_durable,
                chain_hash: expected_hash,
                frame_count: global_frame_count,
                anchor: lane_anchor,
                partial_stripe,
                frames_replayed,
                frames_healed,
                repaired_frames,
            })
        };

        let lane_results: Vec<io::Result<LaneTailResult>> = if num_lanes > 1 {
            thread::scope(|scope| {
                let handles: Vec<_> = (0..num_lanes)
                    .map(|lane_id| scope.spawn(move || scan_lane(lane_id, &lanes[lane_id])))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        } else {
            (0..num_lanes).map(|i| scan_lane(i, &lanes[i])).collect()
        };

        let mut records = Vec::new();
        let mut half_saved = Vec::new();
        let mut frames_healed_by_parity = 0usize;
        let mut repaired_frames = Vec::new();
        for (i, res) in lane_results.into_iter().enumerate() {
            let r = res?;
            durable_lsns[i] = r.durable_lsn;
            lane_chain_hashes[i] = r.chain_hash;
            lane_frame_counts[i] = r.frame_count;
            lane_anchors[i] = r.anchor;
            lane_partial_stripes[i] = r.partial_stripe;
            let _ = r.frames_replayed;
            frames_healed_by_parity += r.frames_healed;
            repaired_frames.extend(r.repaired_frames);
            records.extend(r.records);
            half_saved.extend(r.half_saved);
        }
        records.sort_by_key(|r| r.stamp);
        Ok(TailRecovery {
            half_saved,
            records,
            durable_lsns,
            lane_chain_hashes,
            lane_frame_counts,
            lane_anchors,
            lane_partial_stripes,
            frames_healed_by_parity,
            repaired_frames,
        })
    }

    /// Builds a live `WalEngine` directly from verified checkpoint shards plus any
    /// post-checkpoint tail records, returning the engine and the list of tail records
    /// that won LWW so `KibanOmega` can apply them to `ordered` and `hot_shards`.
    /// Cold-extent state from metadata and the trailing partial stripe (at most
    /// `PARITY_STRIPE_K` frames), without replaying the extent. Returns `InvalidData` when the
    /// tail frames do not form a valid hash-chained suffix ending at the committed frame count.
    fn cold_state_from_tail(backend: &B, lane_id: u16) -> io::Result<ColdExtentState> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "cold extent tail mismatch");
        if let Some(manifest) = backend.read_cold_manifest(lane_id)? {
            return Ok(ColdExtentState::from_manifest(lane_id, &manifest));
        }
        let Some(meta) = backend.read_cold_extent_meta(lane_id)? else {
            return Ok(ColdExtentState::new(lane_id));
        };
        if meta.data_frames == 0 {
            return Ok(ColdExtentState { generation: meta.generation, ..ColdExtentState::new(lane_id) });
        }
        let k = PARITY_STRIPE_K as u64;
        let rem = meta.data_frames % k;
        let start = meta.data_frames - if rem == 0 { 1 } else { rem };
        let frames = backend.read_cold_frames_batch(lane_id, start, (meta.data_frames - start) as usize)?;
        if frames.len() as u64 != meta.data_frames - start {
            return Err(invalid());
        }
        let mut last: Option<crate::wal::frame::FrameHeader> = None;
        for f in &frames {
            let h = validate_frame_header_and_body(f).ok_or_else(invalid)?;
            if h.lane_id != lane_id {
                return Err(invalid());
            }
            if let Some(p) = last
                && h.prev_chain_hash != chain_hash(p.prev_chain_hash, p.lane_id, p.lsn, p.frame_crc)
            {
                return Err(invalid());
            }
            last = Some(h);
        }
        let h = last.ok_or_else(invalid)?;
        Ok(ColdExtentState {
            generation: meta.generation,
            data_frames: meta.data_frames,
            last_lsn: h.lsn,
            chain_hash: chain_hash(h.prev_chain_hash, h.lane_id, h.lsn, h.frame_crc),
            total_records: meta.total_records,
            cut_stamp_ns: meta.cut_stamp_ns,
            partial_frames: if rem == 0 { Vec::new() } else { frames },
        })
    }

    pub(crate) fn try_from_checkpoint(
        backend: Arc<B>,
        config: WalConfig,
        last_tick_ns: u64,
        lanes: &[crate::wal::checkpoint::LaneCheckpointMeta],
        mut shard_states: Vec<WiredState>,
        tail: TailRecovery,
    ) -> io::Result<(Self, Vec<WalRecord>)> {
        assert!(config.num_lanes > 0 && config.num_lanes <= MAX_CAUSAL_LANES);
        let mut repaired_lanes: Vec<u16> = Vec::new();
        for (lane, pos, frame) in &tail.repaired_frames {
            backend.write_frame(*lane, *pos, frame)?;
            if !repaired_lanes.contains(lane) {
                repaired_lanes.push(*lane);
            }
        }
        for lane in repaired_lanes {
            backend.fdatasync_lane(lane)?;
        }

        for st in &mut shard_states {
            st.superseded = SupersededLog::enabled(backend.supports_cold_segments());
        }

        let mut fronts: Vec<Mutex<LaneFront>> = (0..config.num_lanes)
            .map(|i| {
                let mut f = LaneFront::new(i as u16);
                let d_lsn = tail.durable_lsns.get(i).copied().unwrap_or(0);
                f.next_lsn = (d_lsn >> REC_SHIFT) + 1;
                f.buffered_lsn = d_lsn;
                for (k, rec) in &lanes[i].tombstones {
                    f.tombstones.insert(k.clone(), rec.clone());
                }
                Mutex::new(f)
            })
            .collect();

        // The checkpoint snapshots logical state, not the cold-extent bookkeeping the next
        // compaction appends to. Rebuild that from the persisted metadata plus the last few cold
        // frames; anything inconsistent rejects the checkpoint so the caller falls back to replay.
        let mut cold_states = Vec::with_capacity(config.num_lanes);
        for i in 0..config.num_lanes {
            cold_states.push(Self::cold_state_from_tail(backend.as_ref(), i as u16)?);
        }

        let mut io_states = Vec::with_capacity(config.num_lanes);
        for (i, cold) in cold_states.into_iter().enumerate() {
            let mut io_st = LaneIoState::new(i as u16);
            io_st.cold = cold;
            let fc = tail.lane_frame_counts[i];
            io_st.next_frame_idx = fc;
            io_st.chain_hash = tail.lane_chain_hashes[i];
            let (ap, al, ac) = tail.lane_anchors[i];
            io_st.anchor_pos = ap;
            io_st.anchor_lsn = al;
            io_st.anchor_crc = ac;
            let partial = &tail.lane_partial_stripes[i];
            if !partial.is_empty() {
                io_st.stripes.seed(fc - partial.len() as u64, partial);
            }
            let parity_frames = if config.enable_parity {
                fc.div_ceil(PARITY_STRIPE_K as u64)
            } else {
                0
            };
            backend.truncate_lane(i as u16, fc, parity_frames)?;
            // That has synced what was recovered.
            io_st.synced = (fc > 0).then_some(tail.durable_lsns[i]);
            io_states.push(Mutex::new(io_st));
        }

        let durability = Arc::new(
            (0..config.num_lanes)
                .map(|i| {
                    let d = LaneDurability::new();
                    d.durable_lsn.store(tail.durable_lsns[i], Ordering::Release);
                    d
                })
                .collect(),
        );

        let num_lanes = config.num_lanes;
        // Restore explicit tombstone headers for any pre-checkpoint deletes so `get_id`
        // returns `Ok(None)` even under compact live-record checkpoint encoding (`mode = 0`).
        for lane_meta in lanes {
            for (_, tomb_rec) in &lane_meta.tombstones {
                let shard = (tomb_rec.memory_id.arena_id() as usize) % num_lanes;
                shard_states[shard]
                    .manifold
                    .replay_tombstone_with_id(tomb_rec.memory_id);
            }
        }
        let mut floor = last_tick_ns;
        let mut applied = Vec::with_capacity(tail.records.len());
        // Per shard: memories from `minted_log` deleted in the tail, and the lengths of the
        // prefixes written to. Used once after the loop, not per record.
        let mut deleted_minted: Vec<HashSet<MemoryId>> = vec![HashSet::new(); num_lanes];
        let mut prefix_lens: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_lanes];
        for rec in tail.records {
            floor = floor.max(rec.stamp.hlc_ns());
            let shard = (rec.memory_id.arena_id() as usize) % num_lanes;
            let st = &mut shard_states[shard];
            // Enforce strict LWW stamp precedence against the checkpointed entry on this shard.
            let stale = st
                .live_keys
                .get(&rec.key)
                .is_some_and(|cur| cur.stamp > rec.stamp);
            if stale {
                continue;
            }
            prefix_lens[shard].insert(rec.prefix.len());
            match rec.op {
                WalOp::Put => {
                    st.manifold
                        .replay_put_with_id_flagged(rec.memory_id, &rec.value, rec.compressed);
                    let loc = ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset());
                    let existed = if let Some(slot) = st.live_keys.get_mut(&rec.key) {
                        let was_live = !slot.is_delete;
                        slot.stamp = rec.stamp;
                        slot.locator = loc;
                        slot.is_delete = false;
                        slot.rank_metric = rec.rank_metric;
                        slot.field = rec.field.clone();
                        slot.decay_meta = rec.decay_meta;
                        was_live
                    } else {
                        st.live_keys.insert(
                            rec.key.clone(),
                            BaseEntry {
                                key: rec.key.clone(),
                                stamp: rec.stamp,
                                locator: loc,
                                is_delete: false,
                                rank_metric: rec.rank_metric,
                                field: rec.field.clone(),
                                decay_meta: rec.decay_meta,
                            },
                        );
                        false
                    };
                    if !existed {
                        st.live_count += 1;
                    }
                    let cw = CrystalWrite {
                        key: &rec.key,
                        prefix: &rec.prefix,
                        value: &[],
                        stamp: rec.stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: rec.rank_metric,
                        field: rec.field.as_deref(),
                    };
                    st.crystals.replay_write(&cw, existed);
                }
                WalOp::Delete => {
                    let lane = rec.stamp.core_id() as usize;
                    if let Some(front) = fronts.get_mut(lane) {
                        front.get_mut().unwrap().tombstones.insert(rec.key.clone(), rec.clone());
                    }
                    let _ = if rec.erases().is_some() {
                        st.manifold.erase(rec.memory_id)
                    } else {
                        st.manifold.delete(rec.memory_id)
                    };
                    st.manifold.replay_tombstone_with_id(rec.memory_id);
                    // The log is in id order.
                    let removed_minted = st
                        .minted_log
                        .binary_search_by_key(&rec.memory_id, |m| m.memory_id)
                        .is_ok()
                        && deleted_minted[shard].insert(rec.memory_id);
                    let existed = if let Some(slot) = st.live_keys.get_mut(&rec.key) {
                        let was_live = !slot.is_delete;
                        slot.stamp = rec.stamp;
                        slot.locator = ValueLocator::NONE;
                        slot.is_delete = true;
                        slot.rank_metric = None;
                        slot.field = rec.field.clone();
                        slot.decay_meta = None;
                        was_live
                    } else {
                        st.live_keys.insert(
                            rec.key.clone(),
                            BaseEntry {
                                key: rec.key.clone(),
                                stamp: rec.stamp,
                                locator: ValueLocator::NONE,
                                is_delete: true,
                                rank_metric: None,
                                field: rec.field.clone(),
                                decay_meta: None,
                            },
                        );
                        removed_minted
                    };
                    if existed {
                        st.live_count = st.live_count.saturating_sub(1);
                    }
                    let cw = CrystalWrite {
                        key: &rec.key,
                        prefix: &rec.prefix,
                        value: &[],
                        stamp: rec.stamp,
                        locator: ValueLocator::NONE,
                        is_delete: true,
                        rank_metric: None,
                        field: rec.field.as_deref(),
                    };
                    st.crystals.replay_write(&cw, existed);
                }
            }
            applied.push(rec);
        }

        for ((st, deleted), lens) in shard_states.iter_mut().zip(deleted_minted).zip(prefix_lens) {
            if !deleted.is_empty() {
                st.minted_log.retain(|m| !deleted.contains(&m.memory_id));
            }
            let WiredState { crystals, live_keys, minted_log, .. } = st;
            crystals.finish_replay(lens, || {
                let indexed = live_keys.values().map(Cow::Borrowed);
                Box::new(indexed.chain(minted_log.iter().map(|m| Cow::Owned(m.to_entry()))))
            });
        }

        // Advance manifold epochs strictly past any checkpointed or replayed arenas.
        for st in &mut shard_states {
            st.manifold.seal_after_recovery();
        }

        let shards = shard_states.into_iter().map(RwLock::new).collect();
        Ok((
            Self {
                backend,
                config,
                epoch_start: Instant::now(),
                last_tick: AtomicU64::new(floor),
                erase_pending: Self::erases_in(&fronts),
                fronts,
                io_states,
                syncs: (0..config.num_lanes).map(|_| Mutex::new(())).collect(),
                durability,
                shards,
                compaction_mu: Mutex::new(None),
                lane_compaction_locks: (0..config.num_lanes).map(|_| RwLock::new(())).collect(),
            shard_writers_waiting: (0..config.num_lanes).map(|_| AtomicUsize::new(0)).collect(),
            segment_accounting: Self::new_segment_accounting(config.num_lanes),
                stop_flag: Arc::new(AtomicBool::new(false)),
                bg_thread: Mutex::new(None),
            },
            applied,
        ))
    }
}

struct LaneTailResult {
    half_saved: Option<Vec<u8>>,
    records: Vec<WalRecord>,
    durable_lsn: u64,
    chain_hash: u64,
    frame_count: u64,
    anchor: (u64, u64, u32),
    partial_stripe: Vec<[u8; FRAME_SIZE]>,
    frames_replayed: usize,
    frames_healed: usize,
    repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
}

/// A compressed payload waiting to replace its uncompressed version in memory.
struct PlannedInstall {
    memory_id: MemoryId,
    key: Vec<u8>,
    raw_off: usize,
    raw_len: u32,
    enc_off: usize,
    enc_len: u32,
}

/// Compresses records on their way to cold storage and remembers what to install in memory.
#[derive(Default)]
struct ColdEncoder {
    planned: Vec<PlannedInstall>,
    raw_buf: Vec<u8>,
    enc_buf: Vec<u8>,
    /// Records whose encoding did not round-trip; surfaces as a proof mismatch.
    failed_in_lt: LtHash,
}

impl ColdEncoder {
    /// Returns the compressed value, or `None` if the record should be stored as it is.
    fn encode(&mut self, codec: Option<&LangCodec>, rec: &WalRecord) -> Option<Vec<u8>> {
        let codec = codec?;
        if rec.op != WalOp::Put || rec.compressed {
            return None;
        }
        let enc = codec.encode(&rec.value);
        if enc.len() >= rec.value.len() {
            return None;
        }
        if codec.decode(&enc).is_none_or(|dec| dec != rec.value) {
            self.failed_in_lt
                .insert_kv(&rec.memory_id.to_le_bytes(), &rec.value);
            return None;
        }
        if !fits_in_place_slack(rec.value.len(), enc.len()) {
            return None;
        }
        self.planned.push(PlannedInstall {
            memory_id: rec.memory_id,
            key: rec.key.clone(),
            raw_off: self.raw_buf.len(),
            raw_len: rec.value.len() as u32,
            enc_off: self.enc_buf.len(),
            enc_len: enc.len() as u32,
        });
        self.raw_buf.extend_from_slice(&rec.value);
        self.enc_buf.extend_from_slice(&enc);
        Some(enc)
    }
}

/// End of a fully replayed cold frame chain.
struct ColdChainEnd {
    chain_hash: u64,
    records: usize,
}

/// Replays a complete chain of cold frames into `latest`. Returns `None` if any frame is
/// missing, damaged or out of order; `latest` may then hold part of the records.
fn replay_cold_chain(
    lane_id: u16,
    raw_frames: &[[u8; FRAME_SIZE]],
    headers: &[Option<crate::wal::frame::FrameHeader>],
    sink: &mut impl RecordSink,
) -> Option<ColdChainEnd> {
    let mut end = ColdChainEnd {
        chain_hash: initial_lane_hash(lane_id),
        records: 0,
    };
    let mut prev_lsn = 0u64;
    let mut in_progress: Option<(usize, Vec<u8>)> = None;
    for (at, (frame, hdr)) in raw_frames.iter().zip(headers).enumerate() {
        let hdr = (*hdr)?;
        if hdr.lane_id != lane_id || hdr.prev_chain_hash != end.chain_hash || hdr.lsn <= prev_lsn {
            return None;
        }
        end.chain_hash = chain_hash(end.chain_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
        prev_lsn = hdr.lsn;
        let payload = &frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + hdr.used_bytes as usize];
        match hdr.flags {
            FLAG_DATA if in_progress.is_none() => {
                end.records += sink.data_frame(at, payload, hdr.record_count);
            }
            FLAG_LARGE_START | FLAG_LARGE_CONT => {
                let total = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                let offset = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
                let data = &payload[LARGE_CHUNK_HEADER_LEN..];
                let mut buf = match (hdr.flags, in_progress.take()) {
                    (FLAG_LARGE_START, None) => Vec::with_capacity(total),
                    (FLAG_LARGE_CONT, Some((t, buf))) if t == total => buf,
                    _ => return None,
                };
                if buf.len() != offset || buf.len() + data.len() > total {
                    return None;
                }
                buf.extend_from_slice(data);
                if buf.len() < total {
                    in_progress = Some((total, buf));
                } else if sink.large_record(buf) {
                    end.records += 1;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    in_progress.is_none().then_some(end)
}

/// Takes the records of a frame chain, in order.
trait RecordSink {
    /// The records of the frame at position `at`. Returns how many there are.
    fn data_frame(&mut self, at: usize, payload: &[u8], records: u32) -> usize;
    /// One that was spread over several frames. Returns `false` if it makes no sense.
    fn large_record(&mut self, record: Vec<u8>) -> bool;
}

/// Keeps the newest version of every key.
struct LatestRecords<'a> {
    from_cold: bool,
    latest: &'a mut HashMap<Vec<u8>, (WalRecord, bool)>,
    tombstones: &'a mut HashMap<Vec<u8>, WalRecord>,
    hot_superseded_puts: Option<&'a mut Vec<(MemoryId, Vec<u8>, bool)>>,
    delete_mem_ids: &'a mut Vec<(HlcStamp, MemoryId)>,
}

impl RecordSink for LatestRecords<'_> {
    fn data_frame(&mut self, _at: usize, payload: &[u8], records: u32) -> usize {
        apply_data_frame_dedup(
            payload,
            records,
            self.from_cold,
            self.latest,
            self.tombstones,
            self.hot_superseded_puts.as_deref_mut(),
            self.delete_mem_ids,
        )
    }

    fn large_record(&mut self, record: Vec<u8>) -> bool {
        apply_single_record_dedup(
            &record,
            self.from_cold,
            self.latest,
            self.tombstones,
            self.hot_superseded_puts.as_deref_mut(),
            self.delete_mem_ids,
        )
    }
}

struct HotSegmentScanOut {
    durable_lsn: u64,
    chain_hash: u64,
    frame_count: u64,
    /// The key of the last record, if the one that belongs after it is not there.
    missing_next: Option<Vec<u8>>,
    partial_stripe: Vec<[u8; FRAME_SIZE]>,
    max_lsn: u64,
    frames_replayed: usize,
    records_replayed: usize,
    frames_healed: usize,
    repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
}

/// Result of replaying only WAL frames newer than a verified checkpoint.
pub(crate) struct TailRecovery {
    /// See [`RecoveredState::half_saved`].
    pub half_saved: Vec<Vec<u8>>,
    pub records: Vec<WalRecord>,
    pub durable_lsns: Vec<u64>,
    pub lane_chain_hashes: Vec<u64>,
    pub lane_frame_counts: Vec<u64>,
    pub lane_anchors: Vec<(u64, u64, u32)>,
    pub lane_partial_stripes: Vec<Vec<[u8; FRAME_SIZE]>>,
    pub frames_healed_by_parity: usize,
    pub repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
}

impl<B: StorageBackend> Drop for WalEngine<B> {
    fn drop(&mut self) {
        self.stop_background_flusher();
    }
}

/// Contiguous buffer for Phase 1 cold-compressed payloads, avoiding one heap
/// allocation per compressed record.
struct PackedEnc {
    data: Vec<u8>,
    index: HashMap<MemoryId, (usize, u32)>,
    locators: HashSet<(u32, u64)>,
}

impl PackedEnc {
    fn with_capacity(entries: usize, data_bytes: usize) -> Self {
        Self {
            data: Vec::with_capacity(data_bytes),
            index: HashMap::with_capacity(entries),
            locators: HashSet::with_capacity(entries),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn insert_with_locator(&mut self, id: MemoryId, arena_id: u32, offset: u64, bytes: &[u8]) {
        let off = self.data.len();
        self.data.extend_from_slice(bytes);
        self.index.insert(id, (off, bytes.len() as u32));
        self.locators.insert((arena_id, offset));
    }

    #[inline]
    fn contains_locator(&self, arena_id: u32, offset: u64) -> bool {
        self.locators.contains(&(arena_id, offset))
    }

    #[inline]
    fn get(&self, id: &MemoryId) -> Option<(usize, u32)> {
        self.index.get(id).copied()
    }

    #[inline]
    fn slice(&self, off: usize, len: u32) -> &[u8] {
        &self.data[off..off + len as usize]
    }
}

/// Deferred frame header fields populated after `old_frame_lsn` is read from `LaneFront`.
struct CompactedFrameMeta {
    flags: u16,
    record_count: u32,
    used_bytes: u32,
    max_stamp: HlcStamp,
}

/// Zero-record-allocation streaming builder for compacted WAL frames.
struct CompactedFrameBuilder {
    frames: Vec<[u8; FRAME_SIZE]>,
    metas: Vec<CompactedFrameMeta>,
    open_payload: Vec<u8>,
    open_records: u32,
    open_max_stamp: HlcStamp,
    large_scratch: Vec<u8>,
    total_records: usize,
}

impl CompactedFrameBuilder {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            metas: Vec::new(),
            open_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            open_records: 0,
            open_max_stamp: HlcStamp::ZERO,
            large_scratch: Vec::new(),
            total_records: 0,
        }
    }

    fn seal_open(&mut self) {
        if self.open_records == 0 {
            return;
        }
        let used = self.open_payload.len();
        let mut frame = [0u8; FRAME_SIZE];
        frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + used].copy_from_slice(&self.open_payload);
        self.frames.push(frame);
        self.metas.push(CompactedFrameMeta {
            flags: FLAG_DATA,
            record_count: self.open_records,
            used_bytes: used as u32,
            max_stamp: self.open_max_stamp,
        });
        self.open_payload.clear();
        self.open_records = 0;
        self.open_max_stamp = HlcStamp::ZERO;
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn push_slices(
        &mut self,
        op: WalOp,
        stamp: HlcStamp,
        memory_id: MemoryId,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
        compressed: bool,
    ) {
        let enc_len = WalRecord::encoded_len_slices(decay_meta, prefix, key, field, value);
        if enc_len <= FRAME_MAX_PAYLOAD {
            if self.open_records > 0 && self.open_payload.len() + enc_len > FRAME_MAX_PAYLOAD {
                self.seal_open();
            }
            WalRecord::encode_slices_into(
                &mut self.open_payload,
                op,
                stamp,
                memory_id,
                rank_metric,
                decay_meta,
                prefix,
                key,
                field,
                value,
                compressed,
            );
            self.open_records += 1;
            if stamp > self.open_max_stamp {
                self.open_max_stamp = stamp;
            }
            self.total_records += 1;
            return;
        }

        if self.open_records > 0 {
            self.seal_open();
        }
        self.large_scratch.clear();
        self.large_scratch.reserve(enc_len);
        WalRecord::encode_slices_into(
            &mut self.large_scratch,
            op,
            stamp,
            memory_id,
            rank_metric,
            decay_meta,
            prefix,
            key,
            field,
            value,
            compressed,
        );
        let scratch = std::mem::take(&mut self.large_scratch);
        self.push_large(stamp, &scratch);
        self.large_scratch = scratch;
        self.total_records += 1;
    }

    /// Spreads a record that is too long for one frame over several.
    fn push_large(&mut self, stamp: HlcStamp, record: &[u8]) {
        let total_len = record.len() as u32;
        let mut offset = 0usize;
        while offset < record.len() {
            let chunk_end = (offset + LARGE_CHUNK_MAX_DATA).min(record.len());
            let is_start = offset == 0;
            let is_last = chunk_end == record.len();
            let used_bytes = LARGE_CHUNK_HEADER_LEN + (chunk_end - offset);
            let mut frame = [0u8; FRAME_SIZE];
            let p = FRAME_HEADER_LEN;
            frame[p..p + 4].copy_from_slice(&total_len.to_le_bytes());
            frame[p + 4..p + 8].copy_from_slice(&(offset as u32).to_le_bytes());
            frame[p + 8..p + used_bytes].copy_from_slice(&record[offset..chunk_end]);
            self.frames.push(frame);
            self.metas.push(CompactedFrameMeta {
                flags: if is_start {
                    FLAG_LARGE_START
                } else {
                    FLAG_LARGE_CONT
                },
                record_count: if is_last { 1 } else { 0 },
                used_bytes: used_bytes as u32,
                max_stamp: stamp,
            });
            offset = chunk_end;
        }
    }

    /// Adds a record that is already encoded.
    fn push_encoded(&mut self, stamp: HlcStamp, record: &[u8]) {
        if record.len() > FRAME_MAX_PAYLOAD {
            self.seal_open();
            self.push_large(stamp, record);
        } else {
            if self.open_payload.len() + record.len() > FRAME_MAX_PAYLOAD {
                self.seal_open();
            }
            self.open_payload.extend_from_slice(record);
            self.open_records += 1;
            self.open_max_stamp = self.open_max_stamp.max(stamp);
        }
        self.total_records += 1;
    }

    fn finish(mut self) -> (Vec<[u8; FRAME_SIZE]>, Vec<CompactedFrameMeta>, usize) {
        if self.open_records > 0 {
            self.seal_open();
        }
        (self.frames, self.metas, self.total_records)
    }
}

/// Validates a single 4 KiB frame header, CRC32C, bounds, and record framing without
/// allocating `WalRecord` or field `Vec`s. Returns `(prev_chain_hash, flags, record_count, crc)`.
fn verify_frame_in_place(
    frame: &[u8; FRAME_SIZE],
    expected_lane_id: u16,
    expected_lsn: u64,
    expected_stripe_id: u32,
) -> io::Result<(u64, u16, u32, u32)> {
    let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic != WAL_FRAME_MAGIC {
        return Err(invalid("compacted lane frame failed integrity decode"));
    }
    let stored_crc = u32::from_le_bytes([frame[44], frame[45], frame[46], frame[47]]);
    if compute_frame_crc(frame) != stored_crc {
        return Err(invalid("compacted lane frame failed integrity decode"));
    }
    let lane_id = u16::from_le_bytes([frame[4], frame[5]]);
    let flags = u16::from_le_bytes([frame[6], frame[7]]);
    let lsn = u64::from_le_bytes(frame[8..16].try_into().unwrap());
    let prev_chain_hash = u64::from_le_bytes(frame[24..32].try_into().unwrap());
    let record_count = u32::from_le_bytes([frame[32], frame[33], frame[34], frame[35]]);
    let used_bytes = u32::from_le_bytes([frame[36], frame[37], frame[38], frame[39]]) as usize;
    let stripe_id = u32::from_le_bytes([frame[40], frame[41], frame[42], frame[43]]);

    if used_bytes > FRAME_MAX_PAYLOAD {
        return Err(invalid("compacted lane frame failed integrity decode"));
    }
    let payload = &frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + used_bytes];
    match flags {
        FLAG_DATA => {
            if !verify_data_frame_records(payload, record_count) {
                return Err(invalid("compacted lane frame failed integrity decode"));
            }
        }
        FLAG_LARGE_START | FLAG_LARGE_CONT => {
            if payload.len() <= LARGE_CHUNK_HEADER_LEN {
                return Err(invalid("compacted lane frame failed integrity decode"));
            }
            let total_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let chunk_offset = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            if total_len == 0 || (total_len as usize) > MAX_RECORD_BYTES {
                return Err(invalid("compacted lane frame failed integrity decode"));
            }
            let is_start = flags == FLAG_LARGE_START;
            if (is_start && chunk_offset != 0) || (!is_start && chunk_offset == 0) {
                return Err(invalid("compacted lane frame failed integrity decode"));
            }
            let end = (chunk_offset as usize)
                .checked_add(payload.len() - LARGE_CHUNK_HEADER_LEN)
                .ok_or_else(|| invalid("compacted lane frame failed integrity decode"))?;
            if end > total_len as usize {
                return Err(invalid("compacted lane frame failed integrity decode"));
            }
        }
        _ => return Err(invalid("compacted lane frame failed integrity decode")),
    }
    if lane_id != expected_lane_id {
        return Err(invalid("compacted lane frame lane_id mismatch"));
    }
    if lsn != expected_lsn {
        return Err(invalid("compacted lane frame LSN mismatch or regression"));
    }
    if stripe_id != expected_stripe_id {
        return Err(invalid("compacted lane frame stripe_id mismatch"));
    }
    Ok((prev_chain_hash, flags, record_count, stored_crc))
}

/// [`validate_frame_header_and_body`] for each of `frames`.
fn validate_frames(frames: &[[u8; FRAME_SIZE]]) -> Vec<Option<crate::wal::frame::FrameHeader>> {
    // Below this a thread costs more than it saves.
    let chunks: Vec<_> = frames.chunks(1024).collect();
    in_parallel(&chunks, |chunk| chunk.iter().map(validate_frame_header_and_body).collect::<Vec<_>>())
        .concat()
}

/// Validates a 4 KiB WAL frame header, CRC32C, bounds, and record framing without
/// allocating `WalRecord`s or field buffers. Returns `None` on any corruption.
fn validate_frame_header_and_body(
    frame: &[u8; FRAME_SIZE],
) -> Option<crate::wal::frame::FrameHeader> {
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic != WAL_FRAME_MAGIC {
        return None;
    }
    let stored_crc = u32::from_le_bytes([frame[44], frame[45], frame[46], frame[47]]);
    if compute_frame_crc(frame) != stored_crc {
        return None;
    }
    let hdr = crate::wal::frame::FrameHeader {
        lane_id: u16::from_le_bytes([frame[4], frame[5]]),
        flags: u16::from_le_bytes([frame[6], frame[7]]),
        lsn: u64::from_le_bytes(frame[8..16].try_into().ok()?),
        max_stamp: HlcStamp::from_u64(u64::from_le_bytes(frame[16..24].try_into().ok()?)),
        prev_chain_hash: u64::from_le_bytes(frame[24..32].try_into().ok()?),
        record_count: u32::from_le_bytes([frame[32], frame[33], frame[34], frame[35]]),
        used_bytes: u32::from_le_bytes([frame[36], frame[37], frame[38], frame[39]]),
        stripe_id: u32::from_le_bytes([frame[40], frame[41], frame[42], frame[43]]),
        frame_crc: stored_crc,
    };
    if hdr.used_bytes as usize > FRAME_MAX_PAYLOAD {
        return None;
    }
    let payload = &frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + hdr.used_bytes as usize];
    match hdr.flags {
        FLAG_DATA => verify_data_frame_records(payload, hdr.record_count).then_some(hdr),
        FLAG_LARGE_START | FLAG_LARGE_CONT => {
            if payload.len() <= LARGE_CHUNK_HEADER_LEN {
                return None;
            }
            let total_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let chunk_offset = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            if total_len == 0 || total_len as usize > MAX_RECORD_BYTES {
                return None;
            }
            let is_start = hdr.flags == FLAG_LARGE_START;
            if (is_start && chunk_offset != 0) || (!is_start && chunk_offset == 0) {
                return None;
            }
            let end = (chunk_offset as usize).checked_add(payload.len() - LARGE_CHUNK_HEADER_LEN)?;
            (end <= total_len as usize).then_some(hdr)
        }
        _ => None,
    }
}

/// Applies records from a verified `FLAG_DATA` payload directly into the per-lane
/// deduplication maps, skipping full `WalRecord` allocation for records already
/// superseded by a newer `HlcStamp` (or cold winner on equal stamp).
fn apply_data_frame_dedup(
    payload: &[u8],
    record_count: u32,
    from_cold: bool,
    latest: &mut HashMap<Vec<u8>, (WalRecord, bool)>,
    tombstones: &mut HashMap<Vec<u8>, WalRecord>,
    mut hot_superseded_puts: Option<&mut Vec<(MemoryId, Vec<u8>, bool)>>,
    delete_mem_ids: &mut Vec<(HlcStamp, MemoryId)>,
) -> usize {
    let mut cursor = 0usize;
    let mut count = 0usize;
    for _ in 0..record_count {
        let buf = &payload[cursor..];
        let op_byte = buf[0];
        let flags = buf[1];
        let stamp = HlcStamp::from_u64(u64::from_le_bytes(buf[2..10].try_into().unwrap()));
        let plen = u16::from_le_bytes([buf[34], buf[35]]) as usize;
        let klen = u16::from_le_bytes([buf[36], buf[37]]) as usize;
        let flen = u16::from_le_bytes([buf[38], buf[39]]) as usize;
        let vlen = u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]) as usize;
        let meta_len = if (flags & (1 << 3)) != 0 { 16usize } else { 0usize };
        let total = 44 + meta_len + plen + klen + flen + vlen;
        let key_off = 44 + meta_len + plen;
        let key_slice = &buf[key_off..key_off + klen];

        if op_byte == WalOp::Delete as u8 {
            let mid = MemoryId::from_le_bytes(buf[10..26].try_into().unwrap());
            delete_mem_ids.push((stamp, mid));
        }

        let need_latest = match latest.get(key_slice) {
            None => true,
            Some((prev, prev_cold)) => {
                stamp > prev.stamp || (stamp == prev.stamp && (from_cold || !*prev_cold))
            }
        };
        let need_tomb = op_byte == WalOp::Delete as u8
            && tombstones
                .get(key_slice)
                .is_none_or(|prev| stamp >= prev.stamp);
        let need_superseded_put = hot_superseded_puts.is_some() && op_byte == WalOp::Put as u8;

        if need_latest || need_tomb || need_superseded_put {
            let (rec, _) = WalRecord::decode_from(&buf[..total]).expect("pre-validated record");
            if need_tomb {
                tombstones.insert(rec.key.clone(), rec.clone());
            }
            if need_latest {
                if let Some((slot, slot_cold)) = latest.get_mut(key_slice) {
                    let old = std::mem::replace(slot, rec);
                    let was_cold = std::mem::replace(slot_cold, from_cold);
                    if !was_cold
                        && old.op == WalOp::Put
                        && let Some(ref mut list) = hot_superseded_puts
                    {
                        list.push((old.memory_id, old.value, old.compressed));
                    }
                } else {
                    latest.insert(rec.key.clone(), (rec, from_cold));
                }
            } else if need_superseded_put
                && let Some(ref mut list) = hot_superseded_puts
            {
                list.push((rec.memory_id, rec.value, rec.compressed));
            }
        }
        cursor += total;
        count += 1;
    }
    count
}

fn apply_single_record_dedup(
    buf: &[u8],
    from_cold: bool,
    latest: &mut HashMap<Vec<u8>, (WalRecord, bool)>,
    tombstones: &mut HashMap<Vec<u8>, WalRecord>,
    hot_superseded_puts: Option<&mut Vec<(MemoryId, Vec<u8>, bool)>>,
    delete_mem_ids: &mut Vec<(HlcStamp, MemoryId)>,
) -> bool {
    let Some((rec, used)) = WalRecord::decode_from(buf) else {
        return false;
    };
    if used != buf.len() {
        return false;
    }
    if rec.op == WalOp::Delete {
        delete_mem_ids.push((rec.stamp, rec.memory_id));
        let prev = tombstones.get(&rec.key);
        let replace_tomb = prev.is_none_or(|p| rec.stamp >= p.stamp);
        if replace_tomb {
            let mut tomb = rec.clone();
            if tomb.erases().is_none()
                && let Some(p) = prev
                && p.erases().is_some()
            {
                tomb.decay_meta = p.decay_meta;
            }
            tombstones.insert(rec.key.clone(), tomb);
        }
    }
    match latest.get_mut(&rec.key) {
        None => {
            latest.insert(rec.key.clone(), (rec, from_cold));
        }
        Some((prev, prev_cold)) => {
            if rec.stamp > prev.stamp || (rec.stamp == prev.stamp && (from_cold || !*prev_cold)) {
                let old = std::mem::replace(prev, rec);
                let was_cold = std::mem::replace(prev_cold, from_cold);
                if !was_cold
                    && old.op == WalOp::Put
                    && let Some(list) = hot_superseded_puts
                {
                    list.push((old.memory_id, old.value, old.compressed));
                }
            } else if rec.op == WalOp::Put
                && let Some(list) = hot_superseded_puts
            {
                list.push((rec.memory_id, rec.value, rec.compressed));
            }
        }
    }
    true
}

#[inline]
fn verify_data_frame_records(payload: &[u8], record_count: u32) -> bool {
    if record_count as usize > payload.len() / 44 {
        return false;
    }
    let mut cursor = 0usize;
    for _ in 0..record_count {
        let buf = &payload[cursor..];
        if buf.len() < 44 {
            return false;
        }
        let op = buf[0];
        if op != 1 && op != 2 {
            return false;
        }
        let flags = buf[1];
        let plen = u16::from_le_bytes([buf[34], buf[35]]) as usize;
        let klen = u16::from_le_bytes([buf[36], buf[37]]) as usize;
        let flen = u16::from_le_bytes([buf[38], buf[39]]) as usize;
        let vlen = u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]) as usize;
        let meta_len = if (flags & (1 << 3)) != 0 { 16usize } else { 0usize };
        let Some(total) = 44usize
            .checked_add(meta_len)
            .and_then(|s| s.checked_add(plen))
            .and_then(|s| s.checked_add(klen))
            .and_then(|s| s.checked_add(flen))
            .and_then(|s| s.checked_add(vlen))
        else {
            return false;
        };
        if buf.len() < total {
            return false;
        }
        cursor += total;
    }
    cursor == payload.len()
}

#[inline]
fn fits_in_place_slack(raw_len: usize, enc_len: usize) -> bool {
    // Mirrors `ValueManifold::overwrite_compressed_in_place` header/granule slack limit
    // (`RECORD_HEADER_LEN = 28`, `GRANULE_SIZE = 16`, `FLAG_SLACK_SHIFT = 4`).
    const RECORD_HEADER_LEN: usize = 28;
    const GRANULE_SIZE: usize = 16;
    const MAX_IN_PLACE_SLACK_BYTES: usize = ((u16::MAX >> 4) as usize) * GRANULE_SIZE;
    let align = |n: usize| (n + GRANULE_SIZE - 1) & !(GRANULE_SIZE - 1);
    let old_aligned = align(RECORD_HEADER_LEN + raw_len);
    let new_aligned = align(RECORD_HEADER_LEN + enc_len);
    old_aligned >= new_aligned && (old_aligned - new_aligned) <= MAX_IN_PLACE_SLACK_BYTES
}

fn infer_prefix_bytes(key: &[u8]) -> &[u8] {
    if key.starts_with(b"ag:")
        && key.len() >= 10
        && key[9] == b':'
    {
        return &key[..10];
    }
    if key.starts_with(b"kv:") {
        return b"kv:";
    }
    if let Some(pos) = key.iter().position(|&b| b == b':') {
        return &key[..=pos];
    }
    &key[..key.len().min(8)]
}

#[inline]
fn format_minted_prefix(agent_id: u32) -> [u8; 10] {
    crate::db::format_agent_prefix(agent_id)
}

#[inline]
fn format_minted_key(prefix: &[u8; 10], seq: u64) -> [u8; 21] {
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

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::{WalConfig, WalEngine};

    /// Only for what is stuck for good if it fails: whatever it waits behind is held until the
    /// test lets go. So a slow machine gets all the time it needs.
    const HANG: Duration = Duration::from_secs(60);
    use crate::algebra::HlcStamp;
    use crate::compress::LangCodec;
    use crate::manifold::{DedupManifold, MemoryId};
    use crate::sim::SimBackend;
    use crate::wal::backend::{ColdExtentMeta, StorageBackend};
    use crate::wal::frame::{FRAME_MAX_PAYLOAD, FRAME_SIZE, WalOp, WalRecord};

    type ReplacePause = (u16, mpsc::Sender<()>, mpsc::Receiver<()>);

    struct FaultBackend {
        inner: Arc<SimBackend>,
        fail_write: AtomicBool,
        fail_sync: AtomicBool,
        fail_truncate: AtomicBool,
        fail_replace_lane: Mutex<Option<u16>>,
        pause_replace_lane: Mutex<Option<ReplacePause>>,
        writes_attempted: AtomicUsize,
        replaces_attempted: AtomicUsize,
    }

    impl FaultBackend {
        fn new(inner: Arc<SimBackend>) -> Self {
            Self {
                inner,
                fail_write: AtomicBool::new(false),
                fail_sync: AtomicBool::new(false),
                fail_truncate: AtomicBool::new(false),
                fail_replace_lane: Mutex::new(None),
                pause_replace_lane: Mutex::new(None),
                writes_attempted: AtomicUsize::new(0),
                replaces_attempted: AtomicUsize::new(0),
            }
        }
    }

    impl StorageBackend for FaultBackend {
        fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
            self.writes_attempted.fetch_add(1, Ordering::SeqCst);
            if self.fail_write.load(Ordering::SeqCst) {
                return Err(io::Error::other("injected repair write error"));
            }
            self.inner.write_frame(lane_id, frame_idx, frame)
        }

        fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
            if self.fail_sync.load(Ordering::SeqCst) {
                return Err(io::Error::other("injected repair sync error"));
            }
            self.inner.fdatasync_lane(lane_id)
        }

        fn read_frame(&self, lane_id: u16, frame_idx: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            self.inner.read_frame(lane_id, frame_idx, out)
        }

        fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
            self.inner.lane_frame_count(lane_id)
        }

        fn write_parity_frame(&self, lane_id: u16, stripe_id: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
            self.inner.write_parity_frame(lane_id, stripe_id, frame)
        }

        fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
            self.inner.fdatasync_parity(lane_id)
        }

        fn read_parity_frame(&self, lane_id: u16, stripe_id: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            self.inner.read_parity_frame(lane_id, stripe_id, out)
        }

        fn truncate_lane(&self, lane_id: u16, data_frames: u64, parity_frames: u64) -> io::Result<()> {
            if self.fail_truncate.load(Ordering::SeqCst) {
                return Err(io::Error::other("injected tail truncate error"));
            }
            self.inner.truncate_lane(lane_id, data_frames, parity_frames)
        }

        fn replace_lane_atomic(
            &self,
            lane_id: u16,
            data_frames: &[[u8; FRAME_SIZE]],
            parity_frames: &[[u8; FRAME_SIZE]],
        ) -> io::Result<()> {
            self.replaces_attempted.fetch_add(1, Ordering::SeqCst);
            let pause = {
                let mut slot = self.pause_replace_lane.lock().unwrap();
                if slot.as_ref().is_some_and(|(target, _, _)| *target == lane_id) {
                    slot.take()
                } else {
                    None
                }
            };
            if let Some((_, entered_tx, release_rx)) = pause {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
            }
            if *self.fail_replace_lane.lock().unwrap() == Some(lane_id) {
                return Err(io::Error::other(format!(
                    "injected replace_lane_atomic error on lane {lane_id}"
                )));
            }
            self.inner
                .replace_lane_atomic(lane_id, data_frames, parity_frames)
        }
    }

    fn seed_healed_recovery(seed: u64) -> (Arc<SimBackend>, WalConfig, super::RecoveredState) {
        let cfg = WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
        };
        let sim = Arc::new(SimBackend::new(2));
        let wal = WalEngine::new(Arc::clone(&sim), cfg);
        for i in 0..4u64 {
            let key = format!("ag:000001:m{i:010}").into_bytes();
            let val = vec![(i as u8).wrapping_add(1); 128];
            wal.put(0, b"ag:000001:", &key, &val, Some(i), None).unwrap();
        }
        wal.flush_and_sync_lane(0).unwrap();
        drop(wal);
        let crashed = Arc::new(sim.crash_and_reboot(seed));
        assert!(crashed.inject_durable_sector_tear(0, 0, 0, false));
        let rec = WalEngine::recover(crashed.as_ref(), 2, 64 * 1024, true).unwrap();
        assert_eq!(rec.frames_healed_by_parity, 1);
        assert_eq!(rec.repaired_frames.len(), 1);
        (crashed, cfg, rec)
    }

    #[test]
    fn try_from_recovered_propagates_repair_write_sync_and_truncate_errors() {
        // 1. Repair write failure
        {
            let (crashed, cfg, rec) = seed_healed_recovery(0x101);
            let faulty = Arc::new(FaultBackend::new(crashed));
            faulty.fail_write.store(true, Ordering::SeqCst);
            let err = match WalEngine::try_from_recovered(Arc::clone(&faulty), cfg, rec) {
                Ok(_) => panic!("expected repair write error"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("repair write"), "unexpected error: {err}");
            assert!(faulty.writes_attempted.load(Ordering::SeqCst) >= 1);
        }

        // 2. Repair fdatasync failure (write succeeded, sync failed)
        {
            let (crashed, cfg, rec) = seed_healed_recovery(0x202);
            let faulty = Arc::new(FaultBackend::new(crashed));
            faulty.fail_sync.store(true, Ordering::SeqCst);
            let err = match WalEngine::try_from_recovered(Arc::clone(&faulty), cfg, rec) {
                Ok(_) => panic!("expected repair sync error"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("repair sync"), "unexpected error: {err}");
            assert!(faulty.writes_attempted.load(Ordering::SeqCst) >= 1);
        }

        // 3. Tail truncate failure (repair write & sync succeeded, truncate failed)
        {
            let (crashed, cfg, rec) = seed_healed_recovery(0x303);
            let faulty = Arc::new(FaultBackend::new(crashed));
            faulty.fail_truncate.store(true, Ordering::SeqCst);
            let err = match WalEngine::try_from_recovered(Arc::clone(&faulty), cfg, rec) {
                Ok(_) => panic!("expected tail truncate error"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("tail truncate"), "unexpected error: {err}");
            assert!(faulty.writes_attempted.load(Ordering::SeqCst) >= 1);
        }
    }

    fn train_test_codec() -> LangCodec {
        let corpus: Vec<Vec<u8>> = (0..16)
            .map(|i| {
                format!(
                    "Per-lane cold compaction test payload #{i}: repeated compressible text repeated compressible text."
                )
                .into_bytes()
            })
            .collect();
        LangCodec::train(corpus.iter().map(Vec::as_slice))
    }

    fn compressible_payload(tag: &str, idx: usize) -> Vec<u8> {
        format!(
            "Per-lane cold compaction test payload #{idx} ({tag}): repeated compressible text repeated compressible text."
        )
        .into_bytes()
    }

    #[test]
    fn independent_lane_writers_and_readers_progress_during_blocked_lane_replace() {
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 3,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 128 * 1024,
        };
        let sim = Arc::new(SimBackend::new(3));
        let faulty = Arc::new(FaultBackend::new(Arc::clone(&sim)));
        let wal = Arc::new(WalEngine::new(Arc::clone(&faulty), cfg));

        let mut expected: Vec<(u16, Vec<u8>, Vec<u8>)> = Vec::new();
        let mut lane0_id = None;
        for lane in 0..3u16 {
            for i in 0..4usize {
                let k = format!("kv:l{lane}:k{i}").into_bytes();
                let v = compressible_payload(&format!("seed-l{lane}"), i);
                let (id, _) = wal.put(lane, b"kv:", &k, &v, None, None).unwrap();
                if lane == 0 && i == 0 {
                    lane0_id = Some(id);
                }
                expected.push((lane, k, v));
            }
        }
        let pre_frontier = wal.sync_all().unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *faulty.pause_replace_lane.lock().unwrap() = Some((0, entered_tx, release_rx));

        let wal_c1 = Arc::clone(&wal);
        let codec_c1 = codec.clone();
        let c1 = thread::spawn(move || wal_c1.compact_cold_records_verified(Some(&codec_c1), None));

        entered_rx
            .recv_timeout(HANG)
            .expect("compaction never entered replace_lane_atomic on lane 0");

        // Readers on lane 0 still proceed and observe uncompressed bytes before publication.
        let id0 = lane0_id.unwrap();
        let (r0_tx, r0_rx) = mpsc::channel();
        let wal_r0 = Arc::clone(&wal);
        let r0 = thread::spawn(move || {
            let (raw, is_comp) = wal_r0.with_id_shard(id0, |st| {
                let (_, b, comp) = st
                    .manifold
                    .get_at_locator(id0.arena_id(), id0.offset())
                    .unwrap();
                (b.to_vec(), comp)
            });
            r0_tx.send((raw, is_comp)).unwrap();
        });
        let (r0_bytes, r0_comp) = r0_rx
            .recv_timeout(HANG)
            .expect("lane 0 reader stalled during replace_lane_atomic");
        r0.join().unwrap();
        assert!(!r0_comp, "lane 0 must stay uncompressed until replacement succeeds");
        assert_eq!(r0_bytes, compressible_payload("seed-l0", 0));

        // Independent lane 1 and lane 2 writers + durability flushes proceed unblocked.
        let (w_ind_tx, w_ind_rx) = mpsc::channel();
        let wal_ind = Arc::clone(&wal);
        let w_ind = thread::spawn(move || {
            let k1 = b"kv:l1:during".to_vec();
            let v1 = compressible_payload("during-l1", 99);
            let (_, tok1) = wal_ind.put(1, b"kv:", &k1, &v1, None, None).unwrap();
            let k2 = b"kv:l2:during".to_vec();
            let v2 = compressible_payload("during-l2", 100);
            let (_, tok2) = wal_ind.put(2, b"kv:", &k2, &v2, None, None).unwrap();
            let mut prefix = [0u8; 10];
            prefix.copy_from_slice(b"ag:000002:");
            let mut mkey = [0u8; 21];
            mkey[..10].copy_from_slice(&prefix);
            mkey[10..].copy_from_slice(b"m0000000001");
            let v_mint = compressible_payload("minted-l2", 101);
            let (_, tok_m) = wal_ind
                .put_minted_zero_alloc(2, 2, 1, &prefix, &mkey, &v_mint, false, None, 1, (1, 1), None)
                .unwrap();
            wal_ind.flush_and_sync_lane(1).unwrap();
            wal_ind.flush_and_sync_lane(2).unwrap();
            assert!(wal_ind.wait_durable(tok1).was_already_durable);
            assert!(wal_ind.wait_durable(tok2).was_already_durable);
            assert!(wal_ind.wait_durable(tok_m).was_already_durable);
            w_ind_tx
                .send(((k1, v1), (k2, v2), (mkey.to_vec(), v_mint)))
                .unwrap();
        });
        let ((k1, v1), (k2, v2), (km, vm)) = w_ind_rx
            .recv_timeout(HANG)
            .expect("independent lane 1/2 writers stalled behind lane 0 compaction");
        w_ind.join().unwrap();

        // A writer targeting blocked lane 0 MUST block on lane_compaction_locks[0].
        let (w0_tx, w0_rx) = mpsc::channel();
        let wal_w0 = Arc::clone(&wal);
        let w0 = thread::spawn(move || {
            let k0 = b"kv:l0:after".to_vec();
            let v0 = compressible_payload("after-l0", 200);
            let (_, tok0) = wal_w0.put(0, b"kv:", &k0, &v0, None, None).unwrap();
            w0_tx.send((k0, v0, tok0)).unwrap();
        });
        assert!(
            matches!(
                w0_rx.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "lane 0 writer bypassed lane 0 compaction barrier"
        );

        // A second compactor MUST block on compaction_mu (compactor serialization).
        let (c2_tx, c2_rx) = mpsc::channel();
        let wal_c2 = Arc::clone(&wal);
        let codec_c2 = codec.clone();
        let c2 = thread::spawn(move || {
            let res = wal_c2.compact_cold_records_verified(Some(&codec_c2), None);
            c2_tx.send(res).unwrap();
        });
        assert!(
            matches!(
                c2_rx.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "second compactor ran concurrently with first compactor"
        );

        // Release lane 0 replacement and let everything finish.
        release_tx.send(()).unwrap();
        let s1 = c1.join().unwrap().unwrap();
        assert!(s1.compressed_records >= 12);
        assert_eq!(s1.in_lthash, s1.out_lthash);

        let (k0_after, v0_after, tok0) = w0_rx
            .recv_timeout(HANG)
            .expect("lane 0 writer did not unblock after replacement");
        w0.join().unwrap();
        assert!(tok0.lsn > pre_frontier.lane_lsns[0]);

        let s2 = c2_rx
            .recv_timeout(HANG)
            .expect("second compactor did not complete")
            .unwrap();
        c2.join().unwrap();
        assert_eq!(s2.in_lthash, s2.out_lthash);

        let post_frontier = wal.sync_all().unwrap();
        for lane in 0..3 {
            assert!(post_frontier.lane_lsns[lane] >= pre_frontier.lane_lsns[lane]);
        }

        // Crash and recover: every pre-compaction, concurrent, and post-barrier record survives.
        let rec = WalEngine::recover(&sim.crash_and_reboot(0xC041), 3, 128 * 1024, true).unwrap();
        expected.push((1, k1, v1));
        expected.push((2, k2, v2));
        expected.push((2, km, vm));
        expected.push((0, k0_after, v0_after));
        for (_, k, expected_val) in &expected {
            let e = rec.state.live_keys.get(k).expect("missing recovered key");
            assert!(!e.is_delete);
            let (_, bytes, is_comp) = rec
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .expect("missing recovered value");
            let decoded = if is_comp {
                codec.decode(bytes).expect("failed to decode compressed record")
            } else {
                bytes.to_vec()
            };
            assert_eq!(decoded, *expected_val);
        }
    }

    #[test]
    fn scheduled_lane_retries_and_drains_without_new_writes() {
        let codec = train_test_codec();
        let backend = Arc::new(FaultBackend::new(Arc::new(SimBackend::new(2))));
        let wal = WalEngine::new(backend.clone(), WalConfig { num_lanes: 2, ..Default::default() });
        assert!(wal.compact_next_dirty_lane(&codec).unwrap().is_none());
        for i in 0..4 {
            wal.put(1, b"kv:", &[i], &compressible_payload("dirty", i as usize), None, None).unwrap();
        }
        *backend.fail_replace_lane.lock().unwrap() = Some(1);
        assert!(wal.compact_next_dirty_lane(&codec).is_err());
        *backend.fail_replace_lane.lock().unwrap() = None;
        let (lane, stats) = wal.compact_next_dirty_lane(&codec).unwrap().unwrap();
        assert_eq!(lane, 1);
        assert_eq!(stats.compressed_records, 4);
        assert!(wal.compact_next_dirty_lane(&codec).unwrap().is_none());
    }

    #[test]
    fn failed_replace_keeps_memory_uncompressed_and_retry_compacts_disk() {
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 128 * 1024,
        };
        let sim = Arc::new(SimBackend::new(2));
        let faulty = Arc::new(FaultBackend::new(Arc::clone(&sim)));
        let wal = WalEngine::new(Arc::clone(&faulty), cfg);

        let mut lane0 = Vec::new();
        let mut lane1 = Vec::new();
        for i in 0..4usize {
            let k0 = format!("kv:l0:{i}").into_bytes();
            let v0 = compressible_payload("retry-l0", i);
            let (id0, _) = wal.put(0, b"kv:", &k0, &v0, None, None).unwrap();
            lane0.push((id0, k0, v0));

            let k1 = format!("kv:l1:{i}").into_bytes();
            let v1 = compressible_payload("retry-l1", i);
            let (id1, _) = wal.put(1, b"kv:", &k1, &v1, None, None).unwrap();
            lane1.push((id1, k1, v1));
        }
        wal.sync_all().unwrap();

        // Fail replacement only on lane 1 (lane 0 succeeds, lane 1 fails).
        *faulty.fail_replace_lane.lock().unwrap() = Some(1);
        let mut dedup = DedupManifold::new();
        let err = wal
            .compact_cold_records_verified(Some(&codec), Some(&mut dedup))
            .unwrap_err();
        assert!(err.to_string().contains("lane 1"), "unexpected error: {err}");
        assert_eq!(
            dedup.stats().logical_writes,
            0,
            "dedup must not run on failed compaction"
        );

        // Lane 0 published to memory; lane 1 stayed completely uncompressed in memory.
        for (id0, _, raw0) in &lane0 {
            let (bytes, comp) = wal.with_id_shard(*id0, |st| {
                let (_, b, c) = st.manifold.get_at_locator(id0.arena_id(), id0.offset()).unwrap();
                (b.to_vec(), c)
            });
            assert!(comp, "lane 0 should be compressed after successful lane 0 swap");
            assert_eq!(codec.decode(&bytes).unwrap(), *raw0);
        }
        for (id1, _, raw1) in &lane1 {
            let (bytes, comp) = wal.with_id_shard(*id1, |st| {
                let (_, b, c) = st.manifold.get_at_locator(id1.arena_id(), id1.offset()).unwrap();
                (b.to_vec(), c)
            });
            assert!(
                !comp,
                "lane 1 must remain uncompressed after failed replace_lane_atomic"
            );
            assert_eq!(bytes, *raw1);
        }

        // Pre-retry crash recovery sees lane 0 compressed and lane 1 intact uncompressed.
        let mid_rec = WalEngine::recover(&sim.crash_and_reboot(0xFA12), 2, 128 * 1024, true).unwrap();
        for (_, k1, raw1) in &lane1 {
            let e = mid_rec.state.live_keys.get(k1).unwrap();
            let (_, bytes, comp) = mid_rec
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .unwrap();
            assert!(!comp);
            assert_eq!(bytes, raw1.as_slice());
        }

        // Clear fault and retry: lane 1 MUST now be compressed on both memory and disk.
        *faulty.fail_replace_lane.lock().unwrap() = None;
        let retry_stats = wal
            .compact_cold_records_verified(Some(&codec), Some(&mut dedup))
            .unwrap();
        assert_eq!(retry_stats.compressed_records, lane1.len());
        assert_eq!(retry_stats.in_lthash, retry_stats.out_lthash);
        assert!(
            dedup.stats().logical_writes > 0,
            "dedup must run after successful retry"
        );

        let final_rec = WalEngine::recover(&sim.crash_and_reboot(0xFA13), 2, 128 * 1024, true).unwrap();
        for (_, k, raw) in lane0.iter().chain(lane1.iter()) {
            let e = final_rec.state.live_keys.get(k).unwrap();
            let (_, bytes, comp) = final_rec
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .unwrap();
            assert!(comp, "expected {k:?} compressed on disk after retry");
            assert_eq!(codec.decode(bytes).unwrap(), *raw);
        }
    }

    #[test]
    fn cross_lane_delete_under_compaction_barrier_and_tombstone_preservation() {
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 3,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 128 * 1024,
        };
        let sim = Arc::new(SimBackend::new(3));
        let faulty = Arc::new(FaultBackend::new(Arc::clone(&sim)));
        let wal = Arc::new(WalEngine::new(Arc::clone(&faulty), cfg));

        let target_key = b"kv:cross-del".to_vec();
        let v1 = compressible_payload("cross-v1", 1);
        let v2 = compressible_payload("cross-v2", 2);
        let (_id1, _) = wal.put(0, b"kv:", &target_key, &v1, None, None).unwrap();
        let (id2, _) = wal.put(1, b"kv:", &target_key, &v2, None, None).unwrap();

        // Seed compressible records on lane 1 and lane 2 so lane 1 triggers compaction.
        let keep_key = b"kv:keep".to_vec();
        let keep_val = compressible_payload("keep", 3);
        let (keep_id, _) = wal.put(1, b"kv:", &keep_key, &keep_val, None, None).unwrap();
        wal.put(2, b"kv:", b"kv:l2", &compressible_payload("l2", 4), None, None)
            .unwrap();
        wal.sync_all().unwrap();

        // Pause compaction inside replace_lane_atomic on lane 1.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *faulty.pause_replace_lane.lock().unwrap() = Some((1, entered_tx, release_rx));

        let wal_c = Arc::clone(&wal);
        let codec_c = codec.clone();
        let comp_handle =
            thread::spawn(move || wal_c.compact_cold_records_verified(Some(&codec_c), None));
        entered_rx
            .recv_timeout(HANG)
            .expect("compaction never entered replace_lane_atomic on lane 1");

        // Cross-lane delete (lane=0, shard=1) must block on lane 1's barrier.
        let (del_tx, del_rx) = mpsc::channel();
        let wal_d = Arc::clone(&wal);
        let tk = target_key.clone();
        let del_handle = thread::spawn(move || {
            let tok = wal_d.delete(0, b"kv:", &tk, id2, None).unwrap();
            del_tx.send(tok).unwrap();
        });
        assert!(
            matches!(
                del_rx.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "cross-lane delete bypassed shard 1 compaction barrier"
        );

        // Even while cross-lane delete holds lane 0's read barrier and waits on lane 1,
        // independent writers on lane 0 and lane 2 keep progressing (shared read lock!).
        let (w_tx, w_rx) = mpsc::channel();
        let wal_w = Arc::clone(&wal);
        let w_handle = thread::spawn(move || {
            wal_w
                .put(0, b"kv:", b"kv:l0-live", &compressible_payload("l0-live", 5), None, None)
                .unwrap();
            wal_w
                .put(2, b"kv:", b"kv:l2-live", &compressible_payload("l2-live", 6), None, None)
                .unwrap();
            w_tx.send(()).unwrap();
        });
        w_rx.recv_timeout(HANG)
            .expect("independent lane 0/2 writers stalled behind waiting cross-lane delete");
        w_handle.join().unwrap();

        release_tx.send(()).unwrap();
        let stats = comp_handle.join().unwrap().unwrap();
        assert_eq!(stats.in_lthash, stats.out_lthash);
        del_rx
            .recv_timeout(HANG)
            .expect("cross-lane delete did not unblock");
        del_handle.join().unwrap();

        // Now run opposite-direction cross-lane deletes concurrently with compaction.
        let mut cross_ids = Vec::new();
        for i in 0..8usize {
            let k = format!("kv:race:{i}").into_bytes();
            let lane = (i % 2) as u16;
            let (id, _) = wal
                .put(lane, b"kv:", &k, &compressible_payload("race", i), None, None)
                .unwrap();
            cross_ids.push((k, id, 1 - lane));
        }
        wal.sync_all().unwrap();
        thread::scope(|scope| {
            let wal_rc = Arc::clone(&wal);
            let codec_rc = codec.clone();
            let c_h = scope.spawn(move || {
                wal_rc
                    .compact_cold_records_verified(Some(&codec_rc), None)
                    .unwrap()
            });
            let d0 = {
                let wal_d = Arc::clone(&wal);
                let items: Vec<_> = cross_ids.iter().filter(|(_, _, l)| *l == 0).cloned().collect();
                scope.spawn(move || {
                    for (k, id, del_lane) in items {
                        wal_d.delete(del_lane, b"kv:", &k, id, None).unwrap();
                    }
                })
            };
            let d1 = {
                let wal_d = Arc::clone(&wal);
                let items: Vec<_> = cross_ids.iter().filter(|(_, _, l)| *l == 1).cloned().collect();
                scope.spawn(move || {
                    for (k, id, del_lane) in items {
                        wal_d.delete(del_lane, b"kv:", &k, id, None).unwrap();
                    }
                })
            };
            let _ = c_h.join().unwrap();
            d0.join().unwrap();
            d1.join().unwrap();
        });

        // Final compaction + crash + parity heal on compacted lane 1 + reopen.
        let _ = wal
            .compact_cold_records_verified(Some(&codec), None)
            .unwrap();
        wal.sync_all().unwrap();
        let crashed = sim.crash_and_reboot(0xDE1E);
        assert!(crashed.inject_durable_sector_tear(1, 0, 0, false));
        let rec = WalEngine::recover(&crashed, 3, 128 * 1024, true).unwrap();
        assert_eq!(rec.frames_healed_by_parity, 1);

        assert!(
            rec.state
                .live_keys
                .get(&target_key)
                .is_none_or(|e| e.is_delete),
            "deleted cross-lane key resurrected after compaction + recovery"
        );
        for (k, _, _) in &cross_ids {
            assert!(
                rec.state.live_keys.get(k).is_none_or(|e| e.is_delete),
                "concurrent cross-lane deleted key {k:?} resurrected"
            );
        }
        let ke = rec.state.live_keys.get(&keep_key).unwrap();
        assert!(!ke.is_delete);
        assert_eq!(ke.locator.arena_id(), keep_id.arena_id());
    }

    #[test]
    fn verify_compacted_lane_image_rejects_corruption_and_accepts_large_records() {
        let lane_id = 1u16;
        let old_frame_lsn = 10u64;
        let large_val = vec![b'Z'; FRAME_MAX_PAYLOAD * 2 + 123];
        let records = vec![
            WalRecord {
                op: WalOp::Put,
                stamp: HlcStamp::new(100, lane_id),
                memory_id: MemoryId::from_le_bytes([1u8; 16]),
                rank_metric: None,
                decay_meta: None,
                prefix: b"kv:".to_vec(),
                key: b"kv:large".to_vec(),
                field: None,
                value: large_val,
                compressed: false,
            },
            WalRecord {
                op: WalOp::Put,
                stamp: HlcStamp::new(101, lane_id),
                memory_id: MemoryId::from_le_bytes([2u8; 16]),
                rank_metric: None,
                decay_meta: None,
                prefix: b"kv:".to_vec(),
                key: b"kv:small".to_vec(),
                field: None,
                value: b"hello".to_vec(),
                compressed: false,
            },
        ];
        let tombstones = vec![WalRecord {
            op: WalOp::Delete,
            stamp: HlcStamp::new(102, lane_id),
            memory_id: MemoryId::from_le_bytes([3u8; 16]),
            rank_metric: None,
            decay_meta: None,
            prefix: b"kv:".to_vec(),
            key: b"kv:gone".to_vec(),
            field: None,
            value: Vec::new(),
            compressed: false,
        }];
        let (data, parity, chain, _, _, last_lsn, last_count) =
            WalEngine::<SimBackend>::build_compacted_lane_frames(
                lane_id,
                old_frame_lsn,
                &records,
                &tombstones,
                true,
            );
        assert!(last_lsn > old_frame_lsn);
        assert!(last_count >= 1);
        assert!(data.len() >= 4);

        // Valid image passes.
        WalEngine::<SimBackend>::verify_compacted_lane_image(
            lane_id,
            old_frame_lsn,
            records.len() + tombstones.len(),
            &data,
            &parity,
            chain,
            true,
        )
        .unwrap();

        // LSN regression rejected.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn + 1,
                records.len() + tombstones.len(),
                &data,
                &parity,
                chain,
                true,
            )
            .is_err()
        );

        // Wrong record count rejected.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len(),
                &data,
                &parity,
                chain,
                true,
            )
            .is_err()
        );

        // Wrong final chain hash rejected.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len() + tombstones.len(),
                &data,
                &parity,
                chain ^ 1,
                true,
            )
            .is_err()
        );

        // Corrupted data frame rejected.
        let mut bad_data = data.clone();
        bad_data[0][100] ^= 0xFF;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len() + tombstones.len(),
                &bad_data,
                &parity,
                chain,
                true,
            )
            .is_err()
        );

        // Corrupted parity frame rejected.
        let mut bad_parity = parity.clone();
        bad_parity[0][16] ^= 0x01;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len() + tombstones.len(),
                &data,
                &bad_parity,
                chain,
                true,
            )
            .is_err()
        );

        // Wrong parity stripe count rejected.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len() + tombstones.len(),
                &data,
                &[],
                chain,
                true,
            )
            .is_err()
        );

        // Unexpected parity when disabled rejected.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                records.len() + tombstones.len(),
                &data,
                &parity,
                chain,
                false,
            )
            .is_err()
        );

        // In-place slack boundary check mirrors ValueManifold's u16 slack field.
        assert!(super::fits_in_place_slack(65_520, 0));
        assert!(!super::fits_in_place_slack(65_536, 0));
    }

    #[test]
    fn streaming_compacted_builder_matches_reference_byte_for_byte() {
        let lane_id = 2u16;
        let old_frame_lsn = 42u64;
        let records = vec![
            WalRecord {
                op: WalOp::Put,
                stamp: HlcStamp::new(200, lane_id),
                memory_id: MemoryId::from_le_bytes([10u8; 16]),
                rank_metric: Some(7),
                decay_meta: Some((1.5f64.to_bits(), 2.5f64.to_bits())),
                prefix: b"ag:000002:".to_vec(),
                key: b"ag:000002:m0000000001".to_vec(),
                field: Some(b"mem".to_vec()),
                value: vec![b'A'; 192],
                compressed: true,
            },
            WalRecord {
                op: WalOp::Put,
                stamp: HlcStamp::new(201, lane_id),
                memory_id: MemoryId::from_le_bytes([11u8; 16]),
                rank_metric: None,
                decay_meta: None,
                prefix: b"kv:".to_vec(),
                key: b"kv:large".to_vec(),
                field: None,
                value: vec![b'B'; FRAME_MAX_PAYLOAD * 2 + 57],
                compressed: false,
            },
            WalRecord {
                op: WalOp::Put,
                stamp: HlcStamp::new(202, lane_id),
                memory_id: MemoryId::from_le_bytes([12u8; 16]),
                rank_metric: None,
                decay_meta: None,
                prefix: b"kv:".to_vec(),
                key: b"kv:small".to_vec(),
                field: Some(b"f".to_vec()),
                value: b"world".to_vec(),
                compressed: false,
            },
        ];
        let tombstones = vec![WalRecord {
            op: WalOp::Delete,
            stamp: HlcStamp::new(203, lane_id),
            memory_id: MemoryId::from_le_bytes([13u8; 16]),
            rank_metric: None,
            decay_meta: None,
            prefix: b"kv:".to_vec(),
            key: b"kv:del".to_vec(),
            field: None,
            value: Vec::new(),
            compressed: false,
        }];

        for enable_parity in [true, false] {
            let (ref_data, ref_parity, ref_chain, _, _, ref_last_lsn, ref_last_count) =
                WalEngine::<SimBackend>::build_compacted_lane_frames(
                    lane_id,
                    old_frame_lsn,
                    &records,
                    &tombstones,
                    enable_parity,
                );

            let mut builder = super::CompactedFrameBuilder::new();
            for r in records.iter().chain(tombstones.iter()) {
                builder.push_slices(
                    r.op,
                    r.stamp,
                    r.memory_id,
                    r.rank_metric,
                    r.decay_meta,
                    &r.prefix,
                    &r.key,
                    r.field.as_deref(),
                    &r.value,
                    r.compressed,
                );
            }
            let (mut data, metas, total_recs) = builder.finish();
            let (chain, last_lsn, last_count) =
                WalEngine::<SimBackend>::finalize_compacted_lane_frames(
                    lane_id,
                    old_frame_lsn,
                    &mut data,
                    &metas,
                )
                .unwrap();
            let parity = if enable_parity {
                WalEngine::<SimBackend>::encode_parity_frames(&data)
            } else {
                Vec::new()
            };

            assert_eq!(total_recs, records.len() + tombstones.len());
            assert_eq!(data, ref_data);
            assert_eq!(parity, ref_parity);
            assert_eq!(chain, ref_chain);
            assert_eq!(last_lsn, ref_last_lsn);
            assert_eq!(last_count, ref_last_count);

            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                total_recs,
                &data,
                &parity,
                chain,
                enable_parity,
            )
            .unwrap();
        }
    }

    #[test]
    fn parallel_verify_and_parity_catch_data_seam_parity_and_record_faults() {
        let lane_id = 0u16;
        let old_frame_lsn = 5u64;
        let val = vec![b'Q'; 1200];
        let mut builder = super::CompactedFrameBuilder::new();
        // ~160 frames (> PARALLEL_VERIFY_FRAMES = 128, > PARALLEL_PARITY_STRIPES = 64? 40 stripes).
        // Use 280 records * ~1280B => ~100 frames; 700 records => ~234 frames (~59 stripes);
        // 800 records => ~267 frames (67 stripes >= PARALLEL_PARITY_STRIPES).
        let total = 800usize;
        for i in 0..total {
            let k = format!("kv:{i:06}").into_bytes();
            builder.push_slices(
                WalOp::Put,
                HlcStamp::new(100 + i as u64, lane_id),
                MemoryId::from_le_bytes((i as u128 + 1).to_le_bytes()),
                None,
                None,
                b"kv:",
                &k,
                None,
                &val,
                false,
            );
        }
        let (mut data, metas, count) = builder.finish();
        assert_eq!(count, total);
        assert!(data.len() >= super::PARALLEL_VERIFY_FRAMES);
        assert!(data.len().div_ceil(crate::wal::frame::PARITY_STRIPE_K) >= super::PARALLEL_PARITY_STRIPES);

        let (chain, _, _) = WalEngine::<SimBackend>::finalize_compacted_lane_frames(
            lane_id,
            old_frame_lsn,
            &mut data,
            &metas,
        )
        .unwrap();
        let parity = WalEngine::<SimBackend>::encode_parity_frames(&data);

        // Clean image passes.
        WalEngine::<SimBackend>::verify_compacted_lane_image(
            lane_id,
            old_frame_lsn,
            count,
            &data,
            &parity,
            chain,
            true,
        )
        .unwrap();

        // Corrupt a frame inside a later parallel chunk.
        let mut bad_data = data.clone();
        bad_data[data.len() - 10][200] ^= 0x40;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                count,
                &bad_data,
                &parity,
                chain,
                true,
            )
            .is_err()
        );

        // Corrupt a parity frame in the last stripe.
        let mut bad_parity = parity.clone();
        let last_p = bad_parity.len() - 1;
        bad_parity[last_p][77] ^= 0x01;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                count,
                &data,
                &bad_parity,
                chain,
                true,
            )
            .is_err()
        );

        // Invalid record `op` with valid frame CRC and chain hash must still be rejected.
        let mut bad_op = vec![0u8; 44];
        bad_op[0] = 9; // invalid WalOp
        let (bad_frame, bad_chain) = crate::wal::frame::encode_frame_with_flags(
            lane_id,
            crate::wal::frame::FLAG_DATA,
            old_frame_lsn + 1,
            HlcStamp::new(1, lane_id),
            0x517C_C1B7_2722_0A95 ^ (lane_id as u64),
            1,
            0,
            &bad_op,
        );
        let bad_p = WalEngine::<SimBackend>::encode_parity_frames(&[bad_frame]);
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image(
                lane_id,
                old_frame_lsn,
                1,
                &[bad_frame],
                &bad_p,
                bad_chain,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn parallel_lthash_reduction_and_large_lane_compaction_match_reference() {
        use crate::integrity::LtHash;

        // 1. Direct parity check on reduce_verified_lthash vs sequential LtHash::insert_kv.
        let n = super::PARALLEL_COMPACT_ITEMS + 257;
        let mut raw_buf = Vec::new();
        let mut verified = Vec::with_capacity(n);
        let mut exp_in = LtHash::zero();
        let mut exp_out = LtHash::zero();
        for i in 0..n {
            let mem_id = MemoryId::from_le_bytes((i as u128 + 1).to_le_bytes());
            let raw = format!("payload-{i:05}-abcdefghijklmnopqrstuvwxyz").into_bytes();
            let ok = i != 1234;
            let off = raw_buf.len();
            raw_buf.extend_from_slice(&raw);
            verified.push((mem_id, off, raw.len() as u32, ok));
            exp_in.insert_kv(&mem_id.to_le_bytes(), &raw);
            if ok {
                exp_out.insert_kv(&mem_id.to_le_bytes(), &raw);
            }
        }
        let (got_in, got_out) = WalEngine::<SimBackend>::reduce_verified_lthash(&verified, &raw_buf);
        assert_eq!(got_in, exp_in);
        assert_eq!(got_out, exp_out);
        assert_ne!(got_in, got_out);

        // 2. End-to-end single-lane compaction hitting parallel parity/verify/LtHash paths.
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 1,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 4 * 1024 * 1024,
        };
        let sim = Arc::new(SimBackend::new(1));
        let wal = WalEngine::new(Arc::clone(&sim), cfg);
        let mut expected = Vec::with_capacity(n);
        for i in 0..n {
            let k = format!("kv:{i:06}").into_bytes();
            let v = compressible_payload("par-lane", i);
            let (id, _) = wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            expected.push((id, k, v));
        }
        let pre = wal.sync_all().unwrap();
        let stats = wal
            .compact_cold_records_verified(Some(&codec), None)
            .unwrap();
        assert_eq!(stats.compressed_records, n);
        assert_eq!(stats.in_lthash, stats.out_lthash);
        let post = wal.durable_frontier();
        assert!(post.lane_lsns[0] > pre.lane_lsns[0]);

        let crashed = sim.crash_and_reboot(0xBEEF);
        assert!(crashed.inject_durable_sector_tear(0, 0, 0, false));
        let rec = WalEngine::recover(&crashed, 1, 4 * 1024 * 1024, true).unwrap();
        assert_eq!(rec.frames_healed_by_parity, 1);
        for (_, k, v) in &expected {
            let e = rec.state.live_keys.get(k).unwrap();
            let (_, bytes, comp) = rec
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .unwrap();
            assert!(comp);
            assert_eq!(codec.decode(bytes).unwrap(), *v);
        }
    }

    #[test]
    fn foreground_inplace_overwrite_and_field_transitions_preserve_state_and_recovery() {
        let cfg = WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 64 * 1024,
        };
        let sim = Arc::new(SimBackend::new(2));
        let wal = WalEngine::new(Arc::clone(&sim), cfg);

        let k = b"kv:inplace".to_vec();
        let (_, t1) = wal.put(0, b"kv:", &k, b"v1", Some(1), None).unwrap();
        let (_, t2) = wal.put(0, b"kv:", &k, b"v2", Some(2), Some(b"short")).unwrap();
        let (_, t3) = wal.put(0, b"kv:", &k, b"v3", Some(3), Some(b"longer-field")).unwrap();
        let (_, t4) = wal.put(0, b"kv:", &k, b"v4", Some(4), Some(b"s")).unwrap();
        let (id5, t5) = wal.put(0, b"kv:", &k, b"v5", Some(5), None).unwrap();
        assert!(t1 < t2 && t2 < t3 && t3 < t4 && t4 < t5);
        assert_eq!(wal.total_live_count(), 1);

        let td = wal.delete(0, b"kv:", &k, id5, Some(b"tomb")).unwrap();
        assert!(t5 < td);
        assert_eq!(wal.total_live_count(), 0);

        let (id6, t6) = wal.put(0, b"kv:", &k, b"v6-reborn", Some(6), Some(b"meta")).unwrap();
        assert!(td < t6);
        assert_eq!(wal.total_live_count(), 1);
        wal.flush_and_sync_lane(0).unwrap();

        let rec = WalEngine::recover(&sim.crash_and_reboot(0x5A5A), 2, 64 * 1024, true).unwrap();
        let e = rec.state.live_keys.get(&k).unwrap();
        assert!(!e.is_delete);
        assert_eq!(e.field.as_deref(), Some(b"meta".as_slice()));
        assert_eq!(e.rank_metric, Some(6));
        let (mid, bytes, comp) = rec
            .state
            .manifold
            .get_at_locator(e.locator.arena_id(), e.locator.offset())
            .unwrap();
        assert_eq!(mid, id6);
        assert!(!comp);
        assert_eq!(bytes, b"v6-reborn");
    }

    struct ExtentSimInner {
        cold_meta: Vec<Option<ColdExtentMeta>>,
        cold_data: Vec<Vec<[u8; FRAME_SIZE]>>,
        cold_parity: Vec<Vec<[u8; FRAME_SIZE]>>,
        sealed_data: Vec<Option<Vec<[u8; FRAME_SIZE]>>>,
        sealed_parity: Vec<Option<Vec<[u8; FRAME_SIZE]>>>,
        hot_truncate_suppressed: bool,
        fail_delta_lane: Option<u16>,
        delta_commits: usize,
        gc_replaces: usize,
        cold_bytes_written: usize,
    }

    struct ExtentSimBackend {
        hot: Arc<SimBackend>,
        inner: Mutex<ExtentSimInner>,
    }

    impl ExtentSimBackend {
        fn new(num_lanes: usize) -> Self {
            Self {
                hot: Arc::new(SimBackend::new(num_lanes)),
                inner: Mutex::new(ExtentSimInner {
                    cold_meta: vec![None; num_lanes],
                    cold_data: vec![Vec::new(); num_lanes],
                    cold_parity: vec![Vec::new(); num_lanes],
                    sealed_data: vec![None; num_lanes],
                    sealed_parity: vec![None; num_lanes],
                    hot_truncate_suppressed: false,
                    fail_delta_lane: None,
                    delta_commits: 0,
                    gc_replaces: 0,
                    cold_bytes_written: 0,
                }),
            }
        }

        fn clone_disk_after_crash(&self, seed: u64) -> Self {
            let g = self.inner.lock().unwrap();
            let mut cold_data = g.cold_data.clone();
            let mut cold_parity = g.cold_parity.clone();
            for (l, meta_opt) in g.cold_meta.iter().enumerate() {
                if let Some(m) = meta_opt {
                    cold_data[l].truncate(m.data_frames as usize);
                    cold_parity[l].truncate(m.parity_frames as usize);
                } else {
                    cold_data[l].clear();
                    cold_parity[l].clear();
                }
            }
            Self {
                hot: Arc::new(self.hot.crash_and_reboot(seed)),
                inner: Mutex::new(ExtentSimInner {
                    cold_meta: g.cold_meta.clone(),
                    cold_data,
                    cold_parity,
                    sealed_data: g.sealed_data.clone(),
                    sealed_parity: g.sealed_parity.clone(),
                    hot_truncate_suppressed: false,
                    fail_delta_lane: None,
                    delta_commits: 0,
                    gc_replaces: 0,
                    cold_bytes_written: 0,
                }),
            }
        }

        fn reset_stats(&self) {
            let mut g = self.inner.lock().unwrap();
            g.delta_commits = 0;
            g.gc_replaces = 0;
            g.cold_bytes_written = 0;
        }
    }

    impl StorageBackend for ExtentSimBackend {
        fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
            self.hot.write_frame(lane_id, frame_idx, frame)
        }
        fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
            self.hot.fdatasync_lane(lane_id)
        }
        fn read_frame(&self, lane_id: u16, frame_idx: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            self.hot.read_frame(lane_id, frame_idx, out)
        }
        fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
            self.hot.lane_frame_count(lane_id)
        }
        fn write_parity_frame(&self, lane_id: u16, stripe_id: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
            self.hot.write_parity_frame(lane_id, stripe_id, frame)
        }
        fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
            self.hot.fdatasync_parity(lane_id)
        }
        fn read_parity_frame(&self, lane_id: u16, stripe_id: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            self.hot.read_parity_frame(lane_id, stripe_id, out)
        }
        fn truncate_lane(&self, lane_id: u16, data_frames: u64, parity_frames: u64) -> io::Result<()> {
            self.hot.truncate_lane(lane_id, data_frames, parity_frames)
        }
        fn supports_cold_extents(&self) -> bool {
            true
        }
        fn read_cold_extent_meta(&self, lane_id: u16) -> io::Result<Option<ColdExtentMeta>> {
            Ok(self.inner.lock().unwrap().cold_meta[lane_id as usize])
        }
        fn read_cold_frame(&self, lane_id: u16, frame_idx: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            let g = self.inner.lock().unwrap();
            let Some(meta) = g.cold_meta[lane_id as usize] else {
                return Ok(false);
            };
            if frame_idx >= meta.data_frames {
                return Ok(false);
            }
            if let Some(f) = g.cold_data[lane_id as usize].get(frame_idx as usize) {
                *out = *f;
                return Ok(true);
            }
            Ok(false)
        }
        fn read_cold_parity_frame(&self, lane_id: u16, stripe_id: u64, out: &mut [u8; FRAME_SIZE]) -> io::Result<bool> {
            let g = self.inner.lock().unwrap();
            let Some(meta) = g.cold_meta[lane_id as usize] else {
                return Ok(false);
            };
            if !meta.data_frames.is_multiple_of(super::PARITY_STRIPE_K as u64)
                && stripe_id == meta.data_frames / super::PARITY_STRIPE_K as u64
                && let Some(tp) = meta.tail_parity
            {
                *out = tp;
                return Ok(true);
            }
            if stripe_id >= meta.parity_frames {
                return Ok(false);
            }
            if let Some(f) = g.cold_parity[lane_id as usize].get(stripe_id as usize) {
                *out = *f;
                return Ok(true);
            }
            Ok(false)
        }
        fn write_cold_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            let d = &mut g.cold_data[lane_id as usize];
            if frame_idx as usize >= d.len() {
                d.resize(frame_idx as usize + 1, [0u8; FRAME_SIZE]);
            }
            d[frame_idx as usize] = *frame;
            Ok(())
        }
        fn truncate_cold_extent(&self, lane_id: u16, data_frames: u64, parity_frames: u64) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            g.cold_data[lane_id as usize].truncate(data_frames as usize);
            g.cold_parity[lane_id as usize].truncate(parity_frames as usize);
            Ok(())
        }
        fn commit_cold_delta(
            &self,
            lane_id: u16,
            base_data_frames: u64,
            delta_data_frames: &[[u8; FRAME_SIZE]],
            delta_parity_start_stripe: u64,
            delta_parity_frames: &[[u8; FRAME_SIZE]],
            new_meta: &ColdExtentMeta,
        ) -> io::Result<()> {
            let suppress = {
                let mut g = self.inner.lock().unwrap();
                if g.fail_delta_lane == Some(lane_id) {
                    return Err(io::Error::other(format!("injected delta failure on lane {lane_id}")));
                }
                let idx = lane_id as usize;
                assert_eq!(g.cold_meta[idx].unwrap().data_frames, base_data_frames);
                g.cold_data[idx].truncate(base_data_frames as usize);
                g.cold_data[idx].extend_from_slice(delta_data_frames);
                let p = &mut g.cold_parity[idx];
                let end_s = delta_parity_start_stripe as usize + delta_parity_frames.len();
                if p.len() < end_s {
                    p.resize(end_s, [0u8; FRAME_SIZE]);
                }
                p[delta_parity_start_stripe as usize..end_s].copy_from_slice(delta_parity_frames);
                g.cold_meta[idx] = Some(*new_meta);
                g.delta_commits += 1;
                g.cold_bytes_written +=
                    (delta_data_frames.len() + delta_parity_frames.len()) * FRAME_SIZE;
                g.hot_truncate_suppressed
            };
            if !suppress {
                self.hot.truncate_lane(lane_id, 0, 0)?;
            }
            Ok(())
        }
        fn replace_cold_extent_atomic(
            &self,
            lane_id: u16,
            data_frames: &[[u8; FRAME_SIZE]],
            parity_frames: &[[u8; FRAME_SIZE]],
            new_meta: &ColdExtentMeta,
        ) -> io::Result<()> {
            let suppress = {
                let mut g = self.inner.lock().unwrap();
                let idx = lane_id as usize;
                g.cold_data[idx] = data_frames.to_vec();
                g.cold_parity[idx] = parity_frames.to_vec();
                g.cold_meta[idx] = Some(*new_meta);
                g.gc_replaces += 1;
                g.cold_bytes_written += (data_frames.len() + parity_frames.len()) * FRAME_SIZE;
                g.hot_truncate_suppressed
            };
            if !suppress {
                self.hot.truncate_lane(lane_id, 0, 0)?;
            }
            Ok(())
        }
        fn supports_hot_rotation(&self) -> bool {
            true
        }
        fn has_sealed_hot_segment(&self, lane_id: u16) -> io::Result<bool> {
            Ok(self.inner.lock().unwrap().sealed_data[lane_id as usize].is_some())
        }
        fn rotate_hot_lane(&self, lane_id: u16) -> io::Result<()> {
            let idx = lane_id as usize;
            let count = self.hot.lane_frame_count(lane_id)?;
            let data = self.hot.read_frames_batch(lane_id, 0, count as usize)?;
            let num_par = count.div_ceil(super::PARITY_STRIPE_K as u64);
            let mut par = Vec::with_capacity(num_par as usize);
            for sid in 0..num_par {
                let mut p = [0u8; FRAME_SIZE];
                if self.hot.read_parity_frame(lane_id, sid, &mut p)? {
                    par.push(p);
                } else {
                    break;
                }
            }
            let mut g = self.inner.lock().unwrap();
            if g.sealed_data[idx].is_some() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, "sealed exists"));
            }
            g.sealed_data[idx] = Some(data);
            g.sealed_parity[idx] = Some(par);
            drop(g);
            self.hot.truncate_lane(lane_id, 0, 0)
        }
        fn sealed_frame_count(&self, lane_id: u16) -> io::Result<u64> {
            Ok(self.inner.lock().unwrap().sealed_data[lane_id as usize]
                .as_ref()
                .map_or(0, |v| v.len() as u64))
        }
        fn read_sealed_frames_batch(
            &self,
            lane_id: u16,
            start_idx: u64,
            count: usize,
        ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
            let g = self.inner.lock().unwrap();
            let Some(v) = g.sealed_data[lane_id as usize].as_ref() else {
                return Ok(Vec::new());
            };
            let s = start_idx as usize;
            if s >= v.len() {
                return Ok(Vec::new());
            }
            let e = s.saturating_add(count).min(v.len());
            Ok(v[s..e].to_vec())
        }
        fn read_sealed_parity_frame(
            &self,
            lane_id: u16,
            stripe_id: u64,
            out: &mut [u8; FRAME_SIZE],
        ) -> io::Result<bool> {
            let g = self.inner.lock().unwrap();
            let Some(v) = g.sealed_parity[lane_id as usize].as_ref() else {
                return Ok(false);
            };
            if let Some(f) = v.get(stripe_id as usize) {
                *out = *f;
                return Ok(true);
            }
            Ok(false)
        }
        fn write_sealed_frame(
            &self,
            lane_id: u16,
            frame_idx: u64,
            frame: &[u8; FRAME_SIZE],
        ) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            if let Some(v) = g.sealed_data[lane_id as usize].as_mut()
                && let Some(slot) = v.get_mut(frame_idx as usize)
            {
                *slot = *frame;
            }
            Ok(())
        }
        fn retire_sealed_hot_segment(&self, lane_id: u16) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            if !g.hot_truncate_suppressed {
                g.sealed_data[lane_id as usize] = None;
                g.sealed_parity[lane_id as usize] = None;
            }
            Ok(())
        }
        fn commit_cold_delta_no_truncate(
            &self,
            lane_id: u16,
            base_data_frames: u64,
            delta_data_frames: &[[u8; FRAME_SIZE]],
            delta_parity_start_stripe: u64,
            delta_parity_frames: &[[u8; FRAME_SIZE]],
            new_meta: &ColdExtentMeta,
        ) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            if g.fail_delta_lane == Some(lane_id) {
                return Err(io::Error::other(format!("injected delta failure on lane {lane_id}")));
            }
            let idx = lane_id as usize;
            assert_eq!(g.cold_meta[idx].unwrap().data_frames, base_data_frames);
            g.cold_data[idx].truncate(base_data_frames as usize);
            g.cold_data[idx].extend_from_slice(delta_data_frames);
            let p = &mut g.cold_parity[idx];
            let end_s = delta_parity_start_stripe as usize + delta_parity_frames.len();
            if p.len() < end_s {
                p.resize(end_s, [0u8; FRAME_SIZE]);
            }
            p[delta_parity_start_stripe as usize..end_s].copy_from_slice(delta_parity_frames);
            g.cold_meta[idx] = Some(*new_meta);
            g.delta_commits += 1;
            g.cold_bytes_written +=
                (delta_data_frames.len() + delta_parity_frames.len()) * FRAME_SIZE;
            Ok(())
        }
        fn replace_cold_extent_atomic_no_truncate(
            &self,
            lane_id: u16,
            data_frames: &[[u8; FRAME_SIZE]],
            parity_frames: &[[u8; FRAME_SIZE]],
            new_meta: &ColdExtentMeta,
        ) -> io::Result<()> {
            let mut g = self.inner.lock().unwrap();
            let idx = lane_id as usize;
            g.cold_data[idx] = data_frames.to_vec();
            g.cold_parity[idx] = parity_frames.to_vec();
            g.cold_meta[idx] = Some(*new_meta);
            g.gc_replaces += 1;
            g.cold_bytes_written += (data_frames.len() + parity_frames.len()) * FRAME_SIZE;
            Ok(())
        }
    }

    #[test]
    fn cold_extent_delta_reuse_cuts_write_amp_and_triggers_staggered_gc() {
        let codec = train_test_codec();
        let num_lanes = 4usize;
        let keys_per_lane = 400usize;
        let cfg = WalConfig {
            num_lanes,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 256 * 1024,
        };
        let backend = Arc::new(ExtentSimBackend::new(num_lanes));
        let wal = WalEngine::new(Arc::clone(&backend), cfg);

        let mut expected = std::collections::BTreeMap::new();
        for lane in 0..num_lanes {
            for i in 0..keys_per_lane {
                let k = format!("kv:l{lane}:k{i:04}").into_bytes();
                let v = compressible_payload("base", lane * 1000 + i);
                wal.put(lane as u16, b"kv:", &k, &v, None, None).unwrap();
                expected.insert(k, v);
            }
        }
        wal.sync_all().unwrap();

        // Epoch 0: full base extent write on every lane.
        let s0 = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
        assert_eq!(s0.compressed_records, num_lanes * keys_per_lane);
        assert_eq!(s0.in_lthash, s0.out_lthash);
        let base_bytes = {
            let g = backend.inner.lock().unwrap();
            assert_eq!(g.gc_replaces, num_lanes);
            assert_eq!(g.delta_commits, 0);
            g.cold_bytes_written
        };

        // Run 14 epochs overwriting 10% of keys per lane each epoch.
        let mut delta_epoch_bytes = Vec::new();
        let mut total_delta_commits = 0usize;
        let mut total_gc_replaces = 0usize;
        for epoch in 1..=14usize {
            backend.reset_stats();
            for lane in 0..num_lanes {
                for j in 0..(keys_per_lane / 10) {
                    let i = (epoch * 37 + j * 11) % keys_per_lane;
                    let k = format!("kv:l{lane}:k{i:04}").into_bytes();
                    let v = compressible_payload(&format!("ep{epoch}"), lane * 1000 + i);
                    wal.put(lane as u16, b"kv:", &k, &v, None, None).unwrap();
                    expected.insert(k, v);
                }
            }
            wal.sync_all().unwrap();
            let stats = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
            assert_eq!(stats.compressed_records, num_lanes * (keys_per_lane / 10));
            assert_eq!(stats.in_lthash, stats.out_lthash);
            let g = backend.inner.lock().unwrap();
            if g.gc_replaces == 0 {
                delta_epoch_bytes.push(g.cold_bytes_written);
            }
            total_delta_commits += g.delta_commits;
            total_gc_replaces += g.gc_replaces;
        }
        assert!(total_delta_commits > 0, "expected delta commits on cold extents");
        assert!(total_gc_replaces > 0, "expected staggered major GC to fire");
        assert!(!delta_epoch_bytes.is_empty());
        let avg_delta_bytes =
            delta_epoch_bytes.iter().sum::<usize>() / delta_epoch_bytes.len();
        assert!(
            avg_delta_bytes * 4 < base_bytes,
            "delta epoch avg ({avg_delta_bytes}B) must be < 25% of base ({base_bytes}B)"
        );

        // Crash & recover: every single key must match its latest overwritten value.
        let crashed = backend.clone_disk_after_crash(0xD17A);
        let rec = WalEngine::recover(&crashed, num_lanes, 256 * 1024, true).unwrap();
        for (k, v) in &expected {
            let e = rec.state.live_keys.get(k).unwrap();
            assert!(!e.is_delete);
            let (_, got, comp) = rec
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .unwrap();
            let decoded = if comp {
                codec.decode(got).unwrap()
            } else {
                got.to_vec()
            };
            assert_eq!(&decoded, v, "mismatch for key {k:?}");
        }
    }

    #[test]
    fn cold_extent_crash_mid_delta_parity_healing_and_post_flip_before_hot_truncate() {
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 256 * 1024,
        };
        let backend = Arc::new(ExtentSimBackend::new(2));
        let wal = WalEngine::new(Arc::clone(&backend), cfg);

        // Put enough records on lane 0 so base extent is > 1 stripe and test unaligned boundary.
        let mut expected = std::collections::BTreeMap::new();
        for i in 0..80usize {
            let k = format!("kv:p:{i:04}").into_bytes();
            let v = compressible_payload("init-parity", i);
            wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            expected.insert(k, v);
        }
        wal.sync_all().unwrap();
        let s0 = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
        assert_eq!(s0.compressed_records, 80);
        assert_eq!(s0.in_lthash, s0.out_lthash);

        // Overwrite 2 keys and inject a delta failure (hot WAL stays intact).
        let k0 = b"kv:p:0000".to_vec();
        let v0 = compressible_payload("delta-fail", 0);
        wal.put(0, b"kv:", &k0, &v0, None, None).unwrap();
        expected.insert(k0.clone(), v0);
        wal.sync_all().unwrap();

        backend.inner.lock().unwrap().fail_delta_lane = Some(0);
        assert!(wal.compact_cold_records_verified(Some(&codec), None).is_err());
        backend.inner.lock().unwrap().fail_delta_lane = None;

        // Retry delta commit with hot truncate suppressed to simulate crash right
        // AFTER `.ext` superblock flip and BEFORE hot `.log` truncate.
        backend.inner.lock().unwrap().hot_truncate_suppressed = true;
        let s1 = wal.compact_cold_records_verified(Some(&codec), None).unwrap();
        assert_eq!(s1.compressed_records, 1);
        assert_eq!(s1.in_lthash, s1.out_lthash);
        assert_eq!(backend.inner.lock().unwrap().delta_commits, 1);

        // Also simulate a corrupt frame in the committed cold extent (healed by parity!)
        // plus an uncommitted tail frame appended past `meta.data_frames`.
        let pre_meta = backend.read_cold_extent_meta(0).unwrap().unwrap();
        {
            let mut g = backend.inner.lock().unwrap();
            let last_idx = pre_meta.data_frames as usize - 1;
            g.cold_data[0][last_idx].fill(0xDE);
            g.cold_data[0].push([0xBA; FRAME_SIZE]);
        }
        // Corrupt the `.par` slot for the boundary stripe if unaligned: `read_cold_parity_frame`
        // must serve durable `tail_parity` from `.ext` instead!
        if !pre_meta.data_frames.is_multiple_of(super::PARITY_STRIPE_K as u64) {
            let mut g = backend.inner.lock().unwrap();
            let bs = (pre_meta.data_frames / super::PARITY_STRIPE_K as u64) as usize;
            g.cold_parity[0][bs].fill(0xEE);
        }

        let crashed = Arc::new(backend.clone_disk_after_crash(0xC01D));
        let rec = WalEngine::recover(crashed.as_ref(), 2, 256 * 1024, true).unwrap();
        assert!(rec.frames_healed_by_parity >= 1);
        assert_eq!(rec.repaired_cold_frames.len(), 1);
        // Equal-stamp tie between cold (compressed) and un-truncated hot (raw) must pick compressed.
        let e0 = rec.state.live_keys.get(&k0).unwrap();
        let (_, b0, comp0) = rec
            .state
            .manifold
            .get_at_locator(e0.locator.arena_id(), e0.locator.offset())
            .unwrap();
        assert!(comp0, "cold compressed record must win equal-stamp tie");
        assert_eq!(codec.decode(b0).unwrap(), expected[&k0]);

        // Reopen with try_from_recovered (persists repaired frame + trims uncommitted tail),
        // then verify tokens remain strictly monotonic and all keys are intact.
        let wal2 = WalEngine::try_from_recovered(Arc::clone(&crashed), cfg, rec).unwrap();
        let old_d = wal2.durable_frontier().lane_lsns[0];
        let (_, tok_new) = wal2
            .put(0, b"kv:", b"kv:after-reopen", b"fresh", None, None)
            .unwrap();
        assert!(tok_new.lsn > old_d);
        wal2.sync_all().unwrap();
        assert!(wal2.is_durable(tok_new));
    }

    #[test]
    fn cold_extent_cross_lane_delete_and_major_gc_no_resurrection() {
        let codec = train_test_codec();
        let cfg = WalConfig {
            num_lanes: 2,
            enable_parity: true,
            bg_flush_interval: Duration::from_millis(10),
            arena_capacity: 256 * 1024,
        };
        let backend = Arc::new(ExtentSimBackend::new(2));
        let wal = WalEngine::new(Arc::clone(&backend), cfg);

        let victim = b"kv:victim".to_vec();
        let mut live = Vec::new();
        for i in 0..20usize {
            let k = format!("kv:keep:{i:02}").into_bytes();
            let v = compressible_payload("survive", i);
            wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            live.push((k, v));
        }
        let (_id0, _) = wal.put(0, b"kv:", &victim, &compressible_payload("v0", 0), None, None).unwrap();
        let (id1, _) = wal.put(1, b"kv:", &victim, &compressible_payload("v1", 1), None, None).unwrap();
        wal.sync_all().unwrap();
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        // Cross-lane delete followed by delta compaction on lane 0 & 1, then reopen.
        wal.delete(1, b"kv:", &victim, id1, None).unwrap();
        for (i, slot) in live.iter_mut().enumerate().take(2) {
            let k = format!("kv:keep:{i:02}").into_bytes();
            let v = compressible_payload("delta-upd", i);
            wal.put(0, b"kv:", &k, &v, None, None).unwrap();
            wal.put(1, b"kv:", &format!("kv:l1:{i}").into_bytes(), &v, None, None).unwrap();
            slot.1 = v;
        }
        wal.sync_all().unwrap();
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        let crashed1 = Arc::new(backend.clone_disk_after_crash(0xDE10));
        let rec1 = WalEngine::recover(crashed1.as_ref(), 2, 256 * 1024, true).unwrap();
        assert!(rec1.state.live_keys.get(&victim).is_none_or(|e| e.is_delete));

        // Reopen, force enough overwrites on lane 0 to trigger major GC, crash, and re-verify.
        let wal2 = WalEngine::try_from_recovered(Arc::clone(&crashed1), cfg, rec1).unwrap();
        for round in 0..14usize {
            for (i, slot) in live.iter_mut().enumerate().take(6) {
                let k = format!("kv:keep:{i:02}").into_bytes();
                let v = compressible_payload(&format!("gc-r{round}"), i);
                wal2.put(0, b"kv:", &k, &v, None, None).unwrap();
                slot.1 = v;
            }
            wal2.sync_all().unwrap();
            wal2.compact_cold_records_verified(Some(&codec), None).unwrap();
        }
        assert!(crashed1.inner.lock().unwrap().gc_replaces >= 1);

        let crashed2 = Arc::new(crashed1.clone_disk_after_crash(0xDE11));
        let rec2 = WalEngine::recover(crashed2.as_ref(), 2, 256 * 1024, true).unwrap();
        assert!(
            rec2.state.live_keys.get(&victim).is_none_or(|e| e.is_delete),
            "deleted key resurrected after delta + reopen + major GC!"
        );
        for (k, v) in &live {
            let e = rec2.state.live_keys.get(k).unwrap();
            assert!(!e.is_delete);
            let (_, got, comp) = rec2
                .state
                .manifold
                .get_at_locator(e.locator.arena_id(), e.locator.offset())
                .unwrap();
            let dec = if comp {
                codec.decode(got).unwrap()
            } else {
                got.to_vec()
            };
            assert_eq!(&dec, v);
        }
    }

    #[test]
    fn cold_extent_delta_verifier_unaligned_parallel_and_fault_rejection() {
        let lane_id = 3u16;
        let base_idx = 5u64; // unaligned: 5 % 4 == 1 partial frame prefix
        let old_lsn = 500u64;
        let partial = vec![[0x33; FRAME_SIZE]];
        let mut builder = super::CompactedFrameBuilder::new();
        for i in 0..1500usize {
            let k = format!("kv:d:{i:04}").into_bytes();
            let v = vec![b'z'; 400];
            builder.push_slices(
                WalOp::Put,
                HlcStamp::new(100 + i as u64, lane_id),
                MemoryId::mint(1, lane_id as u32, (i as u64) * 512, 400, i as u32),
                None,
                None,
                b"kv:",
                &k,
                None,
                &v,
                false,
            );
        }
        let (mut frames, metas, count) = builder.finish();
        assert!(frames.len() >= super::PARALLEL_VERIFY_FRAMES);
        let init_chain = 0x1234_5678_9ABC_DEF0u64;
        let (end_chain, _, _) = WalEngine::<SimBackend>::finalize_compacted_lane_frames_from(
            lane_id,
            old_lsn,
            init_chain,
            base_idx,
            &mut frames,
            &metas,
        )
        .unwrap();
        let parity = WalEngine::<SimBackend>::encode_delta_parity_frames(base_idx, &partial, &frames);
        WalEngine::<SimBackend>::verify_compacted_lane_image_from(
            lane_id,
            old_lsn,
            init_chain,
            base_idx,
            &partial,
            count,
            &frames,
            &parity,
            end_chain,
            true,
        )
        .unwrap();

        // Corrupt boundary partial prefix -> parity check MUST fail.
        let mut bad_partial = partial.clone();
        bad_partial[0][10] ^= 0xFF;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image_from(
                lane_id,
                old_lsn,
                init_chain,
                base_idx,
                &bad_partial,
                count,
                &frames,
                &parity,
                end_chain,
                true,
            )
            .is_err()
        );

        // Corrupt a data frame in a later parallel chunk -> MUST fail.
        let mut bad_frames = frames.clone();
        bad_frames[100][60] ^= 0x01;
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image_from(
                lane_id,
                old_lsn,
                init_chain,
                base_idx,
                &partial,
                count,
                &bad_frames,
                &parity,
                end_chain,
                true,
            )
            .is_err()
        );

        // Wrong stripe_id / base_idx -> MUST fail.
        assert!(
            WalEngine::<SimBackend>::verify_compacted_lane_image_from(
                lane_id,
                old_lsn,
                init_chain,
                base_idx + 1,
                &[[0x33; FRAME_SIZE]; 2],
                count,
                &frames,
                &parity,
                end_chain,
                true,
            )
            .is_err()
        );
    }
}

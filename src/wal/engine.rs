//! A1a + A1c — Multi-Lane WAL Engine with Light-Cone Commit (`DurabilityToken`,
//! `CausalTokenVec`, `durable_frontier`, `wait_durable`, `output_gate`),
//! double-buffered lock-free background flushing, wired directly to
//! `ValueManifold` and `CrystalRegistry`, with `GF(2^8)` torn-sector parity
//! self-healing on recovery.

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::algebra::{CoreHlc, HlcStamp, JoinSemilattice, ValueLocator};
use crate::compress::LangCodec;
use crate::crystal::{BaseEntry, CrystalRegistry, CrystalWrite};
use crate::integrity::LtHash;
use crate::manifold::{DedupManifold, MemoryId, ValueManifold};
use crate::simd::gf256::{ldc_encode_parity, ldc_reconstruct_stripe};
use crate::wal::backend::StorageBackend;
use crate::wal::frame::{
    DecodedFramePayload, FLAG_DATA, FLAG_LARGE_CONT, FLAG_LARGE_START, FRAME_MAX_PAYLOAD,
    FRAME_SIZE, LARGE_CHUNK_HEADER_LEN, LARGE_CHUNK_MAX_DATA, PARITY_STRIPE_K, WalOp, WalRecord,
    chain_hash, decode_frame, encode_frame_with_flags,
};

/// Maximum lanes tracked in a fixed-size stack `CausalTokenVec`.
pub const MAX_CAUSAL_LANES: usize = 16;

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
    pub lsns: [u64; MAX_CAUSAL_LANES],
}

impl CausalTokenVec {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            lsns: [0u64; MAX_CAUSAL_LANES],
        }
    }

    #[inline]
    pub const fn from_token(token: DurabilityToken) -> Self {
        let mut lsns = [0u64; MAX_CAUSAL_LANES];
        let idx = token.lane_id as usize;
        if idx < MAX_CAUSAL_LANES {
            lsns[idx] = token.lsn;
        }
        Self { lsns }
    }

    #[inline]
    pub fn record_token(&mut self, token: DurabilityToken) {
        let idx = token.lane_id as usize;
        debug_assert!(idx < MAX_CAUSAL_LANES);
        if idx < MAX_CAUSAL_LANES && token.lsn > self.lsns[idx] {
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
        let mut out = [0u64; MAX_CAUSAL_LANES];
        for i in 0..MAX_CAUSAL_LANES {
            out[i] = self.lsns[i].max(other.lsns[i]);
        }
        Self { lsns: out }
    }

    #[inline]
    fn join_assign(&mut self, other: &Self) {
        for i in 0..MAX_CAUSAL_LANES {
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

#[repr(C, align(64))]
struct LaneDurability {
    durable_lsn: AtomicU64,
    last_fsync_done_ns: AtomicU64,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

impl LaneDurability {
    fn new() -> Self {
        Self {
            durable_lsn: AtomicU64::new(0),
            last_fsync_done_ns: AtomicU64::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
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

/// Foreground double-buffered append state for a single lane.
///
/// Foreground `put()` ONLY touches this tiny lock (pure RAM append, zero syscalls!).
/// Background flusher swaps out `ready_batches` + `pending_payload` in ~50 ns and
/// performs all framing, `pwrite`, parity encoding, and `fdatasync` under `LaneIoState`.
struct LaneFront {
    lane_id: u16,
    hlc: CoreHlc,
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
            hlc: CoreHlc::new(lane_id),
            next_lsn: 1,
            pending_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            spare_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            pending_records: 0,
            pending_max_stamp: HlcStamp::ZERO,
            buffered_lsn: 0,
            ready_batches: Vec::new(),
        }
    }

    fn seal_pending(&mut self) {
        if self.pending_records == 0 {
            return;
        }
        let mut payload = Vec::with_capacity(FRAME_MAX_PAYLOAD);
        std::mem::swap(&mut payload, &mut self.spare_payload);
        payload.clear();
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

/// The frame that is still filling. Its versions alternate between file positions `base` and
/// `base + 1`, so a torn rewrite can only damage the slot that does not hold the last durable
/// version. Recovery keeps whichever valid copy holds more records.
#[derive(Clone, Copy, Debug)]
struct OpenFrame {
    lsn: u64,
    base: u64,
    latest: u64,
    records: u32,
    hash_after: u64,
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
}

/// Background-only I/O state for a single lane (never touched by foreground `put()`!).
struct LaneIoState {
    /// File position of the next new frame (the open frame's `base` while one is open).
    next_frame_idx: u64,
    /// Chain hash after the last sealed frame (the open frame's `prev_chain_hash`).
    chain_hash: u64,
    open: Option<OpenFrame>,
    stripes: StripeCache,
    /// Parity frames written since the last parity `fdatasync` (parity is synced off the
    /// commit path: it guards against media errors, not against losing acknowledged commits).
    parity_dirty: bool,
}

impl LaneIoState {
    fn new(lane_id: u16) -> Self {
        Self {
            next_frame_idx: 0,
            chain_hash: 0x517C_C1B7_2722_0A95 ^ (lane_id as u64),
            open: None,
            stripes: StripeCache::default(),
            parity_dirty: false,
        }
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

/// In-memory engine state wired directly to the WAL (rebuilt identically on recovery).
pub struct WiredState {
    pub manifold: ValueManifold,
    pub crystals: CrystalRegistry,
    pub live_keys: BTreeMap<Vec<u8>, BaseEntry>,
    pub minted_log: Vec<MintedMeta>,
    pub live_count: usize,
}

/// Result of WAL recovery from durable storage.
pub struct RecoveredState {
    pub state: WiredState,
    pub durable_lsns: Vec<u64>,
    pub lane_chain_hashes: Vec<u64>,
    pub lane_frame_counts: Vec<u64>,
    pub lane_partial_stripes: Vec<Vec<[u8; FRAME_SIZE]>>,
    pub frames_replayed: usize,
    pub records_replayed: usize,
    pub frames_healed_by_parity: usize,
    /// Chain frames that exist only because parity rebuilt them: `(lane, position, frame)`.
    /// `from_recovered` writes them back durably before appending, so the recovered chain never
    /// depends on parity healing succeeding a second time.
    pub repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])>,
}

/// Multi-lane WAL engine implementing Light-Cone Commit (A1a) + `GF(2^8)` parity (A1c).
pub struct WalEngine<B: StorageBackend> {
    backend: Arc<B>,
    config: WalConfig,
    epoch_start: Instant,
    fronts: Vec<Mutex<LaneFront>>,
    io_states: Vec<Mutex<LaneIoState>>,
    durability: Arc<Vec<LaneDurability>>,
    /// Per-lane sharded `ValueManifold` + `CrystalRegistry` + `live_keys` under `RwLock`
    /// so concurrent threads across lanes never contend on a global lock.
    shards: Vec<RwLock<WiredState>>,
    /// Reader-writer barrier between concurrent foreground writes (`read()`) and
    /// cold-tier WAL compaction (`write()`), preventing any write from being dropped
    /// between snapshot and atomic WAL replacement.
    compaction_lock: RwLock<()>,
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
                    live_keys: BTreeMap::new(),
                    minted_log: Vec::new(),
                    live_count: 0,
                })
            })
            .collect();
        Self {
            backend,
            config,
            epoch_start: Instant::now(),
            fronts,
            io_states,
            durability,
            shards,
            compaction_lock: RwLock::new(()),
            stop_flag: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
        }
    }

    /// Constructs a live sharded `WalEngine` seeded with previously recovered durable state
    /// so reopened databases serve all prior records and continue appending seamlessly.
    pub fn from_recovered(backend: Arc<B>, config: WalConfig, recovered: RecoveredState) -> Self {
        assert!(config.num_lanes > 0 && config.num_lanes <= MAX_CAUSAL_LANES);
        // Persist parity-healed chain frames before any append can overwrite a neighbouring slot.
        let mut repaired_lanes: Vec<u16> = Vec::new();
        for (lane, pos, frame) in &recovered.repaired_frames {
            let _ = backend.write_frame(*lane, *pos, frame);
            if !repaired_lanes.contains(lane) {
                repaired_lanes.push(*lane);
            }
        }
        for lane in repaired_lanes {
            let _ = backend.fdatasync_lane(lane);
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
        let io_states = (0..config.num_lanes)
            .map(|i| {
                let mut io_st = LaneIoState::new(i as u16);
                let fc = recovered.lane_frame_counts.get(i).copied().unwrap_or(0);
                io_st.next_frame_idx = fc;
                if let Some(&ch) = recovered.lane_chain_hashes.get(i) {
                    io_st.chain_hash = ch;
                }
                if let Some(partial) = recovered.lane_partial_stripes.get(i) {
                    io_st.stripes.seed(fc - partial.len() as u64, partial);
                }
                // Truncate any corrupt/torn tail frames beyond the last valid frame so
                // future appends maintain strict LSN monotonicity across multi-crash cycles.
                let parity_frames = if config.enable_parity {
                    fc.div_ceil(PARITY_STRIPE_K as u64)
                } else {
                    0
                };
                let _ = backend.truncate_lane(i as u16, fc, parity_frames);
                Mutex::new(io_st)
            })
            .collect();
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
        let mut shard_states: Vec<WiredState> = (0..num_lanes)
            .map(|i| WiredState {
                manifold: ValueManifold::with_shard(
                    i as u32,
                    num_lanes as u32,
                    config.arena_capacity,
                ),
                crystals: CrystalRegistry::new(),
                live_keys: BTreeMap::new(),
                minted_log: Vec::new(),
                live_count: 0,
            })
            .collect();

        // Partition recovered live entries into their owning shards in stamp order.
        let mut entries: Vec<BaseEntry> = recovered
            .state
            .live_keys
            .into_values()
            .filter(|e| !e.is_delete)
            .collect();
        entries.sort_by_key(|e| e.stamp);
        for entry in entries {
            let shard = (entry.locator.arena_id() as usize) % num_lanes;
            if let Some((mem_id, bytes, is_comp)) = recovered
                .state
                .manifold
                .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
            {
                let st = &mut shard_states[shard];
                st.manifold.replay_put_with_id_flagged(mem_id, bytes, is_comp);
                let prefix = infer_prefix_bytes(&entry.key).to_vec();
                st.live_keys.insert(entry.key.clone(), entry.clone());
                st.live_count += 1;
                let live_after = st.live_count;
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
                let WiredState {
                    ref mut crystals,
                    ref live_keys,
                    ..
                } = *st;
                crystals.apply_write(&cw, false, live_after, || {
                    live_keys
                        .values()
                        .filter(|e| e.key.starts_with(&prefix))
                        .cloned()
                        .collect()
                });
            }
        }

        // Seal recovered manifolds so new writes after crash/reopen strictly advance
        // epoch and arena_id and never collide with previously minted MemoryIds.
        if recovered.records_replayed > 0 {
            for st in &mut shard_states {
                st.manifold.seal_after_recovery();
            }
        }

        let shards = shard_states.into_iter().map(RwLock::new).collect();
        Self {
            backend,
            config,
            epoch_start: Instant::now(),
            fronts,
            io_states,
            durability,
            shards,
            compaction_lock: RwLock::new(()),
            stop_flag: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
        }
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
    pub fn with_id_shard<R>(&self, id: MemoryId, f: impl FnOnce(&WiredState) -> R) -> R {
        let shard = (id.arena_id() as usize) % self.config.num_lanes;
        let guard = self.shards[shard].read().unwrap();
        f(&guard)
    }

    /// Sums live key counts across all shards.
    pub fn total_live_count(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().live_count).sum()
    }

    /// Computes the exact logical `LtHash` over all live `(MemoryId, logical_value)`
    /// records across all shards (decoding compressed cold records when `codec` is present).
    pub fn compute_logical_lthash(&self, codec: Option<&LangCodec>) -> LtHash {
        let mut lt = LtHash::zero();
        for shard in &self.shards {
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
                thread::sleep(interval);
            }
        }));
    }

    pub fn stop_background_flusher(&self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.bg_thread.lock().unwrap().take() {
            let _ = handle.join();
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
        self.put_flagged(
            lane_id,
            prefix,
            key,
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
        // Validate record size BEFORE acquiring locks or mutating any shard/index state.
        WalRecord::validate_slices(decay_meta, prefix, key, field, value)?;
        let _compact_guard = self.compaction_lock.read().unwrap();
        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let stamp = {
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            front.hlc.next(now_ns.max(1))
        };

        // 1+2. Apply to shard-local ValueManifold + CrystalRegistry AND append WAL record
        // while holding `shards[lane_id]` write lock (lock order: shards -> fronts;
        // `flush_and_sync_lane` never touches `shards`, so zero deadlock and zero window
        // where a reader can observe a write before it enters the WAL!).
        let (memory_id, token) = {
            let mut st = self.shards[lane_id as usize].write().unwrap();
            let id = st.manifold.put_new_flagged(value, compressed, logical_crc);
            let loc = ValueLocator::new(id.arena_id(), id.offset());
            let existed = st.live_keys.get(key).is_some_and(|e| !e.is_delete);
            let entry = BaseEntry {
                key: key.to_vec(),
                stamp,
                locator: loc,
                is_delete: false,
                rank_metric,
                field: field.map(|f| f.to_vec()),
                decay_meta,
            };
            st.live_keys.insert(key.to_vec(), entry);
            if !existed {
                st.live_count += 1;
            }
            let live_after = st.live_count;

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
                ..
            } = *st;
            crystals.apply_write(&cw, existed, live_after, || {
                live_keys
                    .values()
                    .filter(|e| e.key.starts_with(prefix))
                    .cloned()
                    .collect()
            });

            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let tok = Self::append_slices_front(
                &mut front,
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

    /// Zero-allocation hot path for `KibanOmega::put_new`:
    /// - Bypasses `BTreeMap<Vec<u8>, BaseEntry>` (records compact `Copy` `MintedMeta` in flat `Vec`)
    /// - Updates `ValueManifold` + `CrystalRegistry` (zero-alloc `InlineKey`)
    /// - Serializes `WalRecord` directly from borrowed slices into `LaneFront::pending_payload`
    ///   with **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn put_minted_zero_alloc(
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
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        // Validate record size BEFORE acquiring locks or mutating any shard/index state.
        WalRecord::validate_slices(Some(decay_meta), prefix, key, Some(b"mem"), value)?;
        let _compact_guard = self.compaction_lock.read().unwrap();
        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let (memory_id, token) = {
            let mut st = self.shards[lane_id as usize].write().unwrap();
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let stamp = front.hlc.next(now_ns.max(1));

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
            // Append-only minted insert never retracts keys, so pass 0 for underflow check.
            st.crystals.apply_write(&cw, false, 0, Vec::new);

            let tok = Self::append_slices_front(
                &mut front,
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
        WalRecord::validate_slices(None, prefix, key, field, &[])?;
        let _compact_guard = self.compaction_lock.read().unwrap();
        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let stamp = {
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            front.hlc.next(now_ns.max(1))
        };

        {
            let shard = (memory_id.arena_id() as usize) % self.config.num_lanes;
            let mut st = self.shards[shard].write().unwrap();
            let _ = st.manifold.delete(memory_id);
            let existed = st.live_keys.get(key).is_some_and(|e| !e.is_delete);
            let entry = BaseEntry {
                key: key.to_vec(),
                stamp,
                locator: ValueLocator::NONE,
                is_delete: true,
                rank_metric: None,
                field: field.map(|f| f.to_vec()),
                decay_meta: None,
            };
            st.live_keys.insert(key.to_vec(), entry);
            if existed {
                st.live_count = st.live_count.saturating_sub(1);
            }
            let live_after = st.live_count;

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
                ..
            } = *st;
            crystals.apply_write(&cw, existed, live_after, || {
                live_keys
                    .values()
                    .filter(|e| e.key.starts_with(prefix))
                    .cloned()
                    .collect()
            });
        }

        let rec = WalRecord {
            op: WalOp::Delete,
            stamp,
            memory_id,
            rank_metric: None,
            decay_meta: None,
            prefix: prefix.to_vec(),
            key: key.to_vec(),
            field: field.map(|f| f.to_vec()),
            value: Vec::new(),
            compressed: false,
        };
        let mut front = self.fronts[lane_id as usize].lock().unwrap();
        Ok(Self::append_record_front(&mut front, &rec))
    }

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
    /// a short front lock, then frames, writes and syncs them without blocking foreground `put()`.
    fn flush_lane(&self, lane_id: u16, sync_parity: bool) -> io::Result<u64> {
        // Holding `io_states[lane_id]` serializes flushers of one lane in strict LSN order;
        // a waiter that blocks here joins the next group commit.
        let mut io_st = self.io_states[lane_id as usize].lock().unwrap();
        let dur = &self.durability[lane_id as usize];

        let (batches, synced_lsn) = {
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let already_durable = dur.durable_lsn.load(Ordering::Acquire);
            if front.buffered_lsn <= already_durable && front.ready_batches.is_empty() {
                drop(front);
                if sync_parity && io_st.parity_dirty {
                    self.backend.fdatasync_parity(lane_id)?;
                    io_st.parity_dirty = false;
                }
                return Ok(already_durable);
            }
            let mut batches = std::mem::take(&mut front.ready_batches);
            if token_pos(front.next_lsn, front.pending_records) > already_durable
                && let Some(open) = front.snapshot_open()
            {
                batches.push(open);
            }
            (batches, front.buffered_lsn)
        };

        // Work on a copy of the I/O state and publish it only after `fdatasync` succeeds, so a
        // failed attempt never moves the "latest durable slot" of the open frame.
        let mut next_idx = io_st.next_frame_idx;
        let mut chain = io_st.chain_hash;
        let mut open = io_st.open;
        let mut touched: Vec<u64> = Vec::with_capacity(2);
        let result: io::Result<()> = (|| {
            for batch in &batches {
                if let Some(o) = open
                    && o.lsn != batch.lsn
                {
                    // Defensive: an open frame is always sealed under its own LSN first.
                    chain = o.hash_after;
                    next_idx = o.latest + 1;
                    open = None;
                }
                if let Some(o) = open
                    && batch.sealed
                    && o.records == batch.record_count
                {
                    // Sealing adds nothing the durable copy lacks: finalize it where it is.
                    chain = o.hash_after;
                    next_idx = o.latest + 1;
                    open = None;
                    continue;
                }
                let (base, pos) = match open {
                    Some(o) => (o.base, if o.latest == o.base { o.base + 1 } else { o.base }),
                    None => (next_idx, next_idx),
                };
                let (frame, next_hash) = encode_frame_with_flags(
                    lane_id,
                    batch.flags,
                    batch.lsn,
                    batch.max_stamp,
                    chain,
                    batch.record_count,
                    (pos / PARITY_STRIPE_K as u64) as u32,
                    &batch.payload,
                );
                self.backend.write_frame(lane_id, pos, &frame)?;
                if self.config.enable_parity {
                    let new_id = pos / PARITY_STRIPE_K as u64;
                    // Flush any completed stripe that would be evicted by inserting `new_id`
                    // (StripeCache retains the last 2 stripes).
                    let mut still_touched = Vec::with_capacity(touched.len());
                    for &old_id in &touched {
                        if old_id + 1 < new_id {
                            if let Some(parity) = io_st.stripes.parity(old_id) {
                                self.backend.write_parity_frame(lane_id, old_id, &parity)?;
                            }
                        } else {
                            still_touched.push(old_id);
                        }
                    }
                    touched = still_touched;
                    let id = io_st.stripes.put(pos, &frame);
                    if !touched.contains(&id) {
                        touched.push(id);
                    }
                }
                if batch.sealed {
                    chain = next_hash;
                    // A rewritten frame owns both slots until this flush is durable: the slot not
                    // written now may hold its last durable version, so the next frame skips it.
                    next_idx = if open.is_some() { base + 2 } else { pos + 1 };
                    open = None;
                } else {
                    open = Some(OpenFrame {
                        lsn: batch.lsn,
                        base,
                        latest: pos,
                        records: batch.record_count,
                        hash_after: next_hash,
                    });
                }
            }
            for &id in &touched {
                if let Some(parity) = io_st.stripes.parity(id) {
                    self.backend.write_parity_frame(lane_id, id, &parity)?;
                }
            }
            self.backend.fdatasync_lane(lane_id)
        })();

        if let Err(e) = result {
            // Nothing was published: hand the sealed batches back, in order, ahead of newer ones.
            let mut front = self.fronts[lane_id as usize].lock().unwrap();
            let mut remaining: Vec<ReadyBatch> = batches.into_iter().filter(|b| b.sealed).collect();
            remaining.append(&mut front.ready_batches);
            front.ready_batches = remaining;
            return Err(e);
        }
        io_st.next_frame_idx = next_idx;
        io_st.chain_hash = chain;
        io_st.open = open;
        if !touched.is_empty() {
            io_st.parity_dirty = true;
        }
        if sync_parity && io_st.parity_dirty {
            self.backend.fdatasync_parity(lane_id)?;
            io_st.parity_dirty = false;
        }

        let done_ns = self.epoch_start.elapsed().as_nanos() as u64;
        dur.last_fsync_done_ns.store(done_ns, Ordering::Release);
        {
            let _g = dur.wait_lock.lock().unwrap();
            dur.durable_lsn.fetch_max(synced_lsn, Ordering::Release);
            dur.wait_cv.notify_all();
        }
        Ok(synced_lsn)
    }

    pub fn sync_all(&self) -> io::Result<DurableFrontier> {
        for lane_id in 0..self.config.num_lanes {
            self.flush_and_sync_lane(lane_id as u16)?;
        }
        Ok(self.durable_frontier())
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
        self.durability[token.lane_id as usize]
            .durable_lsn
            .load(Ordering::Acquire)
            >= token.lsn
    }

    pub fn wait_durable(&self, token: DurabilityToken) -> GateWaitStats {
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
            if self.flush_lane_for_commit(token.lane_id).is_err() {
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
        // Exclusive compaction barrier: foreground writers take a shared `read()` guard
        // (zero contention among foreground writers), while compaction holds `write()`
        // across sync -> snapshot -> atomic WAL swap -> state update so zero concurrent
        // writes can ever slip in and be dropped.
        let _compact_guard = self.compaction_lock.write().unwrap();
        let _ = self.sync_all()?;

        let num_lanes = self.config.num_lanes;
        let mut per_lane: Vec<Vec<WalRecord>> = (0..num_lanes).map(|_| Vec::new()).collect();
        let mut compressed_count = 0usize;

        {
            let mut dedup_opt = dedup;
            for shard_idx in 0..num_lanes {
                let mut st = self.shards[shard_idx].write().unwrap();
                let live_entries: Vec<BaseEntry> = st
                    .live_keys
                    .values()
                    .filter(|e| !e.is_delete)
                    .cloned()
                    .collect();

                for entry in live_entries {
                    let Some((mem_id, cur_bytes, was_compressed)) = st
                        .manifold
                        .get_at_locator(entry.locator.arena_id(), entry.locator.offset())
                    else {
                        continue;
                    };
                    let cur_owned = cur_bytes.to_vec();
                    let (final_bytes, is_compressed) = if !was_compressed
                        && let Some(c) = codec
                    {
                        let enc = c.encode(&cur_owned);
                        if enc.len() < cur_owned.len()
                            && st.manifold.overwrite_compressed_in_place(mem_id, &enc)
                        {
                            compressed_count += 1;
                            (enc, true)
                        } else {
                            (cur_owned, false)
                        }
                    } else {
                        (cur_owned, was_compressed)
                    };

                    if let Some(ref mut d) = dedup_opt {
                        let _ = d.put(&final_bytes);
                    }

                    if codec.is_some() {
                        let prefix = infer_prefix_bytes(&entry.key).to_vec();
                        per_lane[shard_idx].push(WalRecord {
                            op: WalOp::Put,
                            stamp: entry.stamp,
                            memory_id: mem_id,
                            rank_metric: entry.rank_metric,
                            decay_meta: entry.decay_meta,
                            prefix,
                            key: entry.key,
                            field: entry.field,
                            value: final_bytes,
                            compressed: is_compressed,
                        });
                    }
                }

                // Also compact all zero-alloc minted records in `st.minted_log`!
                let minted_entries = st.minted_log.clone();
                for meta in minted_entries {
                    let Some((mem_id, cur_bytes, was_compressed)) = st
                        .manifold
                        .get_at_locator(meta.memory_id.arena_id(), meta.memory_id.offset())
                    else {
                        continue;
                    };
                    let cur_owned = cur_bytes.to_vec();
                    let (final_bytes, is_compressed) = if !was_compressed
                        && let Some(c) = codec
                    {
                        let enc = c.encode(&cur_owned);
                        if enc.len() < cur_owned.len()
                            && st.manifold.overwrite_compressed_in_place(mem_id, &enc)
                        {
                            compressed_count += 1;
                            (enc, true)
                        } else {
                            (cur_owned, false)
                        }
                    } else {
                        (cur_owned, was_compressed)
                    };

                    if let Some(ref mut d) = dedup_opt {
                        let _ = d.put(&final_bytes);
                    }

                    if codec.is_some() {
                        let prefix = format_minted_prefix(meta.agent_id);
                        let key = format_minted_key(&prefix, meta.global_seq);
                        per_lane[shard_idx].push(WalRecord {
                            op: WalOp::Put,
                            stamp: meta.stamp,
                            memory_id: mem_id,
                            rank_metric: Some(meta.rank_metric),
                            decay_meta: Some((meta.s0_bits, meta.t0_bits)),
                            prefix: prefix.to_vec(),
                            key: key.to_vec(),
                            field: Some(b"mem".to_vec()),
                            value: final_bytes,
                            compressed: is_compressed,
                        });
                    }
                }
            }
        }

        if compressed_count == 0 {
            return Ok(0);
        }

        // Atomically replace each lane's WAL + GF(2^8) parity files (temp -> fdatasync ->
        // rename -> dir fsync) so a power loss mid-compaction never corrupts the live WAL.
        for (lane_idx, records) in per_lane.into_iter().enumerate() {
            let lane_id = lane_idx as u16;
            let mut io_st = self.io_states[lane_idx].lock().unwrap();
            let mut front = self.fronts[lane_idx].lock().unwrap();
            let dur = &self.durability[lane_idx];

            // Preserve strict LSN / durability-position monotonicity across compaction:
            // compacted frames start strictly after the highest prior frame LSN so
            // `durable_lsn` NEVER resets backward and outstanding tokens remain valid!
            let old_durable = dur.durable_lsn.load(Ordering::Acquire);
            let old_frame_lsn = (old_durable >> REC_SHIFT).max(front.next_lsn.saturating_sub(1));

            let mut new_chain_hash = 0x517C_C1B7_2722_0A95 ^ (lane_id as u64);
            let mut new_stripe_frames: Vec<[u8; FRAME_SIZE]> =
                Vec::with_capacity(PARITY_STRIPE_K);
            let mut new_next_stripe_id = 0u64;
            let mut last_count = 0u32;

            let mut staging_front = LaneFront::new(lane_id);
            staging_front.next_lsn = old_frame_lsn + 1;
            for rec in &records {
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
                    new_next_stripe_id as u32,
                    &batch.payload,
                );
                compacted_data.push(frame);
                new_chain_hash = next_hash;
                last_lsn = batch.lsn;
                last_count = batch.record_count;

                if self.config.enable_parity {
                    new_stripe_frames.push(frame);
                    if new_stripe_frames.len() == PARITY_STRIPE_K {
                        let mut parity = [0u8; FRAME_SIZE];
                        let refs: [&[u8]; PARITY_STRIPE_K] = [
                            new_stripe_frames[0].as_slice(),
                            new_stripe_frames[1].as_slice(),
                            new_stripe_frames[2].as_slice(),
                            new_stripe_frames[3].as_slice(),
                        ];
                        ldc_encode_parity(&refs, &mut parity);
                        compacted_parity.push(parity);
                        new_stripe_frames.clear();
                        new_next_stripe_id += 1;
                    }
                }
            }
            if self.config.enable_parity && !new_stripe_frames.is_empty() {
                let zero_frame = [0u8; FRAME_SIZE];
                let mut refs: [&[u8]; PARITY_STRIPE_K] = [&zero_frame; PARITY_STRIPE_K];
                for (i, f) in new_stripe_frames.iter().enumerate() {
                    refs[i] = f.as_slice();
                }
                let mut parity = [0u8; FRAME_SIZE];
                ldc_encode_parity(&refs, &mut parity);
                compacted_parity.push(parity);
            }

            // Atomic on-disk swap: if this fails, live in-memory & on-disk WAL remain untouched!
            self.backend
                .replace_lane_atomic(lane_id, &compacted_data, &compacted_parity)?;

            io_st.next_frame_idx = compacted_data.len() as u64;
            io_st.chain_hash = new_chain_hash;
            io_st.open = None;
            io_st.parity_dirty = false;
            io_st.stripes.seed(
                new_next_stripe_id * PARITY_STRIPE_K as u64,
                &new_stripe_frames,
            );

            let new_durable = if compacted_data.is_empty() {
                old_durable
            } else {
                token_pos(last_lsn, last_count).max(old_durable)
            };

            front.pending_payload.clear();
            front.pending_records = 0;
            front.pending_max_stamp = HlcStamp::ZERO;
            front.ready_batches.clear();
            front.next_lsn = last_lsn + 1;
            front.buffered_lsn = new_durable;

            dur.durable_lsn.fetch_max(new_durable, Ordering::Release);
            let _g = dur.wait_lock.lock().unwrap();
            dur.wait_cv.notify_all();
        }

        Ok(compressed_count)
    }

    pub fn recover(
        backend: &B,
        num_lanes: usize,
        arena_capacity: usize,
        enable_parity_healing: bool,
    ) -> io::Result<RecoveredState> {
        let mut all_records: Vec<WalRecord> = Vec::new();
        let mut durable_lsns = vec![0u64; num_lanes];
        let mut lane_chain_hashes: Vec<u64> = (0..num_lanes)
            .map(|i| 0x517C_C1B7_2722_0A95 ^ (i as u64))
            .collect();
        let mut lane_frame_counts = vec![0u64; num_lanes];
        let mut lane_partial_stripes: Vec<Vec<[u8; FRAME_SIZE]>> =
            (0..num_lanes).map(|_| Vec::new()).collect();
        let mut frames_replayed = 0usize;
        let mut frames_healed_by_parity = 0usize;
        let mut repaired_frames: Vec<(u16, u64, [u8; FRAME_SIZE])> = Vec::new();

        for (lane_id, lane_durable_lsn) in durable_lsns.iter_mut().enumerate().take(num_lanes) {
            let count = backend.lane_frame_count(lane_id as u16)?;
            if count == 0 {
                continue;
            }
            let mut raw_frames: Vec<[u8; FRAME_SIZE]> = Vec::with_capacity(count as usize);
            let mut decoded: Vec<
                Option<(crate::wal::frame::FrameHeader, DecodedFramePayload)>,
            > = Vec::with_capacity(count as usize);
            let mut healed_pos: Vec<usize> = Vec::new();

            for idx in 0..count {
                let mut buf = [0u8; FRAME_SIZE];
                if !backend.read_frame(lane_id as u16, idx, &mut buf)? {
                    break;
                }
                let dec = decode_frame(&buf);
                raw_frames.push(buf);
                decoded.push(dec);
            }

            if enable_parity_healing {
                let num_stripes = raw_frames.len().div_ceil(PARITY_STRIPE_K);
                let zero_frame = [0u8; FRAME_SIZE];
                for stripe_id in 0..num_stripes {
                    let start = stripe_id * PARITY_STRIPE_K;
                    let end = (start + PARITY_STRIPE_K).min(raw_frames.len());
                    let bad_indices: Vec<usize> = (start..end)
                        .filter(|&i| decoded[i].is_none())
                        .collect();
                    if bad_indices.len() == 1 {
                        let bad_global = bad_indices[0];
                        let bad_local = bad_global - start;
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
                                let g = start + local;
                                if g < raw_frames.len() {
                                    surviving.push((local, raw_frames[g].as_slice()));
                                } else {
                                    surviving.push((local, zero_frame.as_slice()));
                                }
                            }
                            let mut healed = [0u8; FRAME_SIZE];
                            ldc_reconstruct_stripe(bad_local, &surviving, &parity, &mut healed);
                            if let Some(dec) = decode_frame(&healed) {
                                raw_frames[bad_global] = healed;
                                decoded[bad_global] = Some(dec);
                                frames_healed_by_parity += 1;
                                healed_pos.push(bad_global);
                            }
                        }
                    }
                }
            }

            // Walk the hash chain. A frame that was still filling may sit at two adjacent
            // positions (same LSN, same predecessor); the valid copy with more records wins.
            // Multi-frame large records are reassembled across consecutive LSNs and committed
            // atomically only once all chunks up to `total_len` are intact.
            let mut expected_hash = 0x517C_C1B7_2722_0A95 ^ (lane_id as u64);
            let mut expected_lsn: Option<u64> = None;
            let mut pos = 0usize;
            let mut next_pos = 0usize;

            struct LargeReassembly {
                total_len: usize,
                buf: Vec<u8>,
            }
            let mut in_progress: Option<LargeReassembly> = None;
            let mut committed_hash = expected_hash;
            let mut committed_next_pos = 0usize;
            let mut committed_durable_lsn = 0u64;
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
                // A frame sealed by rewriting its base slot leaves an older copy of itself in the
                // next position; the following frame's slots start after it.
                if let Some(exp) = expected_lsn
                    && exp > 1
                    && decoded[pos]
                        .as_ref()
                        .is_some_and(|(h, _)| h.lane_id == lane_id as u16 && h.lsn == exp - 1)
                {
                    pos += 1;
                    continue;
                }
                let here = matches(&decoded[pos], expected_lsn, expected_hash);
                let alt = pos + 1 < decoded.len()
                    && matches(&decoded[pos + 1], expected_lsn, expected_hash);
                // The base slot may be torn while the alternate holds the last durable version.
                let sel = match (here, alt) {
                    (false, false) => break,
                    (true, false) => pos,
                    (false, true) => pos + 1,
                    (true, true) => {
                        let count = |i: usize| decoded[i].as_ref().map_or(0, |(h, _)| h.record_count);
                        if count(pos + 1) > count(pos) { pos + 1 } else { pos }
                    }
                };
                if healed_pos.contains(&sel) {
                    repaired_frames.push((lane_id as u16, sel as u64, raw_frames[sel]));
                }
                let (hdr, payload) = decoded[sel].take().expect("matched frame");
                expected_hash = chain_hash(expected_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
                expected_lsn = Some(hdr.lsn + 1);
                frames_replayed += 1;
                next_pos = sel + 1;
                pos = sel + 1;

                match payload {
                    DecodedFramePayload::Records(recs) => {
                        if in_progress.is_some() {
                            aborted_large = true;
                            break;
                        }
                        *lane_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                        all_records.extend(recs);
                        committed_hash = expected_hash;
                        committed_next_pos = next_pos;
                        committed_durable_lsn = *lane_durable_lsn;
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
                                        *lane_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                        all_records.push(rec);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_durable_lsn = *lane_durable_lsn;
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
                                        *lane_durable_lsn = token_pos(hdr.lsn, hdr.record_count);
                                        all_records.push(rec);
                                        committed_hash = expected_hash;
                                        committed_next_pos = next_pos;
                                        committed_durable_lsn = *lane_durable_lsn;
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
                *lane_durable_lsn = committed_durable_lsn;
                frames_replayed = committed_frames_replayed;
                repaired_frames.truncate(committed_repaired_len);
            }
            lane_chain_hashes[lane_id] = expected_hash;
            lane_frame_counts[lane_id] = next_pos as u64;
            let partial_rem = next_pos % PARITY_STRIPE_K;
            if partial_rem > 0 {
                lane_partial_stripes[lane_id] = raw_frames[next_pos - partial_rem..next_pos].to_vec();
            }
        }

        all_records.sort_by_key(|r| r.stamp);
        let records_replayed = all_records.len();

        let mut manifold = ValueManifold::with_arena_capacity(arena_capacity);
        let mut live_keys: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
        let mut key_prefix: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

        for rec in all_records {
            key_prefix.insert(rec.key.clone(), rec.prefix.clone());
            match rec.op {
                WalOp::Put => {
                    manifold.replay_put_with_id_flagged(rec.memory_id, &rec.value, rec.compressed);
                    let loc = ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset());
                    let entry = BaseEntry {
                        key: rec.key.clone(),
                        stamp: rec.stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: rec.rank_metric,
                        field: rec.field.clone(),
                        decay_meta: rec.decay_meta,
                    };
                    live_keys.insert(rec.key.clone(), entry);
                }
                WalOp::Delete => {
                    let _ = manifold.delete(rec.memory_id);
                    let entry = BaseEntry {
                        key: rec.key.clone(),
                        stamp: rec.stamp,
                        locator: ValueLocator::NONE,
                        is_delete: true,
                        rank_metric: None,
                        field: rec.field.clone(),
                        decay_meta: None,
                    };
                    live_keys.insert(rec.key.clone(), entry);
                }
            }
        }

        let mut final_entries: Vec<(Vec<u8>, BaseEntry)> = live_keys
            .iter()
            .map(|(k, e)| (key_prefix[k].clone(), e.clone()))
            .collect();
        final_entries.sort_by_key(|(_, e)| e.stamp);

        let mut crystals = CrystalRegistry::new();
        let mut live_counts: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        for (prefix, entry) in &final_entries {
            if !entry.is_delete {
                *live_counts.entry(prefix.clone()).or_insert(0) += 1;
            }
            let live_after = live_counts.get(prefix).copied().unwrap_or(0);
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
            crystals.apply_write(&cw, false, live_after, || {
                live_keys
                    .values()
                    .filter(|e| key_prefix.get(&e.key).map(Vec::as_slice) == Some(prefix.as_slice()))
                    .cloned()
                    .collect()
            });
        }

        let recovered_live_count = live_keys.values().filter(|e| !e.is_delete).count();
        Ok(RecoveredState {
            state: WiredState {
                manifold,
                crystals,
                live_keys,
                minted_log: Vec::new(),
                live_count: recovered_live_count,
            },
            durable_lsns,
            lane_chain_hashes,
            lane_frame_counts,
            lane_partial_stripes,
            frames_replayed,
            records_replayed,
            frames_healed_by_parity,
            repaired_frames,
        })
    }
}

impl<B: StorageBackend> Drop for WalEngine<B> {
    fn drop(&mut self) {
        self.stop_background_flusher();
    }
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
    let mut buf = *b"ag:000000:";
    let mut n = agent_id % 1_000_000;
    for i in (3..9).rev() {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf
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

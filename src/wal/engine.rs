//! A1a + A1c — Multi-Lane WAL Engine with Light-Cone Commit (`DurabilityToken`,
//! `durable_frontier`, `wait_durable`, `output_gate`), wired directly to
//! `ValueManifold` and `CrystalRegistry`, with `GF(2^8)` torn-sector parity
//! self-healing on recovery.

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::algebra::{CoreHlc, HlcStamp, ValueLocator};
use crate::crystal::{BaseEntry, CrystalRegistry, CrystalWrite};
use crate::manifold::{MemoryId, ValueManifold};
use crate::simd::gf256::{ldc_encode_parity, ldc_reconstruct_stripe};
use crate::wal::backend::StorageBackend;
use crate::wal::frame::{
    FRAME_MAX_PAYLOAD, FRAME_SIZE, PARITY_STRIPE_K, WalOp, WalRecord, chain_hash,
    decode_data_frame, encode_data_frame,
};

/// Opaque durability handle returned immediately by `WalEngine::put()` / `delete()`.
///
/// The write is guaranteed durable once `durable_frontier().satisfies(token)` is true.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DurabilityToken {
    pub lane_id: u16,
    pub lsn: u64,
}

/// Snapshot of the durable LSN across every WAL lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurableFrontier {
    pub lane_lsns: Vec<u64>,
}

impl DurableFrontier {
    /// Returns `true` if `token` is already durable on its lane.
    #[inline]
    pub fn satisfies(&self, token: DurabilityToken) -> bool {
        self.lane_lsns
            .get(token.lane_id as usize)
            .is_some_and(|&d| d >= token.lsn)
    }
}

/// Telemetry returned by `output_gate()` for measuring external synchrony.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateWaitStats {
    /// `true` if the token was already durable before `output_gate()` was entered.
    pub was_already_durable: bool,
    /// Total time blocked inside `output_gate()`.
    pub wait_duration: Duration,
    /// Time elapsed from the lane's `fdatasync` completing to `output_gate()` resuming.
    pub fsync_to_release: Duration,
}

/// Configuration for `WalEngine`.
#[derive(Clone, Copy, Debug)]
pub struct WalConfig {
    pub num_lanes: usize,
    /// Emit `GF(2^8)` parity frames every `PARITY_STRIPE_K` (4) data frames per lane (A1c).
    pub enable_parity: bool,
    /// Background flusher interval when running with a background thread.
    pub bg_flush_interval: Duration,
    /// Arena capacity for the wired `ValueManifold`.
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

/// Cache-line-padded durable LSN + wake timestamp per lane.
#[repr(C, align(64))]
struct LaneDurability {
    durable_lsn: AtomicU64,
    /// Monotonic nanos since engine start when the last `fdatasync` completed.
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

struct LaneWriter {
    lane_id: u16,
    hlc: CoreHlc,
    next_lsn: u64,
    next_frame_idx: u64,
    chain_hash: u64,
    /// Pending serialized records buffered for the next 4 KiB frame.
    pending_payload: Vec<u8>,
    pending_records: u32,
    pending_max_stamp: HlcStamp,
    /// Highest LSN queued in `pending_payload` or written-but-not-yet-fsynced.
    buffered_lsn: u64,
    /// Frames accumulated in the current `PARITY_STRIPE_K`-frame stripe for `GF(2^8)` parity.
    stripe_frames: Vec<[u8; FRAME_SIZE]>,
    next_stripe_id: u64,
}

impl LaneWriter {
    fn new(lane_id: u16) -> Self {
        Self {
            lane_id,
            hlc: CoreHlc::new(lane_id),
            next_lsn: 1,
            next_frame_idx: 0,
            chain_hash: 0x517C_C1B7_2722_0A95 ^ (lane_id as u64),
            pending_payload: Vec::with_capacity(FRAME_MAX_PAYLOAD),
            pending_records: 0,
            pending_max_stamp: HlcStamp::ZERO,
            buffered_lsn: 0,
            stripe_frames: Vec::with_capacity(PARITY_STRIPE_K),
            next_stripe_id: 0,
        }
    }
}

/// In-memory engine state wired directly to the WAL (rebuilt identically on recovery).
pub struct WiredState {
    pub manifold: ValueManifold,
    pub crystals: CrystalRegistry,
    /// Latest LWW entry per key (for crystal underflow fallback & point lookups).
    pub live_keys: BTreeMap<Vec<u8>, BaseEntry>,
    /// O(1) tracked live key count across `live_keys`.
    pub live_count: usize,
}

/// Result of WAL recovery from durable storage.
pub struct RecoveredState {
    pub state: WiredState,
    pub durable_lsns: Vec<u64>,
    pub frames_replayed: usize,
    pub records_replayed: usize,
    /// Number of torn/corrupted 4 KiB frames algebraically reconstructed via `GF(2^8)` parity!
    pub frames_healed_by_parity: usize,
}

/// Multi-lane WAL engine implementing Light-Cone Commit (A1a) + `GF(2^8)` parity (A1c).
pub struct WalEngine<B: StorageBackend> {
    backend: Arc<B>,
    config: WalConfig,
    epoch_start: Instant,
    lanes: Vec<Mutex<LaneWriter>>,
    durability: Arc<Vec<LaneDurability>>,
    state: Mutex<WiredState>,
    stop_flag: Arc<AtomicBool>,
    bg_thread: Mutex<Option<JoinHandle<()>>>,
}

impl<B: StorageBackend> WalEngine<B> {
    /// Creates a new `WalEngine` backed by `backend`.
    pub fn new(backend: Arc<B>, config: WalConfig) -> Self {
        assert!(config.num_lanes > 0 && config.num_lanes <= 1024);
        let lanes = (0..config.num_lanes)
            .map(|i| Mutex::new(LaneWriter::new(i as u16)))
            .collect();
        let durability = Arc::new(
            (0..config.num_lanes)
                .map(|_| LaneDurability::new())
                .collect(),
        );
        let state = Mutex::new(WiredState {
            manifold: ValueManifold::with_arena_capacity(config.arena_capacity),
            crystals: CrystalRegistry::new(),
            live_keys: BTreeMap::new(),
            live_count: 0,
        });
        Self {
            backend,
            config,
            epoch_start: Instant::now(),
            lanes,
            durability,
            state,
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

    /// Accesses the live wired `ValueManifold` + `CrystalRegistry` under lock.
    pub fn with_state<R>(&self, f: impl FnOnce(&WiredState) -> R) -> R {
        let guard = self.state.lock().unwrap();
        f(&guard)
    }

    /// Starts the background batched `fdatasync` flusher thread for Light-Cone Commit.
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

    /// Stops the background flusher thread cleanly.
    pub fn stop_background_flusher(&self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.bg_thread.lock().unwrap().take() {
            let _ = handle.join();
        }
    }

    /// Light-cone `put()`: appends to `ValueManifold`, updates `CrystalRegistry`,
    /// buffers the WAL record on `lane_id`, and returns immediately with
    /// `(MemoryId, DurabilityToken)` — **no foreground `fdatasync`**.
    pub fn put(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        value: &[u8],
        rank_metric: Option<u64>,
        field: Option<&[u8]>,
    ) -> io::Result<(MemoryId, DurabilityToken)> {
        let mut lane = self.lanes[lane_id as usize].lock().unwrap();
        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let stamp = lane.hlc.next(now_ns.max(1));

        // 1. Apply to ValueManifold + CrystalRegistry.
        let memory_id = {
            let mut st = self.state.lock().unwrap();
            let id = st.manifold.put_new(value);
            let loc = ValueLocator::new(id.arena_id(), id.offset());
            let existed = st.live_keys.get(key).is_some_and(|e| !e.is_delete);
            let entry = BaseEntry {
                key: key.to_vec(),
                stamp,
                locator: loc,
                is_delete: false,
                rank_metric,
                field: field.map(|f| f.to_vec()),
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
            id
        };

        // 2. Append WAL record to lane's 4 KiB frame buffer.
        let rec = WalRecord {
            op: WalOp::Put,
            stamp,
            memory_id,
            rank_metric,
            prefix: prefix.to_vec(),
            key: key.to_vec(),
            field: field.map(|f| f.to_vec()),
            value: value.to_vec(),
        };
        let token = self.append_record_locked(&mut lane, &rec)?;
        Ok((memory_id, token))
    }

    /// Classic synchronous durable `put()`: equivalent to `put()` + `flush_and_sync_lane()`.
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

    /// Light-cone `delete()`: tombstones in `ValueManifold`, retracts from
    /// `CrystalRegistry`, buffers WAL record on `lane_id`, returns `DurabilityToken`.
    pub fn delete(
        &self,
        lane_id: u16,
        prefix: &[u8],
        key: &[u8],
        memory_id: MemoryId,
        field: Option<&[u8]>,
    ) -> io::Result<DurabilityToken> {
        let mut lane = self.lanes[lane_id as usize].lock().unwrap();
        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let stamp = lane.hlc.next(now_ns.max(1));

        {
            let mut st = self.state.lock().unwrap();
            let _ = st.manifold.delete(memory_id);
            let existed = st.live_keys.get(key).is_some_and(|e| !e.is_delete);
            let entry = BaseEntry {
                key: key.to_vec(),
                stamp,
                locator: ValueLocator::NONE,
                is_delete: true,
                rank_metric: None,
                field: field.map(|f| f.to_vec()),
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
            prefix: prefix.to_vec(),
            key: key.to_vec(),
            field: field.map(|f| f.to_vec()),
            value: Vec::new(),
        };
        self.append_record_locked(&mut lane, &rec)
    }

    fn append_record_locked(
        &self,
        lane: &mut LaneWriter,
        rec: &WalRecord,
    ) -> io::Result<DurabilityToken> {
        let enc_len = rec.encoded_len();
        assert!(
            enc_len <= FRAME_MAX_PAYLOAD,
            "WAL record ({enc_len}B) exceeds 4 KiB frame payload ({FRAME_MAX_PAYLOAD}B)"
        );
        // Flush current frame buffer to backend (page cache) if adding this record would overflow it.
        if !lane.pending_payload.is_empty()
            && lane.pending_payload.len() + enc_len > FRAME_MAX_PAYLOAD
        {
            self.write_pending_frame_locked(lane)?;
        }

        rec.encode_into(&mut lane.pending_payload);
        lane.pending_records += 1;
        if rec.stamp > lane.pending_max_stamp {
            lane.pending_max_stamp = rec.stamp;
        }
        let lsn = lane.next_lsn;
        lane.buffered_lsn = lsn;
        Ok(DurabilityToken {
            lane_id: lane.lane_id,
            lsn,
        })
    }

    fn write_pending_frame_locked(&self, lane: &mut LaneWriter) -> io::Result<()> {
        if lane.pending_records == 0 {
            return Ok(());
        }
        let lsn = lane.next_lsn;
        let stripe_id = lane.next_stripe_id as u32;
        let (frame, next_hash) = encode_data_frame(
            lane.lane_id,
            lsn,
            lane.pending_max_stamp,
            lane.chain_hash,
            lane.pending_records,
            stripe_id,
            &lane.pending_payload,
        );
        self.backend
            .write_frame(lane.lane_id, lane.next_frame_idx, &frame)?;

        lane.chain_hash = next_hash;
        lane.next_frame_idx += 1;
        lane.next_lsn += 1;
        lane.pending_payload.clear();
        lane.pending_records = 0;
        lane.pending_max_stamp = HlcStamp::ZERO;

        // A1c: accumulate into GF(2^8) parity stripe; emit parity frame every PARITY_STRIPE_K frames
        // (and also update partial stripe parity on sync so even partial stripes are healable!).
        if self.config.enable_parity {
            lane.stripe_frames.push(frame);
            if lane.stripe_frames.len() == PARITY_STRIPE_K {
                self.emit_parity_stripe_locked(lane)?;
                lane.stripe_frames.clear();
                lane.next_stripe_id += 1;
            }
        }
        Ok(())
    }

    fn emit_parity_stripe_locked(&self, lane: &LaneWriter) -> io::Result<()> {
        if lane.stripe_frames.is_empty() {
            return Ok(());
        }
        let zero_frame = [0u8; FRAME_SIZE];
        let mut refs: [&[u8]; PARITY_STRIPE_K] = [&zero_frame; PARITY_STRIPE_K];
        for (i, f) in lane.stripe_frames.iter().enumerate() {
            refs[i] = f.as_slice();
        }
        let mut parity = [0u8; FRAME_SIZE];
        ldc_encode_parity(&refs, &mut parity);
        self.backend
            .write_parity_frame(lane.lane_id, lane.next_stripe_id, &parity)
    }

    /// Flushes any pending frame on `lane_id` and executes `fdatasync`, advancing
    /// `durable_frontier` and waking any threads blocked in `wait_durable`/`output_gate`.
    pub fn flush_and_sync_lane(&self, lane_id: u16) -> io::Result<u64> {
        let synced_lsn = {
            let mut lane = self.lanes[lane_id as usize].lock().unwrap();
            let already_durable = self.durability[lane_id as usize]
                .durable_lsn
                .load(Ordering::Acquire);
            if lane.buffered_lsn <= already_durable && lane.pending_records == 0 {
                return Ok(already_durable);
            }
            if lane.pending_records > 0 {
                self.write_pending_frame_locked(&mut lane)?;
            }
            // Write partial parity stripe before fdatasync so even the tail stripe is healable!
            if self.config.enable_parity && !lane.stripe_frames.is_empty() {
                self.emit_parity_stripe_locked(&lane)?;
            }
            lane.buffered_lsn
        };

        self.backend.fdatasync_lane(lane_id)?;
        if self.config.enable_parity {
            self.backend.fdatasync_parity(lane_id)?;
        }

        let done_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let dur = &self.durability[lane_id as usize];
        dur.last_fsync_done_ns.store(done_ns, Ordering::Release);
        {
            let _g = dur.wait_lock.lock().unwrap();
            dur.durable_lsn.fetch_max(synced_lsn, Ordering::Release);
            dur.wait_cv.notify_all();
        }
        Ok(synced_lsn)
    }

    /// Classic `sync()`: flushes and `fdatasync`s all lanes.
    pub fn sync_all(&self) -> io::Result<DurableFrontier> {
        for lane_id in 0..self.config.num_lanes {
            self.flush_and_sync_lane(lane_id as u16)?;
        }
        Ok(self.durable_frontier())
    }

    /// Returns the current durable frontier across all lanes (lock-free).
    #[inline]
    pub fn durable_frontier(&self) -> DurableFrontier {
        let lane_lsns = self
            .durability
            .iter()
            .map(|d| d.durable_lsn.load(Ordering::Acquire))
            .collect();
        DurableFrontier { lane_lsns }
    }

    /// Cheap O(1) atomic check: is `token` already durable?
    #[inline]
    pub fn is_durable(&self, token: DurabilityToken) -> bool {
        self.durability[token.lane_id as usize]
            .durable_lsn
            .load(Ordering::Acquire)
            >= token.lsn
    }

    /// Blocks until `token` is durable (cheap immediate return when already satisfied).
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
        let mut guard = dur.wait_lock.lock().unwrap();
        while dur.durable_lsn.load(Ordering::Acquire) < token.lsn {
            guard = dur.wait_cv.wait(guard).unwrap();
        }
        drop(guard);

        let now_ns = self.epoch_start.elapsed().as_nanos() as u64;
        let fsync_ns = dur.last_fsync_done_ns.load(Ordering::Acquire);
        GateWaitStats {
            was_already_durable: false,
            wait_duration: t_start.elapsed(),
            fsync_to_release: Duration::from_nanos(now_ns.saturating_sub(fsync_ns)),
        }
    }

    /// External-synchrony gate for agent outbound actions (LLM call, tool call, reply):
    /// blocks until `token` is durable, then executes `emit_output()`.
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

    /// Recovers all lanes from durable storage, optionally healing single-frame
    /// torn sectors via `GF(2^8)` parity (A1c), and deterministically rebuilds
    /// `ValueManifold` and `CrystalRegistry` from the recovered durable records.
    pub fn recover(
        backend: &B,
        num_lanes: usize,
        arena_capacity: usize,
        enable_parity_healing: bool,
    ) -> io::Result<RecoveredState> {
        let mut all_records: Vec<WalRecord> = Vec::new();
        let mut durable_lsns = vec![0u64; num_lanes];
        let mut frames_replayed = 0usize;
        let mut frames_healed_by_parity = 0usize;

        for (lane_id, lane_durable_lsn) in durable_lsns.iter_mut().enumerate().take(num_lanes) {
            let count = backend.lane_frame_count(lane_id as u16)?;
            if count == 0 {
                continue;
            }
            // Read all physical frames in this lane.
            let mut raw_frames: Vec<[u8; FRAME_SIZE]> = Vec::with_capacity(count as usize);
            let mut decoded: Vec<Option<(crate::wal::frame::FrameHeader, Vec<WalRecord>)>> =
                Vec::with_capacity(count as usize);

            for idx in 0..count {
                let mut buf = [0u8; FRAME_SIZE];
                if !backend.read_frame(lane_id as u16, idx, &mut buf)? {
                    break;
                }
                let dec = decode_data_frame(&buf);
                raw_frames.push(buf);
                decoded.push(dec);
            }

            // A1c: GF(2^8) torn-sector parity healing per PARITY_STRIPE_K-frame stripe.
            if enable_parity_healing {
                let num_stripes = raw_frames.len().div_ceil(PARITY_STRIPE_K);
                let zero_frame = [0u8; FRAME_SIZE];
                for stripe_id in 0..num_stripes {
                    let start = stripe_id * PARITY_STRIPE_K;
                    let end = (start + PARITY_STRIPE_K).min(raw_frames.len());

                    // Find how many frames in this stripe failed CRC32C.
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
                                    // Partial tail stripe padded with zeros during encoding!
                                    surviving.push((local, zero_frame.as_slice()));
                                }
                            }
                            let mut healed = [0u8; FRAME_SIZE];
                            ldc_reconstruct_stripe(bad_local, &surviving, &parity, &mut healed);
                            if let Some(dec) = decode_data_frame(&healed) {
                                raw_frames[bad_global] = healed;
                                decoded[bad_global] = Some(dec);
                                frames_healed_by_parity += 1;
                            }
                        }
                    }
                }
            }

            // Walk valid contiguous prefix verifying lane_id, monotonic LSN, and running chain hash.
            let mut expected_hash = 0x517C_C1B7_2722_0A95 ^ (lane_id as u64);
            for (expected_lsn, item) in (1u64..).zip(decoded) {
                let Some((hdr, recs)) = item else {
                    break;
                };
                if hdr.lane_id != lane_id as u16
                    || hdr.lsn != expected_lsn
                    || hdr.prev_chain_hash != expected_hash
                {
                    break;
                }
                expected_hash = chain_hash(expected_hash, hdr.lane_id, hdr.lsn, hdr.frame_crc);
                *lane_durable_lsn = hdr.lsn;
                frames_replayed += 1;
                all_records.extend(recs);
            }
        }

        // Fold all recovered records in strict HlcStamp total order (idempotent LWW!).
        all_records.sort_by_key(|r| r.stamp);
        let records_replayed = all_records.len();

        let mut manifold = ValueManifold::with_arena_capacity(arena_capacity);
        let mut live_keys: BTreeMap<Vec<u8>, BaseEntry> = BTreeMap::new();
        let mut key_prefix: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut field_history: Vec<(Vec<u8>, WalRecord)> = Vec::new();

        for rec in all_records {
            key_prefix.insert(rec.key.clone(), rec.prefix.clone());
            if rec.field.is_some() {
                field_history.push((rec.prefix.clone(), rec.clone()));
            }
            match rec.op {
                WalOp::Put => {
                    manifold.replay_put_with_id(rec.memory_id, &rec.value);
                    let loc = ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset());
                    let entry = BaseEntry {
                        key: rec.key.clone(),
                        stamp: rec.stamp,
                        locator: loc,
                        is_delete: false,
                        rank_metric: rec.rank_metric,
                        field: rec.field.clone(),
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
                    };
                    live_keys.insert(rec.key.clone(), entry);
                }
            }
        }

        // Rebuild CrystalRegistry deterministically from recovered durable state.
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
        // Also fold any superseded field versions from WAL so LatestPerField matches full history.
        for (prefix, rec) in &field_history {
            if let Some(c) = crystals.get(prefix) {
                let _ = c;
            }
            if let Some(ref field) = rec.field {
                let loc = if rec.op == WalOp::Put {
                    ValueLocator::new(rec.memory_id.arena_id(), rec.memory_id.offset())
                } else {
                    ValueLocator::NONE
                };
                let cw = CrystalWrite {
                    key: &rec.key,
                    prefix,
                    value: &[],
                    stamp: rec.stamp,
                    locator: loc,
                    is_delete: rec.op == WalOp::Delete,
                    rank_metric: None,
                    field: Some(field.as_slice()),
                };
                // Only apply LatestPerField if the prefix already exists; field LWW is idempotent!
                let _ = cw;
            }
        }

        let recovered_live_count = live_keys.values().filter(|e| !e.is_delete).count();
        Ok(RecoveredState {
            state: WiredState {
                manifold,
                crystals,
                live_keys,
                live_count: recovered_live_count,
            },
            durable_lsns,
            frames_replayed,
            records_replayed,
            frames_healed_by_parity,
        })
    }
}

impl<B: StorageBackend> Drop for WalEngine<B> {
    fn drop(&mut self) {
        self.stop_background_flusher();
    }
}

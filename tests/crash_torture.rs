//! Black-box crash, concurrency, and durability-model torture tests for `kiban-omega`.
//!
//! Written strictly against the engine's public promises (`KibanOmega`, `WalEngine`,
//! `FileBackend`, `SimBackend`, `StorageBackend`, `DurabilityToken`, `CausalTokenVec`,
//! `DurableFrontier`) without depending on internal data structures such as per-lane
//! `live_keys` maps.
//!
//! Environment variables:
//! - `KIBAN_TORTURE_LONG=1`: run a longer multi-seed sweep (10x default scale).
//! - `KIBAN_TORTURE_SEEDS=<N>`: override the seed count for the multi-seed concurrent crash test.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::algebra::JoinSemilattice;
use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::integrity::LtHash;
use kiban_omega::manifold::MemoryId;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::backend::ColdExtentMeta;
use kiban_omega::wal::cold_segments::{ColdCommit, ColdManifest, ColdSegment};
use kiban_omega::wal::{
    CHECKPOINT_FILENAME, CausalTokenVec, DurabilityToken, FRAME_SIZE, FileBackend,
    StorageBackend, WalConfig, WalEngine,
};

type Frame = [u8; FRAME_SIZE];

const PAYLOAD_MAGIC: [u8; 4] = *b"KBT1";
const HEADER_LEN: usize = 30;
const WAIT_TIMEOUT: Duration = Duration::from_secs(15);

fn long_mode() -> bool {
    std::env::var("KIBAN_TORTURE_LONG")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

fn sweep_seeds(default_seeds: u64) -> u64 {
    if let Ok(v) = std::env::var("KIBAN_TORTURE_SEEDS")
        && let Ok(n) = v.parse::<u64>()
        && n > 0
    {
        return n;
    }
    if long_mode() {
        default_seeds * 10
    } else {
        default_seeds
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kiban_omega_torture_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn ckpt_path(&self) -> PathBuf {
        self.0.join(CHECKPOINT_FILENAME)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Signal {
    state: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    fn new() -> Self {
        Self::default()
    }

    fn set(&self) {
        let mut g = self.state.lock().unwrap();
        *g = true;
        self.cv.notify_all();
    }

    fn wait(&self, label: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut g = self.state.lock().unwrap();
        while !*g {
            let now = Instant::now();
            if now >= deadline {
                panic!("timed out after {timeout:?} waiting for signal: {label}");
            }
            let (ng, res) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
            if res.timed_out() && !*g {
                panic!("timed out after {timeout:?} waiting for signal: {label}");
            }
        }
    }
}

fn train_codec() -> LangCodec {
    LangCodec::train([
        &[b'A'; 512][..],
        &[b'B'; 512][..],
        &[b'C'; 512][..],
        &[b'D'; 512][..],
        &[b'E'; 512][..],
        &[b'F'; 512][..],
        b"torture-compressible-payload-torture-compressible-payload-0123456789abcdef",
    ])
}

fn db_opts(
    num_lanes: usize,
    with_codec: bool,
    enable_parity: bool,
    enable_dedup: bool,
    bg_flush_interval: Duration,
    checkpoint_every_compactions: u32,
) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes,
        enable_parity,
        bg_flush_interval,
        arena_capacity: 256 * 1024,
        enable_dedup,
        lang_codec: with_codec.then(train_codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        sieve_cache_bytes: 8 * 1024,
        checkpoint_every_compactions,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    }
}

fn key_bytes(key_id: u32) -> Vec<u8> {
    format!("tk:{key_id:05}").into_bytes()
}

fn fill_byte(seed: u32, key_id: u32, writer_id: u32, version: u64, lane: u16) -> u8 {
    let mix = (seed as u8).wrapping_mul(37)
        ^ (key_id as u8).wrapping_mul(31)
        ^ (writer_id as u8).wrapping_mul(23)
        ^ (version as u8).wrapping_mul(17)
        ^ (lane as u8).wrapping_mul(13);
    b'A' + (mix % 6)
}

/// Self-describing value format to immediately catch torn writes, corruption,
/// decompression bugs, or cross-key bleed.
fn encode_val(
    seed: u32,
    key_id: u32,
    writer_id: u32,
    version: u64,
    lane: u16,
    len: usize,
) -> Vec<u8> {
    let total = len.max(HEADER_LEN);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&PAYLOAD_MAGIC);
    out.extend_from_slice(&seed.to_le_bytes());
    out.extend_from_slice(&key_id.to_le_bytes());
    out.extend_from_slice(&writer_id.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&lane.to_le_bytes());
    let expected_fill = fill_byte(seed, key_id, writer_id, version, lane);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.resize(total, expected_fill);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedVal {
    seed: u32,
    key_id: u32,
    writer_id: u32,
    version: u64,
    lane: u16,
}

fn decode_val(val: &[u8]) -> Option<DecodedVal> {
    if val.len() < HEADER_LEN || val[..4] != PAYLOAD_MAGIC {
        return None;
    }
    let seed = u32::from_le_bytes(val[4..8].try_into().ok()?);
    let key_id = u32::from_le_bytes(val[8..12].try_into().ok()?);
    let writer_id = u32::from_le_bytes(val[12..16].try_into().ok()?);
    let version = u64::from_le_bytes(val[16..24].try_into().ok()?);
    let lane = u16::from_le_bytes(val[24..26].try_into().ok()?);
    let expected_len = u32::from_le_bytes(val[26..30].try_into().ok()?) as usize;
    if val.len() != expected_len {
        return None;
    }
    let expected_fill = fill_byte(seed, key_id, writer_id, version, lane);
    if !val[HEADER_LEN..].iter().all(|&b| b == expected_fill) {
        return None;
    }
    Some(DecodedVal {
        seed,
        key_id,
        writer_id,
        version,
        lane,
    })
}

fn expected_lthash(map: &BTreeMap<Vec<u8>, Vec<u8>>) -> LtHash {
    let mut lt = LtHash::zero();
    for (k, v) in map {
        lt.insert_kv(k, v);
    }
    lt
}

/// Linearizable happens-before write model tracking every put and delete,
/// its durability token, and whether it was ever observed or acknowledged durable.
#[derive(Clone, Debug)]
enum OpKind {
    Put(Vec<u8>),
    Delete,
}

#[derive(Clone, Debug)]
struct OpRecord {
    id: usize,
    key: Vec<u8>,
    kind: OpKind,
    start_seq: u64,
    end_seq: Option<u64>,
    token: Option<DurabilityToken>,
    acked: bool,
}

struct DurabilityModel {
    seq: AtomicU64,
    ops: Mutex<Vec<OpRecord>>,
    max_frontier: Mutex<Vec<u64>>,
}

impl DurabilityModel {
    fn new(num_lanes: usize) -> Self {
        Self {
            seq: AtomicU64::new(1),
            ops: Mutex::new(Vec::new()),
            max_frontier: Mutex::new(vec![0u64; num_lanes]),
        }
    }

    fn begin_put(&self, key: Vec<u8>, value: Vec<u8>) -> usize {
        let start_seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let mut g = self.ops.lock().unwrap();
        let id = g.len();
        g.push(OpRecord {
            id,
            key,
            kind: OpKind::Put(value),
            start_seq,
            end_seq: None,
            token: None,
            acked: false,
        });
        id
    }

    fn begin_delete(&self, key: Vec<u8>) -> usize {
        let start_seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let mut g = self.ops.lock().unwrap();
        let id = g.len();
        g.push(OpRecord {
            id,
            key,
            kind: OpKind::Delete,
            start_seq,
            end_seq: None,
            token: None,
            acked: false,
        });
        id
    }

    fn finish_op(&self, op_id: usize, token: DurabilityToken) {
        let end_seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let mut g = self.ops.lock().unwrap();
        let rec = &mut g[op_id];
        rec.end_seq = Some(end_seq);
        rec.token = Some(token);
    }

    fn mark_acked(&self, op_id: usize) {
        let mut g = self.ops.lock().unwrap();
        g[op_id].acked = true;
    }

    fn mark_lane_acked_up_to(&self, lane: u16, durable_lsn: u64) {
        let mut g = self.ops.lock().unwrap();
        for rec in g.iter_mut() {
            if let Some(tok) = rec.token
                && tok.lane_id == lane
                && tok.lsn <= durable_lsn
            {
                rec.acked = true;
            }
        }
    }

    /// Observes the live WAL frontier and asserts durability tokens never go backwards.
    /// Also checks `is_durable(tok)` for every completed unacked op so that any op for
    /// which `is_durable` ever returned `true` is permanently promoted to `acked`.
    fn poll_frontier_and_tokens<B: StorageBackend>(&self, label: &str, wal: &WalEngine<B>) {
        {
            let mut max_f = self.max_frontier.lock().unwrap();
            let frontier = wal.durable_frontier();
            assert_eq!(
                frontier.lane_lsns.len(),
                max_f.len(),
                "{label}: durable_frontier lane count mismatch"
            );
            for (lane, (&cur, prev)) in frontier.lane_lsns.iter().zip(max_f.iter_mut()).enumerate()
            {
                assert!(
                    cur >= *prev,
                    "{label}: durable_frontier went backwards on lane {lane}: {cur} < {prev}"
                );
                *prev = cur;
            }
        }
        let mut g = self.ops.lock().unwrap();
        for rec in g.iter_mut() {
            if !rec.acked
                && let Some(tok) = rec.token
                && wal.is_durable(tok)
            {
                rec.acked = true;
            }
        }
    }

    /// Snapshot all currently acknowledged ops (plus any op for which `is_durable`
    /// currently returns `true`). Must be called BEFORE taking a crash snapshot.
    fn snapshot_acked_before_crash<B: StorageBackend>(
        &self,
        label: &str,
        wal: &WalEngine<B>,
    ) -> Vec<OpRecord> {
        self.poll_frontier_and_tokens(label, wal);
        let g = self.ops.lock().unwrap();
        g.iter().filter(|r| r.acked).cloned().collect()
    }

    /// Snapshot all ops started up to now (including in-flight ones). Must be called
    /// AFTER taking a crash snapshot so it is a superset of every write that could
    /// have reached media before the crash.
    fn snapshot_all_after_crash(&self) -> Vec<OpRecord> {
        self.ops.lock().unwrap().clone()
    }
}

/// Verifies every engine durability & consistency promise on a reopened database:
/// 1. Every acknowledged put (or a concurrent/newer version) is present;
/// 2. No key has a value that was never written to it (and every value decodes cleanly);
/// 3. Deleted keys whose delete was acknowledged do not come back (unless re-inserted);
/// 4. Never-written probe keys remain absent;
/// 5. `get_batch_pipelined` (<=64 and >64 with duplicates) and `snapshot().lthash`
///    agree with point lookups.
fn verify_reopened_against_model<B: StorageBackend>(
    label: &str,
    db: &KibanOmega<B>,
    acked_before: &[OpRecord],
    all_after: &[OpRecord],
    probe_absent_keys: &[Vec<u8>],
) {
    let mut all_by_key: BTreeMap<&[u8], Vec<&OpRecord>> = BTreeMap::new();
    for rec in all_after {
        all_by_key.entry(rec.key.as_slice()).or_default().push(rec);
    }

    let mut acked_by_key: BTreeMap<&[u8], Vec<&OpRecord>> = BTreeMap::new();
    for rec in acked_before {
        acked_by_key.entry(rec.key.as_slice()).or_default().push(rec);
    }

    let mut live_map: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

    for (&key, key_ops) in &all_by_key {
        let got = db.get_key(key);

        // Rule 2: No key has a value that was never written to it.
        let matched_ops: Vec<&OpRecord> = if let Some(ref bytes) = got {
            let matches: Vec<&OpRecord> = key_ops
                .iter()
                .copied()
                .filter(|op| matches!(&op.kind, OpKind::Put(v) if v == bytes))
                .collect();
            assert!(
                !matches.is_empty(),
                "{label}: key {:?} returned value never written to it (len={}, decoded={:?})",
                String::from_utf8_lossy(key),
                bytes.len(),
                decode_val(bytes),
            );
            live_map.insert(key.to_vec(), bytes.clone());
            matches
        } else {
            Vec::new()
        };

        // Rules 1 & 3: Check against every acknowledged op on this key.
        if let Some(acked_ops) = acked_by_key.get(key) {
            for ack in acked_ops {
                match &ack.kind {
                    OpKind::Put(_) => match &got {
                        None => {
                            // Allowed ONLY if a Delete on this key was concurrent with or after `ack`.
                            let concurrent_or_newer_delete = key_ops.iter().any(|op| {
                                matches!(op.kind, OpKind::Delete)
                                    && op.end_seq.is_none_or(|e| e >= ack.start_seq)
                            });
                            assert!(
                                concurrent_or_newer_delete,
                                "{label}: acknowledged put (op_id={}, tok={:?}) for key {:?} was LOST (got None)",
                                ack.id,
                                ack.token,
                                String::from_utf8_lossy(key),
                            );
                        }
                        Some(val) => {
                            // Value must come from `ack` itself OR an op not strictly before `ack`.
                            let ok = matched_ops.iter().any(|op| {
                                op.id == ack.id || op.end_seq.is_none_or(|e| e >= ack.start_seq)
                            });
                            assert!(
                                ok,
                                "{label}: key {:?} regressed to stale value {:?} older than acked put op_id={} (tok={:?})",
                                String::from_utf8_lossy(key),
                                decode_val(val),
                                ack.id,
                                ack.token,
                            );
                        }
                    },
                    OpKind::Delete => {
                        if let Some(val) = &got {
                            // Allowed ONLY if a Put on this key was concurrent with or after `ack`.
                            let ok = matched_ops
                                .iter()
                                .any(|op| op.end_seq.is_none_or(|e| e >= ack.start_seq));
                            assert!(
                                ok,
                                "{label}: acknowledged delete (op_id={}, tok={:?}) for key {:?} RESURRECTED stale value {:?}",
                                ack.id,
                                ack.token,
                                String::from_utf8_lossy(key),
                                decode_val(val),
                            );
                        }
                    }
                }
            }
        }
    }

    // Rule 4: Never-written probe keys must return None.
    for probe in probe_absent_keys {
        assert_eq!(
            db.get_key(probe),
            None,
            "{label}: never-written probe key {:?} unexpectedly present",
            String::from_utf8_lossy(probe),
        );
    }

    // Rule 5: Batch lookups (<=64 and >64 with duplicates) and snapshot LtHash match point lookups.
    let all_keys: Vec<&[u8]> = all_by_key.keys().copied().collect();
    if !all_keys.is_empty() {
        let small: Vec<&[u8]> = (0..64)
            .map(|i| all_keys[(i * 3) % all_keys.len()])
            .collect();
        let small_res = db.get_batch_pipelined(&small);
        assert_eq!(small_res.len(), small.len());
        for (k, got) in small.iter().zip(small_res.iter()) {
            assert_eq!(
                got.as_deref(),
                live_map.get(*k).map(Vec::as_slice),
                "{label}: small batch mismatch for {:?}",
                String::from_utf8_lossy(k),
            );
        }

        let large: Vec<&[u8]> = (0..96)
            .map(|i| all_keys[(i * 7 + (i / 16)) % all_keys.len()])
            .collect();
        let large_res = db.get_batch_pipelined(&large);
        assert_eq!(large_res.len(), large.len());
        for (k, got) in large.iter().zip(large_res.iter()) {
            assert_eq!(
                got.as_deref(),
                live_map.get(*k).map(Vec::as_slice),
                "{label}: large batch mismatch for {:?}",
                String::from_utf8_lossy(k),
            );
        }
    }

    let snap = db.snapshot();
    assert_eq!(
        snap.lthash,
        expected_lthash(&live_map),
        "{label}: reopened snapshot LtHash mismatch"
    );
}

#[derive(Clone)]
struct OpPause {
    lane_id: Option<u16>,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    armed: Arc<AtomicBool>,
}

type WriteHook = Arc<dyn Fn(u16, u64) + Send + Sync>;
type LaneHook = Arc<dyn Fn(u16) + Send + Sync>;

/// Generic fault-injecting `StorageBackend` wrapper that forwards EVERY current
/// `StorageBackend` method (including cold-extent, rotation and checkpoint methods).
/// New trait methods with a default body must be forwarded here too: inheriting the
/// default would silently test the default path instead of the wrapped backend's.
struct FaultBackend<B: StorageBackend> {
    inner: B,
    /// Shared read lock held around every inner backend call; an exclusive write lock
    /// freezes all backend calls momentarily to copy a consistent point-in-time directory.
    freeze: RwLock<()>,
    fail_fdatasync_all: AtomicBool,
    fail_fdatasync_once: [AtomicBool; 16],
    fail_replace_all: AtomicBool,
    fail_replace_once: [AtomicBool; 16],
    fail_cold_delta_once: [AtomicBool; 16],
    fail_cold_replace_once: [AtomicBool; 16],
    fdatasync_calls: AtomicUsize,
    replace_calls: AtomicUsize,
    cold_delta_calls: AtomicUsize,
    cold_replace_calls: AtomicUsize,
    fdatasync_pause: Mutex<Option<OpPause>>,
    replace_pause: Mutex<Option<OpPause>>,
    cold_commit_pause: Mutex<Option<OpPause>>,
    on_write_hook: Mutex<Option<WriteHook>>,
    on_fdatasync_pre_hook: Mutex<Option<LaneHook>>,
    on_replace_pre_hook: Mutex<Option<LaneHook>>,
    /// Runs before each cold segment is read, which compaction does after rotating the log.
    on_segment_read_hook: Mutex<Option<LaneHook>>,
    /// Hides segment support, to create data in the format that preceded it.
    segments_disabled: AtomicBool,
    segment_reads: AtomicUsize,
}

impl<B: StorageBackend> FaultBackend<B> {
    fn new(inner: B) -> Self {
        Self {
            inner,
            freeze: RwLock::new(()),
            fail_fdatasync_all: AtomicBool::new(false),
            fail_fdatasync_once: std::array::from_fn(|_| AtomicBool::new(false)),
            fail_replace_all: AtomicBool::new(false),
            fail_replace_once: std::array::from_fn(|_| AtomicBool::new(false)),
            fail_cold_delta_once: std::array::from_fn(|_| AtomicBool::new(false)),
            fail_cold_replace_once: std::array::from_fn(|_| AtomicBool::new(false)),
            fdatasync_calls: AtomicUsize::new(0),
            replace_calls: AtomicUsize::new(0),
            cold_delta_calls: AtomicUsize::new(0),
            cold_replace_calls: AtomicUsize::new(0),
            fdatasync_pause: Mutex::new(None),
            replace_pause: Mutex::new(None),
            cold_commit_pause: Mutex::new(None),
            on_write_hook: Mutex::new(None),
            on_fdatasync_pre_hook: Mutex::new(None),
            on_replace_pre_hook: Mutex::new(None),
            on_segment_read_hook: Mutex::new(None),
            segments_disabled: AtomicBool::new(false),
            segment_reads: AtomicUsize::new(0),
        }
    }

    fn inner(&self) -> &B {
        &self.inner
    }

    fn set_fail_fdatasync_all(&self, fail: bool) {
        self.fail_fdatasync_all.store(fail, Ordering::SeqCst);
    }

    fn fail_fdatasync_once(&self, lane: u16) {
        self.fail_fdatasync_once[lane as usize].store(true, Ordering::SeqCst);
    }

    fn set_fail_replace_all(&self, fail: bool) {
        self.fail_replace_all.store(fail, Ordering::SeqCst);
    }

    fn fail_replace_once(&self, lane: u16) {
        self.fail_replace_once[lane as usize].store(true, Ordering::SeqCst);
    }

    fn fail_cold_delta_once(&self, lane: u16) {
        self.fail_cold_delta_once[lane as usize].store(true, Ordering::SeqCst);
    }

    fn fail_cold_replace_once(&self, lane: u16) {
        self.fail_cold_replace_once[lane as usize].store(true, Ordering::SeqCst);
    }

    fn set_fdatasync_pause(&self, lane_id: Option<u16>) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.fdatasync_pause.lock().unwrap() = Some(OpPause {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn set_replace_pause(&self, lane_id: Option<u16>) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.replace_pause.lock().unwrap() = Some(OpPause {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn maybe_pause(slot: &Mutex<Option<OpPause>>, lane_id: u16, label: &str) {
        let pause = slot.lock().unwrap().clone();
        if let Some(p) = pause
            && p.lane_id.is_none_or(|l| l == lane_id)
            && p.armed.swap(false, Ordering::AcqRel)
        {
            p.entered.set();
            p.release.wait(label, WAIT_TIMEOUT);
        }
    }

    fn set_write_hook(&self, hook: Option<WriteHook>) {
        *self.on_write_hook.lock().unwrap() = hook;
    }

    fn set_fdatasync_pre_hook(&self, hook: Option<LaneHook>) {
        *self.on_fdatasync_pre_hook.lock().unwrap() = hook;
    }

    fn set_replace_pre_hook(&self, hook: Option<LaneHook>) {
        *self.on_replace_pre_hook.lock().unwrap() = hook;
    }

    fn with_frozen_backend<R>(&self, f: impl FnOnce(&B) -> R) -> R {
        let _g = self.freeze.write().unwrap();
        f(&self.inner)
    }
}

impl<B: StorageBackend> StorageBackend for FaultBackend<B> {
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let res = {
            let _g = self.freeze.read().unwrap();
            self.inner.write_frame(lane_id, frame_idx, frame)
        };
        if res.is_ok()
            && let Some(hook) = self.on_write_hook.lock().unwrap().clone()
        {
            hook(lane_id, frame_idx);
        }
        res
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        self.fdatasync_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(hook) = self.on_fdatasync_pre_hook.lock().unwrap().clone() {
            hook(lane_id);
        }
        Self::maybe_pause(&self.fdatasync_pause, lane_id, "FaultBackend::fdatasync_lane");
        if self.fail_fdatasync_all.load(Ordering::SeqCst)
            || self.fail_fdatasync_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected fdatasync_lane failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner.fdatasync_lane(lane_id)
    }

    fn read_frame(&self, lane_id: u16, frame_idx: u64, out: &mut Frame) -> io::Result<bool> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_frame(lane_id, frame_idx, out)
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let _g = self.freeze.read().unwrap();
        self.inner.lane_frame_count(lane_id)
    }

    fn write_parity_frame(&self, lane_id: u16, stripe_id: u64, frame: &Frame) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.write_parity_frame(lane_id, stripe_id, frame)
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.fdatasync_parity(lane_id)
    }

    fn read_parity_frame(&self, lane_id: u16, stripe_id: u64, out: &mut Frame) -> io::Result<bool> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_parity_frame(lane_id, stripe_id, out)
    }

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.truncate_lane(lane_id, data_frames, parity_frames)
    }

    fn checkpoint_dir(&self) -> Option<&Path> {
        self.inner.checkpoint_dir()
    }

    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[Frame],
        parity_frames: &[Frame],
    ) -> io::Result<()> {
        self.replace_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(hook) = self.on_replace_pre_hook.lock().unwrap().clone() {
            hook(lane_id);
        }
        Self::maybe_pause(
            &self.replace_pause,
            lane_id,
            "FaultBackend::replace_lane_atomic",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_replace_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected replace_lane_atomic failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner
            .replace_lane_atomic(lane_id, data_frames, parity_frames)
    }

    fn read_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<Frame>> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_frames_batch(lane_id, start_idx, count)
    }

    fn supports_cold_extents(&self) -> bool {
        self.inner.supports_cold_extents()
    }

    fn read_cold_extent_meta(&self, lane_id: u16) -> io::Result<Option<ColdExtentMeta>> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_cold_extent_meta(lane_id)
    }

    fn read_cold_frame(&self, lane_id: u16, frame_idx: u64, out: &mut Frame) -> io::Result<bool> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_cold_frame(lane_id, frame_idx, out)
    }

    fn read_cold_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<Frame>> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_cold_frames_batch(lane_id, start_idx, count)
    }

    fn read_cold_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut Frame,
    ) -> io::Result<bool> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_cold_parity_frame(lane_id, stripe_id, out)
    }

    fn write_cold_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.write_cold_frame(lane_id, frame_idx, frame)
    }

    fn fdatasync_cold_extent(&self, lane_id: u16) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.fdatasync_cold_extent(lane_id)
    }

    fn truncate_cold_extent(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner
            .truncate_cold_extent(lane_id, data_frames, parity_frames)
    }

    fn commit_cold_delta(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[Frame],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.cold_delta_calls.fetch_add(1, Ordering::Relaxed);
        Self::maybe_pause(
            &self.cold_commit_pause,
            lane_id,
            "FaultBackend::commit_cold_delta",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_cold_delta_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected commit_cold_delta failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner.commit_cold_delta(
            lane_id,
            base_data_frames,
            delta_data_frames,
            delta_parity_start_stripe,
            delta_parity_frames,
            new_meta,
        )
    }

    fn replace_cold_extent_atomic(
        &self,
        lane_id: u16,
        data_frames: &[Frame],
        parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.cold_replace_calls.fetch_add(1, Ordering::Relaxed);
        Self::maybe_pause(
            &self.cold_commit_pause,
            lane_id,
            "FaultBackend::replace_cold_extent_atomic",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_cold_replace_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected replace_cold_extent_atomic failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner
            .replace_cold_extent_atomic(lane_id, data_frames, parity_frames, new_meta)
    }

    fn supports_hot_rotation(&self) -> bool {
        self.inner.supports_hot_rotation()
    }

    fn has_sealed_hot_segment(&self, lane_id: u16) -> io::Result<bool> {
        self.inner.has_sealed_hot_segment(lane_id)
    }

    fn rotate_hot_lane(&self, lane_id: u16) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.rotate_hot_lane(lane_id)
    }

    fn sealed_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let _g = self.freeze.read().unwrap();
        self.inner.sealed_frame_count(lane_id)
    }

    fn read_sealed_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<Frame>> {
        let _g = self.freeze.read().unwrap();
        self.inner
            .read_sealed_frames_batch(lane_id, start_idx, count)
    }

    fn read_sealed_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut Frame,
    ) -> io::Result<bool> {
        let _g = self.freeze.read().unwrap();
        self.inner.read_sealed_parity_frame(lane_id, stripe_id, out)
    }

    fn write_sealed_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.write_sealed_frame(lane_id, frame_idx, frame)
    }

    fn fdatasync_sealed_hot(&self, lane_id: u16) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.fdatasync_sealed_hot(lane_id)
    }

    fn retire_sealed_hot_segment(&self, lane_id: u16) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner.retire_sealed_hot_segment(lane_id)
    }

    fn commit_cold_delta_no_truncate(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[Frame],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.cold_delta_calls.fetch_add(1, Ordering::Relaxed);
        Self::maybe_pause(
            &self.cold_commit_pause,
            lane_id,
            "FaultBackend::commit_cold_delta_no_truncate",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_cold_delta_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected commit_cold_delta failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner.commit_cold_delta_no_truncate(
            lane_id,
            base_data_frames,
            delta_data_frames,
            delta_parity_start_stripe,
            delta_parity_frames,
            new_meta,
        )
    }

    fn replace_cold_extent_atomic_no_truncate(
        &self,
        lane_id: u16,
        data_frames: &[Frame],
        parity_frames: &[Frame],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.cold_replace_calls.fetch_add(1, Ordering::Relaxed);
        Self::maybe_pause(
            &self.cold_commit_pause,
            lane_id,
            "FaultBackend::replace_cold_extent_atomic_no_truncate",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_cold_replace_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected replace_cold_extent_atomic failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner.replace_cold_extent_atomic_no_truncate(
            lane_id,
            data_frames,
            parity_frames,
            new_meta,
        )
    }

    fn supports_cold_segments(&self) -> bool {
        !self.segments_disabled.load(Ordering::SeqCst) && self.inner.supports_cold_segments()
    }

    fn read_cold_manifest(&self, lane_id: u16) -> io::Result<Option<ColdManifest>> {
        self.inner.read_cold_manifest(lane_id)
    }

    fn read_cold_segment(
        &self,
        lane_id: u16,
        segment: &ColdSegment,
    ) -> io::Result<(Vec<Frame>, Vec<Frame>)> {
        self.segment_reads.fetch_add(1, Ordering::Relaxed);
        let hook = self.on_segment_read_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(lane_id);
        }
        let _g = self.freeze.read().unwrap();
        self.inner.read_cold_segment(lane_id, segment)
    }

    fn repair_cold_segment_frame(
        &self,
        lane_id: u16,
        segment: &ColdSegment,
        frame_idx: u64,
        frame: &Frame,
    ) -> io::Result<()> {
        let _g = self.freeze.read().unwrap();
        self.inner
            .repair_cold_segment_frame(lane_id, segment, frame_idx, frame)
    }

    fn commit_cold_segments(
        &self,
        lane_id: u16,
        commit: &ColdCommit<'_>,
    ) -> io::Result<ColdManifest> {
        self.cold_replace_calls.fetch_add(1, Ordering::Relaxed);
        Self::maybe_pause(
            &self.cold_commit_pause,
            lane_id,
            "FaultBackend::commit_cold_segments",
        );
        if self.fail_replace_all.load(Ordering::SeqCst)
            || self.fail_cold_replace_once[lane_id as usize].swap(false, Ordering::SeqCst)
        {
            return Err(io::Error::other(format!(
                "injected commit_cold_segments failure on lane {lane_id}"
            )));
        }
        let _g = self.freeze.read().unwrap();
        self.inner.commit_cold_segments(lane_id, commit)
    }

    fn cold_version(&self, lane_id: u16) -> io::Result<Option<(u64, u64)>> {
        self.inner.cold_version(lane_id)
    }
}

fn copy_dir_files(src: &Path, dst: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let Ok(entry) = entry else { continue };
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_file()
            && let Err(e) = std::fs::copy(entry.path(), dst.join(entry.file_name()))
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(e);
        }
    }
    Ok(())
}

/// 1. Crashes during concurrent `put_key` + `try_compact` across many seeds, with
///    unsynced writes randomly dropped, reordered, 512B-torn, or 4KB-corrupted.
///
/// Captures crash images both from backend hooks (`write_frame`, `fdatasync_lane`,
/// `replace_lane_atomic`) and from a concurrent crash-sampling thread while writers
/// and compaction race. Verifies the full happens-before durability model, token
/// monotonicity, and `is_durable` soundness on every single crash image.
#[test]
fn concurrent_put_compact_crash_many_seeds() {
    let seeds = sweep_seeds(64);
    let num_lanes = 4usize;
    let num_keys = 32u32;
    let probe_keys = vec![b"tk:never_0".to_vec(), b"tk:never_1".to_vec()];

    for seed in 0..seeds {
        let with_codec = true;
        let enable_parity = seed.is_multiple_of(2);
        let enable_dedup = seed.is_multiple_of(3);
        let opts = db_opts(
            num_lanes,
            with_codec,
            enable_parity,
            enable_dedup,
            Duration::from_secs(60),
            0,
        );

        let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap());
        let model = Arc::new(DurabilityModel::new(num_lanes));

        type CrashSample = (&'static str, Vec<OpRecord>, SimBackend, Vec<OpRecord>);
        let samples: Arc<Mutex<Vec<CrashSample>>> = Arc::new(Mutex::new(Vec::new()));
        let sample_counter = Arc::new(AtomicU64::new(0));
        let max_hook_samples = 6usize;

        // Capture mid-flight crash images at write_frame, fdatasync_lane, and replace_lane_atomic.
        {
            let backend_ref = Arc::clone(&backend);
            let db_ref = Arc::clone(&db);
            let model_ref = Arc::clone(&model);
            let samples_ref = Arc::clone(&samples);
            let counter_ref = Arc::clone(&sample_counter);
            backend.set_write_hook(Some(Arc::new(move |_lane, frame_idx| {
                if frame_idx.is_multiple_of(3) {
                    let c = counter_ref.fetch_add(1, Ordering::Relaxed);
                    if (c as usize) < max_hook_samples {
                        let acked = model_ref
                            .snapshot_acked_before_crash("hook write_frame", db_ref.wal());
                        let crashed = backend_ref
                            .inner()
                            .crash_and_reboot(seed.wrapping_mul(997) ^ c.wrapping_mul(131));
                        let all = model_ref.snapshot_all_after_crash();
                        samples_ref
                            .lock()
                            .unwrap()
                            .push(("write_frame", acked, crashed, all));
                    }
                }
            })));
        }
        {
            let backend_ref = Arc::clone(&backend);
            let db_ref = Arc::clone(&db);
            let model_ref = Arc::clone(&model);
            let samples_ref = Arc::clone(&samples);
            let counter_ref = Arc::clone(&sample_counter);
            backend.set_replace_pre_hook(Some(Arc::new(move |lane| {
                let c = counter_ref.fetch_add(1, Ordering::Relaxed);
                let acked =
                    model_ref.snapshot_acked_before_crash("hook replace_lane_atomic", db_ref.wal());
                let crashed = backend_ref
                    .inner()
                    .crash_and_reboot(seed.wrapping_mul(4099) ^ (lane as u64) ^ c);
                let all = model_ref.snapshot_all_after_crash();
                samples_ref
                    .lock()
                    .unwrap()
                    .push(("pre_replace", acked, crashed, all));
            })));
        }

        let writers_done = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(num_lanes + 2));
        let version_counter = Arc::new(AtomicU64::new(1));

        thread::scope(|scope| {
            let mut writer_handles = Vec::new();
            for wid in 0..num_lanes {
                let db = Arc::clone(&db);
                let model = Arc::clone(&model);
                let barrier = Arc::clone(&barrier);
                let version_counter = Arc::clone(&version_counter);
                writer_handles.push(scope.spawn(move || {
                    let mut rng = Rng::new(seed.wrapping_mul(1009) + wid as u64 + 1);
                    let mut last_lane_lsn = vec![0u64; num_lanes];
                    barrier.wait();
                    for step in 0..48u64 {
                        let key_id = (rng.next_u64() % num_keys as u64) as u32;
                        // Mix dedicated-lane and cross-lane writes.
                        let lane = if step.is_multiple_of(4) {
                            ((wid + (step as usize / 4)) % num_lanes) as u16
                        } else {
                            wid as u16
                        };
                        let ver = version_counter.fetch_add(1, Ordering::Relaxed);
                        let len = if step.is_multiple_of(19) { 4500 } else { 192 };
                        let k = key_bytes(key_id);
                        let v = encode_val(seed as u32, key_id, wid as u32, ver, lane, len);

                        let op_id = model.begin_put(k.clone(), v.clone());
                        let tok = db.put_key(lane, &k, &v).unwrap();
                        assert_eq!(tok.lane_id, lane);
                        if lane as usize == wid {
                            assert!(
                                tok.lsn >= last_lane_lsn[lane as usize],
                                "seed {seed} lane {lane}: durability token went backwards ({} < {})",
                                tok.lsn,
                                last_lane_lsn[lane as usize]
                            );
                        }
                        last_lane_lsn[lane as usize] = last_lane_lsn[lane as usize].max(tok.lsn);
                        model.finish_op(op_id, tok);

                        // Mix flush_and_sync_lane, flush_lane_for_commit, output_gate, and unsynced writes.
                        match rng.next_u64() % 5 {
                            0 => {
                                let d = db.wal().flush_and_sync_lane(lane).unwrap();
                                assert!(d >= tok.lsn);
                                assert!(db.wal().is_durable(tok));
                                model.mark_lane_acked_up_to(lane, d);
                                model.mark_acked(op_id);
                            }
                            1 => {
                                let d = db.wal().flush_lane_for_commit(lane).unwrap();
                                assert!(d >= tok.lsn);
                                assert!(db.wal().is_durable(tok));
                                model.mark_lane_acked_up_to(lane, d);
                                model.mark_acked(op_id);
                            }
                            2 => {
                                let causal = CausalTokenVec::from_token(tok);
                                let (ok, _) = db.output_gate(&causal, || true);
                                assert!(ok);
                                assert!(db.wal().is_durable(tok));
                                model.mark_acked(op_id);
                            }
                            _ => {
                                // Intentionally leave unsynced to exercise volatile drops & tears!
                                model.poll_frontier_and_tokens("writer poll", db.wal());
                            }
                        }
                    }
                }));
            }

            let compactor = {
                let db = Arc::clone(&db);
                let model = Arc::clone(&model);
                let barrier = Arc::clone(&barrier);
                let writers_done = Arc::clone(&writers_done);
                scope.spawn(move || {
                    barrier.wait();
                    let mut rounds = 0usize;
                    while !writers_done.load(Ordering::Acquire) || rounds < 2 {
                        let rep = db.try_compact().expect("try_compact failed");
                        assert!(
                            rep.lthash_verified && rep.crc_combine_verified,
                            "seed {seed}: compaction proof failed: {rep:?}"
                        );
                        model.poll_frontier_and_tokens("post-compact poll", db.wal());
                        rounds += 1;
                    }
                })
            };

            // Async crash-sampler thread polling frontier monotonicity while writers + compactor race.
            let sampler = {
                let backend = Arc::clone(&backend);
                let db = Arc::clone(&db);
                let model = Arc::clone(&model);
                let samples = Arc::clone(&samples);
                let barrier = Arc::clone(&barrier);
                let writers_done = Arc::clone(&writers_done);
                scope.spawn(move || {
                    barrier.wait();
                    let mut n = 0u64;
                    while !writers_done.load(Ordering::Acquire) && n < 4 {
                        let acked =
                            model.snapshot_acked_before_crash("async sampler", db.wal());
                        let crashed = backend
                            .inner()
                            .crash_and_reboot(seed.wrapping_mul(65537) ^ n.wrapping_mul(313));
                        let all = model.snapshot_all_after_crash();
                        samples
                            .lock()
                            .unwrap()
                            .push(("async_race", acked, crashed, all));
                        n += 1;
                        thread::yield_now();
                    }
                })
            };

            for h in writer_handles {
                h.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            compactor.join().unwrap();
            sampler.join().unwrap();
        });

        backend.set_write_hook(None);
        backend.set_replace_pre_hook(None);

        // Capture a final post-race crash (with any remaining trailing unsynced writes).
        let acked_final = model.snapshot_acked_before_crash("final", db.wal());
        let crashed_final = backend
            .inner()
            .crash_and_reboot(seed.wrapping_mul(0x9E37_79B9) ^ 0xF1FA_1234);
        let all_final = model.snapshot_all_after_crash();
        samples
            .lock()
            .unwrap()
            .push(("final", acked_final, crashed_final, all_final));

        let taken = std::mem::take(&mut *samples.lock().unwrap());
        assert!(!taken.is_empty(), "seed {seed}: expected crash samples");

        for (idx, (tag, acked_before, crashed_disk, all_after)) in taken.into_iter().enumerate() {
            let reopened = KibanOmega::open_with_backend(Arc::new(crashed_disk), opts.clone())
                .unwrap_or_else(|e| {
                    panic!("seed {seed} sample {idx} ({tag}): reopen failed: {e:?}")
                });
            verify_reopened_against_model(
                &format!("seed={seed} sample={idx} ({tag})"),
                &reopened,
                &acked_before,
                &all_after,
                &probe_keys,
            );
        }
    }
}

/// 2. Key K has v1 durable and v2 only buffered (unsynced) while compaction runs,
///    then crashes under many seeds (dropping, reordering, tearing unsynced frames).
///    On every crash image, K MUST recover as either v1 or v2 — never None, never corrupt.
#[test]
fn buffered_v2_over_durable_v1_during_compaction_crash() {
    let crash_seeds = sweep_seeds(32);
    let num_lanes = 2usize;
    let k = key_bytes(77);
    let v1 = encode_val(1, 77, 1, 1, 0, 256);
    let v2_same = encode_val(1, 77, 1, 2, 0, 256);
    let v2_other = encode_val(1, 77, 2, 3, 1, 256);

    // Sub-case A: v1 durable on lane 0, v2 buffered (unsynced) on lane 0 before compaction starts.
    // Capture crashes inside fdatasync_lane, inside replace_lane_atomic, and with an injected
    // fdatasync failure during compaction so v2's frames remain unsynced/torn on power loss.
    for seed in 0..crash_seeds {
        let opts = db_opts(num_lanes, true, true, false, Duration::from_secs(60), 0);
        let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap());

        // Write filler keys so compaction always has compressible cold candidates.
        for i in 0..8u32 {
            let fk = key_bytes(100 + i);
            let fv = encode_val(1, 100 + i, 0, 1, 0, 256);
            db.put_key(0, &fk, &fv).unwrap();
        }
        let tok1 = db.put_key(0, &k, &v1).unwrap();
        db.wal().flush_and_sync_lane(0).unwrap();
        assert!(db.wal().is_durable(tok1));

        // Buffer v2 WITHOUT syncing.
        let _tok2 = db.put_key(0, &k, &v2_same).unwrap();

        type CapturedImg = (&'static str, SimBackend);
        let captured: Arc<Mutex<Vec<CapturedImg>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let b = Arc::clone(&backend);
            let cap = Arc::clone(&captured);
            backend.set_fdatasync_pre_hook(Some(Arc::new(move |lane| {
                if lane == 0 {
                    cap.lock().unwrap().push((
                        "pre_fdatasync_in_compact",
                        b.inner().crash_and_reboot(seed.wrapping_mul(31) ^ 0x11),
                    ));
                }
            })));
        }
        {
            let b = Arc::clone(&backend);
            let cap = Arc::clone(&captured);
            backend.set_replace_pre_hook(Some(Arc::new(move |lane| {
                if lane == 0 {
                    cap.lock().unwrap().push((
                        "pre_replace_in_compact",
                        b.inner().crash_and_reboot(seed.wrapping_mul(37) ^ 0x22),
                    ));
                }
            })));
        }

        // On odd seeds, inject a fdatasync failure on lane 0 during compaction so v2 stays unsynced!
        if !seed.is_multiple_of(2) {
            backend.fail_fdatasync_once(0);
            let res = db.try_compact();
            assert!(res.is_err(), "seed {seed}: expected compaction to fail on fdatasync error");
        } else {
            let rep = db.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
        }

        backend.set_fdatasync_pre_hook(None);
        backend.set_replace_pre_hook(None);
        captured.lock().unwrap().push((
            "post_compact_attempt",
            backend.inner().crash_and_reboot(seed.wrapping_mul(43) ^ 0x33),
        ));

        for (tag, img) in std::mem::take(&mut *captured.lock().unwrap()) {
            let reopened = KibanOmega::open_with_backend(Arc::new(img), opts.clone()).unwrap();
            let got = reopened.get_key(&k);
            assert!(
                got.as_deref() == Some(v1.as_slice()) || got.as_deref() == Some(v2_same.as_slice()),
                "subcase A seed={seed} ({tag}): expected v1 or v2, got {:?}",
                got.as_deref().and_then(decode_val),
            );
        }
    }

    // Sub-case B: v1 durable on lane 0; pause compaction in-flight on lane 0 while another
    // thread buffers v2 (unsynced) on lane 1; crash BOTH while compaction is paused and after
    // compaction finishes.
    for seed in 0..crash_seeds {
        let opts = db_opts(num_lanes, true, true, false, Duration::from_secs(60), 0);
        let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap());

        let tok1 = db.put_key(0, &k, &v1).unwrap();
        db.wal().flush_and_sync_lane(0).unwrap();
        assert!(db.wal().is_durable(tok1));

        let (entered, release) = backend.set_replace_pause(Some(0));
        let db_compact = Arc::clone(&db);
        let compactor = thread::spawn(move || db_compact.try_compact());

        entered.wait("subcase B compaction entered replace_lane_atomic", WAIT_TIMEOUT);

        // While lane 0 is paused mid-compaction, buffer v2 on lane 1 (unsynced).
        let _tok2 = db.put_key(1, &k, &v2_other).unwrap();
        let crash_mid = backend.inner().crash_and_reboot(seed.wrapping_mul(53) ^ 0x44);

        release.set();
        let rep = compactor.join().unwrap().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        let crash_post = backend.inner().crash_and_reboot(seed.wrapping_mul(59) ^ 0x55);

        for (tag, img) in [("paused_mid_compact", crash_mid), ("post_compact", crash_post)] {
            let reopened = KibanOmega::open_with_backend(Arc::new(img), opts.clone()).unwrap();
            let got = reopened.get_key(&k);
            assert!(
                got.as_deref() == Some(v1.as_slice()) || got.as_deref() == Some(v2_other.as_slice()),
                "subcase B seed={seed} ({tag}): expected v1 or v2, got {:?}",
                got.as_deref().and_then(decode_val),
            );
        }
    }

    // Sub-case C: v1 is durable AND already cold-compacted, then v2 is buffered (unsynced)
    // and a second compaction fails on replace_lane_atomic; crash must still preserve v1 or v2.
    {
        let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 0);
        let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
        let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
        let tok1 = db.put_key(0, &k, &v1).unwrap();
        db.wal().flush_and_sync_lane(0).unwrap();
        assert!(db.wal().is_durable(tok1));
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);

        let _tok2 = db.put_key(0, &k, &v2_same).unwrap();
        backend.fail_replace_once(0);
        assert!(db.try_compact().is_err());

        for seed in 0..crash_seeds {
            let img = backend.inner().crash_and_reboot(seed.wrapping_mul(67) ^ 0x66);
            let reopened = KibanOmega::open_with_backend(Arc::new(img), opts.clone()).unwrap();
            let got = reopened.get_key(&k);
            assert!(
                got.as_deref() == Some(v1.as_slice()) || got.as_deref() == Some(v2_same.as_slice()),
                "subcase C seed={seed}: expected v1 or v2, got {:?}",
                got.as_deref().and_then(decode_val),
            );
        }
    }
}

/// 3. The same key written through different lanes (ascending, descending, alternating,
///    and interleaved with compactions), then compact, crash and reopen — tested on both
///    `SimBackend` and `FileBackend` (cold extents).
#[test]
fn same_key_across_lanes_compact_crash_reopen() {
    let num_lanes = 4usize;
    let num_keys = 24u32;

    // Part A: SimBackend with codec+dedup on and off, including >4KB multi-frame values.
    for &with_codec in &[false, true] {
        let opts = db_opts(num_lanes, with_codec, true, with_codec, Duration::from_secs(60), 0);
        let mut disk = Arc::new(SimBackend::new(num_lanes));
        let mut expected: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut ver = 0u64;

        for cycle in 0..3u32 {
            let db = KibanOmega::open_with_backend(Arc::clone(&disk), opts.clone()).unwrap();
            if cycle > 0 {
                for (k, v) in &expected {
                    assert_eq!(
                        db.get_key(k).as_deref(),
                        Some(v.as_slice()),
                        "sim codec={with_codec} cycle={cycle} on_open mismatch"
                    );
                }
            }

            // Write every key across all 4 lanes in alternating directions, compacting mid-way.
            for key_id in 0..num_keys {
                let k = key_bytes(key_id);
                let lanes: [u16; 4] = if (key_id + cycle).is_multiple_of(2) {
                    [0, 1, 2, 3]
                } else {
                    [3, 2, 1, 0]
                };
                for (step, &lane) in lanes.iter().enumerate() {
                    ver += 1;
                    let len = if step == 2 && key_id.is_multiple_of(5) {
                        5000
                    } else {
                        220
                    };
                    let v = encode_val(cycle, key_id, 0, ver, lane, len);
                    db.put_key(lane, &k, &v).unwrap();
                    expected.insert(k.clone(), v);
                }
            }

            let rep = db.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);

            // Overwrite half the keys on a different lane AFTER compact, sync, then compact again.
            for key_id in (0..num_keys).step_by(2) {
                ver += 1;
                let k = key_bytes(key_id);
                let lane = ((key_id + cycle + 1) % num_lanes as u32) as u16;
                let v = encode_val(cycle + 10, key_id, 1, ver, lane, 240);
                db.put_key(lane, &k, &v).unwrap();
                expected.insert(k, v);
            }
            db.sync_all().unwrap();
            let rep2 = db.try_compact().unwrap();
            assert!(rep2.lthash_verified && rep2.crc_combine_verified);
            assert_eq!(db.snapshot().lthash, expected_lthash(&expected));

            // Crash and reopen on next cycle.
            disk = Arc::new(disk.crash_and_reboot(700 + cycle as u64 * 17 + with_codec as u64));
        }

        let reopened = KibanOmega::open_with_backend(disk, opts).unwrap();
        for (k, v) in &expected {
            assert_eq!(
                reopened.get_key(k).as_deref(),
                Some(v.as_slice()),
                "sim codec={with_codec} final reopen mismatch for {:?}",
                String::from_utf8_lossy(k)
            );
        }
        assert_eq!(reopened.snapshot().lthash, expected_lthash(&expected));
    }

    // Part B: FileBackend (immutable cold extents per lane!) — ensures cross-lane cold
    // extents resolve the newest version after multiple compactions and full WAL+extent replay.
    let dir = TempDir::new("cross_lane_file");
    let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 0);
    let mut expected: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut ver = 0u64;
    for cycle in 0..4u32 {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for (k, v) in &expected {
            assert_eq!(
                db.get_key(k).as_deref(),
                Some(v.as_slice()),
                "file cycle={cycle} on_open mismatch"
            );
        }
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            let lane = ((key_id + cycle) % num_lanes as u32) as u16;
            ver += 1;
            let v = encode_val(cycle, key_id, 2, ver, lane, 260);
            db.put_key(lane, &k, &v).unwrap();
            expected.insert(k, v);
        }
        let rep = db.try_compact().unwrap();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        db.sync_all().unwrap();
    }
    let final_db = KibanOmega::open(dir.path(), opts).unwrap();
    for (k, v) in &expected {
        assert_eq!(final_db.get_key(k).as_deref(), Some(v.as_slice()));
    }
    assert_eq!(final_db.snapshot().lthash, expected_lthash(&expected));
}

/// 4. Delete, compact, crash, reopen, then re-insert — including cross-lane deletes,
///    acked vs unacked deletes, multi-cycle delete/re-insert, and both `SimBackend`
///    and `FileBackend` (cold extents + checkpoint).
///
/// Uses only public `WalEngine::put` / `WalEngine::delete` and `KibanOmega` APIs
/// (never inspects internal `live_keys`).
#[test]
fn delete_compact_crash_reopen_reinsert() {
    let num_lanes = 4usize;
    let codec = train_codec();
    let opts = db_opts(num_lanes, true, true, false, Duration::from_secs(60), 0);

    // Part A: SimBackend — same-lane delete, cross-lane delete, unacked delete, compact, crash,
    // reopen, then re-insert + compact + crash + reopen.
    {
        let disk = Arc::new(SimBackend::new(num_lanes));
        let wal_cfg = WalConfig {
            num_lanes,
            enable_parity: true,
            bg_flush_interval: Duration::from_secs(60),
            arena_capacity: 256 * 1024,
        };
        let wal = WalEngine::new(Arc::clone(&disk), wal_cfg);
        let model = DurabilityModel::new(num_lanes);

        let k_same = key_bytes(1);
        let k_cross = key_bytes(2);
        let k_keep = key_bytes(3);
        let k_unacked_del = key_bytes(4);

        let v_same_1 = encode_val(1, 1, 0, 1, 0, 240);
        let v_cross_1 = encode_val(1, 2, 0, 1, 0, 240);
        let v_keep = encode_val(1, 3, 0, 1, 1, 240);
        let v_unacked_1 = encode_val(1, 4, 0, 1, 2, 240);

        let op_same = model.begin_put(k_same.clone(), v_same_1.clone());
        let (id_same, t_same) = wal.put(0, b"kv:", &k_same, &v_same_1, None, None).unwrap();
        model.finish_op(op_same, t_same);
        let op_cross_l0 = model.begin_put(k_cross.clone(), v_cross_1.clone());
        let (_id_cross_l0, t_cross_l0) = wal.put(0, b"kv:", &k_cross, &v_cross_1, None, None).unwrap();
        model.finish_op(op_cross_l0, t_cross_l0);
        // Overwrite k_cross on lane 1 so BOTH lane 0 and lane 1 hold durable copies;
        // deleting lane 1's copy relies on lane 1's tombstone surviving compaction so
        // lane 0's older copy cannot resurrect!
        let v_cross_1b = encode_val(1, 2, 1, 2, 1, 240);
        let op_cross = model.begin_put(k_cross.clone(), v_cross_1b.clone());
        let (id_cross, t_cross) = wal.put(1, b"kv:", &k_cross, &v_cross_1b, None, None).unwrap();
        model.finish_op(op_cross, t_cross);
        let op_keep = model.begin_put(k_keep.clone(), v_keep.clone());
        let (_id_keep, t_keep) = wal.put(1, b"kv:", &k_keep, &v_keep, None, None).unwrap();
        model.finish_op(op_keep, t_keep);
        let op_unacked_put = model.begin_put(k_unacked_del.clone(), v_unacked_1.clone());
        let (id_unacked, t_unacked_put) = wal
            .put(2, b"kv:", &k_unacked_del, &v_unacked_1, None, None)
            .unwrap();
        model.finish_op(op_unacked_put, t_unacked_put);
        wal.sync_all().unwrap();
        model.poll_frontier_and_tokens("del pre-compact", &wal);

        // Compact once BEFORE deleting so the original versions are cold-compressed.
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        // Same-lane delete (lane 0) and cross-lane delete (written on lane 0, deleted on lane 1).
        let op_del_same = model.begin_delete(k_same.clone());
        let tok_del_same = wal.delete(0, b"kv:", &k_same, id_same, None).unwrap();
        model.finish_op(op_del_same, tok_del_same);
        let op_del_cross = model.begin_delete(k_cross.clone());
        let tok_del_cross = wal.delete(1, b"kv:", &k_cross, id_cross, None).unwrap();
        model.finish_op(op_del_cross, tok_del_cross);
        // Also write a fresh compressible key on lanes 0 and 1 so the upcoming compaction
        // actually rewrites both deleting lanes (testing that tombstones are preserved
        // across lane rewrite and prevent older cross-lane copies from resurrecting).
        let k_trigger0 = key_bytes(50);
        let v_trigger0 = encode_val(1, 50, 0, 1, 0, 240);
        let op_tr0 = model.begin_put(k_trigger0.clone(), v_trigger0.clone());
        let (_, t_tr0) = wal.put(0, b"kv:", &k_trigger0, &v_trigger0, None, None).unwrap();
        model.finish_op(op_tr0, t_tr0);
        let k_trigger1 = key_bytes(51);
        let v_trigger1 = encode_val(1, 51, 0, 1, 1, 240);
        let op_tr1 = model.begin_put(k_trigger1.clone(), v_trigger1.clone());
        let (_, t_tr1) = wal.put(1, b"kv:", &k_trigger1, &v_trigger1, None, None).unwrap();
        model.finish_op(op_tr1, t_tr1);
        wal.flush_and_sync_lane(0).unwrap();
        wal.flush_and_sync_lane(1).unwrap();
        assert!(wal.is_durable(tok_del_same));
        assert!(wal.is_durable(tok_del_cross));
        model.poll_frontier_and_tokens("del post-sync", &wal);

        // Compact AFTER acked deletes — tombstones MUST NOT be dropped if older copies could
        // resurrect or if cross-lane state exists!
        wal.compact_cold_records_verified(Some(&codec), None).unwrap();

        // Issue an UNACKED delete on lane 2 (not synced!) right before crash.
        let op_unacked_del = model.begin_delete(k_unacked_del.clone());
        let tok_unacked = wal.delete(2, b"kv:", &k_unacked_del, id_unacked, None).unwrap();
        model.finish_op(op_unacked_del, tok_unacked);

        let acked_before = model.snapshot_acked_before_crash("del crash", &wal);

        // Test several crash seeds so the unacked delete is dropped, flushed, and torn.
        for seed in 0..8u64 {
            let crashed = Arc::new(disk.crash_and_reboot(900 + seed));
            let all_after = model.snapshot_all_after_crash();
            let reopened = KibanOmega::open_with_backend(Arc::clone(&crashed), opts.clone()).unwrap();
            verify_reopened_against_model(
                &format!("delete_part_a seed={seed}"),
                &reopened,
                &acked_before,
                &all_after,
                &[b"tk:never_del".to_vec()],
            );

            assert_eq!(
                reopened.get_key(&k_same),
                None,
                "seed {seed}: same-lane acked delete resurrected after compact+crash"
            );
            assert_eq!(
                reopened.get_key(&k_cross),
                None,
                "seed {seed}: cross-lane acked delete resurrected after compact+crash"
            );
            assert_eq!(
                reopened.get_key(&k_keep).as_deref(),
                Some(v_keep.as_slice()),
                "seed {seed}: surviving key lost"
            );
            let got_unacked = reopened.get_key(&k_unacked_del);
            assert!(
                got_unacked.is_none() || got_unacked.as_deref() == Some(v_unacked_1.as_slice()),
                "seed {seed}: unacked delete produced corrupt value {:?}",
                got_unacked.as_deref().and_then(decode_val)
            );

            // Re-insert both deleted keys (on different lanes than before!), compact, crash, reopen.
            let v_same_2 = encode_val(2, 1, 1, 2, 3, 280);
            let v_cross_2 = encode_val(2, 2, 1, 2, 2, 280);
            let t1 = reopened.put_key(3, &k_same, &v_same_2).unwrap();
            let t2 = reopened.put_key(2, &k_cross, &v_cross_2).unwrap();
            reopened.sync_all().unwrap();
            assert!(reopened.wal().is_durable(t1));
            assert!(reopened.wal().is_durable(t2));
            let rep = reopened.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);

            let crashed2 = Arc::new(crashed.crash_and_reboot(950 + seed));
            let reopened2 = KibanOmega::open_with_backend(crashed2, opts.clone()).unwrap();
            assert_eq!(
                reopened2.get_key(&k_same).as_deref(),
                Some(v_same_2.as_slice()),
                "seed {seed}: re-inserted k_same lost after compact+crash"
            );
            assert_eq!(
                reopened2.get_key(&k_cross).as_deref(),
                Some(v_cross_2.as_slice()),
                "seed {seed}: re-inserted k_cross lost after compact+crash"
            );
            assert_eq!(
                reopened2.get_key(&k_keep).as_deref(),
                Some(v_keep.as_slice()),
                "seed {seed}: k_keep lost after re-insert cycle"
            );
        }
    }

    // Part B: FileBackend (cold extents + checkpoints) — delete, compact, reopen both with
    // and without checkpoint, then re-insert, compact, and reopen again.
    {
        let dir = TempDir::new("delete_reinsert_file");
        let file_opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 1);

        // Seed initial keys via WalEngine so we hold their exact MemoryIds without touching internals.
        let mut saved_ids: HashMap<Vec<u8>, MemoryId> = HashMap::new();
        let mut expected = BTreeMap::new();
        {
            let fb = Arc::new(FileBackend::open(dir.path(), num_lanes).unwrap());
            let wal = WalEngine::new(
                fb,
                WalConfig {
                    num_lanes,
                    enable_parity: true,
                    bg_flush_interval: Duration::from_secs(60),
                    arena_capacity: 256 * 1024,
                },
            );
            for key_id in 0..20u32 {
                let k = key_bytes(key_id);
                let lane = (key_id as usize % num_lanes) as u16;
                let v = encode_val(10, key_id, 0, 1, lane, 256);
                let (id, _) = wal.put(lane, b"kv:", &k, &v, None, None).unwrap();
                saved_ids.insert(k.clone(), id);
                expected.insert(k, v);
            }
            wal.sync_all().unwrap();
        }

        // Reopen with KibanOmega, compact once (builds cold extent gen 1 + checkpoint),
        // then delete half the keys (mix of same-lane and cross-lane deletes) and compact again.
        {
            let db = KibanOmega::open(dir.path(), file_opts.clone()).unwrap();
            let rep = db.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);

            for key_id in (0..20u32).step_by(2) {
                let k = key_bytes(key_id);
                let id = saved_ids[&k];
                let del_lane = ((key_id as usize + 1) % num_lanes) as u16;
                let tok = db.wal().delete(del_lane, b"kv:", &k, id, None).unwrap();
                db.wal().flush_and_sync_lane(del_lane).unwrap();
                assert!(db.wal().is_durable(tok));
                expected.remove(&k);
            }
            // Write a fresh compressible key on every lane so delta compaction actually
            // commits on all deleting lanes (preserving tombstones across cold delta commit).
            for lane in 0..num_lanes as u16 {
                let kid = 100 + lane as u32;
                let k = key_bytes(kid);
                let v = encode_val(11, kid, 0, 1, lane, 256);
                db.put_key(lane, &k, &v).unwrap();
                expected.insert(k, v);
            }
            let rep2 = db.try_compact().unwrap();
            assert!(rep2.lthash_verified && rep2.crc_combine_verified);
            db.sync_all().unwrap();
        }

        // Verify reopen WITH checkpoint.
        {
            let db = KibanOmega::open(dir.path(), file_opts.clone()).unwrap();
            assert!(db.loaded_from_checkpoint());
            for key_id in 0..20u32 {
                let k = key_bytes(key_id);
                assert_eq!(
                    db.get_key(&k),
                    expected.get(&k).cloned(),
                    "file ckpt reopen mismatch for key_id={key_id}"
                );
            }
        }

        // Delete checkpoint and verify full cold-extent + WAL replay matches.
        std::fs::remove_file(dir.ckpt_path()).unwrap();
        {
            let db = KibanOmega::open(dir.path(), file_opts.clone()).unwrap();
            assert!(!db.loaded_from_checkpoint());
            for key_id in 0..20u32 {
                let k = key_bytes(key_id);
                assert_eq!(
                    db.get_key(&k),
                    expected.get(&k).cloned(),
                    "file full replay mismatch for key_id={key_id}"
                );
            }

            // Re-insert deleted keys, compact, and sync.
            for key_id in (0..20u32).step_by(2) {
                let k = key_bytes(key_id);
                let lane = ((key_id as usize + 2) % num_lanes) as u16;
                let v = encode_val(20, key_id, 1, 2, lane, 272);
                db.put_key(lane, &k, &v).unwrap();
                expected.insert(k, v);
            }
            let rep = db.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
            db.sync_all().unwrap();
        }

        // Final reopen checks both checkpoint and deleted-checkpoint replay after re-insert.
        for &delete_ckpt in &[false, true] {
            if delete_ckpt {
                std::fs::remove_file(dir.ckpt_path()).unwrap();
            }
            let db = KibanOmega::open(dir.path(), file_opts.clone()).unwrap();
            assert_eq!(db.loaded_from_checkpoint(), !delete_ckpt);
            for (k, v) in &expected {
                assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
            }
            assert_eq!(db.snapshot().lthash, expected_lthash(&expected));
        }
    }
}

/// 5. Compaction whose disk commit fails and is retried — tested on BOTH:
///    - `SimBackend` (`replace_lane_atomic` failures on lane 0, lane 1 mid-compaction, and `fdatasync_lane` failure)
///    - `FileBackend` (`replace_cold_extent_atomic` failure on first compaction AND `commit_cold_delta` failure on delta compaction)
#[test]
fn compaction_disk_commit_failure_and_retry() {
    let num_lanes = 2usize;

    // Part A: SimBackend (`replace_lane_atomic` and `fdatasync_lane` failures + retry).
    {
        let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 0);
        let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
        let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
        let model = DurabilityModel::new(num_lanes);

        let mut expected = BTreeMap::new();
        for key_id in 0..40u32 {
            let k = key_bytes(key_id);
            let lane = (key_id as usize % num_lanes) as u16;
            let v = encode_val(1, key_id, 0, 1, lane, 256);
            let op = model.begin_put(k.clone(), v.clone());
            let tok = db.put_key(lane, &k, &v).unwrap();
            model.finish_op(op, tok);
            expected.insert(k, v);
        }
        db.sync_all().unwrap();
        model.poll_frontier_and_tokens("sim pre-fail", db.wal());

        // Failure 1: fail replace_lane_atomic on lane 0.
        backend.fail_replace_once(0);
        assert!(
            db.try_compact().is_err(),
            "expected try_compact error when lane 0 replace fails"
        );
        model.poll_frontier_and_tokens("sim post-fail-lane0", db.wal());

        // Crash immediately after failed compaction: all acked data must still recover.
        let acked = model.snapshot_acked_before_crash("sim after fail 1", db.wal());
        let img1 = backend.inner().crash_and_reboot(0xFA11_0001);
        let all = model.snapshot_all_after_crash();
        let r1 = KibanOmega::open_with_backend(Arc::new(img1), opts.clone()).unwrap();
        verify_reopened_against_model("sim fail lane 0", &r1, &acked, &all, &[]);

        // Failure 2: let lane 0 succeed, fail lane 1 mid-compaction!
        backend.fail_replace_once(1);
        assert!(
            db.try_compact().is_err(),
            "expected try_compact error when lane 1 replace fails"
        );
        model.poll_frontier_and_tokens("sim post-fail-lane1", db.wal());

        // Add more writes while recovery/retry is pending, then retry compaction cleanly.
        for key_id in 0..10u32 {
            let k = key_bytes(key_id);
            let lane = (key_id as usize % num_lanes) as u16;
            let v = encode_val(2, key_id, 1, 2, lane, 280);
            let op = model.begin_put(k.clone(), v.clone());
            let tok = db.put_key(lane, &k, &v).unwrap();
            model.finish_op(op, tok);
            expected.insert(k, v);
        }
        db.sync_all().unwrap();

        let rep = db.try_compact().expect("retry compaction should succeed");
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert!(rep.cold_compressed_records > 0);
        model.poll_frontier_and_tokens("sim post-retry", db.wal());

        // Verify live + crash reopen after successful retry.
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        let img2 = backend.inner().crash_and_reboot(0xFA11_0002);
        let r2 = KibanOmega::open_with_backend(Arc::new(img2), opts).unwrap();
        for (k, v) in &expected {
            assert_eq!(r2.get_key(k).as_deref(), Some(v.as_slice()));
        }
        assert_eq!(r2.snapshot().lthash, expected_lthash(&expected));
    }

    // Part B: FileBackend (`replace_cold_extent_atomic` AND `commit_cold_delta` failures + retry).
    {
        let dir = TempDir::new("compact_fail_retry_file");
        let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 1);
        let fb = FileBackend::open(dir.path(), num_lanes).unwrap();
        let backend = Arc::new(FaultBackend::new(fb));
        let db = KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap();
        let model = DurabilityModel::new(num_lanes);

        let mut expected = BTreeMap::new();
        for key_id in 0..40u32 {
            let k = key_bytes(key_id);
            let lane = (key_id as usize % num_lanes) as u16;
            let v = encode_val(3, key_id, 0, 1, lane, 256);
            let op = model.begin_put(k.clone(), v.clone());
            let tok = db.put_key(lane, &k, &v).unwrap();
            model.finish_op(op, tok);
            expected.insert(k, v);
        }
        db.sync_all().unwrap();
        model.poll_frontier_and_tokens("file pre-fail-base", db.wal());

        // Inject failure on first cold-extent build (`replace_cold_extent_atomic`).
        backend.fail_cold_replace_once(0);
        backend.fail_replace_once(0); // also catch fallback if backend didn't use cold extents
        assert!(
            db.try_compact().is_err(),
            "expected error on injected cold-extent base commit failure"
        );
        model.poll_frontier_and_tokens("file post-fail-base", db.wal());

        // Retry must succeed cleanly!
        backend.set_fail_replace_all(false);
        let rep1 = db.try_compact().expect("retry base compaction must succeed");
        assert!(rep1.lthash_verified && rep1.crc_combine_verified);
        assert!(rep1.cold_compressed_records > 0);

        // Write a second batch so the next compaction exercises `commit_cold_delta`.
        for key_id in 20..60u32 {
            let k = key_bytes(key_id);
            let lane = (key_id as usize % num_lanes) as u16;
            let v = encode_val(4, key_id, 1, 2, lane, 256);
            let op = model.begin_put(k.clone(), v.clone());
            let tok = db.put_key(lane, &k, &v).unwrap();
            model.finish_op(op, tok);
            expected.insert(k, v);
        }
        db.sync_all().unwrap();

        // Inject failure on cold delta commit (lane 1) AND verify retry converges.
        backend.fail_cold_delta_once(1);
        backend.fail_cold_replace_once(1);
        backend.fail_replace_once(1);
        assert!(
            db.try_compact().is_err(),
            "expected error on injected cold-delta commit failure"
        );
        model.poll_frontier_and_tokens("file post-fail-delta", db.wal());

        let rep2 = db.try_compact().expect("retry delta compaction must succeed");
        assert!(rep2.lthash_verified && rep2.crc_combine_verified);
        db.sync_all().unwrap();
        drop(db);
        drop(backend);

        // Reopen from disk (both with checkpoint and with checkpoint removed) and verify all keys.
        for &remove_ckpt in &[false, true] {
            if remove_ckpt && dir.ckpt_path().exists() {
                std::fs::remove_file(dir.ckpt_path()).unwrap();
            }
            let reopened = KibanOmega::open(dir.path(), opts.clone()).unwrap();
            for (k, v) in &expected {
                assert_eq!(
                    reopened.get_key(k).as_deref(),
                    Some(v.as_slice()),
                    "file retry reopen (remove_ckpt={remove_ckpt}) mismatch"
                );
            }
            assert_eq!(reopened.snapshot().lthash, expected_lthash(&expected));
        }
    }
}

/// 6. File-backed fault-injecting concurrency test with backend-frozen snapshots.
///
/// Why we do NOT do an uncoordinated live userspace directory copy (`cp -r`) while
/// writers and compaction run:
/// - A file-by-file copy reads `wal_lane_XX.ext`, `wal_lane_XX.seg{0,1}.{log,par}`,
///   `wal_lane_XX.log`, and `kiban_omega.ckpt` at different instants.
/// - During compaction, the engine atomically renames `.ext` + dir-fsyncs BEFORE
///   truncating the hot `.log` to zero, and flips ping-pong `.seg0`/`.seg1` before
///   truncating the superseded slot. An uncoordinated copier can read the OLD `.ext`
///   (before rename) and the TRUNCATED hot `.log` (after rename), or read a newer
///   `.ext` pointing to a slot that a subsequent GC already truncated — a time-skewed
///   state that cannot occur on any real crash.
/// - Instead, `FaultBackend<FileBackend>` both injects transient real-backend faults
///   (`fdatasync_lane`, `commit_cold_delta`, `replace_cold_extent_atomic`) under
///   concurrent writers + compaction AND takes backend-frozen point-in-time directory
///   copies (holding `freeze.write()` across the copy so no backend method straddles
///   the copy), opening each copy and verifying the full `DurabilityModel`.
#[test]
fn file_backed_fault_injection_and_frozen_snapshots_under_concurrency() {
    let rounds = if long_mode() { 8 } else { 2 };
    let num_lanes = 4usize;
    let num_keys = 40u32;
    let probe_keys = vec![b"tk:file_absent".to_vec()];

    for round in 0..rounds {
        let dir = TempDir::new(&format!("file_fault_r{round}"));
        let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 1);
        let fb = FileBackend::open(dir.path(), num_lanes).unwrap();
        let backend = Arc::new(FaultBackend::new(fb));
        let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap());
        let model = Arc::new(DurabilityModel::new(num_lanes));

        let writers_done = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(num_lanes + 2));
        let ver_ctr = Arc::new(AtomicU64::new(1));
        type FrozenSnap = (TempDir, Vec<OpRecord>, Vec<OpRecord>);
        let snapshot_dirs: Arc<Mutex<Vec<FrozenSnap>>> =
            Arc::new(Mutex::new(Vec::new()));

        thread::scope(|scope| {
            let mut writers = Vec::new();
            for wid in 0..num_lanes {
                let db = Arc::clone(&db);
                let model = Arc::clone(&model);
                let barrier = Arc::clone(&barrier);
                let ver_ctr = Arc::clone(&ver_ctr);
                writers.push(scope.spawn(move || {
                    let mut rng = Rng::new((round as u64 + 1) * 4099 + wid as u64);
                    barrier.wait();
                    for step in 0..60u64 {
                        let key_id = (rng.next_u64() % num_keys as u64) as u32;
                        let lane = ((wid + (step as usize % 2)) % num_lanes) as u16;
                        let ver = ver_ctr.fetch_add(1, Ordering::Relaxed);
                        let k = key_bytes(key_id);
                        let v = encode_val(round as u32, key_id, wid as u32, ver, lane, 240);

                        let op_id = model.begin_put(k.clone(), v.clone());
                        let tok = db.put_key(lane, &k, &v).unwrap();
                        model.finish_op(op_id, tok);

                        if step.is_multiple_of(5) {
                            let res = if step.is_multiple_of(10) {
                                db.wal().flush_lane_for_commit(lane)
                            } else {
                                db.wal().flush_and_sync_lane(lane)
                            };
                            if let Ok(d) = res {
                                assert!(d >= tok.lsn);
                                model.mark_lane_acked_up_to(lane, d);
                                model.mark_acked(op_id);
                            }
                        }
                    }
                }));
            }

            let compactor = {
                let db = Arc::clone(&db);
                let backend = Arc::clone(&backend);
                let model = Arc::clone(&model);
                let barrier = Arc::clone(&barrier);
                let writers_done = Arc::clone(&writers_done);
                scope.spawn(move || {
                    barrier.wait();
                    let mut iter = 0usize;
                    while !writers_done.load(Ordering::Acquire) || iter < 3 {
                        if iter == 1 {
                            backend.fail_cold_delta_once(0);
                            backend.fail_cold_replace_once(0);
                        }
                        if iter == 2 {
                            backend.fail_fdatasync_once(1);
                        }
                        match db.try_compact() {
                            Ok(rep) => {
                                assert!(rep.lthash_verified && rep.crc_combine_verified);
                            }
                            Err(_) => {
                                // Injected failure — must retry cleanly on next iteration.
                            }
                        }
                        model.poll_frontier_and_tokens("file compactor", db.wal());
                        iter += 1;
                    }
                    // Final fault-free compaction must always succeed.
                    let rep = db.try_compact().expect("final file compaction retry failed");
                    assert!(rep.lthash_verified && rep.crc_combine_verified);
                })
            };

            // Take consistent backend-frozen directory snapshots while writers & compaction run.
            let snap_worker = {
                let db = Arc::clone(&db);
                let backend = Arc::clone(&backend);
                let model = Arc::clone(&model);
                let barrier = Arc::clone(&barrier);
                let writers_done = Arc::clone(&writers_done);
                let snapshot_dirs = Arc::clone(&snapshot_dirs);
                scope.spawn(move || {
                    barrier.wait();
                    let mut taken = 0usize;
                    while !writers_done.load(Ordering::Acquire) && taken < 3 {
                        let copy_dir = TempDir::new(&format!("file_snap_r{round}_{taken}"));
                        let acked =
                            model.snapshot_acked_before_crash("frozen_file_snap", db.wal());
                        backend.with_frozen_backend(|fb| {
                            copy_dir_files(fb.dir(), copy_dir.path()).unwrap();
                        });
                        let all = model.snapshot_all_after_crash();
                        snapshot_dirs.lock().unwrap().push((copy_dir, acked, all));
                        taken += 1;
                        thread::sleep(Duration::from_millis(2));
                    }
                })
            };

            for w in writers {
                w.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            compactor.join().unwrap();
            snap_worker.join().unwrap();
        });

        // Open every frozen snapshot both WITH checkpoint (if present) and WITHOUT checkpoint!
        let snaps = std::mem::take(&mut *snapshot_dirs.lock().unwrap());
        for (idx, (snap_dir, acked, all)) in snaps.into_iter().enumerate() {
            let reopened = KibanOmega::open(snap_dir.path(), opts.clone()).unwrap();
            verify_reopened_against_model(
                &format!("file_frozen round={round} snap={idx} with_ckpt"),
                &reopened,
                &acked,
                &all,
                &probe_keys,
            );
            drop(reopened);

            if snap_dir.ckpt_path().exists() {
                std::fs::remove_file(snap_dir.ckpt_path()).unwrap();
                let reopened_wal = KibanOmega::open(snap_dir.path(), opts.clone()).unwrap();
                verify_reopened_against_model(
                    &format!("file_frozen round={round} snap={idx} wal_only"),
                    &reopened_wal,
                    &acked,
                    &all,
                    &probe_keys,
                );
            }
        }
    }
}

/// 7. Several compactions, then opening with a checkpoint and again with the checkpoint
///    file deleted, comparing FULL contents bit-for-bit (every ordered key, batch queries,
///    deleted keys, minted memories, decay crystals, snapshot LtHash/live_keys/syndrome).
#[test]
fn multi_compaction_checkpoint_vs_deleted_checkpoint_full_comparison() {
    let dir = TempDir::new("ckpt_vs_wal_full");
    let num_lanes = 4usize;
    let opts = db_opts(num_lanes, true, true, true, Duration::from_secs(60), 1);

    let mut expected_kv: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut deleted_keys: Vec<Vec<u8>> = Vec::new();
    let mut expected_minted: Vec<(MemoryId, Vec<u8>)> = Vec::new();
    let mut saved_del_ids: Vec<(Vec<u8>, MemoryId)> = Vec::new();

    // Seed a handful of keys via WalEngine first so we have their MemoryIds for clean deletion.
    {
        let fb = Arc::new(FileBackend::open(dir.path(), num_lanes).unwrap());
        let wal = WalEngine::new(
            fb,
            WalConfig {
                num_lanes,
                enable_parity: true,
                bg_flush_interval: Duration::from_secs(60),
                arena_capacity: 256 * 1024,
            },
        );
        for key_id in 0..16u32 {
            let k = key_bytes(key_id);
            let lane = (key_id as usize % num_lanes) as u16;
            let v = encode_val(0, key_id, 0, 1, lane, 240);
            let (id, _) = wal.put(lane, b"kv:", &k, &v, None, None).unwrap();
            saved_del_ids.push((k.clone(), id));
            expected_kv.insert(k, v);
        }
        wal.sync_all().unwrap();
    }

    // Run 5 compaction cycles with overwrites, cross-lane writes, large values, minted memories,
    // and deletes (plus a post-compaction tail write at the end).
    let cycles = if long_mode() { 10u32 } else { 5u32 };
    let mut ver = 10u64;
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for cycle in 0..cycles {
            for i in 0..120u32 {
                let key_id = 16 + ((i + cycle * 45) % 240);
                let k = key_bytes(key_id);
                let lane = ((key_id + cycle) % num_lanes as u32) as u16;
                ver += 1;
                let len = if i.is_multiple_of(31) { 4800 } else { 220 };
                let v = encode_val(cycle + 1, key_id, 1, ver, lane, len);
                db.put_key(lane, &k, &v).unwrap();
                expected_kv.insert(k, v);
            }
            for a in 0..8u32 {
                let payload = encode_val(cycle + 100, a, 2, ver + a as u64, (a % 4) as u16, 200);
                let (id, _) = db
                    .put_new(
                        a % 4,
                        1.5 + (cycle as f64) * 3.0 + a as f64,
                        1_700_000_000.0 + (cycle as f64) * 100.0 + a as f64,
                        &payload,
                    )
                    .unwrap();
                expected_minted.push((id, payload));
            }
            if cycle == 2 {
                // Delete 8 of the pre-seeded keys mid-way through compaction cycles.
                for (k, id) in saved_del_ids.iter().take(8) {
                    let lane = (deleted_keys.len() % num_lanes) as u16;
                    db.wal().delete(lane, b"kv:", k, *id, None).unwrap();
                    expected_kv.remove(k);
                    deleted_keys.push(k.clone());
                }
            }
            let rep = db.try_compact().unwrap();
            assert!(
                rep.lthash_verified && rep.crc_combine_verified,
                "cycle {cycle}: compaction proof failed: {rep:?}"
            );
        }

        // Write a post-checkpoint WAL tail (overwrites + new keys + minted) and sync.
        for i in 0..24u32 {
            let key_id = 16 + i * 3;
            let k = key_bytes(key_id);
            let lane = (i as usize % num_lanes) as u16;
            ver += 1;
            let v = encode_val(999, key_id, 3, ver, lane, 210);
            db.put_key(lane, &k, &v).unwrap();
            expected_kv.insert(k, v);
        }
        let tail_payload = encode_val(999, 777, 3, ver + 1, 0, 210);
        let (tail_id, _) = db.put_new(1, 999.0, 1_700_100_000.0, &tail_payload).unwrap();
        expected_minted.push((tail_id, tail_payload));
        db.sync_all().unwrap();
    }

    assert!(dir.ckpt_path().exists(), "expected checkpoint file after compactions");

    let compare_dbs = |label: &str,
                       dir_path: &Path,
                       expected_kv: &BTreeMap<Vec<u8>, Vec<u8>>,
                       deleted_keys: &[Vec<u8>],
                       expected_minted: &[(MemoryId, Vec<u8>)]| {
        // Open WITH checkpoint.
        let (ckpt_snap, ckpt_tops, ckpt_recents) = {
            let db = KibanOmega::open(dir_path, opts.clone()).unwrap();
            assert!(db.loaded_from_checkpoint(), "{label}: expected checkpoint load");
            for (k, v) in expected_kv {
                assert_eq!(
                    db.get_key(k).as_deref(),
                    Some(v.as_slice()),
                    "{label}/ckpt: key {:?} mismatch",
                    String::from_utf8_lossy(k)
                );
            }
            let key_refs: Vec<&[u8]> = expected_kv.keys().map(Vec::as_slice).collect();
            let batch = db.get_batch_pipelined(&key_refs);
            for (k, got) in key_refs.iter().zip(batch.iter()) {
                assert_eq!(got.as_deref(), Some(expected_kv[*k].as_slice()));
            }
            for dk in deleted_keys {
                assert_eq!(db.get_key(dk), None, "{label}/ckpt: deleted key resurrected");
            }
            for (id, v) in expected_minted {
                assert_eq!(
                    db.get_id(*id).unwrap().as_deref(),
                    Some(v.as_slice()),
                    "{label}/ckpt: minted {id:?} mismatch"
                );
            }
            let snap = db.snapshot();
            assert_eq!(snap.lthash, expected_lthash(expected_kv));
            let tops: Vec<_> = (0..4u32)
                .map(|a| {
                    db.top_important(a, 10)
                        .into_iter()
                        .map(|e| (e.rank, e.s0.to_bits(), e.t0.to_bits(), e.locator))
                        .collect::<Vec<_>>()
                })
                .collect();
            let recents: Vec<_> = (0..4u32).map(|a| db.recent_for_agent(a, 10)).collect();
            (snap, tops, recents)
        };

        // Delete checkpoint and open WITHOUT checkpoint (full cold-extent + WAL replay).
        std::fs::remove_file(dir_path.join(CHECKPOINT_FILENAME)).unwrap();
        let db_wal = KibanOmega::open(dir_path, opts.clone()).unwrap();
        assert!(!db_wal.loaded_from_checkpoint(), "{label}: expected full WAL replay");

        for (k, v) in expected_kv {
            assert_eq!(
                db_wal.get_key(k).as_deref(),
                Some(v.as_slice()),
                "{label}/wal: key {:?} mismatch",
                String::from_utf8_lossy(k)
            );
        }
        let key_refs: Vec<&[u8]> = expected_kv.keys().map(Vec::as_slice).collect();
        let batch = db_wal.get_batch_pipelined(&key_refs);
        for (k, got) in key_refs.iter().zip(batch.iter()) {
            assert_eq!(got.as_deref(), Some(expected_kv[*k].as_slice()));
        }
        for dk in deleted_keys {
            assert_eq!(db_wal.get_key(dk), None, "{label}/wal: deleted key resurrected");
        }
        for (id, v) in expected_minted {
            assert_eq!(
                db_wal.get_id(*id).unwrap().as_deref(),
                Some(v.as_slice()),
                "{label}/wal: minted {id:?} mismatch"
            );
        }

        let wal_snap = db_wal.snapshot();
        assert_eq!(wal_snap.lthash, ckpt_snap.lthash, "{label}: LtHash diverged");
        assert_eq!(wal_snap.syndrome, ckpt_snap.syndrome, "{label}: syndrome diverged");
        assert_eq!(wal_snap.live_keys, ckpt_snap.live_keys, "{label}: live_keys diverged");

        let wal_tops: Vec<_> = (0..4u32)
            .map(|a| {
                db_wal
                    .top_important(a, 10)
                    .into_iter()
                    .map(|e| (e.rank, e.s0.to_bits(), e.t0.to_bits(), e.locator))
                    .collect::<Vec<_>>()
            })
            .collect();
        let wal_recents: Vec<_> = (0..4u32).map(|a| db_wal.recent_for_agent(a, 10)).collect();
        assert_eq!(wal_tops, ckpt_tops, "{label}: top_important diverged");
        assert_eq!(wal_recents, ckpt_recents, "{label}: recent_for_agent diverged");

        db_wal
    };

    // Pass 1: compare checkpoint open vs deleted-checkpoint replay on a copy, then on live dir.
    let db_after = compare_dbs(
        "pass1",
        dir.path(),
        &expected_kv,
        &deleted_keys,
        &expected_minted,
    );
    // Run one more overwrite + compaction after full replay so a fresh checkpoint is written,
    // reopen from THAT checkpoint, compact AGAIN (guards cold-extent state across checkpoint
    // opens), and compare checkpoint vs deleted-checkpoint a second time!
    for i in 0..40u32 {
        let key_id = 16 + i;
        let k = key_bytes(key_id);
        let lane = (i as usize % num_lanes) as u16;
        ver += 1;
        let v = encode_val(1234, key_id, 4, ver, lane, 230);
        db_after.put_key(lane, &k, &v).unwrap();
        expected_kv.insert(k, v);
    }
    let rep = db_after.try_compact().unwrap();
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    db_after.sync_all().unwrap();
    drop(db_after);

    let db_from_ckpt = KibanOmega::open(dir.path(), opts.clone()).unwrap();
    assert!(db_from_ckpt.loaded_from_checkpoint());
    for i in 40..80u32 {
        let key_id = 16 + i;
        let k = key_bytes(key_id);
        let lane = (i as usize % num_lanes) as u16;
        ver += 1;
        let v = encode_val(5678, key_id, 5, ver, lane, 230);
        db_from_ckpt.put_key(lane, &k, &v).unwrap();
        expected_kv.insert(k, v);
    }
    let rep2 = db_from_ckpt.try_compact().unwrap();
    assert!(rep2.lthash_verified && rep2.crc_combine_verified);
    db_from_ckpt.sync_all().unwrap();
    drop(db_from_ckpt);

    let _ = compare_dbs(
        "pass2_after_ckpt_compact",
        dir.path(),
        &expected_kv,
        &deleted_keys,
        &expected_minted,
    );
}

/// 8. Verifies durability token monotonicity and strict `is_durable` soundness across
///    `flush_and_sync_lane`, `flush_lane_for_commit`, `output_gate_causal`, injected
///    `fdatasync_lane` pauses/failures, and compaction.
///
/// Specifically designed to catch "acknowledge before fsync" or "frontier regresses on
/// compaction" bugs with zero flakiness.
#[test]
fn durability_tokens_monotonic_and_is_durable_sound_across_commit_modes() {
    let num_lanes = 3usize;
    let opts = db_opts(num_lanes, true, true, false, Duration::from_secs(60), 0);
    let backend = Arc::new(FaultBackend::new(SimBackend::new(num_lanes)));
    let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&backend), opts.clone()).unwrap());

    // Step 1: Pause inside fdatasync_lane on lane 0 BEFORE the inner fsync executes.
    // While paused, `is_durable(tok)` MUST remain false, and a crash snapshot taken right
    // then drops the unsynced write (confirming fsync hasn't committed it yet).
    let k0 = key_bytes(10);
    let v0 = encode_val(1, 10, 0, 1, 0, 200);
    let tok0 = db.put_key(0, &k0, &v0).unwrap();
    assert!(!db.wal().is_durable(tok0), "newly buffered write must not be durable before fsync");

    let (entered, release) = backend.set_fdatasync_pause(Some(0));
    let db_sync = Arc::clone(&db);
    let syncer = thread::spawn(move || db_sync.wal().flush_lane_for_commit(0));

    entered.wait("fdatasync_lane pause entered", WAIT_TIMEOUT);
    assert!(
        !db.wal().is_durable(tok0),
        "is_durable returned true BEFORE fdatasync_lane completed!"
    );
    release.set();
    let d0 = syncer.join().unwrap().unwrap();
    assert!(d0 >= tok0.lsn);
    assert!(db.wal().is_durable(tok0));

    // Step 2: Fail fdatasync_lane across all lanes; `sync_all` must fail and `is_durable`
    // MUST stay false while tok0 (already durable) remains durable.
    let k1 = key_bytes(11);
    let v1 = encode_val(1, 11, 0, 2, 1, 200);
    let tok1 = db.put_key(1, &k1, &v1).unwrap();
    backend.set_fail_fdatasync_all(true);
    assert!(db.sync_all().is_err());
    assert!(db.wal().is_durable(tok0));
    assert!(
        !db.wal().is_durable(tok1),
        "is_durable returned true despite failed fdatasync_lane!"
    );
    backend.set_fail_fdatasync_all(false);
    backend.fail_fdatasync_once(1);
    assert!(db.wal().flush_and_sync_lane(1).is_err());
    assert!(
        !db.wal().is_durable(tok1),
        "is_durable returned true despite failed per-lane fdatasync!"
    );

    // Retry with flush_lane_for_commit and verify causal output_gate across lanes 0 + 1.
    let d1 = db.wal().flush_lane_for_commit(1).unwrap();
    assert!(d1 >= tok1.lsn);
    assert!(db.wal().is_durable(tok1));

    let causal = CausalTokenVec::from_token(tok0).join(&CausalTokenVec::from_token(tok1));
    let (released, stats) = db.output_gate(&causal, || true);
    assert!(released);
    assert!(stats.was_already_durable);

    // Step 3: Many sequential writes per lane + interleaved compactions + frontier monotonicity check.
    let mut prev_tokens = vec![0u64; num_lanes];
    let mut prev_frontier = db.wal().durable_frontier().lane_lsns;
    let mut all_acked: Vec<(Vec<u8>, Vec<u8>, DurabilityToken)> = vec![
        (k0.clone(), v0.clone(), tok0),
        (k1.clone(), v1.clone(), tok1),
    ];

    let iters = if long_mode() { 200u64 } else { 40u64 };
    for step in 0..iters {
        let lane = (step as usize % num_lanes) as u16;
        let kid = 20 + (step as u32 % 15);
        let k = key_bytes(kid);
        let v = encode_val(2, kid, 0, step + 10, lane, 240);
        let tok = db.put_key(lane, &k, &v).unwrap();
        assert_eq!(tok.lane_id, lane);
        assert!(
            tok.lsn > prev_tokens[lane as usize],
            "token LSN did not strictly advance on lane {lane}: {} <= {}",
            tok.lsn,
            prev_tokens[lane as usize]
        );
        prev_tokens[lane as usize] = tok.lsn;

        // Before syncing, `is_durable(tok)` must be false.
        assert!(
            !db.wal().is_durable(tok),
            "step {step}: is_durable was true before flush on lane {lane}"
        );

        let d = if step.is_multiple_of(2) {
            db.wal().flush_and_sync_lane(lane).unwrap()
        } else {
            db.wal().flush_lane_for_commit(lane).unwrap()
        };
        assert!(d >= tok.lsn);
        assert!(db.wal().is_durable(tok));
        all_acked.push((k, v, tok));

        if step.is_multiple_of(10) && step > 0 {
            let rep = db.try_compact().unwrap();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
        }

        let cur_frontier = db.wal().durable_frontier().lane_lsns;
        for l in 0..num_lanes {
            assert!(
                cur_frontier[l] >= prev_frontier[l],
                "step {step}: durable_frontier regressed on lane {l}: {} < {}",
                cur_frontier[l],
                prev_frontier[l]
            );
        }
        prev_frontier = cur_frontier;

        // Every previously acked token must STILL satisfy `is_durable`.
        for (_, _, old_tok) in &all_acked {
            assert!(
                db.wal().is_durable(*old_tok),
                "step {step}: previously durable token {old_tok:?} became non-durable!"
            );
        }
    }

    // Final crash + reopen: latest acked value per key must survive 100%.
    let mut latest = BTreeMap::new();
    for (k, v, _) in all_acked {
        latest.insert(k, v);
    }
    let crashed = backend.inner().crash_and_reboot(0xD08A_B1E5);
    let reopened = KibanOmega::open_with_backend(Arc::new(crashed), opts).unwrap();
    for (k, v) in &latest {
        assert_eq!(reopened.get_key(k).as_deref(), Some(v.as_slice()));
    }
    assert_eq!(reopened.snapshot().lthash, expected_lthash(&latest));
}

// ---------------------------------------------------------------------------------------
// Segmented cold storage
// ---------------------------------------------------------------------------------------

type SegEngine = WalEngine<FaultBackend<FileBackend>>;

const SEG_ARENA: usize = 1 << 20;

fn seg_config(num_lanes: usize) -> WalConfig {
    WalConfig {
        num_lanes,
        enable_parity: true,
        arena_capacity: SEG_ARENA,
        ..WalConfig::default()
    }
}

fn open_engine(dir: &Path, num_lanes: usize, segmented: bool) -> io::Result<Arc<SegEngine>> {
    let backend = Arc::new(FaultBackend::new(FileBackend::open(dir, num_lanes)?));
    backend.segments_disabled.store(!segmented, Ordering::SeqCst);
    let recovered = WalEngine::recover(backend.as_ref(), num_lanes, SEG_ARENA, true)?;
    WalEngine::try_from_recovered(backend, seg_config(num_lanes), recovered).map(Arc::new)
}

/// Every live key of an engine's in-memory state, decoded.
fn engine_contents<B: StorageBackend>(
    eng: &WalEngine<B>,
    codec: &LangCodec,
) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut newest: BTreeMap<Vec<u8>, (u64, Option<Vec<u8>>)> = BTreeMap::new();
    for shard in 0..eng.num_lanes() {
        eng.with_shard(shard, |st| {
            for e in st.live_keys.values() {
                let val = (!e.is_delete).then(|| {
                    let (_, bytes, compressed) = st
                        .manifold
                        .get_at_locator(e.locator.arena_id(), e.locator.offset())
                        .expect("live entry has a value");
                    if compressed {
                        codec.decode(bytes).expect("decodable")
                    } else {
                        bytes.to_vec()
                    }
                });
                let stamp = e.stamp.as_u64();
                if newest.get(&e.key).is_none_or(|(s, _)| stamp > *s) {
                    newest.insert(e.key.clone(), (stamp, val));
                }
            }
        });
    }
    newest
        .into_iter()
        .filter_map(|(k, (_, v))| v.map(|v| (k, v)))
        .collect()
}

/// All versions ever written per key, in order. After a crash a key must hold its last
/// version known to be durable or any later one.
#[derive(Default)]
struct History {
    versions: BTreeMap<Vec<u8>, Vec<Option<Vec<u8>>>>,
    /// Number of versions of each key known to be durable.
    durable: BTreeMap<Vec<u8>, usize>,
    ids: BTreeMap<Vec<u8>, MemoryId>,
}

impl History {
    fn mark_durable(&mut self) {
        self.durable = self.versions.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    }

    fn check(&self, label: &str, got: &BTreeMap<Vec<u8>, Vec<u8>>, after_crash: bool) {
        assert!(got.keys().all(|k| self.versions.contains_key(k)), "{label}: unknown key");
        for (key, versions) in &self.versions {
            let known = if after_crash {
                self.durable.get(key).copied().unwrap_or(0)
            } else {
                versions.len()
            };
            let value = got.get(key);
            let ok = (known == 0 && value.is_none())
                || versions[known.saturating_sub(1)..]
                    .iter()
                    .any(|v| v.as_ref() == value);
            assert!(
                ok,
                "{label}: key {} holds version {:?}, but {known} of {} are durable",
                String::from_utf8_lossy(key),
                versions.iter().rposition(|v| v.as_ref() == value),
                versions.len(),
            );
        }
    }

    /// Continue from whatever a crash left behind.
    fn reset_to(&mut self, eng: &SegEngine, got: &BTreeMap<Vec<u8>, Vec<u8>>) {
        for (key, versions) in &mut self.versions {
            *versions = vec![got.get(key).cloned()];
        }
        self.ids.clear();
        for shard in 0..eng.num_lanes() {
            eng.with_shard(shard, |st| {
                for e in st.live_keys.values().filter(|e| !e.is_delete) {
                    let (id, ..) = st
                        .manifold
                        .get_at_locator(e.locator.arena_id(), e.locator.offset())
                        .unwrap();
                    self.ids.insert(e.key.clone(), id);
                }
            });
        }
        self.mark_durable();
    }
}

fn random_write(eng: &SegEngine, hist: &Mutex<History>, rng: &mut Rng, keys: u64) {
    let lanes = eng.num_lanes() as u64;
    // Skewed, so segments end up with very different shares of live data.
    let id = if rng.next_u64().is_multiple_of(2) {
        rng.next_u64() % (keys / 8)
    } else {
        rng.next_u64() % keys
    };
    let key = format!("k:{id:05}").into_bytes();
    let lane = (id % lanes) as u16;
    let mut h = hist.lock().unwrap();
    let roll = rng.next_u64() % 100;
    if roll < 12
        && let Some(&mem_id) = h.ids.get(&key)
    {
        // Mostly on the key's own lane; sometimes logged by another one.
        let log_lane = if roll < 3 { (lane + 1) % lanes as u16 } else { lane };
        eng.delete(log_lane, b"k", &key, mem_id, None).unwrap();
        h.ids.remove(&key);
        h.versions.entry(key).or_default().push(None);
        return;
    }
    let len = match roll % 25 {
        0 => 9_000,
        n => 200 + 60 * n as usize,
    };
    let nonce = rng.next_u64();
    let value: Vec<u8> = if roll.is_multiple_of(3) {
        (0..len / 8).flat_map(|_| rng.next_u64().to_le_bytes()).collect()
    } else {
        let mut v = vec![b'A' + (nonce % 6) as u8; len];
        v[..8].copy_from_slice(&nonce.to_le_bytes());
        v
    };
    let (mem_id, _) = eng.put(lane, b"k", &key, &value, None, None).unwrap();
    h.ids.insert(key.clone(), mem_id);
    h.versions.entry(key).or_default().push(Some(value));
}

/// Random overwrites, deletes, compactions, injected commit failures, clean restarts and
/// crashes. Writes also land in the middle of compactions, after the log was rotated and
/// while old segments are being rewritten, and are then lost in the crash: the versions they
/// replaced must still be there.
#[test]
fn cold_segments_survive_random_histories_with_writes_during_cleaning() {
    let seeds = sweep_seeds(12);
    let workers = thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(1, 8)) as u64;
    let cleaned = AtomicUsize::new(0);
    thread::scope(|scope| {
        for w in 0..workers {
            let cleaned = &cleaned;
            scope.spawn(move || {
                for seed in (w..seeds).step_by(workers as usize) {
                    cleaned.fetch_add(cold_segment_history(seed), Ordering::Relaxed);
                }
            });
        }
    });
    assert!(cleaned.into_inner() > 0, "no segment was ever rewritten");
}

fn cold_segment_history(seed: u64) -> usize {
    let num_lanes = 1 + (seed % 3) as usize;
    let keys = 240 * num_lanes as u64;
    let codec = train_codec();
    let mut dir = TempDir::new("segments");
    let mut eng = open_engine(dir.path(), num_lanes, true).unwrap();
    let hist = Arc::new(Mutex::new(History::default()));
    let mut rng = Rng::new(0x5E6_0000 + seed);
    let mut cleaned = 0;

    for round in 0..50 {
        let label = format!("seed {seed} round {round}");
        for _ in 0..rng.next_u64() % (260 * num_lanes as u64) {
            random_write(&eng, &hist, &mut rng, keys);
        }
        if rng.next_u64().is_multiple_of(2) {
            eng.sync_all().unwrap();
            hist.lock().unwrap().mark_durable();
        }

        let weak = Arc::downgrade(&eng);
        let hook_rng = Mutex::new(Rng::new(rng.next_u64() | 1));
        let hook_hist = Arc::clone(&hist);
        *eng.backend().on_segment_read_hook.lock().unwrap() = Some(Arc::new(move |_| {
            let eng = weak.upgrade().unwrap();
            let mut rng = hook_rng.lock().unwrap();
            for _ in 0..25 {
                random_write(&eng, &hook_hist, &mut rng, keys);
            }
        }));
        let inject = rng.next_u64().is_multiple_of(6);
        if inject {
            eng.backend().fail_cold_replace_once(0);
        }
        let res = eng.compact_cold_records(Some(&codec), None);
        assert!(res.is_ok() || inject, "{label}: {res:?}");
        *eng.backend().on_segment_read_hook.lock().unwrap() = None;
        cleaned += eng.backend().segment_reads.load(Ordering::Relaxed);
        eng.backend().segment_reads.store(0, Ordering::Relaxed);
        eng.backend().fail_cold_replace_once[0].store(false, Ordering::SeqCst);
        hist.lock()
            .unwrap()
            .check(&label, &engine_contents(&eng, &codec), false);

        match rng.next_u64() % 5 {
            0 => {
                // Crash: unflushed writes vanish, everything on disk stays.
                let next = TempDir::new("segments");
                eng.backend()
                    .with_frozen_backend(|_| copy_dir_files(dir.path(), next.path()))
                    .unwrap();
                eng = open_engine(next.path(), num_lanes, true).unwrap();
                dir = next;
                let got = engine_contents(&eng, &codec);
                let mut h = hist.lock().unwrap();
                h.check(&format!("{label} (crash)"), &got, true);
                h.reset_to(&eng, &got);
            }
            1 => {
                eng.sync_all().unwrap();
                drop(eng);
                eng = open_engine(dir.path(), num_lanes, true).unwrap();
                let got = engine_contents(&eng, &codec);
                let mut h = hist.lock().unwrap();
                h.check(&format!("{label} (restart)"), &got, false);
                h.reset_to(&eng, &got);
            }
            _ => {}
        }
    }
    cleaned
}

fn fill_and_compact(eng: &SegEngine, codec: &LangCodec, round: u64, keys: std::ops::Range<u64>) {
    for id in keys {
        let key = format!("k:{id:05}").into_bytes();
        let mut rng = Rng::new(round * 1_000_003 + id + 1);
        let value: Vec<u8> = (0..125).flat_map(|_| rng.next_u64().to_le_bytes()).collect();
        eng.put(0, b"k", &key, &value, None, None).unwrap();
    }
    eng.compact_cold_records(Some(codec), None).unwrap();
}

/// Steady random overwrites: disk use stays bounded and cleaning costs less than rewriting
/// everything would. Neither may depend on having been running since the start.
#[test]
fn cold_segments_bound_space_and_write_cost() {
    let dir = TempDir::new("segments_space");
    let codec = train_codec();
    let keys = 9_000u64;
    let mut eng = open_engine(dir.path(), 1, true).unwrap();
    fill_and_compact(&eng, &codec, 0, 0..keys);
    let live_frames = eng.backend().read_cold_manifest(0).unwrap().unwrap().data_frames();
    let mut rng = Rng::new(7);
    let (mut last_id, mut ingested, mut written) = (0, 0u64, 0u64);
    for round in 1..=60u64 {
        if round % 20 == 0 {
            drop(eng);
            eng = open_engine(dir.path(), 1, true).unwrap();
        }
        let start = rng.next_u64() % (keys - 900);
        let mut picked: Vec<u64> = (0..900).map(|_| rng.next_u64() % keys).collect();
        picked.push(start);
        picked.sort_unstable();
        picked.dedup();
        for id in &picked {
            fill_key(&eng, round, *id);
        }
        eng.compact_cold_records(Some(&codec), None).unwrap();
        let m = eng.backend().read_cold_manifest(0).unwrap().unwrap();
        if round > 25 {
            ingested += (picked.len() as u64).div_ceil(3);
            written += m
                .segments
                .iter()
                .filter(|s| s.id > last_id)
                .map(|s| s.data_frames)
                .sum::<u64>();
        }
        last_id = m.segments.iter().map(|s| s.id).max().unwrap();
        assert!(
            m.data_frames() < 3 * live_frames,
            "round {round}: {} frames for {live_frames} live",
            m.data_frames()
        );
        let file = std::fs::metadata(dir.path().join("wal_lane_00.cold")).unwrap().len();
        assert!(file / (FRAME_SIZE as u64) < 5 * live_frames, "round {round}: file {file}");
    }
    let amplification = written as f64 / ingested as f64;
    assert!(amplification < 2.0, "cleaning wrote {amplification:.2} frames per new frame");
}

fn fill_key(eng: &SegEngine, round: u64, id: u64) {
    let mut rng = Rng::new(round * 1_000_003 + id + 1);
    let value: Vec<u8> = (0..125).flat_map(|_| rng.next_u64().to_le_bytes()).collect();
    eng.put(0, b"k", format!("k:{id:05}").as_bytes(), &value, None, None)
        .unwrap();
}

/// One damaged frame per parity stripe is repaired and written back; more is reported
/// instead of silently opening with records missing.
#[test]
fn cold_segment_damage_is_repaired_or_reported() {
    use std::os::unix::fs::FileExt;
    let dir = TempDir::new("segments_damage");
    let codec = train_codec();
    let want = {
        let eng = open_engine(dir.path(), 1, true).unwrap();
        fill_and_compact(&eng, &codec, 1, 0..600);
        fill_and_compact(&eng, &codec, 2, 100..300);
        engine_contents(&eng, &codec)
    };
    let path = dir.path().join("wal_lane_00.cold");
    let clean = std::fs::read(&path).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    let damage = |frame: u64| file.write_all_at(&[0xEE; 700], frame * FRAME_SIZE as u64 + 90).unwrap();

    damage(3);
    damage(41);
    let eng = open_engine(dir.path(), 1, true).unwrap();
    assert_eq!(engine_contents(&eng, &codec), want);
    drop(eng);
    assert_eq!(std::fs::read(&path).unwrap(), clean, "repair must be written back");

    damage(0);
    damage(1);
    let err = open_engine(dir.path(), 1, true).err().expect("must not open");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
}

/// Every state a crash can leave during a segment commit opens with the right contents:
/// new data written but the manifest still old, and the manifest new with the previous
/// hot segment still present. Also covers migration from the unsegmented format.
#[test]
fn cold_segment_commit_and_migration_crash_points() {
    let codec = train_codec();
    for migrate in [false, true] {
        let dir = TempDir::new("segments_commit");
        let label = format!("migrate={migrate}");
        {
            let eng = open_engine(dir.path(), 1, !migrate).unwrap();
            fill_and_compact(&eng, &codec, 1, 0..900);
            fill_and_compact(&eng, &codec, 2, 0..500);
        }
        let has = |name: &str| dir.path().join(name).exists();
        assert_eq!(has("wal_lane_00.cold.manifest"), !migrate, "{label}");

        let eng = open_engine(dir.path(), 1, true).unwrap();
        for id in 0..850 {
            fill_key(&eng, 3, id);
        }
        eng.sync_all().unwrap();
        let want = engine_contents(&eng, &codec);

        // A directory in the way of the temporary manifest fails the commit after the new
        // segments were written, which is also what a crash at that point leaves behind.
        let block = dir.path().join("wal_lane_00.cold.manifest.tmp");
        std::fs::create_dir(&block).unwrap();
        for _ in 0..3 {
            assert!(eng.compact_cold_records(Some(&codec), None).is_err(), "{label}");
        }
        let crashed = TempDir::new("segments_commit_old");
        copy_dir_files(dir.path(), crashed.path()).unwrap();
        let reopened = open_engine(crashed.path(), 1, true).unwrap();
        assert_eq!(engine_contents(&reopened, &codec), want, "{label}: old manifest");
        reopened.compact_cold_records(Some(&codec), None).unwrap();
        drop(reopened);
        let reopened = open_engine(crashed.path(), 1, true).unwrap();
        assert_eq!(engine_contents(&reopened, &codec), want, "{label}: after redo");

        // Files of the state just before the commit, put next to the committed manifest.
        std::fs::remove_dir(&block).unwrap();
        let before = TempDir::new("segments_commit_new");
        copy_dir_files(dir.path(), before.path()).unwrap();
        eng.compact_cold_records(Some(&codec), None).unwrap();
        assert_eq!(engine_contents(&eng, &codec), want, "{label}: in memory");
        for name in ["wal_lane_00.cold", "wal_lane_00.cold.manifest"] {
            std::fs::copy(dir.path().join(name), before.path().join(name)).unwrap();
        }
        let reopened = open_engine(before.path(), 1, true).unwrap();
        assert_eq!(engine_contents(&reopened, &codec), want, "{label}: new manifest");
        // The hot segment is still there and must be recognized as already absorbed.
        let gen_before = reopened.backend().cold_version(0).unwrap();
        reopened.compact_cold_records(Some(&codec), None).unwrap();
        assert_eq!(reopened.backend().cold_version(0).unwrap(), gen_before, "{label}");
        drop(reopened);
        let reopened = open_engine(before.path(), 1, true).unwrap();
        assert_eq!(engine_contents(&reopened, &codec), want, "{label}: after retire");
        assert!(!before.path().join("wal_lane_00.seg0.log").exists(), "{label}");
        assert!(!before.path().join("wal_lane_00.seg1.log").exists(), "{label}");
        let ext = std::fs::read(before.path().join("wal_lane_00.ext")).unwrap();
        assert!(ext.starts_with(b"KOMOVED1"), "{label}: old versions must refuse to open");
    }
}

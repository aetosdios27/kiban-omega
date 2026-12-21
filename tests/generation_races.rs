//! Adversarial black-box integration tests for compaction generations,
//! competing same-key writes, batch snapshots with duplicate positions,
//! and slow/failing atomic lane replacement followed by retry and reopen.
//!
//! All tests use only public APIs and unprivileged backends (`SimBackend`
//! wrappers and temporary `FileBackend` directories). Synchronization uses
//! explicit barriers and condvars with bounded timeouts rather than blind
//! sleeps, and assertions encode strict logical invariants.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::integrity::LtHash;
use kiban_omega::manifold::MemoryId;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::{
    CausalTokenVec, FRAME_SIZE, StorageBackend, WalConfig, WalEngine,
};

type Frame = [u8; FRAME_SIZE];

const PAYLOAD_MAGIC: [u8; 4] = *b"KBG1";
const HEADER_LEN: usize = 26;
const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kiban_omega_gen_races_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic one-shot/resettable signal with bounded wait to turn
/// deadlocks into fast, informative test failures.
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

    fn is_set(&self) -> bool {
        *self.state.lock().unwrap()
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

fn join_with_timeout<T: Send + 'static>(
    label: &str,
    handle: thread::JoinHandle<T>,
    timeout: Duration,
) -> T {
    let done = Arc::new(Signal::new());
    let done_ref = Arc::clone(&done);
    let waiter = thread::spawn(move || {
        let res = handle.join();
        done_ref.set();
        res
    });
    done.wait(label, timeout);
    match waiter.join().expect("waiter thread panicked") {
        Ok(v) => v,
        Err(payload) => std::panic::resume_unwind(payload),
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
        b"generation-race-compressible-payload-generation-race-compressible-payload-0123456789",
    ])
}

fn opts(num_lanes: usize, with_codec: bool) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 256 * 1024,
        enable_dedup: true,
        lang_codec: with_codec.then(train_codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        sieve_cache_bytes: 8 * 1024,
        ..KibanOmegaOptions::default()
    }
}

fn key_bytes(key_id: u32) -> Vec<u8> {
    format!("gen:{key_id:05}").into_bytes()
}

fn fill_byte(key_id: u32, writer_id: u32, epoch: u32, seq: u64, lane: u16) -> u8 {
    let mix = (key_id as u8).wrapping_mul(31)
        ^ (writer_id as u8).wrapping_mul(23)
        ^ (epoch as u8).wrapping_mul(17)
        ^ (seq as u8).wrapping_mul(13)
        ^ (lane as u8);
    b'A' + (mix % 6)
}

/// Self-describing value format to immediately detect torn bytes,
/// cross-key bleed, or corrupted decompression.
fn encode_val(
    key_id: u32,
    writer_id: u32,
    epoch: u32,
    seq: u64,
    lane: u16,
    len: usize,
) -> Vec<u8> {
    let total = len.max(HEADER_LEN);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&PAYLOAD_MAGIC);
    out.extend_from_slice(&key_id.to_le_bytes());
    out.extend_from_slice(&writer_id.to_le_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&lane.to_le_bytes());
    out.resize(total, fill_byte(key_id, writer_id, epoch, seq, lane));
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedVal {
    key_id: u32,
    writer_id: u32,
    epoch: u32,
    seq: u64,
    lane: u16,
}

fn decode_val(val: &[u8]) -> Option<DecodedVal> {
    if val.len() < HEADER_LEN || val[..4] != PAYLOAD_MAGIC {
        return None;
    }
    let key_id = u32::from_le_bytes(val[4..8].try_into().ok()?);
    let writer_id = u32::from_le_bytes(val[8..12].try_into().ok()?);
    let epoch = u32::from_le_bytes(val[12..16].try_into().ok()?);
    let seq = u64::from_le_bytes(val[16..24].try_into().ok()?);
    let lane = u16::from_le_bytes(val[24..26].try_into().ok()?);
    let expected = fill_byte(key_id, writer_id, epoch, seq, lane);
    if !val[HEADER_LEN..].iter().all(|&b| b == expected) {
        return None;
    }
    Some(DecodedVal {
        key_id,
        writer_id,
        epoch,
        seq,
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

/// Checks every key via point lookup, batch lookup (both `<=64` and `>64` paths
/// with duplicate positions), `snapshot().lthash`, and `snapshot().live_keys`.
fn assert_matches_map<B: StorageBackend>(
    label: &str,
    db: &KibanOmega<B>,
    expected: &BTreeMap<Vec<u8>, Vec<u8>>,
    extra_minted: usize,
) {
    for (k, exp_v) in expected {
        let got = db.get_key(k);
        assert_eq!(
            got.as_deref(),
            Some(exp_v.as_slice()),
            "{label}: point lookup mismatch for {:?}: got {:?}, expected {:?}",
            String::from_utf8_lossy(k),
            got.as_deref().and_then(decode_val),
            decode_val(exp_v),
        );
    }

    if !expected.is_empty() {
        let keys: Vec<Vec<u8>> = expected.keys().cloned().collect();
        // Build a <=64 batch with duplicate positions across TILE=16 boundaries.
        let mut small_batch: Vec<&[u8]> = Vec::with_capacity(64);
        for i in 0..64 {
            small_batch.push(keys[i % keys.len()].as_slice());
        }
        let small_res = db.get_batch_pipelined(&small_batch);
        assert_batch_matches_expected(label, "small(<=64)+dups", &small_batch, &small_res, expected);

        // Build a >64 batch (129 items) with scattered duplicates across shards.
        let mut large_batch: Vec<&[u8]> = Vec::with_capacity(129);
        for i in 0..129 {
            large_batch.push(keys[(i * 7 + (i / 16)) % keys.len()].as_slice());
        }
        let large_res = db.get_batch_pipelined(&large_batch);
        assert_batch_matches_expected(label, "large(>64)+dups", &large_batch, &large_res, expected);
    }

    let snap = db.snapshot();
    assert_eq!(
        snap.lthash,
        expected_lthash(expected),
        "{label}: snapshot LtHash mismatch"
    );
    assert_eq!(
        snap.live_keys,
        expected.len() + extra_minted,
        "{label}: snapshot.live_keys mismatch (got {}, expected {} unique kv + {} minted)",
        snap.live_keys,
        expected.len(),
        extra_minted
    );
}

fn assert_batch_matches_expected(
    label: &str,
    path: &str,
    queries: &[&[u8]],
    results: &[Option<Vec<u8>>],
    expected: &BTreeMap<Vec<u8>, Vec<u8>>,
) {
    assert_eq!(queries.len(), results.len(), "{label}/{path}: batch len mismatch");
    let mut first_seen: HashMap<&[u8], (usize, &Option<Vec<u8>>)> = HashMap::new();
    for (idx, (&q, got)) in queries.iter().zip(results.iter()).enumerate() {
        if let Some((prev_idx, prev_val)) = first_seen.get(q) {
            assert_eq!(
                got, *prev_val,
                "{label}/{path}: duplicate key {:?} diverged within one batch at positions {prev_idx} vs {idx}",
                String::from_utf8_lossy(q),
            );
        } else {
            first_seen.insert(q, (idx, got));
        }
        assert_eq!(
            got.as_deref(),
            expected.get(q).map(Vec::as_slice),
            "{label}/{path}: key {:?} mismatch at pos {idx}",
            String::from_utf8_lossy(q),
        );
    }
}

/// Checks intra-batch consistency for duplicate positions under concurrent writes
/// (every occurrence of the same key within a single batch call must return the
/// exact same `Option<Vec<u8>>`).
fn assert_batch_dup_invariant(
    label: &str,
    queries: &[&[u8]],
    results: &[Option<Vec<u8>>],
    key_id_of: impl Fn(&[u8]) -> Option<u32>,
    must_exist: impl Fn(&[u8]) -> bool,
) {
    assert_eq!(queries.len(), results.len(), "{label}: batch len mismatch");
    let mut first_seen: HashMap<&[u8], (usize, &Option<Vec<u8>>)> = HashMap::new();
    for (idx, (&q, got)) in queries.iter().zip(results.iter()).enumerate() {
        if must_exist(q) {
            assert!(
                got.is_some(),
                "{label}: pre-existing key {:?} returned None at pos {idx}",
                String::from_utf8_lossy(q)
            );
        }
        if let Some(bytes) = got.as_deref() {
            let dec = decode_val(bytes).unwrap_or_else(|| {
                panic!(
                    "{label}: torn/corrupt value for {:?} at pos {idx} (len={})",
                    String::from_utf8_lossy(q),
                    bytes.len()
                )
            });
            let exp_id = key_id_of(q).unwrap_or_else(|| {
                panic!(
                    "{label}: missing key {:?} unexpectedly returned value {:?}",
                    String::from_utf8_lossy(q),
                    dec
                )
            });
            assert_eq!(
                dec.key_id, exp_id,
                "{label}: cross-key bleed for {:?} at pos {idx}: got key_id {}",
                String::from_utf8_lossy(q),
                dec.key_id
            );
        }
        if let Some((prev_idx, prev_val)) = first_seen.get(q) {
            assert_eq!(
                got, *prev_val,
                "{label}: duplicate key {:?} diverged within one batch at positions {prev_idx} vs {idx}: {:?} vs {:?}",
                String::from_utf8_lossy(q),
                prev_val.as_deref().and_then(decode_val),
                got.as_deref().and_then(decode_val),
            );
        } else {
            first_seen.insert(q, (idx, got));
        }
    }
}

fn assert_minted_intact<B: StorageBackend>(
    label: &str,
    db: &KibanOmega<B>,
    minted: &[(MemoryId, Vec<u8>)],
) {
    for (id, expected) in minted {
        let got = db
            .get_id(*id)
            .unwrap_or_else(|e| panic!("{label}: get_id({id:?}) error: {e:?}"));
        assert_eq!(
            got.as_deref(),
            Some(expected.as_slice()),
            "{label}: minted record {id:?} mismatch"
        );
    }
}

#[derive(Clone)]
struct ReplacePause {
    lane_id: u16,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    armed: Arc<AtomicBool>,
}

#[derive(Clone)]
struct SyncPause {
    lane_id: u16,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    armed: Arc<AtomicBool>,
}

/// Public-API `StorageBackend` wrapper for deterministic interception of
/// `replace_lane_atomic` and `fdatasync_lane` without privileged tooling.
struct HookBackend {
    inner: SimBackend,
    replace_calls_total: AtomicUsize,
    replace_calls_per_lane: [AtomicUsize; 16],
    active_replaces: AtomicUsize,
    max_concurrent_replaces: AtomicUsize,
    fail_lane_once: [AtomicBool; 16],
    fail_all_replaces: AtomicBool,
    replace_pause: Mutex<Option<ReplacePause>>,
    sync_pause: Mutex<Option<SyncPause>>,
    capture_after_lane: Mutex<Option<(u16, u64, Vec<SimBackend>)>>,
}

impl HookBackend {
    fn new(num_lanes: usize) -> Self {
        Self {
            inner: SimBackend::new(num_lanes),
            replace_calls_total: AtomicUsize::new(0),
            replace_calls_per_lane: std::array::from_fn(|_| AtomicUsize::new(0)),
            active_replaces: AtomicUsize::new(0),
            max_concurrent_replaces: AtomicUsize::new(0),
            fail_lane_once: std::array::from_fn(|_| AtomicBool::new(false)),
            fail_all_replaces: AtomicBool::new(false),
            replace_pause: Mutex::new(None),
            sync_pause: Mutex::new(None),
            capture_after_lane: Mutex::new(None),
        }
    }

    fn total_replaces(&self) -> usize {
        self.replace_calls_total.load(Ordering::Acquire)
    }

    fn lane_replaces(&self, lane: u16) -> usize {
        self.replace_calls_per_lane[lane as usize].load(Ordering::Acquire)
    }

    fn reset_replace_counts(&self) {
        self.replace_calls_total.store(0, Ordering::Release);
        for c in &self.replace_calls_per_lane {
            c.store(0, Ordering::Release);
        }
    }

    fn max_concurrent_replaces(&self) -> usize {
        self.max_concurrent_replaces.load(Ordering::Acquire)
    }

    fn fail_replace_once(&self, lane: u16) {
        self.fail_lane_once[lane as usize].store(true, Ordering::Release);
    }

    fn set_replace_pause(&self, lane_id: u16) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.replace_pause.lock().unwrap() = Some(ReplacePause {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn set_sync_pause(&self, lane_id: u16) -> (Arc<Signal>, Arc<Signal>) {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        *self.sync_pause.lock().unwrap() = Some(SyncPause {
            lane_id,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            armed: Arc::new(AtomicBool::new(true)),
        });
        (entered, release)
    }

    fn arm_capture_after_lane(&self, lane_id: u16, seed: u64) {
        *self.capture_after_lane.lock().unwrap() = Some((lane_id, seed, Vec::new()));
    }

    fn take_captures(&self) -> Vec<SimBackend> {
        self.capture_after_lane
            .lock()
            .unwrap()
            .take()
            .map(|(_, _, v)| v)
            .unwrap_or_default()
    }

    fn crash_and_reboot(&self, seed: u64) -> SimBackend {
        self.inner.crash_and_reboot(seed)
    }
}

impl StorageBackend for HookBackend {
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &Frame) -> io::Result<()> {
        self.inner.write_frame(lane_id, frame_idx, frame)
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        self.inner.fdatasync_lane(lane_id)?;
        let pause = self.sync_pause.lock().unwrap().clone();
        if let Some(p) = pause
            && p.lane_id == lane_id
            && p.armed.swap(false, Ordering::AcqRel)
        {
            p.entered.set();
            p.release.wait("HookBackend::fdatasync_lane release", WAIT_TIMEOUT);
        }
        Ok(())
    }

    fn read_frame(&self, lane_id: u16, frame_idx: u64, out: &mut Frame) -> io::Result<bool> {
        self.inner.read_frame(lane_id, frame_idx, out)
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        self.inner.lane_frame_count(lane_id)
    }

    fn write_parity_frame(&self, lane_id: u16, stripe_id: u64, frame: &Frame) -> io::Result<()> {
        self.inner.write_parity_frame(lane_id, stripe_id, frame)
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        self.inner.fdatasync_parity(lane_id)
    }

    fn read_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut Frame,
    ) -> io::Result<bool> {
        self.inner.read_parity_frame(lane_id, stripe_id, out)
    }

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        self.inner.truncate_lane(lane_id, data_frames, parity_frames)
    }

    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[Frame],
        parity_frames: &[Frame],
    ) -> io::Result<()> {
        self.replace_calls_total.fetch_add(1, Ordering::AcqRel);
        self.replace_calls_per_lane[lane_id as usize].fetch_add(1, Ordering::AcqRel);

        let cur = self.active_replaces.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_concurrent_replaces.fetch_max(cur, Ordering::AcqRel);

        let pause = self.replace_pause.lock().unwrap().clone();
        if let Some(p) = pause
            && p.lane_id == lane_id
            && p.armed.swap(false, Ordering::AcqRel)
        {
            p.entered.set();
            p.release
                .wait("HookBackend::replace_lane_atomic release", WAIT_TIMEOUT);
        }

        let res = if self.fail_all_replaces.load(Ordering::Acquire)
            || self.fail_lane_once[lane_id as usize].swap(false, Ordering::AcqRel)
        {
            // Contract-compliant atomic failure leaves prior on-disk files untouched.
            Err(io::Error::other(format!(
                "injected replace_lane_atomic failure on lane {lane_id}"
            )))
        } else {
            let r = self
                .inner
                .replace_lane_atomic(lane_id, data_frames, parity_frames);
            if r.is_ok()
                && let Some((target, seed, ref mut imgs)) = *self.capture_after_lane.lock().unwrap()
                && target == lane_id
            {
                let idx = imgs.len() as u64;
                imgs.push(self.inner.crash_and_reboot(seed.wrapping_add(idx * 97)));
            }
            r
        };

        self.active_replaces.fetch_sub(1, Ordering::AcqRel);
        res
    }
}

/// 1. Repeated overlapping compactions alongside multi-lane same-key writers
///    and concurrent point/batch/snapshot readers, using deterministic barriers
///    and bounded runtime.
#[test]
fn repeated_overlapping_compaction_and_same_key_writes() {
    let start = Instant::now();
    let num_lanes = 4usize;
    let hot_keys = 6u32;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap());

    // Pre-seed all hot keys so readers can assert non-absence throughout.
    for key_id in 0..hot_keys {
        let k = key_bytes(key_id);
        let v = encode_val(key_id, 99, 0, 0, (key_id as u16) % num_lanes as u16, 256);
        db.put_key((key_id as u16) % num_lanes as u16, &k, &v).unwrap();
    }
    let key_lookup: HashMap<Vec<u8>, u32> = (0..hot_keys).map(|id| (key_bytes(id), id)).collect();
    let hot_key_vecs: Vec<Vec<u8>> = (0..hot_keys).map(key_bytes).collect();

    for round in 0..6u32 {
        let barrier = Barrier::new(8); // 4 writers + 2 compactors + 2 readers
        let writers_done = AtomicBool::new(false);
        let compact_runs = AtomicUsize::new(0);
        let reader_batches = AtomicUsize::new(0);

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for wid in 0..4u32 {
                let db = &db;
                let barrier = &barrier;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    for step in 0..40u64 {
                        // Half of writes target the single hottest key `gen:00000`.
                        let key_id = if step % 2 == 0 {
                            0
                        } else {
                            (step as u32 + wid) % hot_keys
                        };
                        let lane = ((wid + round + step as u32) as usize % num_lanes) as u16;
                        let k = key_bytes(key_id);
                        let v = encode_val(key_id, wid, round, step, lane, 320);
                        db.put_key(lane, &k, &v).unwrap();
                    }
                }));
            }

            for _ in 0..2 {
                let db = &db;
                let barrier = &barrier;
                let writers_done = &writers_done;
                let compact_runs = &compact_runs;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    let mut iters = 0usize;
                    while !writers_done.load(Ordering::Acquire) || iters < 2 {
                        let rep = db.try_compact().expect("try_compact failed");
                        assert!(
                            rep.lthash_verified && rep.crc_combine_verified,
                            "round {round}: compaction proof failed: {rep:?}"
                        );
                        compact_runs.fetch_add(1, Ordering::Relaxed);
                        iters += 1;
                    }
                }));
            }

            for rid in 0..2u32 {
                let db = &db;
                let barrier = &barrier;
                let writers_done = &writers_done;
                let reader_batches = &reader_batches;
                let hot_key_vecs = &hot_key_vecs;
                let key_lookup = &key_lookup;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    // Alternate between <=64 tiled path and >64 grouped path, both with duplicates.
                    let missing_k = b"gen:missing".to_vec();
                    let small_q: Vec<&[u8]> = (0..64)
                        .map(|i| {
                            if i == 15 || i == 32 || i == 63 {
                                missing_k.as_slice()
                            } else if i % 4 == 0 {
                                hot_key_vecs[0].as_slice()
                            } else {
                                hot_key_vecs[(i + rid as usize) % hot_key_vecs.len()].as_slice()
                            }
                        })
                        .collect();
                    let large_q: Vec<&[u8]> = (0..96)
                        .map(|i| {
                            if i == 0 || i == 33 || i == 65 || i == 95 {
                                missing_k.as_slice()
                            } else if i % 3 == 0 {
                                hot_key_vecs[0].as_slice()
                            } else {
                                hot_key_vecs[(i * 5 + rid as usize) % hot_key_vecs.len()].as_slice()
                            }
                        })
                        .collect();

                    let mut iters = 0usize;
                    while !writers_done.load(Ordering::Acquire) || iters < 4 {
                        let q = if (iters + rid as usize).is_multiple_of(2) {
                            small_q.as_slice()
                        } else {
                            large_q.as_slice()
                        };
                        let res = db.get_batch_pipelined(q);
                        assert_batch_dup_invariant(
                            &format!("round {round} reader {rid} iter {iters}"),
                            q,
                            &res,
                            |k| key_lookup.get(k).copied(),
                            |k| key_lookup.contains_key(k),
                        );
                        let _ = db.snapshot();
                        reader_batches.fetch_add(1, Ordering::Relaxed);
                        iters += 1;
                    }
                }));
            }

            for h in handles.drain(..4) {
                h.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            for h in handles {
                h.join().unwrap();
            }
        });

        assert!(compact_runs.load(Ordering::Relaxed) >= 4);
        assert!(reader_batches.load(Ordering::Relaxed) >= 8);
        assert_eq!(
            backend.max_concurrent_replaces(),
            1,
            "overlapping compactions must serialize replace_lane_atomic"
        );

        let mut live = BTreeMap::new();
        for key_id in 0..hot_keys {
            let k = key_bytes(key_id);
            let v = db.get_key(&k).expect("hot key missing after round");
            let dec = decode_val(&v).expect("corrupt value after round");
            assert_eq!(dec.key_id, key_id);
            live.insert(k, v);
        }
        assert_matches_map(&format!("round {round} live"), &db, &live, 0);

        db.sync_all().unwrap();
        let reopened =
            KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(100 + round as u64)), cfg.clone())
                .unwrap();
        assert_matches_map(&format!("round {round} reopened"), &reopened, &live, 0);
    }

    assert!(
        start.elapsed() < Duration::from_secs(30),
        "test exceeded bounded runtime: {:?}",
        start.elapsed()
    );
}

/// 2. Batch snapshots with duplicate positions across TILE=16 boundaries,
///    the `<=64` vs `>64` threshold, unindexed fallback keys, and missing keys
///    under concurrent same-key writes and compaction.
#[test]
fn batch_snapshot_duplicate_positions_small_and_large_under_races() {
    let start = Instant::now();
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap());

    // Pre-seed 24 keys and compact so they live in `TransportIndex`.
    let base_keys: Vec<Vec<u8>> = (0..24u32).map(key_bytes).collect();
    let mut key_lookup: HashMap<Vec<u8>, u32> = HashMap::new();
    for (i, k) in base_keys.iter().enumerate() {
        let id = i as u32;
        let v = encode_val(id, 0, 0, 0, (id as u16) % num_lanes as u16, 200);
        db.put_key((id as u16) % num_lanes as u16, k, &v).unwrap();
        key_lookup.insert(k.clone(), id);
    }
    let rep = db.try_compact().unwrap();
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    // Exercise empty and single-element edge cases and the pure-base (>64) fast path
    // with duplicate positions before any delta writes exist.
    assert!(db.get_batch_pipelined(&[]).is_empty());
    assert_eq!(
        db.get_batch_pipelined(&[base_keys[0].as_slice()]).len(),
        1
    );
    let pure_base_large: Vec<&[u8]> = (0..160usize)
        .map(|i| base_keys[if i % 5 == 0 { 0 } else { i % base_keys.len() }].as_slice())
        .collect();
    let pure_base_res = db.get_batch_pipelined(&pure_base_large);
    assert_batch_dup_invariant(
        "pure-base(>64) dup",
        &pure_base_large,
        &pure_base_res,
        |k| key_lookup.get(k).copied(),
        |k| key_lookup.get(k).is_some_and(|&id| id < 24),
    );

    // Keys inserted concurrently by a writer (not yet indexed in TransportIndex initially).
    let dynamic_ids: Vec<u32> = (24..32u32).collect();
    let dynamic_keys: Vec<Vec<u8>> = dynamic_ids.iter().copied().map(key_bytes).collect();
    for (k, id) in dynamic_keys.iter().zip(dynamic_ids.iter()) {
        key_lookup.insert(k.clone(), *id);
    }
    let missing_a = b"gen:absent_a".to_vec();
    let missing_b = b"gen:absent_b".to_vec();

    // Small batch (exactly 64): duplicates across TILE=16 boundaries (0,1,15,16,31,32,47,48,63).
    let mut small_q: Vec<&[u8]> = Vec::with_capacity(64);
    for i in 0..64usize {
        let k = match i {
            0 | 1 | 15 | 16 | 31 | 32 | 47 | 48 | 63 => base_keys[0].as_slice(),
            2 | 17 | 33 | 49 => dynamic_keys[0].as_slice(),
            3 | 18 | 34 | 50 => dynamic_keys[1].as_slice(),
            4 | 19 | 35 | 51 => missing_a.as_slice(),
            5 | 20 | 36 | 52 => missing_b.as_slice(),
            _ => base_keys[i % base_keys.len()].as_slice(),
        };
        small_q.push(k);
    }

    // Large batch (160 > 64): forces grouped path + >16 lookups inside single shard groups.
    let mut large_q: Vec<&[u8]> = Vec::with_capacity(160);
    for i in 0..160usize {
        let k = match i % 10 {
            0 | 5 => base_keys[0].as_slice(),
            1 | 6 => base_keys[1].as_slice(),
            2 => dynamic_keys[i % dynamic_keys.len()].as_slice(),
            3 => missing_a.as_slice(),
            4 => missing_b.as_slice(),
            _ => base_keys[(i * 3) % base_keys.len()].as_slice(),
        };
        large_q.push(k);
    }

    let barrier = Barrier::new(4);
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let w_base = scope.spawn(|| {
            barrier.wait();
            for step in 1..=80u64 {
                let id = if step % 3 == 0 { 0 } else { (step as u32) % 24 };
                let lane = (step as usize % num_lanes) as u16;
                let v = encode_val(id, 1, 1, step, lane, 220);
                db.put_key(lane, &key_bytes(id), &v).unwrap();
            }
        });
        let w_dyn = scope.spawn(|| {
            barrier.wait();
            for step in 1..=64u64 {
                let id = dynamic_ids[(step as usize) % dynamic_ids.len()];
                let lane = ((step + 1) as usize % num_lanes) as u16;
                let v = encode_val(id, 2, 1, step, lane, 220);
                db.put_key(lane, &key_bytes(id), &v).unwrap();
            }
        });
        let comp = scope.spawn(|| {
            barrier.wait();
            let mut n = 0usize;
            while !stop.load(Ordering::Acquire) || n < 2 {
                let r = db.try_compact().unwrap();
                assert!(r.lthash_verified && r.crc_combine_verified);
                n += 1;
            }
        });
        let reader = scope.spawn(|| {
            barrier.wait();
            let mut iter = 0usize;
            while !stop.load(Ordering::Acquire) || iter < 8 {
                let rs = db.get_batch_pipelined(&small_q);
                assert_batch_dup_invariant(
                    &format!("small dup iter {iter}"),
                    &small_q,
                    &rs,
                    |k| key_lookup.get(k).copied(),
                    |k| key_lookup.get(k).is_some_and(|&id| id < 24),
                );
                let rl = db.get_batch_pipelined(&large_q);
                assert_batch_dup_invariant(
                    &format!("large dup iter {iter}"),
                    &large_q,
                    &rl,
                    |k| key_lookup.get(k).copied(),
                    |k| key_lookup.get(k).is_some_and(|&id| id < 24),
                );
                iter += 1;
            }
        });

        w_base.join().unwrap();
        w_dyn.join().unwrap();
        stop.store(true, Ordering::Release);
        comp.join().unwrap();
        reader.join().unwrap();
    });

    // Final missing keys must still be None in both batch paths.
    let mut final_map = BTreeMap::new();
    for id in 0..32u32 {
        let k = key_bytes(id);
        let v = db.get_key(&k).expect("key missing after writers finished");
        final_map.insert(k, v);
    }
    assert_matches_map("post-race batch dup final", &db, &final_map, 0);
    assert_eq!(db.get_batch_pipelined(&[missing_a.as_slice(), missing_b.as_slice(), missing_a.as_slice()]), vec![None, None, None]);

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(202)), cfg).unwrap();
    assert_matches_map("post-race batch dup reopened", &reopened, &final_map, 0);
    assert!(start.elapsed() < Duration::from_secs(30));
}

/// 3. Slow `replace_lane_atomic` barrier test:
///    While compaction #1 is deterministically paused inside `replace_lane_atomic(0)`:
///    - Readers (`get_key`, `get_batch_pipelined` with duplicates, `get_id`) MUST make
///      forward progress and return exact values.
///    - A second concurrent `try_compact()` MUST serialize behind #1 (never overlapping
///      `replace_lane_atomic`).
///    - After releasing #1, both compactions complete cleanly and reopen matches.
#[test]
fn slow_lane_replacement_readers_progress_and_second_compact_waits() {
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap());

    let mut expected = BTreeMap::new();
    let mut minted = Vec::new();
    for key_id in 0..20u32 {
        let k = key_bytes(key_id);
        let lane = (key_id as u16) % num_lanes as u16;
        let v = encode_val(key_id, 0, 1, key_id as u64, lane, 384);
        db.put_key(lane, &k, &v).unwrap();
        expected.insert(k, v);
    }
    for agent in 0..4u32 {
        let payload = encode_val(100 + agent, 0, 1, agent as u64, (agent as u16) % 4, 384);
        let (id, _) = db.put_new(agent, 2.0, 10.0 + agent as f64, &payload).unwrap();
        minted.push((id, payload));
    }

    let (entered, release) = backend.set_replace_pause(0);
    let db_c1 = Arc::clone(&db);
    let c1 = thread::spawn(move || db_c1.try_compact());

    entered.wait("compact-1 paused in replace_lane_atomic(0)", WAIT_TIMEOUT);
    assert_eq!(backend.total_replaces(), 1);

    // Readers must proceed while replace_lane_atomic(0) is parked.
    let db_r = Arc::clone(&db);
    let exp_r = expected.clone();
    let minted_r = minted.clone();
    let reader = thread::spawn(move || {
        assert_matches_map("during slow replace", &db_r, &exp_r, minted_r.len());
        assert_minted_intact("during slow replace", &db_r, &minted_r);
    });
    join_with_timeout("reader during slow replace", reader, Duration::from_secs(5));

    // Launch compact-2 and verify it cannot overlap replace_lane_atomic while compact-1 is paused.
    let c2_started = Arc::new(Signal::new());
    let c2_done = Arc::new(Signal::new());
    let db_c2 = Arc::clone(&db);
    let c2_started_ref = Arc::clone(&c2_started);
    let c2_done_ref = Arc::clone(&c2_done);
    let c2 = thread::spawn(move || {
        c2_started_ref.set();
        let res = db_c2.try_compact();
        c2_done_ref.set();
        res
    });
    c2_started.wait("compact-2 started", WAIT_TIMEOUT);
    // Give compact-2 a short bounded window to verify it stays blocked on aux rather than racing.
    thread::sleep(Duration::from_millis(50));
    assert!(!c2_done.is_set(), "compact-2 finished while compact-1 was paused in replace_lane_atomic");
    assert_eq!(
        backend.total_replaces(),
        1,
        "compact-2 entered replace_lane_atomic concurrently with compact-1"
    );

    release.set();
    let r1 = join_with_timeout("compact-1", c1, WAIT_TIMEOUT).expect("compact-1 failed");
    let r2 = join_with_timeout("compact-2", c2, WAIT_TIMEOUT).expect("compact-2 failed");
    assert!(r1.lthash_verified && r1.crc_combine_verified);
    assert!(r2.lthash_verified && r2.crc_combine_verified);
    assert_eq!(backend.max_concurrent_replaces(), 1);

    assert_matches_map("after slow replace", &db, &expected, minted.len());
    assert_minted_intact("after slow replace", &db, &minted);

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(303)), cfg).unwrap();
    assert_matches_map("slow replace reopened", &reopened, &expected, minted.len());
    assert_minted_intact("slow replace reopened", &reopened, &minted);
}

/// 4. Failing `replace_lane_atomic` on lane 0:
///    Verifies error propagation, intact live reads, immediate crash-reopen
///    consistency without retry, retry behavior (explicitly asserting whether
///    no-new-writes retry actually replaces lane 0 on disk), and final reopen
///    after fresh writes + successful retry.
#[test]
fn failing_lane_replacement_first_lane_then_retry_and_reopen() {
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap();

    let mut expected = BTreeMap::new();
    let mut minted = Vec::new();
    for key_id in 0..16u32 {
        let k = key_bytes(key_id);
        let lane = (key_id as u16) % num_lanes as u16;
        let v = encode_val(key_id, 0, 1, key_id as u64, lane, 400);
        db.put_key(lane, &k, &v).unwrap();
        expected.insert(k, v);
    }
    for agent in 0..4u32 {
        let payload = encode_val(200 + agent, 0, 1, agent as u64, agent as u16, 400);
        let (id, _) = db.put_new(agent, 1.5, 20.0 + agent as f64, &payload).unwrap();
        minted.push((id, payload));
    }

    backend.fail_replace_once(0);
    let err = db.try_compact().expect_err("expected lane 0 replace error");
    assert!(err.to_string().contains("lane 0"), "unexpected error: {err}");

    // Live state must remain exact immediately after the failed swap.
    assert_matches_map("after lane0 fail live", &db, &expected, minted.len());
    assert_minted_intact("after lane0 fail live", &db, &minted);

    // Reopen immediately without retry: all data must recover intact.
    {
        let img = Arc::new(backend.crash_and_reboot(404));
        let check = KibanOmega::open_with_backend(img, cfg.clone()).unwrap();
        assert_matches_map("after lane0 fail immediate reopen", &check, &expected, minted.len());
        assert_minted_intact("after lane0 fail immediate reopen", &check, &minted);
    }

    // Retry with NO new writes: records whether lane 0 is actually re-replaced on disk.
    backend.reset_replace_counts();
    let retry_rep = db.try_compact().expect("retry try_compact failed");
    assert!(retry_rep.lthash_verified && retry_rep.crc_combine_verified);
    let retry_lane0_replaces = backend.lane_replaces(0);
    assert_eq!(retry_lane0_replaces, 1);
    assert!(retry_rep.cold_compressed_records > 0);
    assert_matches_map("after lane0 fail retry", &db, &expected, minted.len());
    assert_minted_intact("after lane0 fail retry", &db, &minted);

    // Write fresh compressible overwrites across all lanes, retry compact, sync, reopen.
    for key_id in 0..16u32 {
        let k = key_bytes(key_id);
        let lane = ((key_id + 1) as u16) % num_lanes as u16;
        let v = encode_val(key_id, 1, 2, 100 + key_id as u64, lane, 420);
        db.put_key(lane, &k, &v).unwrap();
        expected.insert(k, v);
    }
    backend.reset_replace_counts();
    let rep2 = db.try_compact().expect("post-write retry try_compact failed");
    assert!(rep2.lthash_verified && rep2.crc_combine_verified);
    assert!(rep2.cold_compressed_records > 0);
    assert_eq!(backend.lane_replaces(0), 1, "post-write compact must replace lane 0");

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(405)), cfg).unwrap();
    assert_matches_map("after lane0 fail post-write reopen", &reopened, &expected, minted.len());
    assert_minted_intact("after lane0 fail post-write reopen", &reopened, &minted);
}

/// 5. Failing `replace_lane_atomic` mid-cycle (lane 0 succeeds, lane 1 fails):
///    Exercises partial multi-lane generation commit, checks live state and the
///    mid-failure crash image (lane 0 compacted, lanes 1..3 old), verifies
///    `output_gate` monotonicity across the failure, then retries and reopens.
#[test]
fn failing_lane_replacement_mid_cycle_partial_commit_then_retry_and_reopen() {
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap();

    let mut expected = BTreeMap::new();
    let mut minted = Vec::new();
    let mut causal = CausalTokenVec::empty();
    // Write every key on lane 0, then overwrite on lane 1 (and lanes 2/3) so
    // lane 0 holds stale older versions while lane 1 holds newer versions.
    for key_id in 0..16u32 {
        let k = key_bytes(key_id);
        let v0 = encode_val(key_id, 0, 1, key_id as u64, 0, 400);
        let t0 = db.put_key(0, &k, &v0).unwrap();
        causal.record_token(t0);

        let v1 = encode_val(key_id, 0, 2, 100 + key_id as u64, 1, 400);
        let t1 = db.put_key(1, &k, &v1).unwrap();
        causal.record_token(t1);
        expected.insert(k.clone(), v1);

        if key_id % 2 == 0 {
            let lane = 2 + (key_id % 2) as u16;
            let v2 = encode_val(key_id, 0, 3, 200 + key_id as u64, lane, 400);
            let t2 = db.put_key(lane, &k, &v2).unwrap();
            causal.record_token(t2);
            expected.insert(k, v2);
        }
    }
    for agent in 0..4u32 {
        let payload = encode_val(300 + agent, 0, 1, agent as u64, agent as u16, 400);
        let (id, tok) = db.put_new(agent, 1.0, 30.0 + agent as f64, &payload).unwrap();
        causal.record_token(tok);
        minted.push((id, payload));
    }

    backend.arm_capture_after_lane(0, 5050);
    backend.fail_replace_once(1);
    let err = db.try_compact().expect_err("expected lane 1 replace error");
    assert!(err.to_string().contains("lane 1"), "unexpected error: {err}");
    assert_eq!(backend.lane_replaces(0), 1);
    assert_eq!(backend.lane_replaces(1), 1);

    // Mid-cycle crash image captured right after lane 0 swapped and before lane 1 failed.
    let captures = backend.take_captures();
    assert_eq!(captures.len(), 1);
    for (i, img) in captures.into_iter().enumerate() {
        let mid_db = KibanOmega::open_with_backend(Arc::new(img), cfg.clone()).unwrap();
        assert_matches_map(&format!("mid-cycle cut {i}"), &mid_db, &expected, minted.len());
        assert_minted_intact(&format!("mid-cycle cut {i}"), &mid_db, &minted);
    }

    // Live state and output_gate must stay consistent after partial failure.
    assert_matches_map("after lane1 fail live", &db, &expected, minted.len());
    assert_minted_intact("after lane1 fail live", &db, &minted);
    let (released, _) = db.output_gate(&causal, || true);
    assert!(released);

    // Retry with NO new writes first: records whether lane 1 is actually re-replaced on disk.
    backend.reset_replace_counts();
    let retry_no_writes = db
        .try_compact()
        .expect("no-new-writes retry after lane1 fail failed");
    assert!(retry_no_writes.lthash_verified && retry_no_writes.crc_combine_verified);
    assert_eq!(backend.lane_replaces(1), 1);
    assert!(retry_no_writes.cold_compressed_records > 0);
    assert_matches_map("after lane1 fail retry no writes", &db, &expected, minted.len());
    assert_minted_intact("after lane1 fail retry no writes", &db, &minted);

    // Token monotonicity on the failed lane after partial replacement.
    let k0 = key_bytes(0);
    let tok_prev = causal.lsns[1];
    let v_after = encode_val(0, 1, 4, 999, 1, 420);
    let tok_next = db.put_key(1, &k0, &v_after).unwrap();
    assert!(
        tok_next.lsn > tok_prev,
        "lane 1 token regressed after failed replace: prev={tok_prev}, next={}",
        tok_next.lsn
    );
    expected.insert(k0, v_after);

    // Retry compaction after fresh write on lane 1.
    backend.reset_replace_counts();
    let rep = db.try_compact().expect("retry after lane1 fail failed");
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    assert!(rep.cold_compressed_records > 0);
    assert_eq!(backend.lane_replaces(1), 1, "retry must replace lane 1");

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(5060)), cfg).unwrap();
    assert_matches_map("after lane1 fail retry reopen", &reopened, &expected, minted.len());
    assert_minted_intact("after lane1 fail retry reopen", &reopened, &minted);
}

/// 6. Deterministic race between Phase 0 `sync_all`, concurrent same-key writes
///    (left unflushed in `LaneFront`), and a mid-cycle `replace_lane_atomic(1)` failure:
///    Both lane 0's and lane 1's concurrent writes must survive live, after
///    `sync_all()` + reopen, and after compaction retry + reopen.
#[test]
fn concurrent_write_between_phase0_sync_and_failed_replace_survives() {
    let num_lanes = 2usize;
    let cfg = opts(num_lanes, true);
    let backend = Arc::new(HookBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(backend.clone(), cfg.clone()).unwrap());

    let mut expected = BTreeMap::new();
    for key_id in 0..8u32 {
        let k = key_bytes(key_id);
        let lane = (key_id as u16) % 2;
        let v = encode_val(key_id, 0, 1, key_id as u64, lane, 400);
        db.put_key(lane, &k, &v).unwrap();
        expected.insert(k, v);
    }

    // Pause Phase 0 at fdatasync_lane(1) so compaction_lock is NOT held yet,
    // inject concurrent same-key writes on BOTH lanes, then fail lane 1's swap.
    let (entered, release) = backend.set_sync_pause(1);
    backend.fail_replace_once(1);

    let db_c = Arc::clone(&db);
    let comp = thread::spawn(move || db_c.try_compact());

    entered.wait("compaction Phase 0 paused at fdatasync_lane(1)", WAIT_TIMEOUT);

    // Concurrent same-key writes land in memory (and LaneFront) after Phase 0 sync.
    let k0 = key_bytes(0);
    let k1 = key_bytes(1);
    let v0_new = encode_val(0, 7, 2, 500, 0, 400);
    let v1_new = encode_val(1, 7, 2, 501, 1, 400);
    db.put_key(0, &k0, &v0_new).unwrap();
    db.put_key(1, &k1, &v1_new).unwrap();
    expected.insert(k0.clone(), v0_new);
    expected.insert(k1.clone(), v1_new);

    release.set();
    let err = join_with_timeout("compaction with failed lane 1", comp, WAIT_TIMEOUT)
        .expect_err("expected lane 1 replace failure");
    assert!(err.to_string().contains("lane 1"));

    // Both concurrent writes must be intact live.
    assert_matches_map("post-race failed replace live", &db, &expected, 0);

    // Flush and reopen immediately (no retry).
    db.sync_all().unwrap();
    {
        let reopened =
            KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(6060)), cfg.clone())
                .unwrap();
        assert_matches_map("post-race failed replace reopen", &reopened, &expected, 0);
    }

    // Retry compact and reopen again.
    let rep = db.try_compact().expect("retry compact failed");
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    db.sync_all().unwrap();
    let final_db =
        KibanOmega::open_with_backend(Arc::new(backend.crash_and_reboot(6061)), cfg).unwrap();
    assert_matches_map("post-race retry reopen", &final_db, &expected, 0);
}

/// 7. Direct `WalEngine` black-box test: cross-lane overwrite + delete,
///    mid-cycle `replace_lane_atomic(1)` failure, immediate reopen, retry
///    compaction (with and without fresh writes), and final reopen.
///    Deleted key must never resurrect.
#[test]
fn failing_replace_with_cross_lane_delete_does_not_resurrect() {
    let codec = train_codec();
    let cfg = WalConfig {
        num_lanes: 2,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 128 * 1024,
    };
    let backend = Arc::new(HookBackend::new(2));
    let wal = WalEngine::new(backend.clone(), cfg);

    let key = b"kv:gen_del";
    let v1 = vec![b'A'; 400];
    let v2 = vec![b'B'; 400];
    let (_id1, _) = wal.put(0, b"kv:", key, &v1, None, None).unwrap();
    let (id2, _) = wal.put(1, b"kv:", key, &v2, None, None).unwrap();
    wal.delete(1, b"kv:", key, id2, None).unwrap();
    // A tombstone-only lane is skipped. Keep a compressible survivor so
    // the injected fault hits a real replacement alongside the tombstone.
    let key2 = b"kv:gen_live";
    let v_live = vec![b'C'; 400];
    let (id_live, _) = wal.put(1, b"kv:", key2, &v_live, None, None).unwrap();
    wal.sync_all().unwrap();

    backend.fail_replace_once(1);
    let err = wal
        .compact_cold_records(Some(&codec), None)
        .expect_err("expected lane 1 replace failure");
    assert!(err.to_string().contains("lane 1"));

    // Immediate reopen without retry must keep key deleted.
    {
        let img = backend.crash_and_reboot(7070);
        let rec = WalEngine::recover(&img, 2, cfg.arena_capacity, true).unwrap();
        let entry = rec.state.live_keys.get(key.as_slice());
        assert!(
            entry.is_none_or(|e| e.is_delete),
            "deleted key resurrected immediately after failed lane 1 replace: {entry:?}"
        );
    }

    // Retry without any new writes.
    let n = wal
        .compact_cold_records(Some(&codec), None)
        .expect("retry compact_cold_records failed");
    assert!(n >= 1);
    wal.sync_all().unwrap();

    let img = backend.crash_and_reboot(7071);
    let rec = WalEngine::recover(&img, 2, cfg.arena_capacity, true).unwrap();
    let del_entry = rec.state.live_keys.get(key.as_slice());
    assert!(
        del_entry.is_none_or(|e| e.is_delete),
        "deleted key resurrected after retry compact: {del_entry:?}"
    );
    let live_entry = rec
        .state
        .live_keys
        .get(key2.as_slice())
        .expect("live key missing after retry compact");
    assert!(!live_entry.is_delete);
    let (got_id, raw, is_comp) = rec
        .state
        .manifold
        .get_at_locator(live_entry.locator.arena_id(), live_entry.locator.offset())
        .expect("live value missing in manifold");
    assert_eq!(got_id, id_live);
    let decoded = if is_comp {
        codec.decode(raw).expect("decode failed")
    } else {
        raw.to_vec()
    };
    assert_eq!(decoded, v_live);
}

/// 8. Multi-generation `FileBackend` test (unprivileged temp directory):
///    Reopens across 4 generations with concurrent same-key writes across lanes,
///    overlapping `try_compact()`, and duplicate-position batch reads.
///    Verifies monotonic survival of every prior generation's final state.
#[test]
fn multi_generation_file_backend_overlapping_compaction_and_reopen() {
    let dir = TempDir::new("file_multi_gen");
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let num_keys = 12u32;
    let mut prev_final: Option<BTreeMap<Vec<u8>, Vec<u8>>> = None;

    for generation in 0..4u32 {
        let db = Arc::new(KibanOmega::open(dir.path(), cfg.clone()).unwrap());
        if let Some(ref prev) = prev_final {
            assert_matches_map(&format!("file gen {generation} on_open"), &db, prev, 0);
        }

        // Write a generation marker across all keys before overlapping work.
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            let lane = ((generation + key_id) as u16) % num_lanes as u16;
            let v = encode_val(key_id, 0, generation, 0, lane, 240);
            db.put_key(lane, &k, &v).unwrap();
        }

        let barrier = Barrier::new(5);
        let done = AtomicBool::new(false);
        let key_lookup: HashMap<Vec<u8>, u32> = (0..num_keys).map(|id| (key_bytes(id), id)).collect();
        let key_vecs: Vec<Vec<u8>> = (0..num_keys).map(key_bytes).collect();

        thread::scope(|scope| {
            let w0 = scope.spawn(|| {
                barrier.wait();
                for step in 1..=30u64 {
                    let id = if step % 2 == 0 { 0 } else { (step as u32) % num_keys };
                    let lane = (step as usize % num_lanes) as u16;
                    let v = encode_val(id, 1, generation, step, lane, 260);
                    db.put_key(lane, &key_bytes(id), &v).unwrap();
                }
            });
            let w1 = scope.spawn(|| {
                barrier.wait();
                for step in 1..=30u64 {
                    let id = if step % 2 == 0 { 0 } else { (step as u32 + 5) % num_keys };
                    let lane = ((step + 2) as usize % num_lanes) as u16;
                    let v = encode_val(id, 2, generation, step, lane, 260);
                    db.put_key(lane, &key_bytes(id), &v).unwrap();
                }
            });
            let c0 = scope.spawn(|| {
                barrier.wait();
                let mut n = 0;
                while !done.load(Ordering::Acquire) || n < 1 {
                    let r = db.try_compact().unwrap();
                    assert!(r.lthash_verified && r.crc_combine_verified);
                    n += 1;
                }
            });
            let c1 = scope.spawn(|| {
                barrier.wait();
                let mut n = 0;
                while !done.load(Ordering::Acquire) || n < 1 {
                    let r = db.try_compact().unwrap();
                    assert!(r.lthash_verified && r.crc_combine_verified);
                    n += 1;
                }
            });
            let r0 = scope.spawn(|| {
                barrier.wait();
                let q: Vec<&[u8]> = (0..72)
                    .map(|i| key_vecs[(if i % 5 == 0 { 0 } else { i }) % key_vecs.len()].as_slice())
                    .collect();
                let mut n = 0;
                while !done.load(Ordering::Acquire) || n < 4 {
                    let res = db.get_batch_pipelined(&q);
                    assert_batch_dup_invariant(
                        &format!("file gen {generation} reader {n}"),
                        &q,
                        &res,
                        |k| key_lookup.get(k).copied(),
                        |k| key_lookup.contains_key(k),
                    );
                    n += 1;
                }
            });

            w0.join().unwrap();
            w1.join().unwrap();
            done.store(true, Ordering::Release);
            c0.join().unwrap();
            c1.join().unwrap();
            r0.join().unwrap();
        });

        let mut gen_final = BTreeMap::new();
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            let v = db.get_key(&k).expect("key missing in file gen");
            let dec = decode_val(&v).expect("corrupt value in file gen");
            assert_eq!(dec.key_id, key_id);
            assert_eq!(dec.epoch, generation, "stale epoch observed in gen {generation}");
            gen_final.insert(k, v);
        }
        assert_matches_map(&format!("file gen {generation} live"), &db, &gen_final, 0);
        db.sync_all().unwrap();
        prev_final = Some(gen_final);
    }

    // Final reopen verification.
    let final_db = KibanOmega::open(dir.path(), cfg).unwrap();
    assert_matches_map(
        "file multi-gen final reopen",
        &final_db,
        prev_final.as_ref().unwrap(),
        0,
    );
}

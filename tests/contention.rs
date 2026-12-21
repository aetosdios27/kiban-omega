//! Adversarial integration tests for competing keys across WAL lanes,
//! repeated reopen, overwrite, and concurrent compaction.
//!
//! All tests use only public APIs and unprivileged backends (`SimBackend` and
//! temporary `FileBackend` directories). Assertions encode strict logical
//! invariants and are never weakened to paper over engine defects.

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::integrity::LtHash;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::{
    CausalTokenVec, FRAME_SIZE, FileBackend, StorageBackend, WalConfig, WalEngine,
};

type Frame = [u8; FRAME_SIZE];

const PAYLOAD_MAGIC: [u8; 4] = *b"KBCN";

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kiban_omega_contention_{label}_{}_{id}",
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

fn train_codec() -> LangCodec {
    LangCodec::train([
        &[b'A'; 512][..],
        &[b'B'; 512][..],
        &[b'C'; 512][..],
        &[b'D'; 512][..],
        &[0x11; 512][..],
        &[0x22; 512][..],
        b"contention-payload-compressible-repeat-contention-payload-compressible-repeat",
    ])
}

fn base_opts(num_lanes: usize, with_codec: bool) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(2),
        arena_capacity: 256 * 1024,
        enable_dedup: true,
        lang_codec: with_codec.then(train_codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        sieve_cache_bytes: 8 * 1024,
        ..KibanOmegaOptions::default()
    }
}

/// Self-describing value format so torn, stale, or cross-key values are immediately identified.
fn encode_val(key_id: u32, epoch: u32, seq: u64, lane: u16, len: usize) -> Vec<u8> {
    let header_len = 22usize;
    let total = len.max(header_len);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&PAYLOAD_MAGIC);
    out.extend_from_slice(&key_id.to_le_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&lane.to_le_bytes());
    let fill = ((key_id as u8).wrapping_mul(31))
        ^ ((epoch as u8).wrapping_mul(17))
        ^ ((seq as u8).wrapping_mul(13))
        ^ (lane as u8);
    out.resize(total, b'A' + (fill % 4));
    out
}

fn decode_val(val: &[u8]) -> Option<(u32, u32, u64, u16)> {
    if val.len() < 22 || val[..4] != PAYLOAD_MAGIC {
        return None;
    }
    let key_id = u32::from_le_bytes(val[4..8].try_into().ok()?);
    let epoch = u32::from_le_bytes(val[8..12].try_into().ok()?);
    let seq = u64::from_le_bytes(val[12..20].try_into().ok()?);
    let lane = u16::from_le_bytes(val[20..22].try_into().ok()?);
    let fill = ((key_id as u8).wrapping_mul(31))
        ^ ((epoch as u8).wrapping_mul(17))
        ^ ((seq as u8).wrapping_mul(13))
        ^ (lane as u8);
    let expected_byte = b'A' + (fill % 4);
    if !val[22..].iter().all(|&b| b == expected_byte) {
        return None;
    }
    Some((key_id, epoch, seq, lane))
}

fn key_bytes(key_id: u32) -> Vec<u8> {
    format!("hot:{key_id:05}").into_bytes()
}

fn expected_lthash(map: &BTreeMap<Vec<u8>, Vec<u8>>) -> LtHash {
    let mut lt = LtHash::zero();
    for (k, v) in map {
        lt.insert_kv(k, v);
    }
    lt
}

/// Checks every key via point lookup, batch lookup (both `<=64` and `>64` paths),
/// and compares `snapshot().lthash`.
fn assert_matches_map<B: StorageBackend>(
    label: &str,
    db: &KibanOmega<B>,
    expected: &BTreeMap<Vec<u8>, Vec<u8>>,
    check_live_count: bool,
) {
    let keys: Vec<Vec<u8>> = expected.keys().cloned().collect();
    let key_refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();

    for (k, exp_v) in expected {
        let got = db.get_key(k);
        assert_eq!(
            got.as_deref(),
            Some(exp_v.as_slice()),
            "{label}: point lookup mismatch for key {:?}: got {:?}, expected {:?}",
            String::from_utf8_lossy(k),
            got.as_deref().and_then(decode_val),
            decode_val(exp_v),
        );
    }

    if !key_refs.is_empty() {
        let small = &key_refs[..key_refs.len().min(64)];
        let got_small = db.get_batch_pipelined(small);
        for (k, got) in small.iter().zip(got_small) {
            let exp_v = &expected[*k];
            assert_eq!(
                got.as_deref(),
                Some(exp_v.as_slice()),
                "{label}: get_batch_pipelined(<=64) mismatch for key {:?}",
                String::from_utf8_lossy(k),
            );
        }

        if key_refs.len() > 64 {
            let got_large = db.get_batch_pipelined(&key_refs);
            for (k, got) in key_refs.iter().zip(got_large) {
                let exp_v = &expected[*k];
                assert_eq!(
                    got.as_deref(),
                    Some(exp_v.as_slice()),
                    "{label}: get_batch_grouped(>64) mismatch for key {:?}",
                    String::from_utf8_lossy(k),
                );
            }
        }
    }

    let snap = db.snapshot();
    assert_eq!(
        snap.lthash,
        expected_lthash(expected),
        "{label}: snapshot LtHash mismatch"
    );
    if check_live_count {
        assert_eq!(
            snap.live_keys,
            expected.len(),
            "{label}: snapshot.live_keys mismatch (got {}, expected {} unique keys)",
            snap.live_keys,
            expected.len()
        );
    }
}

/// Wrapper backend that records independent crash images at chosen boundaries.
struct RecordingBackend {
    disk: SimBackend,
    cuts: Mutex<Vec<(&'static str, SimBackend)>>,
    seed: AtomicU64,
    record_writes: AtomicBool,
}

impl RecordingBackend {
    fn new(disk: SimBackend, seed: u64) -> Self {
        Self {
            disk,
            cuts: Mutex::new(Vec::new()),
            seed: AtomicU64::new(seed),
            record_writes: AtomicBool::new(false),
        }
    }

    fn snapshot(&self, label: &'static str) {
        let s = self.seed.fetch_add(1, Ordering::Relaxed);
        let img = self.disk.crash_and_reboot(s.wrapping_mul(7919));
        self.cuts.lock().unwrap().push((label, img));
    }

    fn take_cuts(&self) -> Vec<(&'static str, SimBackend)> {
        std::mem::take(&mut *self.cuts.lock().unwrap())
    }
}

impl StorageBackend for RecordingBackend {
    fn write_frame(&self, l: u16, i: u64, f: &Frame) -> io::Result<()> {
        self.disk.write_frame(l, i, f)?;
        if self.record_writes.load(Ordering::Acquire) {
            self.snapshot("write_frame");
        }
        Ok(())
    }

    fn fdatasync_lane(&self, l: u16) -> io::Result<()> {
        self.disk.fdatasync_lane(l)?;
        if self.record_writes.load(Ordering::Acquire) {
            self.snapshot("fdatasync_lane");
        }
        Ok(())
    }

    fn write_parity_frame(&self, l: u16, i: u64, f: &Frame) -> io::Result<()> {
        self.disk.write_parity_frame(l, i, f)
    }

    fn fdatasync_parity(&self, l: u16) -> io::Result<()> {
        self.disk.fdatasync_parity(l)
    }

    fn read_frame(&self, l: u16, i: u64, f: &mut Frame) -> io::Result<bool> {
        self.disk.read_frame(l, i, f)
    }

    fn read_parity_frame(&self, l: u16, i: u64, f: &mut Frame) -> io::Result<bool> {
        self.disk.read_parity_frame(l, i, f)
    }

    fn lane_frame_count(&self, l: u16) -> io::Result<u64> {
        self.disk.lane_frame_count(l)
    }

    fn truncate_lane(&self, l: u16, n: u64, p: u64) -> io::Result<()> {
        self.disk.truncate_lane(l, n, p)
    }

    fn replace_lane_atomic(&self, l: u16, d: &[Frame], p: &[Frame]) -> io::Result<()> {
        self.disk.replace_lane_atomic(l, d, p)?;
        if self.record_writes.load(Ordering::Acquire) {
            self.snapshot("replace_lane_atomic");
        }
        Ok(())
    }
}

/// 1. Sequential cross-lane overwrites of the same keys in a single session,
///    then sync + crash + reopen + compact + reopen.
#[test]
fn cross_lane_overwrite_survives_reopen_and_compact() {
    for &num_lanes in &[2usize, 4usize] {
        for &with_codec in &[false, true] {
            let opts = base_opts(num_lanes, with_codec);
            let disk = Arc::new(SimBackend::new(num_lanes));
            let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();

            let mut expected = BTreeMap::new();
            let mut seq = 0u64;
            for key_id in 0..80u32 {
                let k = key_bytes(key_id);
                // Overwrite the exact same key on every WAL lane in reverse-then-forward order.
                for round in 0..2u32 {
                    for lane_step in 0..num_lanes {
                        let lane = if round == 0 {
                            (num_lanes - 1 - lane_step) as u16
                        } else {
                            lane_step as u16
                        };
                        seq += 1;
                        let val = encode_val(key_id, 0, seq, lane, 96);
                        db.put_key(lane, &k, &val).unwrap();
                        expected.insert(k.clone(), val);
                    }
                }
            }

            assert_matches_map(
                &format!("live lanes={num_lanes} codec={with_codec}"),
                &db,
                &expected,
                false,
            );
            db.sync_all().unwrap();

            let after_img = Arc::new(disk.crash_and_reboot(101 + num_lanes as u64));
            let reopened = KibanOmega::open_with_backend(after_img.clone(), opts.clone()).unwrap();
            assert_matches_map(
                &format!("reopen1 lanes={num_lanes} codec={with_codec}"),
                &reopened,
                &expected,
                false,
            );

            let rep = reopened.compact();
            assert!(
                rep.lthash_verified && rep.crc_combine_verified,
                "compact proof failed lanes={num_lanes} codec={with_codec}: {rep:?}"
            );
            assert_matches_map(
                &format!("post_compact lanes={num_lanes} codec={with_codec}"),
                &reopened,
                &expected,
                false,
            );

            let after_compact = Arc::new(after_img.crash_and_reboot(202 + num_lanes as u64));
            let reopened2 = KibanOmega::open_with_backend(after_compact, opts).unwrap();
            assert_matches_map(
                &format!("reopen2 lanes={num_lanes} codec={with_codec}"),
                &reopened2,
                &expected,
                false,
            );
        }
    }
}

/// 2. Snapshot live_keys accounting across cross-lane overwrites and reopen.
///
/// Writes `N` unique keys on lane 0, overwrites all `N` keys on lane 1, and checks
/// `snapshot().live_keys` before and after reopen and compaction.
#[test]
fn cross_lane_overwrite_snapshot_live_keys_matches_unique_keys() {
    let opts = base_opts(2, true);
    let disk = Arc::new(SimBackend::new(2));
    let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();

    let n = 128u32;
    let mut expected = BTreeMap::new();
    for key_id in 0..n {
        let k = key_bytes(key_id);
        let v0 = encode_val(key_id, 0, key_id as u64, 0, 128);
        db.put_key(0, &k, &v0).unwrap();
        expected.insert(k, v0);
    }
    let s0 = db.snapshot();
    assert_eq!(s0.live_keys, n as usize);

    for key_id in 0..n {
        let k = key_bytes(key_id);
        let v1 = encode_val(key_id, 1, key_id as u64 + 1000, 1, 128);
        db.put_key(1, &k, &v1).unwrap();
        expected.insert(k, v1);
    }

    let s1 = db.snapshot();
    assert_eq!(s0.syndrome, s1.syndrome, "membership unchanged on overwrite");
    assert_eq!(s1.lthash, expected_lthash(&expected));

    db.sync_all().unwrap();
    let reopened = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(77)), opts).unwrap();
    let s2 = reopened.snapshot();
    assert_eq!(s2.lthash, s1.lthash);
    assert_eq!(s2.syndrome, s1.syndrome);
    assert_eq!(
        s1.live_keys, s2.live_keys,
        "live_keys changed across reopen: live={} vs reopened={} (unique={n})",
        s1.live_keys, s2.live_keys
    );
    assert_eq!(
        s1.live_keys, n as usize,
        "snapshot.live_keys double-counted cross-lane overwrites: got {}, expected {n}",
        s1.live_keys
    );
}

/// 3. Repeated reopen + overwrite on the same lane (SimBackend):
///    Session 1 ages its `epoch_start` clock before writing, then closes and reopens.
///    Session 2 immediately overwrites the same keys and syncs.
///    Session 3 reopens and checks that Session 2's overwrites did NOT regress to Session 1!
#[test]
fn repeated_reopen_same_lane_overwrite_never_regresses() {
    let opts = base_opts(2, false);
    let mut disk = Arc::new(SimBackend::new(2));
    let mut expected = BTreeMap::new();

    // Epoch 0: let `epoch_start` advance so session 0 stamps have larger physical ns
    // than a freshly reopened session's stamps.
    {
        let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();
        thread::sleep(Duration::from_millis(25));
        for key_id in 0..8u32 {
            let k = key_bytes(key_id);
            let v = encode_val(key_id, 0, 1, 0, 80);
            db.put_key(0, &k, &v).unwrap();
            expected.insert(k, v);
        }
        db.sync_all().unwrap();
        assert_matches_map("epoch0 live", &db, &expected, true);
    }

    // Epochs 1..=4: reopen immediately, overwrite the exact same keys on the exact same lane,
    // sync, reopen, and verify the latest epoch wins.
    for epoch in 1..=4u32 {
        disk = Arc::new(disk.crash_and_reboot(1000 + epoch as u64));
        {
            let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();
            // First verify prior epoch survived.
            assert_matches_map(&format!("epoch{epoch} on_open"), &db, &expected, true);
            // Immediately overwrite (fresh `epoch_start` -> smaller physical ns than epoch 0!).
            for key_id in 0..8u32 {
                let k = key_bytes(key_id);
                let v = encode_val(key_id, epoch, epoch as u64 + 1, 0, 80);
                db.put_key(0, &k, &v).unwrap();
                expected.insert(k, v);
            }
            db.sync_all().unwrap();
            assert_matches_map(&format!("epoch{epoch} live_after_write"), &db, &expected, true);
        }
    }

    let final_disk = Arc::new(disk.crash_and_reboot(2000));
    let final_db = KibanOmega::open_with_backend(final_disk, opts).unwrap();
    assert_matches_map("final reopen after repeated same-lane overwrites", &final_db, &expected, true);
}

/// 4. Repeated reopen + cross-lane overwrite with compaction on `SimBackend`.
#[test]
fn repeated_reopen_cross_lane_overwrite_with_compact_never_regresses() {
    let opts = base_opts(4, true);
    let mut disk = Arc::new(SimBackend::new(4));
    let mut expected = BTreeMap::new();

    for epoch in 0..5u32 {
        if epoch > 0 {
            disk = Arc::new(disk.crash_and_reboot(3000 + epoch as u64));
        }
        let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();
        if epoch > 0 {
            assert_matches_map(&format!("epoch{epoch} on_open"), &db, &expected, false);
        }
        if epoch == 0 {
            // Ensure epoch 0's relative `epoch_start` clock is clearly ahead of freshly reopened engines.
            thread::sleep(Duration::from_millis(25));
        }
        for key_id in 0..16u32 {
            let k = key_bytes(key_id);
            let lane = ((key_id + epoch) % 4) as u16;
            let v = encode_val(key_id, epoch, epoch as u64 + 10, lane, 160);
            db.put_key(lane, &k, &v).unwrap();
            expected.insert(k, v);
        }
        if epoch % 2 == 1 {
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
        }
        db.sync_all().unwrap();
        assert_matches_map(&format!("epoch{epoch} live_end"), &db, &expected, false);
    }

    let final_disk = Arc::new(disk.crash_and_reboot(3999));
    let final_db = KibanOmega::open_with_backend(final_disk, opts).unwrap();
    assert_matches_map("final reopen", &final_db, &expected, false);
}

/// 5. Repeated reopen + overwrite on real `FileBackend` (graceful close + active bg flusher).
#[test]
fn repeated_reopen_overwrite_file_backend_never_regresses() {
    let dir = TempDir::new("file_reopen_hlc");
    let opts = base_opts(4, true);
    let mut expected = BTreeMap::new();

    for epoch in 0..5u32 {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        if epoch > 0 {
            assert_matches_map(&format!("file epoch{epoch} on_open"), &db, &expected, false);
        }
        if epoch == 0 {
            thread::sleep(Duration::from_millis(25));
        }
        for key_id in 0..16u32 {
            let k = key_bytes(key_id);
            let lane = ((key_id + epoch) % 4) as u16;
            let v = encode_val(key_id, epoch, epoch as u64 + 1, lane, 192);
            db.put_key(lane, &k, &v).unwrap();
            expected.insert(k, v);
        }
        if epoch == 2 {
            let rep = db.compact();
            assert!(rep.lthash_verified && rep.crc_combine_verified);
        }
        db.sync_all().unwrap();
        assert_matches_map(&format!("file epoch{epoch} live_end"), &db, &expected, false);
        drop(db);
    }

    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert_matches_map("file final reopen", &db, &expected, false);
}

/// 6. High-contention concurrent test: competing writers overwrite the same hot keys
///    across all WAL lanes while readers run point + batch (`<=64` and `>64`) queries
///    and a background worker triggers `sync_all()` + `compact()` + `output_gate()`.
///    After writers finish, checks live == batch == snapshot == reopened (and post-compact reopen).
#[test]
fn concurrent_competing_keys_across_lanes_and_compaction() {
    let num_lanes = 4usize;
    let num_keys = 96u32; // >64 to exercise both get_batch_pipelined and get_batch_grouped
    let opts = base_opts(num_lanes, true);

    for seed in 1..=8u64 {
        let disk = Arc::new(SimBackend::new(num_lanes));
        let db = Arc::new(KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap());
        let done_writers = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(num_lanes + 3));

        let writer_handles: Vec<_> = (0..num_lanes)
            .map(|tid| {
                let db = db.clone();
                let barrier = barrier.clone();
                thread::spawn(move || {
                    let mut rng = Rng(seed.wrapping_mul(1009) + tid as u64 + 1);
                    let mut local_causal = CausalTokenVec::empty();
                    barrier.wait();
                    for step in 0..160u64 {
                        let key_id = (rng.next_u64() % num_keys as u64) as u32;
                        let lane = ((tid + (step as usize % 2)) % num_lanes) as u16;
                        let len = if step % 17 == 0 { 4200 } else { 128 };
                        let val = encode_val(key_id, seed as u32, (tid as u64) << 32 | step, lane, len);
                        let tok = db.put_key(lane, &key_bytes(key_id), &val).unwrap();
                        local_causal.record_token(tok);
                        if step % 20 == 19 {
                            let (ok, _) = db.output_gate(&local_causal, || {
                                assert!(
                                    db.wal().durable_frontier().satisfies_causal(&local_causal),
                                    "seed {seed} tid {tid} step {step}: output_gate released early"
                                );
                                true
                            });
                            assert!(ok);
                            local_causal = CausalTokenVec::empty();
                        }
                    }
                    let (ok, _) = db.output_gate(&local_causal, || true);
                    assert!(ok);
                })
            })
            .collect();

        // Reader thread 1: point lookups + small batch (<=64)
        let r1 = {
            let db = db.clone();
            let done = done_writers.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                let keys: Vec<Vec<u8>> = (0..64u32).map(key_bytes).collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                barrier.wait();
                let mut reads = 0u64;
                while !done.load(Ordering::Acquire) || reads == 0 {
                    for (idx, got) in db.get_batch_pipelined(&refs).into_iter().enumerate() {
                        if let Some(v) = got {
                            let parsed = decode_val(&v).expect("torn/corrupt batch(<=64) value");
                            assert_eq!(parsed.0, idx as u32, "cross-key bleed in batch(<=64)");
                            assert_eq!(parsed.1, seed as u32);
                        }
                    }
                    for k in (0..num_keys).step_by(3) {
                        if let Some(v) = db.get_key(&key_bytes(k)) {
                            let parsed = decode_val(&v).expect("torn/corrupt get_key value");
                            assert_eq!(parsed.0, k, "cross-key bleed in get_key");
                            assert_eq!(parsed.1, seed as u32);
                        }
                    }
                    reads += 1;
                }
            })
        };

        // Reader thread 2: large grouped batch (>64)
        let r2 = {
            let db = db.clone();
            let done = done_writers.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                let keys: Vec<Vec<u8>> = (0..num_keys).map(key_bytes).collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                barrier.wait();
                let mut reads = 0u64;
                while !done.load(Ordering::Acquire) || reads == 0 {
                    for (idx, got) in db.get_batch_pipelined(&refs).into_iter().enumerate() {
                        if let Some(v) = got {
                            let parsed = decode_val(&v).expect("torn/corrupt batch(>64) value");
                            assert_eq!(parsed.0, idx as u32, "cross-key bleed in batch(>64)");
                            assert_eq!(parsed.1, seed as u32);
                        }
                    }
                    reads += 1;
                }
            })
        };

        // Compaction + sync worker
        let compactor = {
            let db = db.clone();
            let done = done_writers.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                barrier.wait();
                let mut rounds = 0u32;
                while !done.load(Ordering::Acquire) || rounds == 0 {
                    db.sync_all().unwrap();
                    let rep = db.compact();
                    assert!(
                        rep.lthash_verified && rep.crc_combine_verified,
                        "seed {seed} round {rounds}: compact proof failed: {rep:?}"
                    );
                    rounds += 1;
                }
            })
        };

        for h in writer_handles {
            h.join().unwrap();
        }
        done_writers.store(true, Ordering::Release);
        r1.join().unwrap();
        r2.join().unwrap();
        compactor.join().unwrap();

        db.sync_all().unwrap();
        let mut live_map = BTreeMap::new();
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            if let Some(v) = db.get_key(&k) {
                let parsed = decode_val(&v).expect("final live corrupt value");
                assert_eq!(parsed.0, key_id);
                live_map.insert(k, v);
            }
        }
        assert!(!live_map.is_empty());
        assert_matches_map(&format!("seed {seed} final live"), &db, &live_map, false);

        // Verify crash + reopen reproduces the exact live state.
        let reopened_img = Arc::new(disk.crash_and_reboot(seed ^ 0xCAFE_BABE));
        let reopened = KibanOmega::open_with_backend(reopened_img.clone(), opts.clone()).unwrap();
        assert_matches_map(&format!("seed {seed} reopened"), &reopened, &live_map, false);

        // Verify another compact + crash + reopen preserves every overwritten key.
        let rep = reopened.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        let reopened2 =
            KibanOmega::open_with_backend(Arc::new(reopened_img.crash_and_reboot(seed + 777)), opts.clone())
                .unwrap();
        assert_matches_map(&format!("seed {seed} reopened_after_compact"), &reopened2, &live_map, false);
    }
}

/// 7. Real `FileBackend` concurrent stress with active background flusher across repeated reopen epochs.
#[test]
fn concurrent_file_backend_competing_keys_reopen_epochs() {
    let dir = TempDir::new("concurrent_file_epochs");
    let num_lanes = 4usize;
    let num_keys = 64u32;
    let opts = base_opts(num_lanes, true);

    let mut last_live: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    for epoch in 0..4u32 {
        let db = Arc::new(KibanOmega::open(dir.path(), opts.clone()).unwrap());
        if epoch > 0 {
            assert_matches_map(
                &format!("file concurrent epoch {epoch} on_open"),
                &db,
                &last_live,
                false,
            );
        }

        let done = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(num_lanes + 2));

        let writers: Vec<_> = (0..num_lanes)
            .map(|tid| {
                let db = db.clone();
                let barrier = barrier.clone();
                thread::spawn(move || {
                    barrier.wait();
                    for step in 0..80u64 {
                        let key_id = ((step as usize + tid * 7) % num_keys as usize) as u32;
                        let lane = ((tid + epoch as usize + step as usize) % num_lanes) as u16;
                        let val = encode_val(key_id, epoch, (tid as u64) << 32 | step, lane, 160);
                        db.put_key(lane, &key_bytes(key_id), &val).unwrap();
                    }
                })
            })
            .collect();

        let reader = {
            let db = db.clone();
            let done = done.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                let keys: Vec<Vec<u8>> = (0..num_keys).map(key_bytes).collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    for (idx, got) in db.get_batch_pipelined(&refs).into_iter().enumerate() {
                        if let Some(v) = got {
                            let parsed = decode_val(&v).expect("file concurrent corrupt value");
                            assert_eq!(parsed.0, idx as u32);
                        }
                    }
                }
            })
        };

        let compactor = {
            let db = db.clone();
            let done = done.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    let rep = db.compact();
                    assert!(rep.lthash_verified && rep.crc_combine_verified);
                }
            })
        };

        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();
        compactor.join().unwrap();

        // Write a deterministic final epoch watermark per key on a lane that changes each epoch
        // so repeated reopen ordering is strictly verifiable too.
        let mut expected = BTreeMap::new();
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            let lane = ((key_id + epoch) % num_lanes as u32) as u16;
            let val = encode_val(key_id, epoch, 1_000_000 + epoch as u64, lane, 160);
            db.put_key(lane, &k, &val).unwrap();
            expected.insert(k, val);
        }
        db.sync_all().unwrap();
        assert_matches_map(&format!("file concurrent epoch {epoch} end"), &db, &expected, false);
        last_live = expected;
        drop(db);
    }

    let final_db = KibanOmega::open(dir.path(), opts).unwrap();
    assert_matches_map("file concurrent final reopen", &final_db, &last_live, false);
}

/// 8. Multi-frame large values (> FRAME_MAX_PAYLOAD) overwritten across competing lanes,
///    compacted with LangCodec + dedup, then subjected to a durable sector tear on every
///    lane and reopened.
#[test]
fn large_values_cross_lane_overwrite_compact_and_parity_heal() {
    let opts = base_opts(2, true);
    let disk = Arc::new(SimBackend::new(2));
    let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();

    let mut expected = BTreeMap::new();
    for key_id in 0..8u32 {
        let k = key_bytes(key_id);
        let v0 = encode_val(key_id, 0, 1, 0, 8193);
        db.put_key(0, &k, &v0).unwrap();
        let v1 = encode_val(key_id, 1, 2, 1, 12_345);
        db.put_key(1, &k, &v1).unwrap();
        let v2 = encode_val(key_id, 2, 3, (key_id % 2) as u16, 9001);
        db.put_key((key_id % 2) as u16, &k, &v2).unwrap();
        expected.insert(k, v2);
    }

    let rep = db.compact();
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    db.sync_all().unwrap();
    assert_matches_map("large pre-tear", &db, &expected, false);

    let torn = disk.crash_and_reboot(5050);
    let l0_frames = torn.lane_frame_count(0).unwrap();
    let l1_frames = torn.lane_frame_count(1).unwrap();
    assert!(l0_frames > 0 && l1_frames > 0);
    assert!(torn.inject_durable_sector_tear(0, 0, 3, false));
    assert!(torn.inject_durable_sector_tear(1, 0, 5, false));

    let torn_arc = Arc::new(torn);
    let healed = KibanOmega::open_with_backend(torn_arc.clone(), opts.clone()).unwrap();
    assert_eq!(healed.frames_healed_on_open(), 2);
    assert_matches_map("large post-heal", &healed, &expected, false);

    // Overwrite again after healing, sync, crash, and reopen.
    for key_id in 0..8u32 {
        let k = key_bytes(key_id);
        let lane = ((key_id + 1) % 2) as u16;
        let v3 = encode_val(key_id, 3, 4, lane, 8200);
        healed.put_key(lane, &k, &v3).unwrap();
        expected.insert(k, v3);
    }
    healed.sync_all().unwrap();
    let final_db =
        KibanOmega::open_with_backend(Arc::new(torn_arc.crash_and_reboot(6060)), opts).unwrap();
    assert_matches_map("large final reopen", &final_db, &expected, false);
}

/// 9. Out-of-order lane durability flush for competing writes on the same key:
///    `k = v0` written on lane 0, then `k = v1` written on lane 1.
///    Lane 1 is flushed to disk first, then lane 0 is flushed, then both pass `output_gate`.
///    Verifies crash cuts at every boundary and final state `v1`.
#[test]
fn cross_lane_overwrite_out_of_order_lane_flush_cuts() {
    let opts = base_opts(2, false);
    let rec = Arc::new(RecordingBackend::new(SimBackend::new(2), 9001));
    let db = KibanOmega::open_with_backend(rec.clone(), opts.clone()).unwrap();

    let k = b"competing:key";
    let v0 = encode_val(7, 0, 1, 0, 100);
    let v1 = encode_val(7, 0, 2, 1, 100);
    let t0 = db.put_key(0, k, &v0).unwrap();
    let t1 = db.put_key(1, k, &v1).unwrap();

    rec.record_writes.store(true, Ordering::Release);
    // Flush lane 1 BEFORE lane 0!
    db.wal().flush_and_sync_lane(1).unwrap();
    rec.snapshot("after_lane1_sync");
    db.wal().flush_and_sync_lane(0).unwrap();
    rec.snapshot("after_lane0_sync");

    let mut deps = CausalTokenVec::from_token(t0);
    deps.record_token(t1);
    let (ok, _) = db.output_gate(&deps, || true);
    assert!(ok);
    rec.snapshot("after_gate");
    rec.record_writes.store(false, Ordering::Release);

    let mut saw_after_lane1 = false;
    let mut saw_after_lane0 = false;
    for (label, img) in rec.take_cuts() {
        let check = KibanOmega::open_with_backend(Arc::new(img), opts.clone()).unwrap();
        let got = check.get_key(k);
        match label {
            "after_lane1_sync" => {
                saw_after_lane1 = true;
                assert_eq!(got.as_deref(), Some(v1.as_slice()), "cut {label}");
            }
            "after_lane0_sync" | "after_gate" => {
                saw_after_lane0 = true;
                assert_eq!(got.as_deref(), Some(v1.as_slice()), "cut {label}");
            }
            _ => {
                assert!(
                    got.is_none()
                        || got.as_deref() == Some(v0.as_slice())
                        || got.as_deref() == Some(v1.as_slice()),
                    "illegal value at cut {label}: {:?}",
                    got.as_deref().and_then(decode_val)
                );
            }
        }
    }
    assert!(saw_after_lane1 && saw_after_lane0);
}

/// 10. Exercises the parallel compaction & parallel tile rebuild threshold (>= 8,192 live
///     entries) using competing cross-lane overwrites (only 4,200 unique keys written twice
///     across 4 lanes -> 8,400 shard-local live entries).
#[test]
fn cross_lane_overwrite_triggers_parallel_compaction_threshold() {
    let num_lanes = 4usize;
    let unique_keys = 4_200u32;
    let mut opts = base_opts(num_lanes, true);
    opts.arena_capacity = 512 * 1024;
    let disk = Arc::new(SimBackend::new(num_lanes));
    let db = KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap();

    let mut expected = BTreeMap::new();
    for key_id in 0..unique_keys {
        let k = key_bytes(key_id);
        let lane0 = (key_id % num_lanes as u32) as u16;
        let v0 = encode_val(key_id, 0, key_id as u64, lane0, 96);
        db.put_key(lane0, &k, &v0).unwrap();
    }
    // Overwrite every key on a different lane so total_live_count() == 8,400 >= 8,192.
    for key_id in 0..unique_keys {
        let k = key_bytes(key_id);
        let lane1 = ((key_id + 1) % num_lanes as u32) as u16;
        let v1 = encode_val(key_id, 1, key_id as u64 + 10_000, lane1, 96);
        db.put_key(lane1, &k, &v1).unwrap();
        expected.insert(k, v1);
    }

    let rep = db.compact();
    assert!(
        rep.lthash_verified && rep.crc_combine_verified,
        "parallel compaction proof failed: {rep:?}"
    );
    assert!(rep.cold_compressed_records > 0);
    assert_eq!(rep.transport_keys_indexed, unique_keys as usize);

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(8192)), opts).unwrap();
    assert_matches_map("parallel threshold reopened", &reopened, &expected, false);
}

/// 11. Concurrent `compact()` vs `put_key` across competing lanes when `compact()` runs
///     repeatedly with `LangCodec` (tests compaction_lock barrier under write pressure).
#[test]
fn rapid_overwrite_and_concurrent_compact_cycles_with_reopen() {
    let opts = base_opts(4, true);
    let disk = Arc::new(SimBackend::new(4));
    let db = Arc::new(KibanOmega::open_with_backend(disk.clone(), opts.clone()).unwrap());

    let num_keys = 32u32;
    let start = Instant::now();
    for cycle in 0..10u32 {
        let barrier = Barrier::new(3);
        let stop = AtomicBool::new(false);
        thread::scope(|scope| {
            let db_w0 = &db;
            let db_w1 = &db;
            let db_c = &db;
            let b = &barrier;
            let stop_ref = &stop;

            let w0 = scope.spawn(move || {
                b.wait();
                for step in 0..50u64 {
                    let k = key_bytes((step as u32) % num_keys);
                    let v = encode_val((step as u32) % num_keys, cycle, step, 0, 200);
                    db_w0.put_key(((cycle + step as u32) % 2) as u16, &k, &v).unwrap();
                }
            });
            let w1 = scope.spawn(move || {
                b.wait();
                for step in 0..50u64 {
                    let k = key_bytes((step as u32) % num_keys);
                    let v = encode_val((step as u32) % num_keys, cycle, 1000 + step, 2, 200);
                    db_w1.put_key((2 + (cycle + step as u32) % 2) as u16, &k, &v).unwrap();
                }
            });
            let c = scope.spawn(move || {
                b.wait();
                while !stop_ref.load(Ordering::Acquire) {
                    let rep = db_c.compact();
                    assert!(rep.lthash_verified && rep.crc_combine_verified);
                }
            });
            w0.join().unwrap();
            w1.join().unwrap();
            stop.store(true, Ordering::Release);
            c.join().unwrap();
        });

        let mut live = BTreeMap::new();
        for key_id in 0..num_keys {
            let k = key_bytes(key_id);
            let v = db.get_key(&k).expect("key missing after compact cycle");
            assert_eq!(decode_val(&v).expect("corrupt value").0, key_id);
            live.insert(k, v);
        }
        db.sync_all().unwrap();
        let img = Arc::new(disk.crash_and_reboot(4000 + cycle as u64));
        let check = KibanOmega::open_with_backend(img, opts.clone()).unwrap();
        assert_matches_map(&format!("cycle {cycle} reopened"), &check, &live, false);
    }
    assert!(start.elapsed() < Duration::from_secs(60));
}

/// 12. Direct `WalEngine` adversarial test:
///     Write `k = v1` on lane 0, overwrite `k = v2` on lane 1, then delete `k` using `v2`'s
///     `MemoryId` on lane 1. Run `compact_cold_records` with a codec and reopen.
///     The deleted key must remain deleted and must NOT resurrect `v1` from lane 0.
#[test]
fn wal_cross_lane_overwrite_then_delete_does_not_resurrect_on_compact() {
    let codec = train_codec();
    let cfg = WalConfig {
        num_lanes: 2,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 128 * 1024,
    };
    let disk = Arc::new(SimBackend::new(2));
    let wal = WalEngine::new(disk.clone(), cfg);

    let key = b"kv:resurrect";
    let v1 = vec![b'A'; 256];
    let v2 = vec![b'B'; 256];

    let (_id1, _t1) = wal.put(0, b"kv:", key, &v1, None, None).unwrap();
    let (id2, _t2) = wal.put(1, b"kv:", key, &v2, None, None).unwrap();
    let _td = wal.delete(1, b"kv:", key, id2, None).unwrap();
    wal.sync_all().unwrap();

    // First verify recovery before compaction sees `k` as deleted.
    let before_rec =
        WalEngine::recover(disk.as_ref(), cfg.num_lanes, cfg.arena_capacity, true).unwrap();
    let before_entry = before_rec.state.live_keys.get(key.as_slice());
    assert!(
        before_entry.is_none_or(|e| e.is_delete),
        "pre-compact recovery should keep key deleted, got {before_entry:?}"
    );

    // Compact cold records (compresses lane 0's stale v1 and drops lane 1's tombstone!).
    let compacted = wal.compact_cold_records(Some(&codec), None).unwrap();
    assert!(compacted >= 1, "expected compaction to rewrite WAL");
    wal.sync_all().unwrap();

    let after_img = disk.crash_and_reboot(12345);
    let after_rec =
        WalEngine::recover(&after_img, cfg.num_lanes, cfg.arena_capacity, true).unwrap();
    let after_entry = after_rec.state.live_keys.get(key.as_slice());
    assert!(
        after_entry.is_none_or(|e| e.is_delete),
        "deleted key resurrected after cross-lane overwrite + compact + reopen: {after_entry:?}"
    );
}

/// 13. Real `FileBackend` test verifying `compact()` after cross-lane overwrites
///     leaves zero stale entries on disk across graceful close and reopen.
#[test]
fn file_backend_cross_lane_overwrite_compact_reopen_consistency() {
    let dir = TempDir::new("file_cross_lane_compact");
    let opts = base_opts(4, true);
    let mut expected = BTreeMap::new();

    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for key_id in 0..48u32 {
            let k = key_bytes(key_id);
            for lane in 0..4u16 {
                let v = encode_val(key_id, 0, lane as u64 + 1, lane, 140);
                db.put_key(lane, &k, &v).unwrap();
                expected.insert(k.clone(), v);
            }
        }
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        db.sync_all().unwrap();
        assert_matches_map("file compact live", &db, &expected, false);
    }

    let reopened = KibanOmega::open(dir.path(), opts).unwrap();
    assert_matches_map("file compact reopened", &reopened, &expected, false);
}

/// 14. Sanity test for `FileBackend` direct reopen without sleep: ensures fresh
///     `FileBackend` writes and overwrites across lanes survive at least one reopen.
#[test]
fn file_backend_single_reopen_cross_lane_overwrite() {
    let dir = TempDir::new("file_single_reopen");
    let opts = base_opts(2, false);
    let mut expected = BTreeMap::new();

    {
        let backend = Arc::new(FileBackend::open(dir.path(), opts.num_lanes).unwrap());
        let db = KibanOmega::open_with_backend(backend, opts.clone()).unwrap();
        for key_id in 0..32u32 {
            let k = key_bytes(key_id);
            let v0 = encode_val(key_id, 0, 1, 0, 72);
            let v1 = encode_val(key_id, 0, 2, 1, 72);
            db.put_key(0, &k, &v0).unwrap();
            db.put_key(1, &k, &v1).unwrap();
            expected.insert(k, v1);
        }
        db.sync_all().unwrap();
    }

    {
        let backend = Arc::new(FileBackend::open(dir.path(), opts.num_lanes).unwrap());
        let db = KibanOmega::open_with_backend(backend, opts).unwrap();
        assert_matches_map("file single reopen", &db, &expected, false);
    }
}

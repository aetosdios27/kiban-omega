//! Black-box concurrency, in-place overwrite, incremental proof, and mixed
//! ordered+minted workload invariants for `kiban-omega`.
//!
//! Targets regressions in:
//! - in-place overwrites and incremental compaction proofs in the ordered index
//!   (same-size, shrinking, growing, empty, and >4 KiB overwrites under concurrent
//!   point/batch reads and compaction);
//! - replacement of per-lane key tracking (`put_key` + `put_new` + `delete` churn,
//!   `snapshot().live_keys` / `lthash` / `syndrome` accounting, recovery);
//! - hot-WAL rotation / non-blocking compaction under rapid back-to-back compactions
//!   and concurrent `flush_and_sync_lane` / `flush_lane_for_commit` writers.
//!
//! Uses only public APIs and supports `KIBAN_TORTURE_LONG=1` for extended sweeps.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::Duration;

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::integrity::LtHash;
use kiban_omega::manifold::MemoryId;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::StorageBackend;

const MAGIC: [u8; 4] = *b"KBI1";
const HDR: usize = 24;

fn long_mode() -> bool {
    std::env::var("KIBAN_TORTURE_LONG")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

fn train_codec() -> LangCodec {
    LangCodec::train([
        &[b'A'; 512][..],
        &[b'B'; 512][..],
        &[b'C'; 512][..],
        &[b'D'; 512][..],
        b"ordered-index-inplace-overwrite-incremental-proof-verification-payload-0123456789",
    ])
}

fn opts(num_lanes: usize, with_codec: bool) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 256 * 1024,
        enable_dedup: with_codec,
        lang_codec: with_codec.then(train_codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        sieve_cache_bytes: 8 * 1024,
        checkpoint_every_compactions: 0,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    }
}

fn make_key(id: u32) -> Vec<u8> {
    format!("inv:{id:05}").into_bytes()
}

fn fill_for(key_id: u32, writer: u32, ver: u64) -> u8 {
    let m = (key_id as u8).wrapping_mul(31)
        ^ (writer as u8).wrapping_mul(17)
        ^ (ver as u8).wrapping_mul(13);
    b'A' + (m % 4)
}

fn make_val(key_id: u32, writer: u32, ver: u64, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let total = len.max(HDR);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&key_id.to_le_bytes());
    out.extend_from_slice(&writer.to_le_bytes());
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.resize(total, fill_for(key_id, writer, ver));
    out
}

fn check_val(expected_key_id: u32, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    assert!(
        bytes.len() >= HDR && bytes[..4] == MAGIC,
        "corrupt/torn value for key {expected_key_id} (len={})",
        bytes.len()
    );
    let key_id = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let writer = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let ver = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    let total = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    assert_eq!(key_id, expected_key_id, "cross-key bleed detected");
    assert_eq!(bytes.len(), total, "torn length detected for key {key_id}");
    let fill = fill_for(key_id, writer, ver);
    assert!(
        bytes[HDR..].iter().all(|&b| b == fill),
        "torn payload bytes detected for key {key_id} ver {ver}"
    );
}

fn expected_lthash(map: &BTreeMap<Vec<u8>, Vec<u8>>) -> LtHash {
    let mut lt = LtHash::zero();
    for (k, v) in map {
        lt.insert_kv(k, v);
    }
    lt
}

fn assert_db_exact<B: StorageBackend>(
    label: &str,
    db: &KibanOmega<B>,
    expected: &BTreeMap<Vec<u8>, Vec<u8>>,
    expected_minted: usize,
) {
    for (k, v) in expected {
        assert_eq!(
            db.get_key(k).as_deref(),
            Some(v.as_slice()),
            "{label}: get_key mismatch for {:?}",
            String::from_utf8_lossy(k)
        );
    }
    if !expected.is_empty() {
        let keys: Vec<&[u8]> = expected.keys().map(Vec::as_slice).collect();
        let small: Vec<&[u8]> = (0..64).map(|i| keys[i % keys.len()]).collect();
        let res_s = db.get_batch_pipelined(&small);
        for (k, got) in small.iter().zip(res_s.iter()) {
            assert_eq!(got.as_deref(), Some(expected[*k].as_slice()));
        }
        let large: Vec<&[u8]> = (0..128).map(|i| keys[(i * 5) % keys.len()]).collect();
        let res_l = db.get_batch_pipelined(&large);
        for (k, got) in large.iter().zip(res_l.iter()) {
            assert_eq!(got.as_deref(), Some(expected[*k].as_slice()));
        }
    }
    let snap = db.snapshot();
    assert_eq!(snap.lthash, expected_lthash(expected), "{label}: LtHash mismatch");
    assert_eq!(
        snap.live_keys,
        expected.len() + expected_minted,
        "{label}: live_keys mismatch"
    );
}

/// 1. Overwrites of varying value sizes (empty, same-size, shrink, grow, >4 KiB, identical
///    no-op overwrite) across repeated compactions, verifying `lthash`, `syndrome`, `live_keys`,
///    and `CompactionProof` (`lthash_verified && crc_combine_verified`) at every step and after crash.
#[test]
fn varying_size_overwrites_and_incremental_compaction_proofs() {
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let disk = Arc::new(SimBackend::new(num_lanes));
    let db = KibanOmega::open_with_backend(Arc::clone(&disk), cfg.clone()).unwrap();

    let num_keys = 128u32;
    let mut expected = BTreeMap::new();
    let mut ver = 0u64;

    // Initial insert of all keys + compact into ordered base.
    for kid in 0..num_keys {
        ver += 1;
        let k = make_key(kid);
        let v = make_val(kid, 0, ver, 128);
        db.put_key((kid as usize % num_lanes) as u16, &k, &v).unwrap();
        expected.insert(k, v);
    }
    let initial_syndrome = db.snapshot().syndrome;
    let rep = db.try_compact().unwrap();
    assert!(rep.lthash_verified && rep.crc_combine_verified);
    assert_db_exact("after initial compact", &db, &expected, 0);

    // Phase sequence exercising every size transition:
    // same-size -> shrink -> empty -> grow -> >4KiB -> same-size -> identical no-op -> shrink.
    let sizes = [128usize, 48, 0, 320, 5120, 5120, 5120, 64, 192];
    let rounds = if long_mode() { 4usize } else { 1usize };

    for round in 0..rounds {
        for (phase, &sz) in sizes.iter().enumerate() {
            for kid in 0..num_keys {
                // Keep some keys untouched in alternating phases to test partial-overwrite proofs.
                if phase.is_multiple_of(2) && kid.is_multiple_of(3) {
                    continue;
                }
                let k = make_key(kid);
                let lane = ((kid as usize + phase + round) % num_lanes) as u16;
                let v = if phase == 6 {
                    // Identical no-op overwrite of the exact existing value!
                    expected[&k].clone()
                } else {
                    ver += 1;
                    make_val(kid, phase as u32, ver, sz)
                };
                db.put_key(lane, &k, &v).unwrap();
                expected.insert(k, v);
            }

            // Syndrome must stay unchanged because membership never changed!
            assert_eq!(
                db.snapshot().syndrome,
                initial_syndrome,
                "round={round} phase={phase}: syndrome changed on pure overwrite!"
            );
            assert_db_exact(&format!("round={round} phase={phase} pre-compact"), &db, &expected, 0);

            let rep = db.try_compact().unwrap();
            assert!(
                rep.lthash_verified && rep.crc_combine_verified,
                "round={round} phase={phase}: compaction proof failed: {rep:?}"
            );
            assert_eq!(db.snapshot().syndrome, initial_syndrome);
            assert_db_exact(&format!("round={round} phase={phase} post-compact"), &db, &expected, 0);
        }
    }

    db.sync_all().unwrap();
    let reopened =
        KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(0x0F1E_2026)), cfg).unwrap();
    assert_db_exact("reopened after size-transition overwrites", &reopened, &expected, 0);
    assert_eq!(reopened.snapshot().syndrome, initial_syndrome);
}

/// 2. Concurrent readers (`get_key` + `get_batch_pipelined` small/large with duplicates)
///    racing against concurrent varying-size overwriters and rapid back-to-back compactions.
///
/// Catches torn in-place value reads, divergent duplicate positions inside a batch,
/// or broken incremental proofs during concurrent overwrites + compaction.
#[test]
fn concurrent_varying_size_overwrites_readers_and_rapid_compactions() {
    let num_lanes = 4usize;
    let num_keys = 80u32;
    let cfg = opts(num_lanes, true);
    let disk = Arc::new(SimBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&disk), cfg.clone()).unwrap());

    // Seed all keys so readers can assert every key is always present and valid.
    let key_vecs: Vec<Vec<u8>> = (0..num_keys).map(make_key).collect();
    let key_lookup: HashMap<Vec<u8>, u32> = key_vecs
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as u32))
        .collect();
    for (i, k) in key_vecs.iter().enumerate() {
        let v = make_val(i as u32, 0, 1, 160);
        db.put_key((i % num_lanes) as u16, k, &v).unwrap();
    }
    let rep = db.try_compact().unwrap();
    assert!(rep.lthash_verified && rep.crc_combine_verified);

    let rounds = if long_mode() { 10u32 } else { 3u32 };
    let steps_per_writer = if long_mode() { 120u64 } else { 50u64 };

    for round in 0..rounds {
        let barrier = Barrier::new(num_lanes + 3);
        let writers_done = AtomicBool::new(false);
        let compactions = AtomicUsize::new(0);
        let ver_ctr = AtomicU64::new(1000 * (round as u64 + 1));

        thread::scope(|scope| {
            let mut writers = Vec::new();
            for wid in 0..num_lanes {
                let db = &db;
                let barrier = &barrier;
                let ver_ctr = &ver_ctr;
                let key_vecs = &key_vecs;
                writers.push(scope.spawn(move || {
                    barrier.wait();
                    let sizes = [64usize, 160, 0, 512, 4600, 128];
                    for step in 0..steps_per_writer {
                        let kid = ((step as usize * 7 + wid * 3) % num_keys as usize) as u32;
                        let lane = ((wid + (step as usize % 3)) % num_lanes) as u16;
                        let sz = sizes[(step as usize + wid) % sizes.len()];
                        let ver = ver_ctr.fetch_add(1, Ordering::Relaxed);
                        let v = make_val(kid, wid as u32, ver, sz);
                        db.put_key(lane, &key_vecs[kid as usize], &v).unwrap();
                        if step.is_multiple_of(8) {
                            if step.is_multiple_of(16) {
                                db.wal().flush_lane_for_commit(lane).unwrap();
                            } else {
                                db.wal().flush_and_sync_lane(lane).unwrap();
                            }
                        }
                    }
                }));
            }

            // Two reader threads hammering point lookups and duplicate-heavy small/large batches.
            let mut readers = Vec::new();
            for rid in 0..2usize {
                let db = &db;
                let barrier = &barrier;
                let writers_done = &writers_done;
                let key_vecs = &key_vecs;
                let key_lookup = &key_lookup;
                readers.push(scope.spawn(move || {
                    let small_q: Vec<&[u8]> = (0..64usize)
                        .map(|i| key_vecs[if i.is_multiple_of(4) { rid } else { i % key_vecs.len() }].as_slice())
                        .collect();
                    let large_q: Vec<&[u8]> = (0..112usize)
                        .map(|i| key_vecs[if i.is_multiple_of(5) { rid + 2 } else { (i * 3) % key_vecs.len() }].as_slice())
                        .collect();
                    barrier.wait();
                    let mut iters = 0usize;
                    while !writers_done.load(Ordering::Acquire) || iters < 4 {
                        let q = if iters.is_multiple_of(2) {
                            small_q.as_slice()
                        } else {
                            large_q.as_slice()
                        };
                        let res = db.get_batch_pipelined(q);
                        assert_eq!(res.len(), q.len());
                        let mut seen: HashMap<&[u8], &Vec<u8>> = HashMap::new();
                        for (&k, got) in q.iter().zip(res.iter()) {
                            let bytes = got.as_ref().expect("pre-seeded key returned None");
                            let kid = key_lookup[k];
                            check_val(kid, bytes);
                            if let Some(prev) = seen.get(k) {
                                assert_eq!(
                                    *prev, bytes,
                                    "round {round} reader {rid}: duplicate key {kid} diverged inside batch"
                                );
                            } else {
                                seen.insert(k, bytes);
                            }
                        }
                        // Also check a point lookup.
                        let pk = &key_vecs[(iters + rid) % key_vecs.len()];
                        let pv = db.get_key(pk).expect("point lookup returned None");
                        check_val(key_lookup[pk.as_slice()], &pv);
                        iters += 1;
                    }
                }));
            }

            let compactor = {
                let db = &db;
                let barrier = &barrier;
                let writers_done = &writers_done;
                let compactions = &compactions;
                scope.spawn(move || {
                    barrier.wait();
                    let mut c = 0usize;
                    while !writers_done.load(Ordering::Acquire) || c < 2 {
                        let rep = db.try_compact().unwrap();
                        assert!(
                            rep.lthash_verified && rep.crc_combine_verified,
                            "round {round} compact {c}: proof failed: {rep:?}"
                        );
                        compactions.fetch_add(1, Ordering::Relaxed);
                        c += 1;
                    }
                })
            };

            for w in writers {
                w.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
            compactor.join().unwrap();
        });

        assert!(compactions.load(Ordering::Relaxed) >= 2);
        db.sync_all().unwrap();

        let mut live = BTreeMap::new();
        for (i, k) in key_vecs.iter().enumerate() {
            let v = db.get_key(k).expect("key missing after round");
            check_val(i as u32, &v);
            live.insert(k.clone(), v);
        }
        assert_db_exact(&format!("round {round} live"), &db, &live, 0);

        let reopened = KibanOmega::open_with_backend(
            Arc::new(disk.crash_and_reboot(0xBEEF + round as u64)),
            cfg.clone(),
        )
        .unwrap();
        assert_db_exact(&format!("round {round} reopened"), &reopened, &live, 0);
    }
}

/// 3. Interleaved `put_key` (ordered keys) and `put_new` (minted agent memories with decay
///    crystals) under concurrent writers, compaction, and crash+reopen.
///
/// Guards against per-lane key-map replacements accidentally dropping or double-counting
/// minted memories, corrupting `MemoryId` locators during cold compression, or desyncing
/// `snapshot().live_keys` and decay top-K crystals across reopen.
#[test]
fn mixed_ordered_and_minted_concurrent_compaction_and_crash_reopen() {
    let num_lanes = 4usize;
    let cfg = opts(num_lanes, true);
    let disk = Arc::new(SimBackend::new(num_lanes));
    let db = Arc::new(KibanOmega::open_with_backend(Arc::clone(&disk), cfg.clone()).unwrap());

    type MintedLog = Arc<Mutex<Vec<(MemoryId, Vec<u8>)>>>;
    let minted_records: MintedLog = Arc::new(Mutex::new(Vec::new()));
    let writers_done = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(num_lanes + 2));
    let ops_per_lane = if long_mode() { 150u64 } else { 45u64 };

    thread::scope(|scope| {
        let mut writers = Vec::new();
        for wid in 0..num_lanes {
            let db = Arc::clone(&db);
            let minted_records = Arc::clone(&minted_records);
            let barrier = Arc::clone(&barrier);
            writers.push(scope.spawn(move || {
                barrier.wait();
                for step in 0..ops_per_lane {
                    let lane = ((wid + (step as usize % 2)) % num_lanes) as u16;
                    let kid = (step as u32 + wid as u32 * 13) % 64;
                    let k = make_key(kid);
                    let v = make_val(kid, wid as u32, step + 1, 200);
                    db.put_key(lane, &k, &v).unwrap();

                    if step.is_multiple_of(3) {
                        let agent_id = (wid as u32) + if step.is_multiple_of(6) { 0 } else { 4 };
                        let payload = make_val(10_000 + agent_id, wid as u32, step + 1, 240);
                        let (id, _) = db
                            .put_new(
                                agent_id,
                                1.0 + step as f64 * 1.5,
                                1_700_000_000.0 + step as f64 * 10.0,
                                &payload,
                            )
                            .unwrap();
                        minted_records.lock().unwrap().push((id, payload));
                    }
                }
            }));
        }

        let compactor = {
            let db = Arc::clone(&db);
            let barrier = Arc::clone(&barrier);
            let writers_done = Arc::clone(&writers_done);
            scope.spawn(move || {
                barrier.wait();
                let mut n = 0usize;
                while !writers_done.load(Ordering::Acquire) || n < 2 {
                    let rep = db.try_compact().unwrap();
                    assert!(rep.lthash_verified && rep.crc_combine_verified);
                    n += 1;
                }
            })
        };

        // Reader checking minted IDs stay readable even during compaction.
        let reader = {
            let db = Arc::clone(&db);
            let minted_records = Arc::clone(&minted_records);
            let barrier = Arc::clone(&barrier);
            let writers_done = Arc::clone(&writers_done);
            scope.spawn(move || {
                barrier.wait();
                while !writers_done.load(Ordering::Acquire) {
                    let sample: Vec<(MemoryId, Vec<u8>)> = {
                        let g = minted_records.lock().unwrap();
                        g.iter().rev().take(8).cloned().collect()
                    };
                    for (id, exp) in sample {
                        let got = db.get_id(id).expect("get_id error during compaction");
                        assert_eq!(got.as_deref(), Some(exp.as_slice()));
                    }
                    thread::yield_now();
                }
            })
        };

        for w in writers {
            w.join().unwrap();
        }
        writers_done.store(true, Ordering::Release);
        compactor.join().unwrap();
        reader.join().unwrap();
    });

    db.sync_all().unwrap();
    let minted = minted_records.lock().unwrap().clone();
    assert!(!minted.is_empty());

    let mut live_kv = BTreeMap::new();
    for kid in 0..64u32 {
        let k = make_key(kid);
        if let Some(v) = db.get_key(&k) {
            check_val(kid, &v);
            live_kv.insert(k, v);
        }
    }
    assert_db_exact("mixed live", &db, &live_kv, minted.len());
    for (id, exp) in &minted {
        assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(exp.as_slice()));
    }

    let expected_tops: Vec<_> = (0..8u32)
        .map(|a| {
            db.top_important(a, 10)
                .into_iter()
                .map(|e| (e.rank, e.s0.to_bits(), e.t0.to_bits(), e.locator))
                .collect::<Vec<_>>()
        })
        .collect();

    // Crash + reopen and verify ordered keys, minted IDs, live_keys, LtHash, and decay crystals.
    let reopened =
        KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(0xA1E7_CAFE)), cfg).unwrap();
    assert_db_exact("mixed reopened", &reopened, &live_kv, minted.len());
    for (id, exp) in &minted {
        assert_eq!(
            reopened.get_id(*id).unwrap().as_deref(),
            Some(exp.as_slice()),
            "minted id {id:?} mismatch after reopen"
        );
    }
    let got_tops: Vec<_> = (0..8u32)
        .map(|a| {
            reopened
                .top_important(a, 10)
                .into_iter()
                .map(|e| (e.rank, e.s0.to_bits(), e.t0.to_bits(), e.locator))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(got_tops, expected_tops, "decay crystals diverged after reopen");
}

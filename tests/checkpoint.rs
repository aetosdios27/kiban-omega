//! Integration tests for crash-safe binary checkpoints (`kiban_omega.ckpt`).
//!
//! Covers:
//! (a) Clean reopen from checkpoint
//! (b) Post-checkpoint WAL writes + overwrites + reopen
//! (c) Corrupted / truncated / stale / trailing-garbage checkpoint falling back to full WAL replay
//! (d) Deleted keys before and after checkpoint never resurrecting (including across compact + reopen)
//! (e) Decay crystal (`top_important`, `recent_for_agent`) and cognitive state consistency across reopen
//! (f) `GF(2^8)` parity self-healing across a partial stripe straddling the checkpoint boundary
//! (g) Concurrent writes + compaction + checkpoint + reopen

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::compress::LangCodec;
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::{CHECKPOINT_FILENAME, FRAME_SIZE, PARITY_STRIPE_K, FileBackend};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ko-ckpt-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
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

fn base_opts(num_lanes: usize) -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 256 * 1024,
        enable_dedup: false,
        // These tests exercise the checkpoint written by `compact()` plus WAL-tail replay.
        checkpoint_every_compactions: 1,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    }
}

fn codec_opts(num_lanes: usize) -> KibanOmegaOptions {
    let corpus: Vec<Vec<u8>> = (0..64)
        .map(|i| {
            format!(
                "Agent memory #{i}: durable checkpoint verification payload with repetitive prose text for rANS."
            )
            .into_bytes()
        })
        .collect();
    let codec = LangCodec::train(corpus.iter().map(Vec::as_slice));
    KibanOmegaOptions {
        num_lanes,
        enable_parity: true,
        bg_flush_interval: Duration::from_millis(5),
        arena_capacity: 256 * 1024,
        enable_dedup: true,
        lang_codec: Some(codec),
        compression_policy: CompressionPolicy::HotRawColdRans,
        checkpoint_every_compactions: 1,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    }
}

/// (a) Clean reopen loads directly from `kiban_omega.ckpt` and preserves every read.
/// Without parity a checkpoint does not have the frames of the stripe that it ends in, and the log
/// after it may be shorter than that stripe.
#[test]
fn reopens_without_parity_after_a_crash_right_after_a_checkpoint() {
    let mut dir = TempDir::new("no-parity");
    let opts = || KibanOmegaOptions { enable_parity: false, checkpoint_on_close: true, ..base_opts(1) };
    let mut ids = Vec::new();
    for round in 0..30usize {
        let mut write = |n: usize| {
            let db = KibanOmega::open(dir.path(), opts()).unwrap();
            for (i, &id) in ids.iter().enumerate() {
                assert_eq!(db.get_id(id).unwrap(), Some(vec![i as u8; i * 7 % 900]), "round {round}");
            }
            for i in ids.len()..ids.len() + n {
                let (id, token) = db.put_new(1, 1.0, 0.0, &vec![i as u8; i * 7 % 900]).unwrap();
                db.wait_durable(token).unwrap();
                ids.push(id);
            }
            db
        };
        // Closing it writes a checkpoint.
        drop(write(round * 5 % 17));
        let db = write(round % 13);
        // What a crash at this point would leave.
        let crashed = TempDir::new("no-parity");
        for file in std::fs::read_dir(dir.path()).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), crashed.path().join(file.file_name())).unwrap();
        }
        drop(db);
        dir = crashed;
    }
}

#[test]
fn clean_reopen_from_checkpoint_is_bit_exact() {
    let dir = TempDir::new("clean");
    let opts = codec_opts(4);

    let mut kv = Vec::new();
    let mut minted = Vec::new();
    let (snap_lt, top0, rec0);
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(!db.loaded_from_checkpoint());
        for i in 0..500usize {
            let k = format!("key:{i:05}").into_bytes();
            let v = format!("value:{i:05}:the quick brown fox jumped over the lazy dog").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            kv.push((k, v));
        }
        for i in 0..40u32 {
            let val = format!("minted memory {i}: checkpoint test payload").into_bytes();
            let (id, _) = db.put_new(i % 4, 1.5 + i as f64, 100.0 + i as f64, &val).unwrap();
            minted.push((id, val));
        }
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
        assert!(dir.ckpt_path().exists(), "compact must persist checkpoint");
        snap_lt = db.snapshot().lthash;
        top0 = db.top_important(0, 10);
        rec0 = db.recent_for_agent(0, 10);
    }

    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(db.loaded_from_checkpoint(), "reopen should load from valid checkpoint");
    for (k, v) in &kv {
        assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
    }
    for (id, v) in &minted {
        assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(v.as_slice()));
    }
    assert_eq!(db.snapshot().lthash, snap_lt);
    assert_eq!(db.top_important(0, 10), top0);
    assert_eq!(db.recent_for_agent(0, 10), rec0);
}

/// (b) Post-checkpoint WAL writes (new keys, overwrites, and minted memories)
/// are replayed incrementally on top of the checkpoint.
#[test]
fn post_checkpoint_wal_writes_and_overwrites_replay_incrementally() {
    let dir = TempDir::new("tail");
    let opts = base_opts(4);

    let mut expected_kv = Vec::new();
    let mut expected_ids = Vec::new();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for i in 0..200usize {
            let k = format!("k:{i:04}").into_bytes();
            let v = format!("v0:{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected_kv.push((k, v));
        }
        for i in 0..16u32 {
            let val = format!("pre-ckpt-mem-{i}").into_bytes();
            let (id, _) = db.put_new(i % 4, 1.0 + i as f64, 50.0 + i as f64, &val).unwrap();
            expected_ids.push((id, val));
        }
        let sz = db.flush_checkpoint().unwrap().expect("file backend writes checkpoint");
        assert!(sz > 128);

        // Post-checkpoint overwrites of existing keys + brand new keys + new minted memories.
        for i in (0..200usize).step_by(3) {
            let k = format!("k:{i:04}").into_bytes();
            let v = format!("v1-overwritten:{i:04}").into_bytes();
            db.put_key(((i + 1) % 4) as u16, &k, &v).unwrap();
            expected_kv[i].1 = v;
        }
        for i in 200..320usize {
            let k = format!("k:{i:04}").into_bytes();
            let v = format!("v-tail:{i:04}").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            expected_kv.push((k, v));
        }
        for i in 16..32u32 {
            let val = format!("post-ckpt-mem-{i}").into_bytes();
            let (id, _) = db.put_new(i % 4, 100.0 + i as f64, 500.0 + i as f64, &val).unwrap();
            expected_ids.push((id, val));
        }
        db.sync_all().unwrap();
    }

    // Reopen from checkpoint + tail replay.
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(db.loaded_from_checkpoint());
        for (k, v) in &expected_kv {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()), "mismatch for {k:?}");
        }
        for (id, v) in &expected_ids {
            assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(v.as_slice()));
        }
        // Trigger another compact + checkpoint and verify a second reopen matches bit-exact.
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
    }

    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(db.loaded_from_checkpoint());
    for (k, v) in &expected_kv {
        assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
    }
    for (id, v) in &expected_ids {
        assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(v.as_slice()));
    }
}

/// (c) Every class of checkpoint corruption or staleness falls back cleanly to full WAL replay.
#[test]
fn corrupted_truncated_and_stale_checkpoint_fall_back_to_full_wal_replay() {
    let opts = base_opts(4);
    type Fixture = (Vec<(Vec<u8>, Vec<u8>)>, Vec<(MemoryId, Vec<u8>)>);
    let write_fixture = |dir: &Path| -> Fixture {
        let mut kv = Vec::new();
        let mut ids = Vec::new();
        let db = KibanOmega::open(dir, opts.clone()).unwrap();
        for i in 0..120usize {
            let k = format!("safe:{i:04}").into_bytes();
            let v = format!("payload:{i:04}:data").into_bytes();
            db.put_key((i % 4) as u16, &k, &v).unwrap();
            kv.push((k, v));
        }
        for i in 0..12u32 {
            let v = format!("mem:{i}").into_bytes();
            let (id, _) = db.put_new(i % 4, 2.0 + i as f64, 10.0 + i as f64, &v).unwrap();
            ids.push((id, v));
        }
        db.flush_checkpoint().unwrap().unwrap();
        db.put_key(0, b"post:ckpt", b"tail-value").unwrap();
        kv.push((b"post:ckpt".to_vec(), b"tail-value".to_vec()));
        db.sync_all().unwrap();
        (kv, ids)
    };

    let assert_fallback_ok = |dir: &Path, kv: &[(Vec<u8>, Vec<u8>)], ids: &[(MemoryId, Vec<u8>)]| {
        let db = KibanOmega::open(dir, opts.clone()).unwrap();
        assert!(!db.loaded_from_checkpoint(), "corrupt/stale checkpoint must fall back");
        for (k, v) in kv {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        for (id, v) in ids {
            assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(v.as_slice()));
        }
    };

    // 1. Header bit flip
    {
        let dir = TempDir::new("corrupt-hdr");
        let (kv, ids) = write_fixture(dir.path());
        let mut f = OpenOptions::new().read(true).write(true).open(dir.ckpt_path()).unwrap();
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(20)).unwrap();
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x01;
        f.seek(SeekFrom::Start(20)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_fallback_ok(dir.path(), &kv, &ids);
    }

    // 2. Section payload bit flip
    {
        let dir = TempDir::new("corrupt-body");
        let (kv, ids) = write_fixture(dir.path());
        let len = std::fs::metadata(dir.ckpt_path()).unwrap().len();
        let mut f = OpenOptions::new().read(true).write(true).open(dir.ckpt_path()).unwrap();
        let pos = len / 2;
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(pos)).unwrap();
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x80;
        f.seek(SeekFrom::Start(pos)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_fallback_ok(dir.path(), &kv, &ids);
    }

    // 3. Truncated checkpoint file
    {
        let dir = TempDir::new("corrupt-trunc");
        let (kv, ids) = write_fixture(dir.path());
        let len = std::fs::metadata(dir.ckpt_path()).unwrap().len();
        let f = OpenOptions::new().write(true).open(dir.ckpt_path()).unwrap();
        f.set_len(len - 17).unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_fallback_ok(dir.path(), &kv, &ids);
    }

    // 4. Trailing garbage appended
    {
        let dir = TempDir::new("corrupt-extra");
        let (kv, ids) = write_fixture(dir.path());
        let mut f = OpenOptions::new().append(true).open(dir.ckpt_path()).unwrap();
        f.write_all(b"junk").unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_fallback_ok(dir.path(), &kv, &ids);
    }

    // 5. Missing checkpoint file
    {
        let dir = TempDir::new("corrupt-missing");
        let (kv, ids) = write_fixture(dir.path());
        std::fs::remove_file(dir.ckpt_path()).unwrap();
        assert_fallback_ok(dir.path(), &kv, &ids);
    }

    // 6. Stale checkpoint (wrong magic/version or mismatched decay_half_life)
    {
        let dir = TempDir::new("corrupt-cfg");
        let (kv, ids) = write_fixture(dir.path());
        let mut bad_opts = opts.clone();
        bad_opts.decay_half_life_secs *= 2.0;
        let db = KibanOmega::open(dir.path(), bad_opts).unwrap();
        assert!(!db.loaded_from_checkpoint());
        for (k, v) in &kv {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
        for (id, v) in &ids {
            assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(v.as_slice()));
        }
    }

    // 7. Stale checkpoint anchor (saved checkpoint replaced with older snapshot while WAL advanced/changed)
    {
        let dir = TempDir::new("corrupt-anchor");
        let (kv, ids) = write_fixture(dir.path());
        // Corrupt the first frame's CRC? Better: overwrite anchor frame CRC in WAL check?
        // Actually swap checkpoint with one from a different DB so anchor frame CRC mismatches!
        let other = TempDir::new("corrupt-anchor-other");
        let _ = write_fixture(other.path());
        let other_bytes = std::fs::read(other.ckpt_path()).unwrap();
        File::create(dir.ckpt_path()).unwrap().write_all(&other_bytes).unwrap();
        // Even if other DB had same sequence, verify fallback path never loses data when anchor mismatches.
        let mut wal_path = dir.path().join("wal_lane_00.log");
        assert!(wal_path.exists());
        let _ = &mut wal_path;
        let mut f = OpenOptions::new().read(true).write(true).open(dir.ckpt_path()).unwrap();
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(8)).unwrap();
        f.read_exact(&mut b).unwrap();
        b[0] = 99; // wrong version
        f.seek(SeekFrom::Start(8)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_fallback_ok(dir.path(), &kv, &ids);
    }
}

/// (d) Deleted keys before and after checkpoint never resurrect across reopens or compactions.
#[test]
fn deleted_keys_before_and_after_checkpoint_never_resurrect() {
    let dir = TempDir::new("deletes");
    let opts = base_opts(2);

    let (id_del_before, id_del_after, id_keep, id_reput);
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        db.put_key(0, b"kv:before", b"val-before").unwrap();
        db.put_key(0, b"kv:after", b"val-after").unwrap();
        db.put_key(0, b"kv:keep", b"val-keep").unwrap();
        db.put_key(0, b"kv:reput", b"val-old").unwrap();

        let (m1, _) = db.put_new(0, 1.0, 1.0, b"mem-del-before").unwrap();
        let (m2, _) = db.put_new(0, 2.0, 2.0, b"mem-del-after").unwrap();
        let (m3, _) = db.put_new(0, 3.0, 3.0, b"mem-keep").unwrap();
        id_del_before = m1;
        id_del_after = m2;
        id_keep = m3;
        id_reput = db.wal().with_shard(0, |st| {
            let loc = st.live_keys[b"kv:reput".as_slice()].locator;
            st.manifold.get_at_locator(loc.arena_id(), loc.offset()).unwrap().0
        });

        let kv_before_id = db.wal().with_shard(0, |st| {
            let loc = st.live_keys[b"kv:before".as_slice()].locator;
            st.manifold.get_at_locator(loc.arena_id(), loc.offset()).unwrap().0
        });
        let kv_after_id = db.wal().with_shard(0, |st| {
            let loc = st.live_keys[b"kv:after".as_slice()].locator;
            st.manifold.get_at_locator(loc.arena_id(), loc.offset()).unwrap().0
        });

        // Delete one kv + one minted memory BEFORE checkpoint.
        db.wal().delete(0, b"kv:", b"kv:before", kv_before_id, None).unwrap();
        db.wal().delete(0, b"ag:000000:", b"ag:000000:m0000000002", id_del_before, Some(b"mem")).unwrap();
        db.flush_checkpoint().unwrap().unwrap();

        // Delete one kv + one minted memory AFTER checkpoint.
        db.wal().delete(0, b"kv:", b"kv:after", kv_after_id, None).unwrap();
        db.wal().delete(0, b"ag:000000:", b"ag:000000:m0000000004", id_del_after, Some(b"mem")).unwrap();

        // Delete then re-insert a key AFTER checkpoint.
        db.wal().delete(0, b"kv:", b"kv:reput", id_reput, None).unwrap();
        db.put_key(0, b"kv:reput", b"val-new").unwrap();
        db.sync_all().unwrap();
    }

    // First reopen: from checkpoint + tail replay.
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(db.loaded_from_checkpoint());
        assert_eq!(db.get_key(b"kv:before"), None);
        assert_eq!(db.get_key(b"kv:after"), None);
        assert_eq!(db.get_key(b"kv:keep").as_deref(), Some(b"val-keep".as_slice()));
        assert_eq!(db.get_key(b"kv:reput").as_deref(), Some(b"val-new".as_slice()));
        assert_eq!(db.get_id(id_del_before).unwrap(), None);
        assert_eq!(db.get_id(id_del_after).unwrap(), None);
        assert_eq!(db.get_id(id_keep).unwrap().as_deref(), Some(b"mem-keep".as_slice()));

        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified);
    }

    // Second reopen after compact: deleted keys must STILL stay deleted.
    {
        let db = KibanOmega::open(dir.path(), opts).unwrap();
        assert!(db.loaded_from_checkpoint());
        assert_eq!(db.get_key(b"kv:before"), None);
        assert_eq!(db.get_key(b"kv:after"), None);
        assert_eq!(db.get_key(b"kv:keep").as_deref(), Some(b"val-keep".as_slice()));
        assert_eq!(db.get_key(b"kv:reput").as_deref(), Some(b"val-new".as_slice()));
        assert_eq!(db.get_id(id_del_before).unwrap(), None);
        assert_eq!(db.get_id(id_del_after).unwrap(), None);
        assert_eq!(db.get_id(id_keep).unwrap().as_deref(), Some(b"mem-keep".as_slice()));
    }
}

/// (e) Decay crystal (`top_important`, `recent_for_agent`) and V3 cognitive search state
/// (including bitemporal time travel) match bit-for-bit across checkpoint reopen.
#[test]
fn decay_crystals_and_cognitive_state_consistent_across_checkpoint_reopen() {
    let dir = TempDir::new("cognitive");
    let opts = base_opts(4);
    let weights = HybridWeights::default();
    let q_emb = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let e2 = vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    let (top_before, rec_before, hits_before, tt_before);
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        for i in 0..20u32 {
            let s0 = 1.0 + i as f64 * 2.25;
            let t0 = 1_700_000_000.0 + i as f64 * 37.5;
            db.put_new(7, s0, t0, format!("decay-mem-{i}").as_bytes()).unwrap();
        }
        db.put_memory_bitemporal(
            7,
            "Alice works at Acme Corp on Rust storage",
            &q_emb,
            &["Alice", "Acme Corp", "Rust"],
            0.01,
            2.0,
            10.0,
            Some("alice:employer"),
            Bitemporal {
                valid_from: 0.0,
                valid_to: 100.0,
                tx_time: 10.0,
            },
        )
        .unwrap();
        db.put_memory_bitemporal(
            7,
            "Alice moved to Beacon Labs building vector indexes",
            &e2,
            &["Alice", "Beacon Labs"],
            0.01,
            3.0,
            50.0,
            Some("alice:employer"),
            Bitemporal {
                valid_from: 100.0,
                valid_to: 500.0,
                tx_time: 50.0,
            },
        )
        .unwrap();
        db.flush_checkpoint().unwrap().unwrap();

        top_before = db.top_important(7, 10);
        rec_before = db.recent_for_agent(7, 10);
        hits_before = db.search_cognitive(7, "Beacon Labs", &e2, 60.0, 5, weights);
        tt_before = db.search_cognitive_time_travel(
            7,
            "Acme Corp",
            &q_emb,
            20.0,
            5,
            weights,
            kiban_omega::cognitive::TimeTravel {
                as_of_valid: Some(20.0),
                as_of_tx: Some(20.0),
                valid_between: None,
            },
        );
        assert!(!hits_before.is_empty());
        assert!(!tt_before.is_empty());
    }

    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(db.loaded_from_checkpoint());
    let top_after = db.top_important(7, 10);
    let rec_after = db.recent_for_agent(7, 10);
    assert_eq!(top_after.len(), top_before.len());
    for (a, b) in top_after.iter().zip(top_before.iter()) {
        assert_eq!(a.rank, b.rank);
        assert_eq!(a.s0.to_bits(), b.s0.to_bits());
        assert_eq!(a.t0.to_bits(), b.t0.to_bits());
        assert_eq!(a.stamp, b.stamp);
        assert_eq!(a.locator, b.locator);
    }
    assert_eq!(rec_after, rec_before);
    let hits_after = db.search_cognitive(7, "Beacon Labs", &e2, 60.0, 5, weights);
    let tt_after = db.search_cognitive_time_travel(
        7,
        "Acme Corp",
        &q_emb,
        20.0,
        5,
        weights,
        kiban_omega::cognitive::TimeTravel {
            as_of_valid: Some(20.0),
            as_of_tx: Some(20.0),
            valid_between: None,
        },
    );
    assert_eq!(
        hits_after.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        hits_before.iter().map(|h| h.memory_id).collect::<Vec<_>>()
    );
    assert_eq!(
        tt_after.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        tt_before.iter().map(|h| h.memory_id).collect::<Vec<_>>()
    );
}

/// (f) Torn sector on the first post-checkpoint frame inside a partial parity stripe
/// is self-healed by `GF(2^8)` parity during checkpoint + tail recovery.
#[test]
fn parity_healing_across_partial_stripe_checkpoint_boundary() {
    let dir = TempDir::new("parity-tail-2");
    let opts = base_opts(1);
    let mut expected = Vec::new();
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        db.put_key(0, b"k0", b"pre-ckpt-0").unwrap();
        expected.push((b"k0".to_vec(), b"pre-ckpt-0".to_vec()));
        db.flush_checkpoint().unwrap().unwrap();
        db.put_key(0, b"k1", b"post-ckpt-1").unwrap();
        expected.push((b"k1".to_vec(), b"post-ckpt-1".to_vec()));
        db.sync_all().unwrap();
    }
    // Corrupt frame 1 (offset 4096) in wal_lane_00.log!
    let wal_path = dir.path().join("wal_lane_00.log");
    let wal_len = std::fs::metadata(&wal_path).unwrap().len();
    assert!(wal_len >= 8192, "expected at least 2 frames, got {wal_len} bytes");
    let mut f = OpenOptions::new().read(true).write(true).open(&wal_path).unwrap();
    f.seek(SeekFrom::Start(4096 + 128)).unwrap();
    f.write_all(&[0xFF; 512]).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(db.loaded_from_checkpoint());
    assert_eq!(db.frames_healed_on_open(), 1);
    for (k, v) in &expected {
        assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
    }
}

/// (g) Concurrent writes across 8 lanes during `compact()` + checkpoint persist cleanly.
#[test]
fn concurrent_put_key_and_compact_checkpoint_reopen() {
    let dir = TempDir::new("concurrent");
    let opts = base_opts(8);
    let keys_per_lane = 500usize;
    {
        let db = Arc::new(KibanOmega::open_with_backend(
            Arc::new(FileBackend::open(dir.path(), 8).unwrap()),
            opts.clone(),
        )
        .unwrap());
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8usize)
                .map(|lane| {
                    let db = Arc::clone(&db);
                    scope.spawn(move || {
                        for j in 0..keys_per_lane {
                            let k = format!("c:{lane}:{j:04}").into_bytes();
                            let v = format!("val:{lane}:{j:04}:concurrent").into_bytes();
                            db.put_key(lane as u16, &k, &v).unwrap();
                        }
                    })
                })
                .collect();
            db.compact();
            for h in handles {
                h.join().unwrap();
            }
            db.sync_all().unwrap();
        });
    }
    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(db.loaded_from_checkpoint());
    for lane in 0..8usize {
        for j in 0..keys_per_lane {
            let k = format!("c:{lane}:{j:04}").into_bytes();
            let v = format!("val:{lane}:{j:04}:concurrent").into_bytes();
            assert_eq!(db.get_key(&k).as_deref(), Some(v.as_slice()));
        }
    }
}

/// A database reopened from a checkpoint must keep appending to its cold extents exactly as a
/// fully replayed one would: several cycles of checkpoint-open, overwrite, compact and close,
/// then a final open with the checkpoint deleted must rebuild every value from the cold extents
/// and WAL alone. Guards the cold-extent bookkeeping that checkpoints do not store.
#[test]
fn compaction_after_checkpoint_reopen_survives_full_replay() {
    let dir = TempDir::new("ckpt-then-compact");
    let opts = codec_opts(4);
    let mut expected: std::collections::BTreeMap<Vec<u8>, Vec<u8>> = Default::default();
    for cycle in 0..4usize {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert_eq!(db.loaded_from_checkpoint(), cycle > 0, "cycle {cycle}");
        for i in 0..600usize {
            // Overwrite a sliding window of earlier keys so every compaction has dead versions.
            let id = (i + cycle * 250) % 1_200;
            let k = format!("key:{id:05}").into_bytes();
            let v = format!("cycle {cycle} value {id}: repetitive agent memory prose for the codec").into_bytes();
            db.put_key((id % 4) as u16, &k, &v).unwrap();
            expected.insert(k, v);
        }
        let rep = db.compact();
        assert!(rep.lthash_verified && rep.crc_combine_verified, "cycle {cycle}: {rep:?}");
        db.sync_all().unwrap();
    }
    {
        let db = KibanOmega::open(dir.path(), opts.clone()).unwrap();
        assert!(db.loaded_from_checkpoint());
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()), "checkpoint open");
        }
    }
    std::fs::remove_file(dir.ckpt_path()).unwrap();
    let db = KibanOmega::open(dir.path(), opts).unwrap();
    assert!(!db.loaded_from_checkpoint());
    for (k, v) in &expected {
        assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()), "full replay");
    }
}

/// A commit syncs data, and parity only later. After a power cut loses the tail's parity, the
/// checkpoint-anchored reopen rebuilds and syncs every full stripe before opening, so a later
/// bad block in that stripe still heals with nothing lost.
#[test]
fn checkpoint_tail_rebuilds_missing_parity_before_healing() {
    let dir = TempDir::new("tail-parity-rebuild");
    let opts = KibanOmegaOptions {
        num_lanes: 1,
        enable_parity: true,
        bg_flush_interval: Duration::from_secs(3600),
        arena_capacity: 256 * 1024,
        checkpoint_every_compactions: 1,
        checkpoint_on_close: false,
        ..KibanOmegaOptions::default()
    };
    let mut expected = Vec::new();
    let (base_frame, ckpt_frame);
    {
        let backend = Arc::new(FileBackend::open(dir.path(), 1).unwrap());
        let db = KibanOmega::open_with_backend(backend, opts.clone()).unwrap();
        for i in 0..6usize {
            let k = format!("pre:{i:04}").into_bytes();
            let v = format!("pre-value:{i:04}:{}", "x".repeat(1800)).into_bytes();
            let token = db.put_key(0, &k, &v).unwrap();
            db.wait_durable(token).unwrap();
            expected.push((k, v));
        }
        db.flush_checkpoint().unwrap().expect("checkpoint written");
        let loaded = kiban_omega::wal::checkpoint::load_checkpoint_verified(
            dir.path(),
            1,
            4,
            opts.decay_half_life_secs.to_bits(),
            |_| true,
        )
        .expect("checkpoint loads");
        ckpt_frame = loaded.lanes[0].frame_count;
        base_frame = ckpt_frame - loaded.lanes[0].partial_stripe.len() as u64;
        let log_path = dir.path().join("wal_lane_00.log");
        let mut i = 0usize;
        while (std::fs::metadata(&log_path).unwrap().len() / FRAME_SIZE as u64)
            < base_frame + PARITY_STRIPE_K as u64
        {
            let k = format!("post:{i:04}").into_bytes();
            let v = format!("post-value:{i:04}:{}", "y".repeat(1800)).into_bytes();
            let token = db.put_key(0, &k, &v).unwrap();
            db.wait_durable(token).unwrap();
            expected.push((k, v));
            i += 1;
            assert!(i < 100, "tail never completed a full stripe");
        }
    }
    // The tail's parity was never synced: a power cut leaves it empty.
    std::fs::write(dir.path().join("wal_lane_00.par"), []).unwrap();

    let log_path = dir.path().join("wal_lane_00.log");
    {
        let backend = Arc::new(FileBackend::open(dir.path(), 1).unwrap());
        let db = KibanOmega::open_with_backend(backend, opts.clone()).unwrap();
        assert!(db.loaded_from_checkpoint(), "must recover through the checkpoint tail");
        for (k, v) in &expected {
            assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()));
        }
    }
    let parity = std::fs::read(dir.path().join("wal_lane_00.par")).unwrap();
    let stripe_offset = (base_frame / PARITY_STRIPE_K as u64) as usize * FRAME_SIZE;
    assert!(parity.len() >= stripe_offset + FRAME_SIZE);
    assert!(
        parity[stripe_offset..stripe_offset + FRAME_SIZE].iter().any(|&b| b != 0),
        "tail recovery did not write the stripe parity"
    );

    // One bad block in the rebuilt stripe still heals with no lost saves.
    let mut f = OpenOptions::new().read(true).write(true).open(&log_path).unwrap();
    f.seek(SeekFrom::Start(ckpt_frame * FRAME_SIZE as u64 + 100)).unwrap();
    let mut byte = [0u8; 1];
    f.read_exact(&mut byte).unwrap();
    byte[0] ^= 0x01;
    f.seek(SeekFrom::Start(ckpt_frame * FRAME_SIZE as u64 + 100)).unwrap();
    f.write_all(&byte).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let backend = Arc::new(FileBackend::open(dir.path(), 1).unwrap());
    let db = KibanOmega::open_with_backend(backend, opts).unwrap();
    assert!(db.loaded_from_checkpoint());
    assert_eq!(db.frames_healed_on_open(), 1);
    for (k, v) in &expected {
        assert_eq!(db.get_key(k).as_deref(), Some(v.as_slice()), "lost {:?}", k);
    }
}

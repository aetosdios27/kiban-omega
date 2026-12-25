//! Public API crash oracles. Each captured image is independent of subsequent writes.
use kiban_omega::{
    db::{KibanOmega, KibanOmegaOptions},
    sim::SimBackend,
    wal::{CausalTokenVec, FRAME_SIZE, StorageBackend},
};
use std::{
    io::Result,
    sync::{Arc, Barrier, Mutex},
};
type Frame = [u8; FRAME_SIZE];
struct Recorder {
    disk: SimBackend,
    cuts: Mutex<Vec<(&'static str, SimBackend)>>,
    seed: u64,
}
impl Recorder {
    fn new(disk: SimBackend, seed: u64) -> Self {
        Self {
            disk,
            cuts: Mutex::default(),
            seed,
        }
    }
    fn mark(&self, label: &'static str) -> Result<()> {
        let mut cuts = self.cuts.lock().unwrap();
        let seed = self.seed.wrapping_mul(7919) + cuts.len() as u64;
        cuts.push((label, self.disk.crash_and_reboot(seed)));
        Ok(())
    }
    fn take(&self) -> Vec<(&'static str, SimBackend)> {
        std::mem::take(&mut *self.cuts.lock().unwrap())
    }
}
impl StorageBackend for Recorder {
    fn write_frame(&self, l: u16, i: u64, f: &Frame) -> Result<()> {
        self.disk.write_frame(l, i, f)?;
        self.mark("write")
    }
    fn fdatasync_lane(&self, l: u16) -> Result<()> {
        self.disk.fdatasync_lane(l)?;
        self.mark("sync")
    }
    fn write_parity_frame(&self, l: u16, i: u64, f: &Frame) -> Result<()> {
        self.disk.write_parity_frame(l, i, f)?;
        self.mark("parity")
    }
    fn fdatasync_parity(&self, l: u16) -> Result<()> {
        self.disk.fdatasync_parity(l)?;
        self.mark("sync parity")
    }
    fn read_frame(&self, l: u16, i: u64, f: &mut Frame) -> Result<bool> {
        self.disk.read_frame(l, i, f)
    }
    fn read_parity_frame(&self, l: u16, i: u64, f: &mut Frame) -> Result<bool> {
        self.disk.read_parity_frame(l, i, f)
    }
    fn lane_frame_count(&self, l: u16) -> Result<u64> {
        self.disk.lane_frame_count(l)
    }
    fn truncate_lane(&self, l: u16, n: u64, p: u64) -> Result<()> {
        self.disk.truncate_lane(l, n, p)?;
        self.mark("truncate")
    }
    fn replace_lane_atomic(&self, l: u16, d: &[Frame], p: &[Frame]) -> Result<()> {
        self.disk.replace_lane_atomic(l, d, p)?;
        self.mark("swap")
    }
}
fn opts() -> KibanOmegaOptions {
    KibanOmegaOptions {
        num_lanes: 2,
        arena_capacity: 128 * 1024,
        sieve_cache_bytes: 4096,
        ..Default::default()
    }
}
#[test]
fn godrick() {
    let mut total = 0;
    let mut config = opts();
    config.lang_codec = Some(kiban_omega::compress::LangCodec::train([
        &[1; 512][..],
        &[2; 512][..],
        &[3; 512][..],
        &[4; 512][..],
    ]));
    for history in 0..625 {
        let rec = Arc::new(Recorder::new(SimBackend::new(2), history));
        let db = KibanOmega::open_with_backend(rec.clone(), config.clone()).unwrap();
        rec.take();
        let mut legal: [Vec<Option<Vec<u8>>>; 2] = [vec![None], vec![None]];
        let mut causal = CausalTokenVec::empty();
        for step in 0..4 {
            let op = history / 5u64.pow(step) % 5;
            match op {
                0 | 1 => {
                    let v = vec![step as u8 + 1; if step == 2 { 8193 } else { 71 }];
                    let t = db.put_key(op as u16, &[op as u8], &v).unwrap();
                    legal[op as usize].push(Some(v));
                    causal.record_token(t);
                }
                2 => {
                    db.sync_all().unwrap();
                }
                3 => {
                    assert!(db.output_gate(&causal, || true).0);
                }
                _ => {
                    assert!(db.compact().lthash_verified);
                }
            }
            let mut images = rec.take();
            rec.mark("returned").unwrap();
            images.extend(rec.take());
            for (label, image) in images {
                if label == "returned" && (op == 2 || op == 3) {
                    for set in &mut legal {
                        let latest = set.pop().unwrap();
                        *set = vec![latest];
                    }
                }
                let check = KibanOmega::open_with_backend(Arc::new(image), config.clone()).unwrap();
                for (k, set) in legal.iter().enumerate() {
                    let got = check.get_key(&[k as u8]);
                    assert!(
                        set.contains(&got),
                        "history {history} step {step} {label} key {k} got {:?}",
                        got.as_ref().map(|v| (v[0], v.len()))
                    );
                }
                total += 1;
            }
        }
    }
    eprintln!("625 histories, {total} images");
}
#[test]
fn maliketh() {
    let mut total = 0;
    for seed in 1..=32 {
        let disk = Arc::new(SimBackend::new(2));
        let db = KibanOmega::open_with_backend(disk.clone(), opts()).unwrap();
        let value = vec![seed as u8; 8193];
        for lane in 0..2 {
            db.put_key(lane, &[lane as u8], &value).unwrap();
        }
        db.sync_all().unwrap();
        let torn = disk.crash_and_reboot(seed);
        for l in 0..2 {
            assert!(torn.inject_durable_sector_tear(l, 0, seed as usize % 8, false));
        }
        let first = Arc::new(Recorder::new(torn, seed));
        let _db = KibanOmega::open_with_backend(first.clone(), opts()).unwrap();
        let cuts = first.take();
        assert_eq!(cuts.iter().filter(|c| c.0 == "write").count(), 2);
        for (_, image) in cuts {
            let second = Arc::new(Recorder::new(image, seed + 41));
            let db2 = KibanOmega::open_with_backend(second.clone(), opts()).unwrap();
            for l in 0..2 {
                assert!(db2.get_key(&[l]).as_ref() == Some(&value));
            }
            second.mark("returned").unwrap();
            for (_, image) in second.take() {
                let disk = Arc::new(image);
                let db3 = KibanOmega::open_with_backend(disk.clone(), opts()).unwrap();
                db3.put_key(0, b"after", b"alive").unwrap();
                db3.sync_all().unwrap();
                let final_db =
                    KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(seed)), opts())
                        .unwrap();
                for l in 0..2 {
                    assert!(
                        final_db.get_key(&[l]).as_ref() == Some(&value),
                        "seed {seed}"
                    );
                }
                assert_eq!(final_db.get_key(b"after").unwrap(), b"alive");
                total += 1;
            }
        }
    }
    eprintln!("{total} double recovery cuts");
}

#[test]
fn radahn() {
    let mut config = opts();
    config.lang_codec = Some(kiban_omega::compress::LangCodec::train([
        &[1; 1024][..],
        &[2; 1024][..],
    ]));
    for seed in 1..=16 {
        let disk = Arc::new(SimBackend::new(2));
        let db = KibanOmega::open_with_backend(disk.clone(), config.clone()).unwrap();
        let barrier = Barrier::new(4);
        for i in 1..=12 {
            std::thread::scope(|scope| {
                for role in 0..4 {
                    let db = &db;
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        match role {
                            0 | 1 => {
                                let v = vec![i; 1024];
                                let token = db.put_key(role, &[role as u8], &v).unwrap();
                                db.output_gate(&CausalTokenVec::from_token(token), || {
                                    assert!(db.wal().is_durable(token))
                                });
                            }
                            2 => {
                                db.sync_all().unwrap();
                                if i % 3 == 0 {
                                    assert!(db.compact().lthash_verified);
                                }
                            }
                            _ => {
                                for key in 0..2 {
                                    if let Some(v) = db.get_key(&[key]) {
                                        assert!(v.len() == 1024 && v.iter().all(|&b| b == v[0]));
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        for k in 0..2 {
            assert!(
                db.get_key(&[k]).unwrap() == [12; 1024],
                "live key {k} seed {seed}"
            );
        }
        let reopened =
            KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(seed)), config.clone())
                .unwrap();
        for k in 0..2 {
            assert!(
                reopened.get_key(&[k]).unwrap() == [12; 1024],
                "replayed key {k} seed {seed}"
            );
        }
    }
}

#[test]
fn overwrite_after_transport_rebuild() {
    let disk = Arc::new(SimBackend::new(2));
    let db = KibanOmega::open_with_backend(disk.clone(), opts()).unwrap();
    db.put_key(0, b"k", b"old").unwrap();
    db.compact();
    db.put_key(0, b"k", b"new").unwrap();
    assert_eq!(db.get_key(b"k").unwrap(), b"new");
    assert_eq!(db.get_batch_pipelined(&[b"k"]), vec![Some(b"new".to_vec())]);
}

#[test]
fn sharded_membership_batch_and_digest_survive_replay() {
    let disk = Arc::new(SimBackend::new(2));
    let db = KibanOmega::open_with_backend(disk.clone(), opts()).unwrap();
    let keys: Vec<_> = (0..256u32).map(|i| i.to_le_bytes()).collect();
    for (i, k) in keys.iter().enumerate() {
        db.put_key((i % 2) as u16, k, b"old").unwrap();
    }
    let initial = db.snapshot();
    db.compact();
    let mut expected = kiban_omega::integrity::LtHash::zero();
    for (i, k) in keys.iter().enumerate() {
        db.put_key((i % 2) as u16, k, k).unwrap();
        expected.insert_kv(k, k);
    }
    let current = db.snapshot();
    assert_eq!(initial.syndrome, current.syndrome);
    assert_eq!(expected, current.lthash);
    let mut batch: Vec<&[u8]> = keys.iter().rev().map(|k| k.as_slice()).collect();
    batch.extend([b"absent".as_slice(), &keys[42], &keys[42]]);
    let check = |db: &KibanOmega<SimBackend>| {
        for (k, got) in batch.iter().zip(db.get_batch_pipelined(&batch)) {
            assert_eq!(got.as_deref(), (*k != b"absent").then_some(*k));
        }
    };
    check(&db);
    db.sync_all().unwrap();
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(99)), opts()).unwrap();
    check(&after);
    let snapshot = after.snapshot();
    assert_eq!(current.syndrome, snapshot.syndrome);
    assert_eq!(expected, snapshot.lthash);
    let report = after.compact();
    assert!(report.lthash_verified && report.crc_combine_verified);
}

#[test]
fn replay_small_prefixes_do_not_trigger_shard_scans() {
    let disk = Arc::new(SimBackend::new(2));
    let db = KibanOmega::open_with_backend(disk.clone(), opts()).unwrap();
    for i in 0..64 {
        db.put_key(0, format!("p{i}:x").as_bytes(), b"value")
            .unwrap();
    }
    db.sync_all().unwrap();
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(7)), opts()).unwrap();
    after.wal().with_shard(0, |state| {
        for i in 0..64 {
            let view = state.crystals.get(format!("p{i}:").as_bytes()).unwrap();
            assert_eq!(view.count.live(), 1);
            assert_eq!(view.recompute_count, 0);
        }
    });
}

#[test]
fn tiled_compaction_and_batch_boundaries() {
    let mut config = opts();
    config.num_lanes = 16;
    config.lang_codec = Some(kiban_omega::compress::LangCodec::train([&[42; 128][..]]));
    config.enable_dedup = true;
    let disk = Arc::new(SimBackend::new(16));
    let db = KibanOmega::open_with_backend(disk.clone(), config.clone()).unwrap();
    let keys: Vec<_> = (0..8301)
        .map(|id| format!("kv:{id}").into_bytes())
        .collect();
    for (i, k) in keys.iter().enumerate() {
        db.put_key((i % 16) as u16, k, &vec![42; 128 + i % 29])
            .unwrap();
    }
    let before = db.snapshot();
    let report = db.compact();
    assert_eq!(report.cold_compressed_records, keys.len());
    // Compacting copies no values into the deduplication cache, even with it turned on.
    assert_eq!(db.dedup_stats().logical_writes, 0);
    assert!(report.lthash_verified && report.crc_combine_verified);
    let after = KibanOmega::open_with_backend(Arc::new(disk.crash_and_reboot(42)), config).unwrap();
    assert_eq!(after.snapshot().lthash, before.lthash);
    for db in [&db, &after] {
        for n in [0, 1, 15, 16, 17, 32, 63, 64, 65, 256] {
            let batch: Vec<&[u8]> = (0..n)
                .map(|i| match i % 9 {
                    0 => b"missing".as_slice(),
                    1 => &keys[5],
                    _ => &keys[(i * 7919) % keys.len()],
                })
                .collect();
            let expected: Vec<_> = batch.iter().map(|key| db.get_key(key)).collect();
            assert_eq!(db.get_batch_pipelined(&batch), expected);
        }
    }
}

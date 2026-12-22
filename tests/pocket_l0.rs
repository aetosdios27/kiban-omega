//! The pocket L0 tier in front of the cold tier: one store to its users, whatever moves
//! between the two, and across restarts, crashes and `kill -9`.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use kiban_omega::compress::LangCodec;
use kiban_omega::db::{KibanOmega as Generic, KibanOmegaOptions, PocketL0Config, ValueBatch};
use kiban_omega::integrity::LtHash;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::{CausalTokenVec, FileBackend, L0_LANE, StorageBackend};
use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

type KibanOmega = Generic<FileBackend>;
type Map = BTreeMap<Vec<u8>, Vec<u8>>;
const MIB: usize = 1 << 20;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("l0-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Self(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn mix(i: u64) -> u64 {
    let z = (i ^ (i >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0) % n
    }
}
/// Short keys (kept inline by the hot tier) and long ones, in an order of their own.
fn key(i: u64) -> Vec<u8> {
    match i % 3 {
        0 => format!("a{i:06}").into_bytes(),
        1 => format!("user/{:03}/item/{i:08}", i % 50).into_bytes(),
        _ => i.to_be_bytes().to_vec(),
    }
}
/// 0 to 8 bytes (inline), and longer.
fn value(id: u64) -> Vec<u8> {
    let w = mix(id).to_le_bytes();
    match id % 5 {
        0 => w[..(id / 5 % 9) as usize].to_vec(),
        1 | 2 => w.to_vec(),
        3 => w.repeat(3),
        _ => w.repeat(1 + (id / 5 % 40) as usize),
    }
}
/// All of this is to be run twice, with the cold tier in memory and on disk.
fn on_disk() -> bool {
    std::env::var_os("KIBAN_TEST_COLD_ON_DISK").is_some()
}
fn options(l0: Option<usize>) -> KibanOmegaOptions {
    // With files on disk there is no going back to a store without the tier.
    let l0 = l0.or(on_disk().then_some(8 * MIB));
    KibanOmegaOptions {
        num_lanes: 4,
        enable_dedup: false,
        lang_codec: Some(LangCodec::train([&[b'm'; 64][..]])),
        pocket_l0: l0.map(|memory_budget| PocketL0Config {
            memory_budget,
            huge_pages: false,
            commit_interval: Duration::from_micros(500),
            cold_on_disk: on_disk(),
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn open(dir: &Dir, l0: Option<usize>) -> KibanOmega {
    KibanOmega::open(&dir.0, options(l0)).unwrap()
}
fn all(db: &KibanOmega) -> Map {
    everything(db)
}
fn everything<B: StorageBackend>(db: &Generic<B>) -> Map {
    let v = db.scan(b"", None, usize::MAX);
    assert!(v.windows(2).all(|w| w[0].0 < w[1].0), "scan out of order or with duplicates");
    v.into_iter().collect()
}
#[track_caller]
fn same(got: &Map, want: &Map) {
    let bad: Vec<_> = got.keys().chain(want.keys()).filter(|k| got.get(*k) != want.get(*k)).take(5).collect();
    assert!(bad.is_empty(), "{} keys, wanted {}; e.g. {bad:?}", got.len(), want.len());
}
/// Point reads, batches and scans must all agree with `want`, also about absent keys.
#[track_caller]
fn check(db: &KibanOmega, want: &Map, keys: u64) {
    same(&all(db), want);
    let (mut lt, snap) = (LtHash::zero(), db.snapshot());
    want.iter().for_each(|(k, v)| lt.insert_kv(k, v));
    assert!(snap.lthash == lt, "the snapshot's digest is not that of the content");
    assert_eq!(snap.live_keys, want.len());
    let ks: Vec<Vec<u8>> = (0..keys).map(key).collect();
    let (mut buf, mut batch) = (Vec::new(), ValueBatch::default());
    for c in ks.chunks(100) {
        let refs: Vec<&[u8]> = c.iter().map(|k| &k[..]).collect();
        db.get_batch_into(&refs, &mut batch);
        assert_eq!(batch.len(), c.len());
        let owned = db.get_batch(&refs);
        for (i, k) in c.iter().enumerate() {
            let w = want.get(k).map(|v| &v[..]);
            assert_eq!(db.get(k).as_deref(), w, "get {k:?}");
            assert_eq!(db.get_into(k, &mut buf).then_some(&buf[..]), w, "get_into {k:?}");
            assert_eq!(batch.get(i), w, "batch {k:?}");
            assert_eq!(owned[i].as_deref(), w, "owned batch {k:?}");
        }
    }
}

#[test]
fn hot_overrides_cold_and_tombstones_hide_it() {
    for long in [false, true] {
        let d = Dir::new(&format!("override-{long}"));
        let k = |s: &str| if long { format!("{s}/with/a/long/key") } else { s.to_string() }.into_bytes();
        let (a, b, c, e) = (k("a"), k("b"), k("c"), k("e"));
        let db = open(&d, Some(4 * MIB));
        for k in [&a, &b, &c] {
            db.put(k, b"old").unwrap();
        }
        assert_eq!(db.drain_to_cold().unwrap(), 3);
        assert_eq!(db.pocket_l0_stats().unwrap().entries, 0);
        assert_eq!(db.get(&a).unwrap(), b"old");
        db.put(&a, b"new").unwrap();
        db.delete(&b).unwrap();
        db.delete(&e).unwrap(); // never existed
        let see = |db: &KibanOmega| {
            assert_eq!(db.get(&a).as_deref(), Some(&b"new"[..]));
            assert_eq!(db.get(&b), None, "the delete must hide the cold value");
            assert_eq!(db.get(&c).as_deref(), Some(&b"old"[..]));
            assert_eq!(db.get(&e), None);
            let want = [(a.clone(), b"new".to_vec()), (c.clone(), b"old".to_vec())];
            assert_eq!(db.scan(b"", None, 9), want);
        };
        see(&db);
        drop(db);
        // From the hot tier's files, then from the cold tier's, compacted and not.
        for compact in [false, false, true, true] {
            let db = open(&d, Some(4 * MIB));
            see(&db);
            db.drain_to_cold().unwrap();
            assert_eq!(db.pocket_l0_stats().unwrap().entries, 0);
            see(&db);
            if compact {
                assert!(db.try_compact().unwrap().lthash_verified);
                see(&db);
            }
        }
        // Back to life after all that.
        let db = open(&d, Some(4 * MIB));
        db.put(&b, b"again").unwrap();
        assert_eq!(db.get(&b).unwrap(), b"again");
    }
}

/// Random writes, drains, compactions, reopens and switching the tier on and off,
/// compared with a map.
#[test]
fn agrees_with_a_model() {
    const KEYS: u64 = 1500;
    std::thread::scope(|sc| {
        for seed in 0..6 {
            sc.spawn(move || {
                let d = Dir::new(&format!("model-{seed}"));
                let (mut r, mut want) = (Rng(seed << 40), Map::new());
                let mut tier = Some(4 * MIB);
                let mut db = open(&d, tier);
                for round in 0..60u64 {
                    // Deletes in the cold tier alone are slow.
                    for i in 0..if tier.is_some() { 400 } else { 60 } {
                        let k = key(r.below(KEYS));
                        if r.below(4) == 0 {
                            db.delete(&k).unwrap();
                            want.remove(&k);
                        } else {
                            let v = value(round << 16 | i);
                            db.put(&k, &v).unwrap();
                            want.insert(k, v);
                        }
                    }
                    let pairs: Vec<_> = (0..300).map(|i| (key(r.below(KEYS)), value(round << 32 | i))).collect();
                    let refs: Vec<_> = pairs.iter().map(|(k, v)| (&k[..], &v[..])).collect();
                    let t = db.put_batch(&refs).unwrap();
                    want.extend(pairs);
                    match r.below(8) {
                        0 | 1 => drop(db.drain_to_cold().unwrap()),
                        2 => assert!(db.try_compact().unwrap().lthash_verified),
                        3 => {
                            db.wait_durable(t).unwrap();
                            assert!(db.is_durable(t));
                        }
                        4 | 5 => {
                            drop(db);
                            tier = [None, Some(4 * MIB), Some(8 * MIB)][r.below(3) as usize];
                            db = open(&d, tier);
                            assert_eq!(d.0.join("pocket-l0").exists(), tier.is_some() || on_disk());
                        }
                        _ => {}
                    }
                    if round % 6 == 0 {
                        check(&db, &want, KEYS);
                    }
                    let (a, b) = (key(r.below(KEYS)), key(r.below(KEYS)));
                    let (a, b) = (a.clone().min(b.clone()), a.max(b));
                    let n = r.below(40) as usize;
                    let w: Vec<_> = want.range(a.clone()..b.clone()).take(n).map(|(k, v)| (k.clone(), v.clone())).collect();
                    assert_eq!(db.scan(&a, Some(&b), n), w);
                }
                check(&db, &want, KEYS);
            });
        }
    });
}

#[test]
fn scans_merge_both_tiers() {
    let d = Dir::new("scan");
    let db = open(&d, Some(4 * MIB));
    let k = |i: u32| format!("k{i:03}").into_bytes();
    for i in 0..100 {
        db.put(&k(i), b"cold").unwrap();
    }
    db.drain_to_cold().unwrap();
    let mut want: Map = (0..100).map(|i| (k(i), b"cold".to_vec())).collect();
    for i in (0..100).step_by(3) {
        db.put(&k(i), b"hot").unwrap();
        want.insert(k(i), b"hot".to_vec());
    }
    for i in 10..40 {
        db.delete(&k(i)).unwrap();
        want.remove(&k(i));
    }
    for i in [105, 103, 101] {
        db.put(&k(i), b"only hot").unwrap();
        want.insert(k(i), b"only hot".to_vec());
    }
    same(&all(&db), &want);
    let list = |m: std::collections::btree_map::Range<Vec<u8>, Vec<u8>>, n| -> Vec<_> {
        m.take(n).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    // The limit counts results, not the 30 deleted keys on the way.
    assert_eq!(db.scan(&k(8), None, 5), list(want.range(k(8)..), 5));
    assert_eq!(db.scan(&k(8), Some(&k(42)), 99), list(want.range(k(8)..k(42)), 99));
    assert_eq!(db.scan_prefix(b"k10", 99), list(want.range(k(100)..), 99));
    assert_eq!(db.scan_prefix(b"k0", 7), list(want.range(k(0)..), 7));
    assert!(db.scan(&k(5), Some(&k(5)), 9).is_empty() && db.scan(b"", None, 0).is_empty());
    for x in [&[0xff, 0xff, 1][..], &[0xff, 0xff], &[0xff, 0xfe]] {
        db.put(x, b"").unwrap();
    }
    assert_eq!(db.scan_prefix(&[0xff, 0xff], 9).len(), 2);
}

/// Many times more data than the hot tier may hold.
#[test]
fn stays_within_its_budget() {
    let d = Dir::new("budget");
    let budget = 8 * MIB;
    let (threads, per) = (8, 40_000u64);
    let v = |i: u64| [i.to_le_bytes(), mix(i).to_le_bytes()].concat().repeat(8);
    let db = open(&d, Some(budget));
    let (most, done) = (AtomicU64::new(0), AtomicBool::new(false));
    std::thread::scope(|sc| {
        let ws: Vec<_> = (0..threads)
            .map(|t| {
                let db = &db;
                sc.spawn(move || {
                    for i in t * per..(t + 1) * per {
                        db.put(&i.to_le_bytes(), &v(i)).unwrap();
                        if i % 10 == 0 {
                            db.delete(&i.to_le_bytes()).unwrap();
                        }
                        if i % 97 == 0 {
                            let j = t * per + mix(i) % (i - t * per + 1);
                            assert_eq!(db.get(&j.to_le_bytes()), (!j.is_multiple_of(10)).then(|| v(j)), "key {j}");
                        }
                    }
                })
            })
            .collect();
        sc.spawn(|| {
            while !done.load(Relaxed) {
                most.fetch_max(db.pocket_l0_stats().unwrap().memory_bytes, Relaxed);
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let r: Vec<_> = ws.into_iter().map(|w| w.join()).collect();
        done.store(true, Relaxed);
        assert!(r.iter().all(|r| r.is_ok()));
    });
    let n = threads * per;
    let (data, most) = (n * 144, most.into_inner());
    println!("{} MB of data, hot tier at most {} MB of {}", data >> 20, most >> 20, budget >> 20);
    assert!(data > 5 * budget as u64);
    assert!(most < budget as u64 * 5 / 4, "{most} bytes in the hot tier");
    let full = |db: &KibanOmega| {
        let mut buf = Vec::new();
        for i in 0..n {
            let found = db.get_into(&i.to_le_bytes(), &mut buf);
            assert!(found == (i % 10 != 0) && (!found || buf == v(i)), "key {i}");
        }
        assert_eq!(db.scan(b"", None, usize::MAX).len() as u64, n / 10 * 9);
    };
    full(&db);
    drop(db);
    full(&open(&d, Some(budget)));
    // A smaller budget than the data that is in it.
    full(&open(&d, Some(4 * MIB)));
    full(&open(&d, None));
}

/// Writers, readers, scanners, explicit drains and compactions at once. Every key has
/// one writer and counts up, so nobody may ever see it go back, or see a deleted one.
#[test]
fn writers_race_with_drains() {
    const WRITERS: u64 = 6;
    const KEYS: u64 = 300;
    let d = Dir::new("race");
    let db = open(&d, Some(4 * MIB));
    let done = AtomicBool::new(false);
    // Of each key: the newest write that has returned, and the newest begun. Odd = deleted.
    let new = || (0..WRITERS * KEYS).map(|_| AtomicU64::new(1)).collect::<Vec<_>>();
    let (returned, begun) = (new(), new());
    let number = |v: Option<&[u8]>| v.map(|v| u64::from_le_bytes(v[..8].try_into().unwrap()));
    let ok = |i: usize, lo: u64, got: Option<u64>| {
        let hi = begun[i].load(SeqCst);
        match got {
            Some(n) => assert!(n % 2 == 0 && lo <= n && n <= hi, "key {i}: {n} not in {lo}..={hi}"),
            None => assert!(hi > lo || lo % 2 == 1, "key {i} at {lo} is missing"),
        }
    };
    let (drains, moved) = (AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|sc| {
        for t in 0..WRITERS {
            let (db, done, returned, begun) = (&db, &done, &returned, &begun);
            sc.spawn(move || {
                let mut r = Rng(t);
                while !done.load(Relaxed) {
                    let i = (t * KEYS + r.below(KEYS)) as usize;
                    let n = begun[i].load(Relaxed) + 1;
                    begun[i].store(n, SeqCst);
                    let k = key(i as u64);
                    if n % 2 == 1 {
                        db.delete(&k).unwrap();
                    } else {
                        db.put(&k, &n.to_le_bytes().repeat(1 + n as usize / 2 % 4)).unwrap();
                    }
                    returned[i].store(n, SeqCst);
                    let got = db.get(&k).map(|v| u64::from_le_bytes(v[..8].try_into().unwrap()));
                    assert_eq!(got, (n % 2 == 0).then_some(n), "a thread must see its own write");
                }
            });
        }
        for t in 0..2 {
            let (db, done, returned) = (&db, &done, &returned);
            sc.spawn(move || {
                let mut r = Rng(100 + t);
                while !done.load(Relaxed) {
                    let i = r.below(WRITERS * KEYS) as usize;
                    let lo = returned[i].load(SeqCst);
                    ok(i, lo, number(db.get(&key(i as u64)).as_deref()));
                }
            });
        }
        sc.spawn(|| {
            while !done.load(Relaxed) {
                let lo: Vec<u64> = returned.iter().map(|x| x.load(SeqCst)).collect();
                let got = all(&db);
                for (i, &lo) in lo.iter().enumerate() {
                    ok(i, lo, number(got.get(&key(i as u64)).map(|v| &v[..])));
                }
            }
        });
        for _ in 0..2 {
            sc.spawn(|| {
                while !done.load(Relaxed) {
                    moved.fetch_add(db.drain_to_cold().unwrap(), Relaxed);
                    drains.fetch_add(1, Relaxed);
                }
            });
        }
        sc.spawn(|| {
            while !done.load(Relaxed) {
                let r = db.try_compact().unwrap();
                assert!(r.lthash_verified && r.crc_combine_verified);
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        std::thread::sleep(Duration::from_secs(4));
        done.store(true, Relaxed);
    });
    println!("{} drains moved {} entries", drains.into_inner(), moved.load(Relaxed));
    assert!(moved.into_inner() > 1000);
    let last = |db: &KibanOmega| {
        for (i, n) in returned.iter().enumerate() {
            let n = n.load(Relaxed);
            assert_eq!(number(db.get(&key(i as u64)).as_deref()), (n % 2 == 0).then_some(n));
        }
    };
    last(&db);
    drop(db);
    last(&open(&d, Some(4 * MIB)));
    last(&open(&d, None));
}

/// Stores made without the tier, and back again.
#[test]
fn switching_the_tier_on_and_off() {
    if on_disk() {
        return;
    }
    let d = Dir::new("switch");
    let mut want = Map::new();
    let db = open(&d, None);
    assert!(db.pocket_l0_stats().is_none());
    for i in 0..3000 {
        // As old programs do it, with lanes of their own choice.
        db.put_key((i % 4) as u16, &key(i), &value(i)).unwrap();
        db.put_key((i / 7 % 4) as u16, &key(i), &value(i + 1)).unwrap();
        want.insert(key(i), value(i + 1));
        if i == 1500 {
            db.try_compact().unwrap();
        }
    }
    drop(db);
    assert!(!d.0.join("pocket-l0").exists());
    let db = open(&d, Some(4 * MIB));
    check(&db, &want, 3100);
    for i in (0..3000).step_by(2) {
        db.delete(&key(i)).unwrap();
        want.remove(&key(i));
    }
    for i in (0..3000).step_by(5) {
        db.put_key(0, &key(i), b"new").unwrap();
        want.insert(key(i), b"new".to_vec());
    }
    check(&db, &want, 3100);
    drop(db);
    // Off: what the hot tier has moves to the cold one, once.
    let db = open(&d, None);
    assert!(!d.0.join("pocket-l0").exists());
    check(&db, &want, 3100);
    db.delete(&key(1)).unwrap();
    want.remove(&key(1));
    db.put(&key(3), b"cold").unwrap();
    want.insert(key(3), b"cold".to_vec());
    db.try_compact().unwrap();
    check(&db, &want, 3100);
    drop(db);
    check(&open(&d, Some(4 * MIB)), &want, 3100);
    check(&open(&d, None), &want, 3100);
}

/// A store that was in memory moves to disk, and stays there.
#[test]
fn moving_to_disk() {
    let d = Dir::new("to-disk");
    let mut want = Map::new();
    let small = |cold_on_disk| {
        let l0 = PocketL0Config { cold_on_disk, ..options(Some(4 * MIB)).pocket_l0.unwrap() };
        KibanOmegaOptions { pocket_l0: Some(l0), ..options(None) }
    };
    let db = KibanOmega::open(&d.0, KibanOmegaOptions { pocket_l0: None, ..options(None) }).unwrap();
    for i in 0..5000 {
        db.put_key((i % 4) as u16, &key(i), &value(i)).unwrap();
        want.insert(key(i), value(i));
        if i == 2500 {
            db.try_compact().unwrap();
        }
    }
    drop(db);
    let db = KibanOmega::open(&d.0, small(true)).unwrap();
    assert_eq!(db.disk_stats().unwrap().entries, 5000);
    check(&db, &want, 5100);
    for i in (0..5000).step_by(3) {
        db.delete(&key(i)).unwrap();
        want.remove(&key(i));
        db.put(&key(i + 1), b"new").unwrap();
        want.insert(key(i + 1), b"new".to_vec());
    }
    check(&db, &want, 5100);
    db.drain_to_cold().unwrap();
    check(&db, &want, 5100);
    drop(db);
    let e = KibanOmega::open(&d.0, KibanOmegaOptions { pocket_l0: None, ..options(None) }).err().unwrap();
    assert_eq!(e.kind(), std::io::ErrorKind::Unsupported);
    // Whatever the option says from now on.
    for on in [false, true] {
        let db = KibanOmega::open(&d.0, small(on)).unwrap();
        assert!(db.disk_stats().unwrap().runs > 0);
        check(&db, &want, 5100);
        for i in 0..20_000 {
            db.put(&key(10_000 + i), &value(i)).unwrap();
            want.insert(key(10_000 + i), value(i));
        }
        check(&db, &want, 5100);
    }
}

/// More threads than the engine has sessions, short-lived ones, and several stores.
#[test]
fn any_number_of_threads_and_stores() {
    let ds: Vec<_> = (0..3).map(|i| Dir::new(&format!("threads-{i}"))).collect();
    for round in 0..2u64 {
        let dbs: Vec<_> = ds.iter().map(|d| open(d, Some(4 * MIB))).collect();
        for wave in 0..3u64 {
            let all_here = std::sync::Barrier::new(200);
            std::thread::scope(|sc| {
                for t in 0..200u64 {
                    let (dbs, all_here) = (&dbs, &all_here);
                    sc.spawn(move || {
                        let k = |i: u64| (round << 40 | wave << 32 | t << 16 | i).to_le_bytes();
                        for i in 0..60u64 {
                            for (n, db) in dbs.iter().enumerate() {
                                db.put(&k(i), &(i + n as u64).to_le_bytes()).unwrap();
                            }
                            if i == 0 {
                                all_here.wait();
                            }
                        }
                        for (n, db) in dbs.iter().enumerate() {
                            assert!((0..60).all(|i| db.get(&k(i)).unwrap() == (i + n as u64).to_le_bytes()));
                        }
                    });
                }
            });
        }
        assert!(dbs.iter().all(|db| all(db).len() as u64 == (round + 1) * 3 * 200 * 60));
        // There is still a session left for draining: this does not fit without.
        for db in &dbs {
            for i in 0..12_000u64 {
                db.put(format!("filler {}", i % 6000).as_bytes(), &[1; 1000]).unwrap();
            }
            for i in 0..6000 {
                db.delete(format!("filler {i}").as_bytes()).unwrap();
            }
        }
    }
}

#[test]
fn tokens_and_limits() {
    let d = Dir::new("tokens");
    let db = open(&d, Some(4 * MIB));
    let t = db.put(b"k", b"v").unwrap();
    assert_eq!(t.lane_id, L0_LANE);
    let mut causal = CausalTokenVec::empty();
    causal.record_token(t);
    db.output_gate(&causal, || assert!(db.is_durable(t)));
    let t = db.delete(b"k").unwrap();
    db.wait_durable(t).unwrap();
    assert!(db.is_durable(t));
    let t = db.put(b"k", b"w").unwrap();
    let frontier = db.sync_all().unwrap();
    assert!(frontier.lane_lsns[L0_LANE as usize] >= t.lsn);
    assert!(db.is_durable(t));
    // Whatever the hot tier takes, the cold one must be able to take later.
    assert!(db.put(&vec![1; 70_000], b"v").is_err() || db.drain_to_cold().is_ok());
    assert!(db.put(b"big", &vec![1; 3 * MIB]).is_err() || db.drain_to_cold().is_ok());
    assert_eq!(db.get(b"k").unwrap(), b"w");
    db.put(b"", b"empty key").unwrap();
    db.drain_to_cold().unwrap();
    assert_eq!(db.get(b"").unwrap(), b"empty key");
}

// ------------------------------------------- power failures of the cold tier

/// A simulated disk for the cold tier, which forgets what was not synced. The hot tier
/// is in real files.
struct Disk {
    sim: SimBackend,
    dir: PathBuf,
    broken: AtomicBool,
    lost_syncs: AtomicU64,
}
type Frame = [u8; 4096];
impl StorageBackend for Disk {
    fn write_frame(&self, l: u16, i: u64, f: &Frame) -> std::io::Result<()> {
        self.sim.write_frame(l, i, f)
    }
    fn fdatasync_lane(&self, l: u16) -> std::io::Result<()> {
        if self.broken.load(SeqCst) {
            self.lost_syncs.fetch_add(1, SeqCst);
            return Err(std::io::Error::other("injected sync failure"));
        }
        self.sim.fdatasync_lane(l)
    }
    fn read_frame(&self, l: u16, i: u64, f: &mut Frame) -> std::io::Result<bool> {
        self.sim.read_frame(l, i, f)
    }
    fn lane_frame_count(&self, l: u16) -> std::io::Result<u64> {
        self.sim.lane_frame_count(l)
    }
    fn write_parity_frame(&self, l: u16, i: u64, f: &Frame) -> std::io::Result<()> {
        self.sim.write_parity_frame(l, i, f)
    }
    fn fdatasync_parity(&self, l: u16) -> std::io::Result<()> {
        self.sim.fdatasync_parity(l)
    }
    fn read_parity_frame(&self, l: u16, i: u64, f: &mut Frame) -> std::io::Result<bool> {
        self.sim.read_parity_frame(l, i, f)
    }
    fn checkpoint_dir(&self) -> Option<&Path> {
        Some(&self.dir)
    }
}
fn at_dir(sim: SimBackend, dir: &Path) -> (std::sync::Arc<Disk>, Generic<Disk>) {
    let disk = Disk { sim, dir: dir.into(), broken: AtomicBool::new(false), lost_syncs: AtomicU64::new(0) };
    let disk = std::sync::Arc::new(disk);
    let opts = KibanOmegaOptions { checkpoint_on_close: false, ..options(Some(4 * MIB)) };
    (disk.clone(), Generic::open_with_backend(disk, opts).unwrap())
}
/// Lose power now, while nothing is running: the hot tier's files as they are, the cold
/// tier's without what was not synced.
fn lose_power(disk: &Disk, to: &Path, seed: u64) -> SimBackend {
    for name in ["pocket-l0", "cold"].iter().filter(|n| disk.dir.join(n).exists()) {
        let to = to.join(name);
        std::fs::create_dir_all(&to).unwrap();
        // The manifest first: files it names are not removed as long as nothing merges,
        // so go again if one was.
        'again: loop {
            let mut all: Vec<_> = std::fs::read_dir(disk.dir.join(name)).unwrap().map(|e| e.unwrap()).collect();
            all.sort_by_key(|e| e.file_name() != "MANIFEST");
            for e in all {
                if std::fs::copy(e.path(), to.join(e.file_name())).is_err() {
                    std::fs::remove_dir_all(&to).unwrap();
                    std::fs::create_dir_all(&to).unwrap();
                    continue 'again;
                }
            }
            break;
        }
    }
    disk.sim.crash_and_reboot(seed)
}
#[test]
fn drained_entries_survive_power_failures() {
    let mut dirs = vec![Dir::new("power-0")];
    std::fs::create_dir_all(&dirs[0].0).unwrap();
    let (mut r, mut want) = (Rng(7), Map::new());
    let (mut disk, mut db) = at_dir(SimBackend::new(4), &dirs[0].0);
    for round in 1..=30u64 {
        for i in 0..500 {
            let k = key(r.below(900));
            if r.below(3) == 0 {
                db.delete(&k).unwrap();
                want.remove(&k);
            } else {
                db.put(&k, &value(round << 16 | i)).unwrap();
                want.insert(k, value(round << 16 | i));
            }
        }
        // Durable in either tier.
        if round % 3 == 0 {
            db.sync_all().unwrap();
        } else {
            db.drain_to_cold().unwrap();
        }
        dirs.push(Dir::new(&format!("power-{round}")));
        let sim = lose_power(&disk, &dirs.last().unwrap().0, round);
        drop(db);
        dirs.remove(0);
        (disk, db) = at_dir(sim, &dirs[0].0);
        same(&everything(&db), &want);
    }
}
/// If the cold tier cannot sync, nothing may leave the hot tier.
#[test]
fn a_failed_drain_evicts_nothing() {
    let d = Dir::new("sync-fails");
    std::fs::create_dir_all(&d.0).unwrap();
    let (disk, db) = at_dir(SimBackend::new(4), &d.0);
    let mut want = Map::new();
    for i in 0..600 {
        db.put(&key(i), b"first").unwrap();
    }
    db.drain_to_cold().unwrap();
    for i in 0..600 {
        if i % 3 == 0 {
            db.delete(&key(i)).unwrap();
        } else {
            db.put(&key(i), &value(i)).unwrap();
            want.insert(key(i), value(i));
        }
    }
    let break_it = |broken: bool| {
        use std::os::unix::fs::PermissionsExt;
        disk.broken.store(broken, SeqCst);
        if on_disk() {
            let mode = if broken { 0o555 } else { 0o755 };
            std::fs::set_permissions(d.0.join("cold"), std::fs::Permissions::from_mode(mode)).unwrap();
        }
    };
    break_it(true);
    db.drain_to_cold().unwrap_err();
    assert!(on_disk() || disk.lost_syncs.load(SeqCst) > 0);
    assert_eq!(db.pocket_l0_stats().unwrap().entries, 600);
    same(&everything(&db), &want);
    // Once the tier is full, writers get the error rather than wait for ever.
    let fill = |n: u64| (0..n).try_for_each(|i| db.put(format!("big {i}").as_bytes(), &[1; 1000]).map(drop));
    let e = fill(1 << 20).unwrap_err();
    assert!(e.to_string().contains(if on_disk() { "denied" } else { "injected" }), "{e}");
    same(&everything(&db).into_iter().filter(|(k, _)| !k.starts_with(b"big")).collect(), &want);
    let after = Dir::new("sync-fails-after");
    let sim = lose_power(&disk, &after.0, 1);
    let (_disk, again) = at_dir(sim, &after.0);
    same(&everything(&again).into_iter().filter(|(k, _)| !k.starts_with(b"big")).collect(), &want);
    // And it recovers by itself.
    break_it(false);
    let t0 = Instant::now();
    while fill(5000).is_err() {
        assert!(t0.elapsed().as_secs() < 20);
        std::thread::sleep(Duration::from_millis(20));
    }
    // Not how many it moved: the drain in the background may have got there first.
    db.drain_to_cold().unwrap();
    assert_eq!(db.pocket_l0_stats().unwrap().entries, 0);
    same(&everything(&db).into_iter().filter(|(k, _)| !k.starts_with(b"big")).collect(), &want);
}

// ----------------------------------------------------------------- kill -9

const THREADS: u64 = 8;
const PER: u64 = 6000;

/// Step `i` of thread `t`: which key, and whether it is a delete.
fn step(t: u64, i: u64) -> (Vec<u8>, bool) {
    let h = mix(t << 40 | i);
    (key(t * PER + (h >> 8) % PER), h.is_multiple_of(4))
}
fn counter(t: u64) -> Vec<u8> {
    format!("counter/{t}").into_bytes()
}
fn count(db: &KibanOmega, t: u64) -> u64 {
    db.get(&counter(t)).map_or(0, |v| u64::from_le_bytes(v.try_into().unwrap()))
}

/// Not a test of its own: does nothing unless a test below started it.
#[test]
fn child() {
    let Ok(dir) = std::env::var("KIBAN_L0_DIR") else { return };
    let db = KibanOmega::open(&Path::new(&dir).join("db"), options(Some(4 * MIB))).unwrap();
    let explicit = std::env::var("KIBAN_L0_MODE").unwrap() == "explicit";
    // Outlives this process in the page cache.
    let acks = std::fs::OpenOptions::new().write(true).open(Path::new(&dir).join("acks")).unwrap();
    std::thread::scope(|sc| {
        for t in 0..THREADS {
            let (db, acks) = (&db, &acks);
            sc.spawn(move || {
                for i in count(db, t) + 1..=u64::MAX {
                    let (k, del) = step(t, i);
                    if del { db.delete(&k) } else { db.put(&k, &value(t << 40 | i)) }.unwrap();
                    let token = db.put(&counter(t), &i.to_le_bytes()).unwrap();
                    if mix(i).is_multiple_of(128) {
                        db.wait_durable(token).unwrap();
                        acks.write_all_at(&i.to_le_bytes(), t * 8).unwrap();
                    }
                }
            });
        }
        // Else the budget has to drain, for which filler makes sure.
        if explicit {
            sc.spawn(|| loop {
                db.drain_to_cold().unwrap();
            });
        } else {
            sc.spawn(|| {
                for i in 0..=u64::MAX {
                    db.put(format!("~filler/{}", i % 20_000).as_bytes(), &[7; 200]).unwrap();
                }
            });
        }
        sc.spawn(|| loop {
            std::thread::sleep(Duration::from_millis(40));
            db.try_compact().unwrap();
        });
    });
}
fn start(dir: &Path, mode: &str, point: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture"])
        .env("KIBAN_L0_DIR", dir)
        .env("KIBAN_L0_MODE", mode)
        .env("KIBAN_L0_CRASH", point)
        .stdout(Stdio::null())
        .spawn()
        .unwrap()
}
fn acks(dir: &Path) -> Vec<u64> {
    let b = std::fs::read(dir.join("acks")).unwrap();
    b.as_chunks::<8>().0.iter().map(|x| u64::from_le_bytes(*x)).collect()
}
/// Reopen after a crash: nothing acknowledged is lost, and the state is exactly what
/// each thread's history says at the step it got to. Returns those steps.
fn verify(dir: &Path, l0: Option<usize>) -> Vec<u64> {
    let db = KibanOmega::open(&dir.join("db"), options(l0)).unwrap();
    let mut got = all(&db);
    got.retain(|k, v| !k.starts_with(b"~filler/") || *v != [7; 200]);
    let done: Vec<u64> = (0..THREADS).map(|t| count(&db, t)).collect();
    let mut want = Map::new();
    for (t, (&n, ack)) in (0..).zip(done.iter().zip(acks(dir))) {
        assert!(n >= ack, "thread {t} is at step {n}, but {ack} was acknowledged");
        if n > 0 {
            want.insert(counter(t), n.to_le_bytes().to_vec());
        }
        let last: BTreeMap<_, _> = (1..=n).map(|i| ((mix(t << 40 | i) >> 8) % PER, i)).collect();
        for i in last.into_values() {
            let (k, del) = step(t, i);
            if !del {
                want.insert(k, value(t << 40 | i));
            }
        }
        // The crash may have come between the two writes of the next step.
        let (k, del) = step(t, n + 1);
        let next = (!del).then(|| value(t << 40 | (n + 1)));
        if got.get(&k) == next.as_ref() {
            match next {
                Some(v) => want.insert(k, v),
                None => want.remove(&k),
            };
        }
    }
    same(&got, &want);
    // Point reads take another way than the scan.
    assert!((0..THREADS * PER).map(key).all(|k| db.get(&k).as_ref() == want.get(&k)));
    done
}
fn setup(name: &str) -> Dir {
    let d = Dir::new(name);
    std::fs::create_dir_all(&d.0).unwrap();
    std::fs::write(d.0.join("acks"), vec![0; THREADS as usize * 8]).unwrap();
    d
}
fn kill_rounds(mode: &str, rounds: u64) {
    let d = setup(&format!("kill-{mode}"));
    let (mut r, mut before) = (Rng(mode.len() as u64), vec![0; THREADS as usize]);
    for round in 0..rounds {
        let was = acks(&d.0);
        let mut c = start(&d.0, mode, "");
        let t0 = Instant::now();
        // Sometimes during recovery, mostly under load.
        while round % 5 != 4 && acks(&d.0) == was {
            assert!(c.try_wait().unwrap().is_none(), "the child died by itself");
            assert!(t0.elapsed().as_secs() < 30, "the child makes no progress");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_micros(r.below(300_000)));
        c.kill().unwrap();
        assert_eq!(c.wait().unwrap().signal(), Some(9), "the child died by itself");
        // Now and then recover without the tier, which moves all of it to the cold one.
        let now = verify(&d.0, (round % 4 != 3).then_some(4 * MIB));
        assert!(now.iter().zip(&before).all(|(n, b)| n >= b), "went back in time");
        before = now;
    }
    println!("{mode}: {rounds} kills, {} steps", before.iter().sum::<u64>());
    assert!(before.iter().all(|&n| n > 1000), "{before:?}");
}
#[test]
fn kill_9_while_draining_explicitly() {
    kill_rounds("explicit", 20);
}
#[test]
fn kill_9_while_over_budget() {
    kill_rounds("budget", 20);
}
/// Dying right before, and right after the cold tier has made a batch durable.
#[test]
fn die_inside_a_drain() {
    let d = setup("points");
    for _ in 0..4 {
        for point in ["drain-written", "drain-synced"] {
            for mode in ["explicit", "budget"] {
                let mut c = start(&d.0, mode, point);
                let t0 = Instant::now();
                let status = loop {
                    if let Some(s) = c.try_wait().unwrap() {
                        break s;
                    }
                    if t0.elapsed().as_secs() > 30 {
                        c.kill().unwrap();
                        panic!("never got to {point}");
                    }
                    std::thread::sleep(Duration::from_millis(2));
                };
                assert_eq!(status.signal(), Some(9), "{point}");
                verify(&d.0, Some(4 * MIB));
            }
        }
    }
}

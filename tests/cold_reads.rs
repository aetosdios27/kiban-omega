//! Lookups and scans in the cold tier's in-memory index agree with a map, whatever the keys
//! look like and wherever they are: in the deltas, merged, or loaded from a checkpoint.

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::filter::monkey::hash_key_64;
use kiban_omega::sim::SimBackend;
use kiban_omega::wal::StorageBackend;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::*};

type Map = BTreeMap<Vec<u8>, Vec<u8>>;
const LIMITS: [usize; 7] = [0, 1, 10, 100, 1000, 5000, usize::MAX];

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

fn options(lanes: usize) -> KibanOmegaOptions {
    KibanOmegaOptions { num_lanes: lanes, ..Default::default() }
}
fn open(lanes: usize) -> KibanOmega<SimBackend> {
    KibanOmega::open_with_backend(Arc::new(SimBackend::new(lanes)), options(lanes)).unwrap()
}

/// Keys whose first 8 bytes tell few of them apart, in different ways.
fn shapes() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let text = |s: String| s.into_bytes();
    vec![
        ("two prefixes", (0..8000).map(|i| text(format!("{}/{i:06}", ["messages", "sessions"][i % 2]))).collect()),
        ("many prefixes", (0..8000).map(|i| text(format!("table-{:02}/{i:06}", i % 13))).collect()),
        // One long run of equal coordinates between keys that have their own.
        (
            "one big user",
            (0..8000).map(|i| text(format!("u:{:08}:{i:06}", if i % 2 == 0 { 5_000 } else { i }))).collect(),
        ),
        // All coordinates are equal, up to the last.
        ("runs at the ends", (0..6000).map(|i| text(format!("{}{i:06}", ["aaaaaaaa", "zzzzzzzz"][(i == 7) as usize]))).collect()),
        // Zero bytes make short keys share a coordinate with longer ones.
        ("zeros", (0..4000).map(|i| if i < 9 { vec![0; i] } else { [&[0; 9][..], &(i as u32).to_be_bytes()].concat() }).collect()),
    ]
}

/// Every key, and others close to them.
fn check_gets<B: StorageBackend>(name: &str, db: &KibanOmega<B>, want: &Map, keys: &[Vec<u8>]) {
    let mut ask = keys.to_vec();
    for k in keys.iter().step_by(3) {
        ask.push([&k[..], &[0]].concat());
        ask.push([&k[..], b"~"].concat());
        ask.push(k[..k.len().saturating_sub(1)].to_vec());
        let mut other = k.clone();
        other.iter_mut().last().into_iter().for_each(|b| *b ^= 0x40);
        ask.push(other);
    }
    for k in &ask {
        assert_eq!(db.get(k).as_ref(), want.get(k), "{name}: {k:?}");
    }
    for some in ask.chunks(700) {
        let refs: Vec<&[u8]> = some.iter().map(|k| &k[..]).collect();
        for (k, got) in some.iter().zip(db.get_batch(&refs)) {
            assert_eq!(got.as_ref(), want.get(k), "{name}, batch: {k:?}");
        }
    }
}

fn check_scan<B: StorageBackend>(db: &KibanOmega<B>, want: &Map, from: &[u8], end: Option<&[u8]>, limit: usize) {
    let inside = want.range(from.to_vec()..).take_while(|(k, _)| end.is_none_or(|e| &k[..] < e));
    let inside: Vec<_> = inside.take(limit).map(|(k, v)| (k.clone(), v.clone())).collect();
    let got = db.scan(from, end, limit);
    // Not `assert_eq`, which would print thousands of rows.
    assert_eq!(got.len(), inside.len(), "{from:?}..{end:?}, limit {limit}");
    assert!(got == inside, "{from:?}..{end:?}, limit {limit}");
}

#[test]
fn keys_that_share_their_first_bytes_are_found() {
    std::thread::scope(|s| {
        for (name, keys) in shapes() {
            s.spawn(move || {
                let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
                    .join(format!("cold-reads-{}-{}", name.replace(' ', "-"), std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                let mut want = Map::new();
                {
                    let db = KibanOmega::open(&dir, options(2)).unwrap();
                    for (i, k) in keys.iter().enumerate().filter(|(i, _)| i % 10 != 0) {
                        db.put(k, &i.to_le_bytes()).unwrap();
                        want.insert(k.clone(), i.to_le_bytes().to_vec());
                    }
                    check_gets(name, &db, &want, &keys);
                    assert!(db.compact().lthash_verified);
                    check_gets(name, &db, &want, &keys);
                    // Overwrites and deletes find their key by the same index.
                    for (i, k) in keys.iter().enumerate().skip(1).step_by(7) {
                        db.put(k, b"new").unwrap();
                        want.insert(k.clone(), b"new".to_vec());
                        if i % 5 == 0 {
                            db.delete(k).unwrap();
                            want.remove(k);
                        }
                    }
                    check_gets(name, &db, &want, &keys);
                    assert!(db.compact().lthash_verified);
                }
                // From the checkpoint written on closing.
                let db = KibanOmega::open(&dir, options(2)).unwrap();
                check_gets(name, &db, &want, &keys);
                for limit in LIMITS {
                    check_scan(&db, &want, &[], None, limit);
                    check_scan(&db, &want, &keys[keys.len() / 2], None, limit);
                }
                drop(db);
                std::fs::remove_dir_all(&dir).unwrap();
            });
        }
    });
}

/// New keys, overwrites, deletes and compactions, with scans all along.
#[test]
fn scans_between_writes_agree_with_a_map() {
    std::thread::scope(|s| {
        for seed in 0..6 {
            s.spawn(move || {
                let mut r = Rng(seed << 40);
                let db = open([1, 4, 16][seed as usize % 3]);
                let mut want = Map::new();
                let key = |r: &mut Rng| match r.below(3) {
                    0 => format!("sessions/{:05}", r.below(6000)).into_bytes(),
                    1 => format!("messages/{:05}", r.below(6000)).into_bytes(),
                    _ => (r.below(6000) as u32).wrapping_mul(0x9e37_79b9).to_be_bytes().to_vec(),
                };
                for round in 0..400usize {
                    // Often one, so that most scans follow a single write.
                    for i in 0..[1, 1, 1, 150][r.below(4)] {
                        let (k, v) = (key(&mut r), format!("{round}-{i}").into_bytes());
                        db.put(&k, &v).unwrap();
                        want.insert(k, v);
                    }
                    if r.below(2) == 0 {
                        // Mostly a key that exists.
                        let k = key(&mut r);
                        let k = want.range(k.clone()..).next().map_or(k, |(k, _)| k.clone());
                        db.delete(&k).unwrap();
                        want.remove(&k);
                    }
                    if r.below(25) == 0 {
                        assert!(db.compact().lthash_verified);
                    }
                    let (a, b) = (key(&mut r), key(&mut r));
                    check_scan(&db, &want, &a, None, LIMITS[r.below(LIMITS.len())]);
                    check_scan(&db, &want, &a, Some(&b), LIMITS[r.below(LIMITS.len())]);
                }
                for limit in LIMITS {
                    check_scan(&db, &want, &[], None, limit);
                }
            });
        }
    });
}

/// If one shard has nearly all keys of a range, a scan must keep going back to it.
#[test]
fn scans_of_unevenly_spread_keys_are_complete() {
    let db = open(4);
    let mut want = Map::new();
    // 4 lanes make 16 shards, picked by the low bits of the hash.
    let mut one_shard = (0u32..).map(|i| format!("k{i:08}").into_bytes()).filter(|k| hash_key_64(k) % 16 == 3);
    for k in one_shard.by_ref().take(5000) {
        want.insert(k, b"crowded".to_vec());
    }
    for i in 0..40u32 {
        want.insert(format!("k{:08}+", i * 1999).into_bytes(), b"rare".to_vec());
    }
    for (k, v) in &want {
        db.put(k, v).unwrap();
    }
    for compacted in [false, true] {
        if compacted {
            assert!(db.compact().lthash_verified);
        }
        for limit in LIMITS {
            check_scan(&db, &want, &[], None, limit);
            check_scan(&db, &want, b"k00009", Some(b"k00055"), limit);
        }
    }
}

/// A scan takes several looks at a shard. Whatever happens in between, it has all keys that
/// were there before it began and stay, once and in order.
#[test]
fn scans_during_writes_and_compactions_miss_nothing() {
    let db = open(4);
    let stays = |i: u32| format!("k{i:06}").into_bytes();
    for i in 0..20_000 {
        db.put(&stays(i), b"v").unwrap();
    }
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for i in (0..).take_while(|_| !done.load(Acquire)) {
                let other = [&stays(i * 7 % 20_000)[..], b"-"].concat();
                db.put(&other, b"w").unwrap();
                db.put(&stays(i * 13 % 20_000), b"over").unwrap();
                if i % 64 == 0 {
                    db.delete(&other).unwrap();
                }
            }
        });
        s.spawn(|| {
            while !done.load(Acquire) {
                assert!(db.compact().lthash_verified);
            }
        });
        for round in 0..30 {
            let limit = [usize::MAX, 9000][round % 2];
            let got = db.scan(b"", None, limit);
            assert!(got.is_sorted_by(|a, b| a.0 < b.0));
            let old: Vec<_> = got.iter().filter(|(k, _)| k.len() == 7).map(|(k, _)| k.clone()).collect();
            assert!(old.iter().cloned().eq((0..old.len() as u32).map(stays)));
            assert!(limit != usize::MAX || old.len() == 20_000, "{}", old.len());
        }
        done.store(true, Release);
    });
}

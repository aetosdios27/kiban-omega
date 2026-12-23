//! Reads, writes, epochs, table replacement and memory.
mod common;
use common::*;
use kiban_pocket::hash::{mix, unmix};
use kiban_pocket::{Config, Engine, Error, MAX_BLOCK, Op};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

#[test]
fn every_length_of_key_and_value() {
    let d = Dir::new("lengths");
    let mut keys: Vec<Vec<u8>> = Vec::new();
    for n in [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 1024, 5000] {
        // All NUL (told apart by nothing but length), all 0xFF, and a counter.
        keys.push(vec![0; n]);
        if n > 0 {
            keys.push(vec![255; n]);
            keys.push((0..n).map(|i| (i as u8).wrapping_add(1)).collect());
        }
    }
    keys.extend(["é", "ключ", "鍵の名前", "🔑🔑🔑", "a\0b", "a\0b\0\0\0\0\0\0c"].map(|s| s.as_bytes().to_vec()));
    let vals: Vec<Vec<u8>> =
        [0, 1, 7, 8, 9, 63, 64, 65, 4096, 100_000].iter().map(|&n| (0..n).map(|i| (i * 7 + n) as u8).collect()).collect();
    let mut want = BTreeMap::new();
    let eng = Engine::open(small(&d.0)).unwrap();
    let mut s = eng.session();
    assert!(keys.iter().all(|k| s.get(k).is_none()));
    // Every value over every other value of every key.
    for round in 0..vals.len() * 2 {
        for (i, k) in keys.iter().enumerate() {
            let v = &vals[(i + round * (1 + i % 3)) % vals.len()];
            let had = s.put(k, v).unwrap().old.1 != 0;
            assert_eq!(had, want.insert(k.clone(), v.clone()).is_some());
        }
        for k in &keys {
            assert_eq!(s.get(k).as_ref(), want.get(k));
        }
        for k in keys.iter().skip(round).step_by(5) {
            assert_eq!(s.delete(k).unwrap().epoch != 0, want.remove(k).is_some());
            assert_eq!(s.delete(k).unwrap().epoch, 0, "deleting twice is no write");
            assert_eq!(s.get(k), None);
        }
    }
    s.sync().unwrap();
    drop(s);
    same(&state(&eng), &want, "live");
    drop(eng);
    let eng = Engine::open(small(&d.0)).unwrap();
    same(&state(&eng), &want, "reopened");
    assert_eq!(eng.session().put(b"k", &vec![0; MAX_BLOCK + 1]), Err(Error::TooLarge));
}

#[test]
fn integer_calls_are_the_byte_calls() {
    let eng = Engine::open(Config { huge_pages: false, ..Config::default() }).unwrap();
    let mut s = eng.session();
    for i in 0..1000u64 {
        let (k, v) = (mix(i), mix(!i));
        s.put_u64(k, v).unwrap();
        assert_eq!(s.get(&k.to_le_bytes()).unwrap(), v.to_le_bytes());
        s.put(&k.to_le_bytes(), &i.to_le_bytes()).unwrap();
        assert_eq!(s.get_u64(k), Some(i));
        s.put(&k.to_le_bytes(), b"longer than eight").unwrap();
        assert_eq!(s.get_u64(k), None);
        assert_eq!(s.delete_u64(k).unwrap().old.1, 3);
        assert_eq!(s.get(&k.to_le_bytes()), None);
    }
    assert_eq!(eng.arena_used(), 64 << 10, "one chunk for the long values, none for the rest");
    assert_eq!((s.sync(), eng.wait_durable(1)), (Err(Error::Volatile), Err(Error::Volatile)));
}

/// 8-byte keys and values must not touch the arena at all.
#[test]
fn small_pairs_stay_in_the_pocket() {
    let eng = Engine::open(Config { huge_pages: false, ..Config::default() }).unwrap();
    let mut s = eng.session();
    for i in 0..100_000u64 {
        s.put_u64(i, i).unwrap();
        s.put(&(i as u32).to_le_bytes(), &i.to_le_bytes()[..(i % 9) as usize]).unwrap();
    }
    assert_eq!(eng.arena_used(), 0);
}

const ROUNDS: u64 = 16;
fn stress(name: &str, per: u64, edit: impl Fn(&mut Config)) -> kiban_pocket::Stats {
    let d = Dir::new(name);
    let mut cfg = small(&d.0);
    edit(&mut cfg);
    let eng = Engine::open(cfg.clone()).unwrap();
    // In rounds, each ending with a sync, for more epochs of more different sizes.
    let mut seen = Vec::new();
    for round in 1..=ROUNDS {
        seen.extend(hammer(&eng, 16, per / ROUNDS, 3000, per / ROUNDS, round));
        eng.wait_durable(eng.epoch()).unwrap();
    }
    eng.wait_durable(seen.iter().map(|x| x.s.epoch).max().unwrap()).unwrap();
    let st = eng.stats();
    assert_eq!(st.ops, seen.iter().filter(|x| x.s.epoch != 0).count() as u64);
    same(&state(&eng), &Oracle::new(&seen).last(), "live state");
    drop(eng);
    println!("{name}: {st:?}");
    assert!(check_epochs(&cfg, &seen) > 20);
    st
}
/// 16 threads overwrite, insert and delete keys of all kinds while the table is
/// replaced under them; every single epoch on disk must be an exact cut.
#[test]
fn stress_every_epoch_exact() {
    let st = stress("stress", 32_000, |_| ());
    assert!(st.resizes >= 1, "{st:?}");
}
#[test]
fn stress_plain_io() {
    stress("plain", 32_000, |c| (c.io_uring, c.direct_io) = (false, false));
}
/// Journals so small that writers constantly have to wait for the next epoch.
#[test]
fn stress_tiny_journals() {
    stress("tiny", 3200, |c| (c.journal_cap, c.interval) = (160, Duration::from_secs(10)));
}
/// Large epochs, encoded by several threads.
#[test]
fn stress_large_epochs() {
    let d = Dir::new("large");
    let cfg = Config { journal_cap: 1 << 16, pocket_bits: 16, ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    let mut seen = Vec::new();
    for round in 0..3 {
        // Mostly first touches, all in few epochs.
        let part: Vec<Seen> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..16u64)
                .map(|t| {
                    let eng = &eng;
                    sc.spawn(move || {
                        let (mut s, mut r) = (eng.session(), Rng(round << 8 | t));
                        let one = |i: u64| {
                            let (k, id) = (r.below(100_000), round << 56 | t << 40 | i << 4 | r.below(15));
                            Seen { key: k, s: s.put(&key(k), &content(id)).unwrap(), id }
                        };
                        (0..12_000).map(one).collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        seen.extend(part);
        eng.wait_durable(eng.epoch()).unwrap();
    }
    drop(eng);
    let found = kiban_pocket::log::recover(&d.0, 4).unwrap();
    assert!(found.epochs().iter().any(|e| e.2 > 40_000), "no large epoch: {:?}", found.epochs());
    drop(found);
    check_epochs(&cfg, &seen);
}

/// Replacing the table again and again, with writers, deleters and readers on it.
#[test]
fn growth_loses_nothing() {
    let d = Dir::new("growth");
    let cfg = Config { interval: Duration::from_millis(1), journal_cap: 1 << 14, ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    const FIXED: u64 = 5000;
    let mut s = eng.session();
    (0..FIXED).for_each(|k| assert!(s.put(&key(k), &content(k)).unwrap().epoch > 0));
    let stop = AtomicBool::new(false);
    std::thread::scope(|sc| {
        for t in 0..4u64 {
            // Readers of keys nobody writes: these must never be missing.
            let (eng, stop) = (&eng, &stop);
            sc.spawn(move || {
                let (mut s, mut r, mut b) = (eng.session(), Rng(t), Vec::new());
                while !stop.load(Relaxed) {
                    let k = r.below(FIXED);
                    assert!(s.get_into(&key(k), &mut b), "key {k} vanished");
                    assert_eq!(b, content(k));
                }
            });
        }
        let ws: Vec<_> = (0..12u64)
            .map(|t| {
                let eng = &eng;
                sc.spawn(move || {
                    let mut s = eng.session();
                    let id = |i: u64| 1 << 20 | t << 32 | i;
                    for i in 0..90_000 {
                        s.put(&key(id(i)), &i.to_le_bytes()).unwrap();
                        // Two of three go again, so tombstones pile up too.
                        if i % 3 != 0 {
                            s.delete(&key(id(i - i % 3 / 2))).unwrap();
                        }
                        let k = i / 2 / 3 * 3;
                        assert!(s.get(&key(id(k))).is_some(), "own write of {k} vanished at {i}");
                    }
                })
            })
            .collect();
        ws.into_iter().for_each(|w| w.join().unwrap());
        stop.store(true, Relaxed);
    });
    s.sync().unwrap();
    drop(s);
    let st = eng.stats();
    assert!(st.resizes >= 3 && eng.pocket_bits() >= 18, "{st:?}, bits {}", eng.pocket_bits());
    let live = state(&eng);
    assert_eq!(live.len() as u64, FIXED + 12 * (30_000 + 30_000));
    drop(eng);
    same(&state(&Engine::open(cfg).unwrap()), &live, "reopened");
}

/// A session may start at any point of a table replacement, and must know of it.
#[test]
fn sessions_opened_during_growth_see_everything() {
    let eng = Engine::open(Config { huge_pages: false, pocket_bits: 15, helpers: 1, ..Config::default() }).unwrap();
    let grown = AtomicBool::new(false);
    std::thread::scope(|sc| {
        let ws: Vec<_> = (0..8u64)
            .map(|t| {
                let (eng, grown) = (&eng, &grown);
                sc.spawn(move || {
                    let mut i = 0;
                    while !grown.load(Relaxed) {
                        // A new session for every few writes.
                        let mut s = eng.session();
                        for _ in 0..8 {
                            let k = t << 32 | i;
                            assert_eq!(s.put_u64(k, i).unwrap().old, (0, 0));
                            if i > 0 {
                                let r = Rng(i).below(i);
                                assert_eq!(s.put_u64(t << 32 | r, r).unwrap().old, (r, 1), "key {r} of {i} missing");
                            }
                            i += 1;
                        }
                        if i > 150_000 && eng.stats().resizes >= 3 {
                            grown.store(true, Relaxed);
                        }
                    }
                    i as usize
                })
            })
            .collect();
        let n: usize = ws.into_iter().map(|w| w.join().unwrap()).sum();
        assert_eq!((eng.len(), eng.session().iter_live().count()), (n, n));
    });
    assert!(eng.stats().resizes >= 3);
}

/// Ever new keys through a table that may not grow: only reclaiming tombstones can
/// make this work. The table holds 131072 slots, and millions go through.
#[test]
fn deleted_slots_come_back() {
    let d = Dir::new("tombstones");
    let cfg = Config { max_pocket_bits: 15, interval: Duration::from_millis(2), journal_cap: 1 << 14, ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    std::thread::scope(|sc| {
        for t in 0..8u64 {
            let eng = &eng;
            sc.spawn(move || {
                let mut s = eng.session();
                const KEEP: u64 = 500;
                for i in 0..250_000u64 {
                    let k = |i: u64| if t % 2 == 0 { (t << 40 | i).to_le_bytes().to_vec() } else { format!("thread{t}/key{i}").into_bytes() };
                    s.put(&k(i), &i.to_le_bytes()).unwrap();
                    if i >= KEEP {
                        assert!(s.delete(&k(i - KEEP)).unwrap().epoch > 0, "key {} was lost", i - KEEP);
                    }
                }
            });
        }
    });
    let st = eng.stats();
    assert_eq!((eng.len(), eng.pocket_bits()), (8 * 500, 15));
    assert!(st.resizes >= 2_000_000 / 131_072, "{st:?}");
    // 1M records of 48 bytes went through.
    assert!(eng.arena_used() < 24 << 20, "records are not reclaimed: {}", eng.arena_used());
    let live = state(&eng);
    drop(eng);
    same(&state(&Engine::open(cfg).unwrap()), &live, "reopened");
}

/// Gigabytes of overwritten values through a few megabytes of memory.
#[test]
fn overwritten_values_are_freed() {
    fn resident() -> u64 {
        let s = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap();
        let l = s.lines().find(|l| l.starts_with("Rss:")).unwrap();
        l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() << 10
    }
    let eng = Engine::open(Config { huge_pages: false, retire_cap: 4 << 20, ..Config::default() }).unwrap();
    let mut marks = Vec::new();
    for _ in 0..4 {
        std::thread::scope(|sc| {
            for t in 0..8u64 {
                let eng = &eng;
                sc.spawn(move || {
                    let (mut s, mut r) = (eng.session(), Rng(t));
                    let v = vec![t as u8; 4096];
                    for _ in 0..60_000 {
                        // Half under 8-byte keys, half as records of long keys.
                        let k = r.below(2000);
                        let long = [&k.to_le_bytes()[..], b"/record"].concat();
                        s.put(if k % 2 == 0 { &long[..8] } else { &long }, &v).unwrap();
                    }
                });
            }
        });
        marks.push((eng.arena_used(), resident()));
    }
    println!("(arena, resident) after each 2 GB: {marks:?}");
    // 8 MB are live, and each of 8 sessions may have 4 MB waiting and some in stock.
    assert!(marks[3].0 < 100 << 20, "{marks:?}");
    assert!(marks[3].0 <= marks[1].0 + (8 << 20), "still growing: {marks:?}");
}

/// One thread only allocates, the other only frees: blocks must find their way back.
#[test]
fn frees_reach_other_sessions() {
    let eng = Engine::open(Config { huge_pages: false, retire_cap: 4 << 20, ..Config::default() }).unwrap();
    let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(1000);
    std::thread::scope(|sc| {
        let eng = &eng;
        sc.spawn(move || {
            let mut s = eng.session();
            for i in 0..400_000u64 {
                s.put(&i.to_le_bytes(), &[i as u8; 2000]).unwrap();
                tx.send(i).unwrap();
            }
        });
        let mut s = eng.session();
        rx.iter().for_each(|i| assert!(s.delete(&i.to_le_bytes()).unwrap().epoch > 0));
    });
    assert!(eng.is_empty());
    assert!(eng.arena_used() < 64 << 20, "800 MB went through, {} MB kept", eng.arena_used() >> 20);
}

/// Epoch tags here have a period of 14. Touch a key, leave it exactly n periods,
/// touch it again: if its stale tag survived, the write would look like a repeat
/// touch and its key would never reach the log.
#[test]
fn stale_epoch_tags_never_alias() {
    const PERIOD: u64 = 14;
    let d = Dir::new("alias");
    let cfg = Config { interval: Duration::from_secs(10), ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    let mut s = eng.session();
    let (mut seen, mut id) = (Vec::new(), 0);
    // Group g is rewritten g+1 whole periods after its last write; key 9999 only
    // keeps epochs turning.
    let (mut last, mut exact) = ([0u64; 4], [0; 4]);
    while eng.epoch() < PERIOD * 24 {
        let e = eng.epoch();
        for g in 0..4u64 {
            let l = &mut last[g as usize];
            if *l != 0 && e - *l < PERIOD * (g + 1) {
                continue;
            }
            for k in g * 1000..g * 1000 + 300 {
                id += 1;
                seen.push(Seen { key: k, s: s.put(&key(k), &content(id)).unwrap(), id });
            }
            let now = seen.last().unwrap().s.epoch;
            exact[g as usize] += (now - *l == PERIOD * (g + 1)) as u32;
            *l = now;
        }
        id += 1;
        seen.push(Seen { key: 9999, s: s.put(&key(9999), &content(id)).unwrap(), id });
        s.sync().unwrap();
    }
    assert!(exact.iter().all(|&n| n >= 2), "must hit whole periods exactly: {exact:?}");
    assert!(eng.stats().scrubbed > 0);
    drop(s);
    drop(eng);
    check_epochs(&cfg, &seen);
}

/// Batches must equal the same operations done one at a time, for both value kinds,
/// while other threads flip epochs, fight over slots, and make the table grow.
#[test]
fn batches_match_a_model() {
    fn run<const L: usize>(durable: bool) {
        let d = Dir::new(&format!("batch{L}{durable}"));
        let cfg = Config { path: durable.then(|| d.0.clone()), ..small(&d.0) };
        let eng = Engine::open(cfg.clone()).unwrap();
        let models: Vec<BTreeMap<u64, [u8; L]>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..8u64)
                .map(|t| {
                    let eng = &eng;
                    sc.spawn(move || {
                        let (mut s, mut r, mut m) = (eng.session(), Rng(t), BTreeMap::new());
                        for i in 0..12_000u64 {
                            let mut ops: Vec<Op<L>> = (0..1 + r.below(40))
                                .map(|j| {
                                    let key = if r.below(4) == 0 { r.below(80_000) } else { r.skewed(300) } * 8 + t;
                                    let val = std::array::from_fn(|b| (mix(t << 40 | i << 8 | j) >> (b % 8 * 8)) as u8);
                                    match r.below(5) {
                                        0..=1 => Op::Get { key, out: [0; L], hit: false },
                                        2..=3 => Op::Put { key, val },
                                        _ => Op::Delete { key },
                                    }
                                })
                                .collect();
                            s.batch(&mut ops).unwrap();
                            for o in &ops {
                                match o {
                                    Op::Get { key, out, hit } => assert_eq!(hit.then_some(out), m.get(key)),
                                    Op::Put { key, val } => drop(m.insert(*key, *val)),
                                    Op::Delete { key } => drop(m.remove(key)),
                                }
                            }
                            if r.below(50) == 0 {
                                eng.seal();
                            }
                        }
                        m
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(eng.stats().resizes > 0);
        let want = models.iter().flatten().map(|(k, v)| (k.to_le_bytes().to_vec(), v.to_vec())).collect();
        same(&state(&eng), &want, "live");
        drop(eng);
        if durable {
            same(&state(&Engine::open(cfg).unwrap()), &want, "reopened");
        }
    }
    for durable in [false, true] {
        run::<8>(durable);
        run::<64>(durable);
    }
}

/// If a batch reads a value committed in epoch e, its later writes are in e or
/// after. Otherwise a crash could keep the effect and lose the cause.
#[test]
fn batch_writes_never_commit_before_what_they_read() {
    let d = Dir::new("causal");
    let eng = Engine::open(Config { interval: Duration::from_micros(20), ..small(&d.0) }).unwrap();
    let (enough, stop) = (AtomicBool::new(false), AtomicBool::new(false));
    let (wrote, saw) = std::thread::scope(|sc| {
        let w = sc.spawn(|| {
            let mut s = eng.session();
            let go = |i: &u64| *i < 500_000 || !enough.load(Relaxed);
            (0..).take_while(go).map(|i| s.put_u64(1, i).unwrap().epoch).collect::<Vec<u64>>()
        });
        sc.spawn(|| {
            while !stop.load(Relaxed) {
                eng.seal();
                std::hint::spin_loop();
            }
        });
        let mut s = eng.session();
        let mut saw = Vec::new();
        while !w.is_finished() {
            let mut b = [Op::<8>::Get { key: 1, out: [0; 8], hit: false }; 16];
            b[15] = Op::Put { key: 2, val: [1; 8] };
            s.batch(&mut b).unwrap();
            if let Op::Get { out, hit: true, .. } = b[14] {
                saw.push((u64::from_le_bytes(out), s.last_write()));
            }
            enough.store(saw.len() > 20_000, Relaxed);
        }
        stop.store(true, Relaxed);
        (w.join().unwrap(), saw)
    });
    assert!(saw.len() > 20_000);
    for (v, e) in saw {
        assert!(wrote[v as usize] <= e, "wrote in epoch {e} after reading epoch {}", wrote[v as usize]);
    }
}

/// Readers must never see a block that was reused under them, also while the table is
/// being replaced.
#[test]
fn readers_never_see_recycled_blocks() {
    let eng = Engine::open(Config { huge_pages: false, pocket_bits: 15, max_pocket_bits: 15, seed: Some(SEED), interval: Duration::from_micros(200), ..Config::default() }).unwrap();
    let reads = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    // Long keys, half of them hash twins of the other half.
    let k = |i: u64| key(i / 2 * 10 + 8 + i % 2);
    std::thread::scope(|sc| {
        // Constant churn, so that the table is replaced all the time.
        sc.spawn(|| {
            let mut s = eng.session();
            for i in 1u64.. {
                if done.load(Relaxed) {
                    break;
                }
                s.put_u64(i, i).unwrap();
                s.delete_u64(i - 1).unwrap();
            }
        });
        let ws: Vec<_> = (0..8u64)
            .map(|t| {
                let (eng, reads) = (&eng, &reads);
                sc.spawn(move || {
                    let (mut s, mut r, mut buf) = (eng.session(), Rng(t), Vec::new());
                    let t0 = Instant::now();
                    for n in 0u64.. {
                        let few = eng.stats().resizes <= 10 && t0.elapsed().as_secs() < 20;
                        if n >= 400_000 && !few {
                            break;
                        }
                        let i = r.below(16);
                        if t < 4 {
                            let w = mix(i << 32 | r.below(1000)).to_le_bytes();
                            s.put(&k(i), &w.repeat(8)).unwrap();
                        } else if s.get_into(&k(i), &mut buf) {
                            let w = &buf[..8];
                            assert!(buf.len() == 64 && buf.chunks(8).all(|c| c == w), "torn value");
                            let u = unmix(u64::from_le_bytes(w.try_into().unwrap()));
                            assert!(u >> 32 == i && (u as u32) < 1000, "foreign value");
                            reads.fetch_add(1, Relaxed);
                        }
                    }
                })
            })
            .collect();
        ws.into_iter().for_each(|w| w.join().unwrap());
        done.store(true, Relaxed);
    });
    let st = eng.stats();
    assert!(reads.load(Relaxed) > 1000 && st.resizes > 10, "{st:?}");
}

#[test]
fn a_full_table_is_an_error_not_a_hang() {
    let d = Dir::new("full");
    let cfg = Config { max_pocket_bits: 15, interval: Duration::from_millis(1), ..small(&d.0) };
    let eng = Engine::open(cfg.clone()).unwrap();
    let mut s = eng.session();
    // One home pocket: 128 probe pockets hold 512 keys. Growing cannot help these.
    let k = |i: u64| unmix(77 << 40 | i) ^ SEED;
    for i in 0..512 {
        s.put_u64(k(i), i).unwrap();
    }
    assert_eq!(s.put_u64(k(512), 0), Err(Error::Full));
    assert!((0..512).all(|i| s.get_u64(k(i)) == Some(i)) && s.get_u64(k(512)).is_none());
    (0..512).for_each(|i| assert!(s.delete_u64(k(i)).unwrap().epoch > 0));
    // Now the run is full of dead keys, in an almost empty table of the largest size.
    (512..1024).for_each(|i| assert!(s.put_u64(k(i), i).unwrap().epoch > 0));
    assert_eq!(s.put_u64(k(1024), 0), Err(Error::Full));
    s.sync().unwrap();
    (512..1024).for_each(|i| assert!(s.delete_u64(k(i)).unwrap().epoch > 0));
    drop(s);
    drop(eng);
    let eng = Engine::open(cfg.clone()).unwrap();
    assert!(eng.is_empty());
    let mut s = eng.session();
    // Up to the limit, then errors, then room again after deletes.
    let n = (0..).find(|&i| s.put(&key(i), b"x").is_err()).unwrap();
    assert!((100_000..131_072).contains(&n), "{n}");
    assert_eq!(s.put(&key(n), b"x"), Err(Error::Full));
    s.put(&key(3), b"overwriting still works").unwrap();
    (0..n / 2).for_each(|i| assert!(s.delete(&key(i)).unwrap().epoch > 0));
    (n..n + n / 4).for_each(|i| assert!(s.put(&key(i), b"y").is_ok(), "{i}"));
    let mut o = [Op::<8>::Get { key: 0, out: [0; 8], hit: false }];
    s.put_u64(0, 1).unwrap();
    s.batch(&mut o).unwrap();
    s.put(&[0; 8], b"another length").unwrap();
    assert_eq!(s.batch(&mut o), Err(Error::Shape));
    s.sync().unwrap();
    assert!(Engine::open(cfg).is_err(), "two engines on one store");
}

#[test]
fn a_full_arena_is_an_error_not_a_hang() {
    let eng = Engine::open(Config { arena_bytes: 8 << 20, huge_pages: false, ..Config::default() }).unwrap();
    let mut s = eng.session();
    let n = (0..10_000u64).find(|i| s.put(&i.to_le_bytes(), &[1; 4000]).is_err()).unwrap();
    assert!((1000..2100).contains(&n), "{n}");
    assert_eq!(s.get(&(n - 1).to_le_bytes()).unwrap(), [1; 4000]);
    (0..n).for_each(|i| assert!(s.delete(&i.to_le_bytes()).unwrap().epoch > 0));
    // Everything is dead now, so the same amount fits again.
    (0..n).for_each(|i| assert!(s.put(&i.to_le_bytes(), &[2; 4000]).is_ok(), "{i} of {n}"));
}

/// Buried keys: absent to readers, known to a colder tier, and all that across table
/// replacements, the log, a checkpoint and overwrites.
#[test]
fn buried_is_not_absent() {
    use kiban_pocket::{Batch, Found};
    let d = Dir::new("buried");
    let cfg = small(&d.0);
    let want = |i: u64| match i % 5 {
        0 | 1 => Found::Buried,
        2 => Found::Absent,
        _ => Found::Live,
    };
    let n = 200_000u64; // several table sizes
    for round in 0..4 {
        let eng = Engine::open(cfg.clone()).unwrap();
        let mut s = eng.session();
        if round == 0 {
            for i in 0..n {
                let k = key(i);
                if i % 5 != 0 {
                    s.put(&k, &content(i)).unwrap();
                }
                match want(i) {
                    Found::Buried => drop(s.bury(&k).unwrap()),
                    Found::Absent => drop(s.delete(&k).unwrap()),
                    Found::Live => {}
                }
            }
            s.sync().unwrap();
        }
        let keys: Vec<_> = (0..n).map(key).collect();
        let (mut out, mut b) = (Vec::new(), Batch::default());
        s.find_batch(&keys, &mut b);
        for i in 0..n {
            let live = (want(i) == Found::Live).then(|| content(i));
            assert_eq!(s.find_into(&keys[i as usize], &mut out), want(i), "round {round} key {i}");
            assert_eq!(b.found(i as usize), want(i));
            assert_eq!(b.get(i as usize), live.as_deref());
            assert_eq!(s.get(&keys[i as usize]), live);
        }
        assert_eq!(s.iter_live().count() as u64, n / 5 * 2);
        assert_eq!(s.collect_if(|_| true).iter().filter(|e| e.1.is_none()).count() as u64, n / 5 * 2);
        if round == 1 {
            eng.checkpoint().unwrap();
        }
        if round == 3 {
            // A value never passes for buried, nor the other way round.
            assert!(!s.forget_if(&key(0), Some(b"")).unwrap() && !s.forget_if(&key(4), None).unwrap());
            for i in (0..n).filter(|&i| want(i) == Found::Buried) {
                assert!(s.forget_if(&keys[i as usize], None).unwrap(), "{i}");
            }
            assert_eq!((eng.len() as u64, s.collect_if(|_| true).len() as u64), (n / 5 * 2, n / 5 * 2));
            for k in &keys {
                s.delete(k).unwrap();
            }
            assert_eq!((eng.len(), eng.arena_live()), (0, 0));
            assert!(eng.arena_dead() > 0);
            let t0 = std::time::Instant::now();
            while eng.arena_dead() > 0 {
                eng.sweep();
                std::thread::sleep(Duration::from_millis(1));
                assert!(t0.elapsed().as_secs() < 10);
            }
        }
    }
}

/// Drains that stop half-way must not leave a part of the table so full that its keys do
/// not fit the next one: here half of all slots are always in use, and tables are replaced
/// again and again as the drained keys leave dead slots behind.
#[test]
fn drains_leave_no_crowded_corner() {
    let eng = Engine::open(Config { interval: Duration::from_millis(1), ..Default::default() }).unwrap();
    let (mut s, mut at) = (eng.session(), kiban_pocket::Cursor::in_turns());
    let most = 4 << eng.pocket_bits() >> 1;
    for i in 0..40 * most as u64 {
        s.put_u64(i, i).unwrap();
        if i % 1024 == 0 && eng.len() > most * 9 / 10 {
            while eng.len() > most * 7 / 10 {
                let batch = kiban_pocket::BatchSize { entries: 4096, bytes: 1 << 20, least: 0 };
                s.drain(&mut at, 0, batch, |_| true, || eng.len() > most * 7 / 10, |_| Ok(())).unwrap();
            }
        }
    }
    assert!(eng.stats().resizes > 10);
    assert_eq!(eng.pocket_bits(), 16, "the table grew");
}

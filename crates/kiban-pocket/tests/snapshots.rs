//! Reading or emptying the whole engine while it is being written.
mod common;
use common::*;
use kiban_pocket::{Config, Engine, Session};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, AtomicU64, Ordering::*};
use std::time::Duration;

type Map = BTreeMap<Vec<u8>, Vec<u8>>;

/// Every export must be the exact state at the end of the epoch it names.
#[test]
fn exports_are_exact_epochs() {
    let d = Dir::new("export");
    // Little memory for the export to fall behind.
    let eng = Engine::open(Config { queue_bytes: 4 << 20, ..small(&d.0) }).unwrap();
    let (done, exports) = (AtomicBool::new(false), AtomicU64::new(0));
    let (seen, got) = std::thread::scope(|sc| {
        let x = sc.spawn(|| {
            let mut got = Vec::new();
            let mut s = eng.session();
            while !done.load(Relaxed) {
                let mut m = Map::new();
                let e = s.export(|k, v| {
                    match v {
                        Some(v) => m.insert(k.to_vec(), v.to_vec()),
                        None => m.remove(k),
                    };
                    Ok(())
                });
                got.push((e.unwrap(), m));
                exports.fetch_add(1, Relaxed);
            }
            got
        });
        let mut seen = Vec::new();
        for round in 0..6 {
            seen.extend(hammer(&eng, 14, 8000, 3000, 8000, round));
        }
        for round in 6..100 {
            if exports.load(Relaxed) < 6 {
                seen.extend(hammer(&eng, 2, 20_000, 3000, 0, round));
            }
        }
        done.store(true, Relaxed);
        (seen, x.join().unwrap())
    });
    assert!(got.len() >= 5 && eng.stats().resizes > 0, "{} exports, {:?}", got.len(), eng.stats());
    let oracle = Oracle::new(&seen);
    for (e, m) in &got {
        same(m, &oracle.at(*e), &format!("export of epoch {e}"));
    }
    // An export that fails half-way must not keep the next one from running.
    let mut s = eng.session();
    assert!(s.export(|_, _| Err(std::io::Error::other("sink"))).is_err());
    assert!(s.export(|_, _| Ok(())).is_ok());
    println!("{} exports", got.len());
}

/// `iter_live` returns each key that exists throughout exactly once, also when the
/// table is replaced in the middle.
#[test]
fn iteration_survives_growth() {
    let eng = Engine::open(Config { huge_pages: false, pocket_bits: 15, interval: Duration::from_micros(200), ..Config::default() }).unwrap();
    const FIXED: u64 = 20_000;
    let mut s = eng.session();
    (0..FIXED).for_each(|i| assert!(s.put(&key(i), &content(i)).is_ok()));
    let fixed: HashMap<_, _> = (0..FIXED).map(|i| (key(i), i)).collect();
    let done = AtomicBool::new(false);
    let (mut scans, mut crossed) = (0, 0);
    std::thread::scope(|sc| {
        let ws: Vec<_> = (0..6u64)
            .map(|t| {
                let eng = &eng;
                sc.spawn(move || {
                    let mut s = eng.session();
                    for i in 0..400_000u64 {
                        let k = |i: u64| key((t + 1) << 32 | i);
                        s.put(&k(i), &content(i)).unwrap();
                        if i % 2 == 0 && i > 1000 {
                            s.delete(&k(i - 1000)).unwrap();
                        }
                    }
                })
            })
            .collect();
        sc.spawn(|| {
            ws.into_iter().for_each(|w| w.join().unwrap());
            done.store(true, Relaxed);
        });
        while !done.load(Relaxed) {
            let (before, mut n, mut seen) = (eng.stats().resizes, 0, vec![false; FIXED as usize]);
            for (k, v) in s.iter_live() {
                if let Some(&i) = fixed.get(&k) {
                    assert!(!std::mem::replace(&mut seen[i as usize], true), "key {i} came twice");
                    assert_eq!(v, content(i));
                    n += 1;
                }
            }
            assert_eq!(n, FIXED);
            scans += 1;
            crossed += (eng.stats().resizes > before) as u32;
        }
    });
    println!("{scans} scans, {crossed} across a replacement");
    assert!(crossed > 0, "{scans} scans");
}

const GONE: &[u8] = b"\0deleted\0";

/// Draining into a colder store under constant writes: hot over cold must be what was
/// written, and the engine must end up empty.
#[test]
fn draining_loses_nothing() {
    for durable in [true, false] {
        let d = Dir::new(&format!("drain{durable}"));
        let eng = Engine::open(Config { path: durable.then(|| d.0.clone()), ..small(&d.0) }).unwrap();
        let cold = Mutex::new(Map::new());
        let drain = |s: &mut Session, idle| {
            s.drain_cold_epoch(idle, |pairs| {
                cold.lock().unwrap().extend(pairs.iter().cloned());
                Ok(())
            })
            .unwrap()
        };
        let look = |s: &mut Session, k: &[u8]| s.get(k).or_else(|| cold.lock().unwrap().get(k).cloned()).filter(|v| v != GONE);
        let done = AtomicBool::new(false);
        let drained = AtomicUsize::new(0);
        let models = std::thread::scope(|sc| {
            sc.spawn(|| {
                let mut s = eng.session();
                while !done.load(Relaxed) {
                    drained.fetch_add(drain(&mut s, 2) as usize, Relaxed);
                }
            });
            let hs: Vec<_> = (0..8u64)
                .map(|t| {
                    let (eng, look, drained) = (&eng, &look, &drained);
                    sc.spawn(move || {
                        let (mut s, mut r, mut m) = (eng.session(), Rng(t), Map::new());
                        // On a busy machine the drain may get its turn late: keep writing until it did.
                        for i in 0..4_000_000u64 {
                            if i >= 40_000 && drained.load(Relaxed) > 10_000 {
                                break;
                            }
                            let k = key(t << 32 | r.skewed(5000));
                            match r.below(8) {
                                0..=3 => {
                                    let v = content(t << 40 | i);
                                    s.put(&k, &v).unwrap();
                                    m.insert(k, v);
                                }
                                4 => {
                                    s.put(&k, GONE).unwrap();
                                    m.remove(&k);
                                }
                                _ => assert_eq!(look(&mut s, &k).as_ref(), m.get(&k)),
                            }
                        }
                        m
                    })
                })
                .collect();
            let models: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
            done.store(true, Relaxed);
            models
        });
        let drained = drained.into_inner();
        assert!(drained > 10_000, "only {drained} drained");
        let mut s = eng.session();
        let want: Map = models.into_iter().flatten().collect();
        drain(&mut s, 0);
        assert!(eng.is_empty(), "{} left", eng.len());
        let got = cold.lock().unwrap().iter().filter(|x| *x.1 != GONE).map(|(k, v)| (k.clone(), v.clone())).collect();
        same(&got, &want, "cold store");
    }
}

/// Only keys that have rested are drained, and a failing sink costs nothing.
#[test]
fn draining_spares_the_hot_ones() {
    let d = Dir::new("spare");
    let eng = Engine::open(Config { pocket_bits: 18, interval: Duration::from_secs(10), ..small(&d.0) }).unwrap();
    let mut s = eng.session();
    let idle = eng.idle_horizon().min(6);
    assert!(idle >= 3, "{idle}");
    (0..2000).for_each(|i| assert!(s.put(&key(i), b"v").is_ok()));
    s.sync().unwrap();
    for _ in 0..idle + 1 {
        (0..500).for_each(|i| assert!(s.put(&key(i), b"w").is_ok()));
        s.sync().unwrap();
    }
    assert!(s.drain_cold_epoch(idle, |_| Err(std::io::Error::other("sink"))).is_err());
    assert_eq!(eng.len(), 2000);
    let mut out = Vec::new();
    let n = s.drain_cold_epoch(idle, |p| {
        let _: () = out.extend(p.iter().map(|x| x.0.clone()));
        Ok(())
    }).unwrap();
    out.sort();
    let mut want: Vec<_> = (500..2000).map(key).collect();
    want.sort();
    assert_eq!((n, eng.len()), (1500, 500));
    assert!(out == want);
}

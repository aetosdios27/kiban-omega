//! Keys in order: `Session::keys_from` against a model, and against writers.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod common;
use common::Rng;
use kiban_pocket::{Config, Engine, Found, Session};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::Duration;

fn engine() -> Engine {
    Engine::open(Config { pocket_bits: 4, interval: Duration::from_millis(1), ..Default::default() }).unwrap()
}
/// All keys in a range that exist, found `step` at a time.
fn range(s: &mut Session, start: &[u8], end: Option<&[u8]>, step: usize) -> Vec<Vec<u8>> {
    let (mut from, mut out, mut keys, mut v) = (start.to_vec(), Vec::new(), Vec::new(), Vec::new());
    loop {
        let all = s.keys_from(&from, end, step, &mut keys);
        assert!(keys.len() <= step && keys.is_sorted_by(|a, b| a < b));
        assert!(keys.iter().all(|k| *k >= from && end.is_none_or(|e| k.as_slice() < e)));
        out.extend(keys.iter().filter(|k| s.find_into(k, &mut v) != Found::Absent).cloned());
        if all {
            return out;
        }
        from = keys.last().unwrap().clone();
        from.push(0);
    }
}
/// Few distinct bytes and many lengths, so that prefixes and zeros at the end abound.
fn odd_key(r: &mut Rng) -> Vec<u8> {
    let n = r.below(14);
    (0..n).map(|_| [0, 0, 1, b'a', 255][r.below(5) as usize]).collect()
}

#[test]
fn agrees_with_a_sorted_set() {
    for seed in 0..20 {
        let eng = engine();
        let (mut s, mut r, mut want) = (eng.session(), Rng(seed), BTreeSet::new());
        for step in 0..4000 {
            let k = if step % 2 == 0 { odd_key(&mut r) } else { r.below(3000).to_be_bytes().to_vec() };
            match r.below(10) {
                0..5 => {
                    s.put(&k, &[7; 20][..r.below(20) as usize]).unwrap();
                    want.insert(k);
                }
                5 => {
                    s.bury(&k).unwrap();
                    want.insert(k);
                }
                6..9 => {
                    s.delete(&k).unwrap();
                    want.remove(&k);
                }
                _ => {
                    let (a, b) = (odd_key(&mut r), (r.below(3) > 0).then(|| odd_key(&mut r)));
                    let got = range(&mut s, &a, b.as_deref(), 1 + r.below(50) as usize);
                    let inside = |k: &&Vec<u8>| **k >= a && b.as_ref().is_none_or(|b| *k < b);
                    assert_eq!(got, want.iter().filter(inside).cloned().collect::<Vec<_>>(), "seed {seed} step {step}");
                }
            }
        }
        assert!(range(&mut s, b"", None, 1000).iter().eq(&want));
    }
}

/// Each writer adds its keys in turn and says how far it is; keys it said it had added
/// must be in any scan that begins later. It also removes and adds again others, and
/// overwrites keys another writer is just adding.
#[test]
fn scans_miss_nothing_while_writers_run() {
    let eng = engine();
    let (done, stop) = ([const { AtomicU64::new(0) }; 6], AtomicBool::new(false));
    let key = |t: u64, i: u64| {
        let mut k = (kiban_pocket::hash::mix(i) % 1000).to_be_bytes().to_vec();
        k.extend((i << 8 | t).to_be_bytes());
        k.truncate(if t.is_multiple_of(2) { 16 } else { 15 });
        k
    };
    let short = |t: u64, i: u64| (kiban_pocket::hash::mix(i << 8 | t)).to_be_bytes();
    std::thread::scope(|sc| {
        for t in 0..6u64 {
            let (eng, done, stop) = (&eng, &done, &stop);
            sc.spawn(move || {
                let mut s = eng.session();
                for i in 0..120_000 {
                    // Pairs of threads add the same keys, so one of them finds it there.
                    s.put_u64(u64::from_le_bytes(short(t / 2, i)), i).unwrap();
                    if i % 16 == 0 {
                        s.put(&key(t, i / 16), b"x").unwrap();
                    }
                    if i % 8 == 0 {
                        let k = [b"z", &(i % 5000).to_be_bytes()[..]].concat();
                        if i % 16 == 0 { s.put(&k, b"y").unwrap() } else { s.delete(&k).unwrap() };
                    }
                    done[t as usize].store(i + 1, Release);
                }
                stop.fetch_or(t == 0, Release);
            });
        }
        for _ in 0..3 {
            sc.spawn(|| {
                let (mut s, mut n) = (eng.session(), 0);
                while !stop.load(Acquire) || n < 3 {
                    let before: Vec<u64> = done.iter().map(|d| d.load(Acquire)).collect();
                    let got: BTreeSet<_> = range(&mut s, b"", None, 5000).into_iter().collect();
                    for t in 0..6 {
                        for i in (0..before[t as usize]).rev().take(20_000).chain((0..before[t as usize]).step_by(97)) {
                            assert!(got.contains(&short(t / 2, i)[..]), "key {i} of {t}, scan {n}");
                            assert!(i % 16 > 0 || got.contains(&key(t, i / 16)), "long key {i} of {t}, scan {n}");
                        }
                    }
                    n += 1;
                }
            });
        }
    });
    let mut s = eng.session();
    assert_eq!(range(&mut s, b"", None, 1 << 20).len(), eng.len());
}

/// What drains and deletes leave behind must not pile up.
#[test]
fn removed_keys_go_away() {
    let eng = engine();
    let mut s = eng.session();
    let mut keys = Vec::new();
    s.keys_from(b"", None, 1, &mut keys);
    for round in 0..40u64 {
        for i in 0..50_000u64 {
            s.put(&(round << 32 | i).to_be_bytes(), b"v").unwrap();
        }
        for i in 0..50_000u64 {
            s.delete(&(round << 32 | i).to_be_bytes()).unwrap();
        }
    }
    let t = std::time::Instant::now();
    loop {
        s.keys_from(b"", None, usize::MAX, &mut keys);
        if keys.len() < 400_000 {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(20), "{} keys left", keys.len());
        std::thread::sleep(Duration::from_millis(20));
    }
}

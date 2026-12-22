//! What the tests share. The oracle never looks at the engine's own bookkeeping: it
//! rebuilds every epoch's state from what each write *returned* (old state, new state,
//! epoch) and compares that with what comes off the disk.
#![allow(dead_code)]

use kiban_pocket::hash::mix;
use kiban_pocket::{Config, Engine, Session, Swapped, log};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::Duration;

pub struct Dir(pub PathBuf);
impl Dir {
    pub fn new(name: &str) -> Self {
        Self::under(&std::env::temp_dir(), name)
    }
    /// On the file system the project is on, rather than in memory.
    pub fn on_disk(name: &str) -> Self {
        Self::under(Path::new(env!("CARGO_TARGET_TMPDIR")), name)
    }
    fn under(base: &Path, name: &str) -> Self {
        let d = base.join(format!("kiban-pocket-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    pub fn files(&self) -> Vec<String> {
        let mut v: Vec<_> =
            std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
pub fn copy_dir(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().map(|e| e.unwrap()) {
        std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        mix(self.0)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// Heavily skewed towards 0 (roughly 1/x).
    pub fn skewed(&mut self, n: u64) -> u64 {
        let u = self.next() as f64 / u64::MAX as f64;
        ((n as f64).powf(u) as u64 - 1).min(n - 1)
    }
}

pub const SEED: u64 = 0x1234_5678_9abc_def1;
pub fn small(path: &Path) -> Config {
    Config {
        path: Some(path.into()),
        pocket_bits: 15,
        arena_bytes: 1 << 30,
        huge_pages: false,
        journal_cap: 4096,
        interval: Duration::from_micros(50),
        checkpoint_log_bytes: None,
        seed: Some(SEED),
        ..Config::default()
    }
}

/// The 16-byte key with the same 64-bit hash under [`SEED`]: `hash_long` multiplies
/// its two halves, so swapping the factors changes nothing.
pub fn twin(k: [u8; 16]) -> [u8; 16] {
    const C1: u64 = 0xbf58_476d_1ce4_e5b9;
    const C2: u64 = 0x94d0_49bb_1331_11eb;
    let r = (SEED ^ C1) as u128 * (16 ^ C2) as u128;
    let h = r as u64 ^ (r >> 64) as u64;
    let w = |i: usize| u64::from_le_bytes(k[i..i + 8].try_into().unwrap());
    let mut out = [0; 16];
    out[..8].copy_from_slice(&(w(8) ^ h ^ C1).to_le_bytes());
    out[8..].copy_from_slice(&(w(0) ^ C1 ^ h).to_le_bytes());
    out
}

/// Key number `i`: every length class, NUL bytes, UTF-8, and pairs of hash twins.
pub fn key(i: u64) -> Vec<u8> {
    let n = i / 10;
    match i % 10 {
        0..=2 => i.to_le_bytes().to_vec(),
        3 if n < 1 << 16 => (n as u16).to_be_bytes().to_vec(),
        3 => n.to_be_bytes()[1..].to_vec(),
        4 => [&[0, 255], &n.to_be_bytes()[1..]].concat(), // 9 bytes, with NULs
        5 => format!("schlüssel/名前/{n}").into_bytes(),
        6 => mix(n).to_le_bytes().repeat(8), // 64 bytes
        7 if n.is_multiple_of(8) => (0..128).flat_map(|j| mix(n << 8 | j).to_le_bytes()).collect(), // 1 KB
        7 => [&n.to_le_bytes()[..], &[1, 2]].concat(),
        k => {
            let mut a = [0; 16];
            a[..8].copy_from_slice(&n.to_le_bytes());
            if k == 8 { a.to_vec() } else { twin(a).to_vec() }
        }
    }
}
/// Content number `id`: 0 to 7, 8, 9 and more bytes, sometimes 4 KB. Contents of up to
/// 3 bytes repeat.
pub fn content(id: u64) -> Vec<u8> {
    let w = mix(id).to_le_bytes();
    match id % 16 {
        n @ 0..8 => w[..n as usize].to_vec(),
        8..=11 => w.to_vec(),
        12 => [&w[..], &[7]].concat(),
        13..=14 => w.repeat(2 + (id / 16 % 30) as usize),
        _ if (id / 16).is_multiple_of(32) => w.repeat(512),
        _ => w.repeat(8),
    }
}

/// A write as its caller saw it. `id` names the content.
#[derive(Clone, Copy)]
pub struct Seen {
    pub key: u64,
    pub s: Swapped,
    pub id: u64,
}

type St = (u64, u64);
/// Lifetimes `[from, to)` in epochs of every value each key ever had, with its content.
pub struct Oracle(HashMap<u64, Vec<(u64, u64, u64)>>);
impl Oracle {
    pub fn new(seen: &[Seen]) -> Self {
        type Ends = (Vec<(u64, u64)>, Vec<u64>);
        let mut nodes: HashMap<(u64, St), Ends> = HashMap::new();
        for x in seen.iter().filter(|x| x.s.epoch != 0) {
            if x.s.new.1 != 0 {
                nodes.entry((x.key, x.s.new)).or_default().0.push((x.s.epoch, x.id));
            }
            if x.s.old.1 != 0 {
                nodes.entry((x.key, x.s.old)).or_default().1.push(x.s.epoch);
            }
        }
        let mut lives: HashMap<u64, Vec<_>> = HashMap::new();
        for ((k, _), (mut born, mut died)) in nodes {
            // The same state can come back, but only after it has gone.
            born.sort();
            died.sort();
            assert!(born.len() == died.len() || born.len() == died.len() + 1, "value lost or invented");
            for (i, (b, id)) in born.into_iter().enumerate() {
                let d = died.get(i).copied().unwrap_or(u64::MAX);
                assert!(b <= d, "epoch order broken: born {b}, replaced {d}");
                if b < d {
                    lives.entry(k).or_default().push((b, d, id));
                }
            }
        }
        for v in lives.values_mut() {
            v.sort();
            assert!(v.windows(2).all(|w| w[0].1 <= w[1].0), "two values of one key in one state");
        }
        Self(lives)
    }
    /// `key bytes -> value bytes` at the end of epoch `e`.
    pub fn at(&self, e: u64) -> BTreeMap<Vec<u8>, Vec<u8>> {
        let live = |v: &Vec<(u64, u64, u64)>| v.iter().find(|l| l.0 <= e && e < l.1).map(|l| content(l.2));
        self.0.iter().filter_map(|(&k, v)| Some((key(k), live(v)?))).collect()
    }
    pub fn last(&self) -> BTreeMap<Vec<u8>, Vec<u8>> {
        self.at(u64::MAX - 1)
    }
}

/// Hammer one engine from many threads; returns what every write saw. Half the threads
/// also insert and delete `churn` keys each that nobody ever uses again.
pub fn hammer(eng: &Engine, threads: u64, per: u64, keys: u64, churn: u64, seed: u64) -> Vec<Seen> {
    let stop = AtomicBool::new(false);
    std::thread::scope(|sc| {
        let ws: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || {
                    let mut r = Rng(seed << 32 | t);
                    let mut s = eng.session();
                    let mut out = Vec::with_capacity(per as usize);
                    let mut put = |s: &mut Session, k: u64, id: u64, del: bool| {
                        let w = if del { s.delete(&key(k)) } else { s.put(&key(k), &content(id)) };
                        out.push(Seen { key: k, s: w.unwrap(), id });
                    };
                    let every = if t % 2 == 0 && churn > 0 { (per / churn).max(1) } else { u64::MAX };
                    for i in 0..per {
                        let k = if t % 4 < 2 { r.skewed(keys) } else { r.below(keys) };
                        let id = seed << 56 | t << 40 | (i + 1) << 5 | r.below(32);
                        match r.below(12) {
                            0..=7 => put(&mut s, k, id, false),
                            8..=9 => put(&mut s, k, id, true),
                            // Insert then delete, and delete then reinsert, back to back.
                            10 => [false, true].into_iter().for_each(|d| put(&mut s, k, id, d)),
                            _ => [true, false].into_iter().for_each(|d| put(&mut s, k, id, d)),
                        }
                        if i % every == 0 {
                            let base = seed << 48 | (t + 1) << 32;
                            put(&mut s, base + i, id, false);
                            if i / every >= 500 {
                                put(&mut s, base + i - 500 * every, id, true);
                            }
                        }
                        if r.below(400) == 0 {
                            eng.seal();
                        }
                    }
                    out
                })
            })
            .collect();
        // Extra epoch flips at random moments.
        let flip = sc.spawn(|| {
            let mut r = Rng(seed);
            while !stop.load(Relaxed) {
                eng.seal();
                std::thread::sleep(Duration::from_micros(r.below(120)));
            }
        });
        let out = ws.into_iter().flat_map(|w| w.join().unwrap()).collect();
        stop.store(true, Relaxed);
        flip.join().unwrap();
        out
    })
}

pub fn state(eng: &Engine) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut m = BTreeMap::new();
    for (k, v) in eng.session().iter_live() {
        assert!(m.insert(k, v).is_none(), "a key was returned twice");
    }
    assert_eq!(m.len(), eng.len());
    m
}

/// Maps are big; say where they differ instead of printing them.
#[track_caller]
pub fn same(got: &BTreeMap<Vec<u8>, Vec<u8>>, want: &BTreeMap<Vec<u8>, Vec<u8>>, what: &str) {
    if got == want {
        return;
    }
    let cut = |b: Option<&Vec<u8>>| b.map(|b| (b.len(), b[..b.len().min(24)].to_vec()));
    let keys = got.keys().chain(want.keys()).filter(|k| got.get(*k) != want.get(*k));
    let diff: Vec<_> = keys.take(5).map(|k| (cut(Some(k)), cut(got.get(k)), cut(want.get(k)))).collect();
    panic!("{what}: {} keys, wanted {}; (key, got, want): {diff:?}", got.len(), want.len());
}

/// Every epoch on disk against the oracle; then recovery. Only without checkpoints.
pub fn check_epochs(cfg: &Config, seen: &[Seen]) -> usize {
    let oracle = Oracle::new(seen);
    let found = log::recover(cfg.path.as_ref().unwrap(), 4).unwrap();
    assert!(!found.tail.torn && found.checkpoint.is_none());
    let mut st = BTreeMap::new();
    let mut now = 0;
    found
        .replay(|e, k, v| {
            if e != now {
                if now > 0 {
                    same(&st, &oracle.at(now), &format!("state after epoch {now}"));
                }
                now = e;
            }
            match v.to_vec() {
                Some(v) => st.insert(k.to_vec(), v),
                None => st.remove(&k.to_vec()),
            };
        })
        .unwrap();
    same(&st, &oracle.last(), "final state");
    let n = found.tail.epochs;
    drop(found);
    let eng = Engine::open(cfg.clone()).unwrap();
    same(&state(&eng), &st, "recovered state");
    assert_eq!(eng.recovered().epochs, n);
    n
}

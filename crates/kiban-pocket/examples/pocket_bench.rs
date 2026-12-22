//! Same key streams, mix and sampling as `target/ycsb/{faster_ycsb.cc,kiban_ycsb.rs}`.
//!
//! `ycsb <keys> <threads> <ops/thread> <stream> <write%> <warm s> <run s> <mode> <batch 1|16> <value 8|64>`
//! `lat <keys> <mode>`
//! `reopen <keys> <8|64>` (needs LOG): time to load a checkpoint, and a log without one
//! mode: off (memory only) | journal (needs LOG). Environment: LOG (directory of the
//! store), BITS (initial pockets, log2), MS (epoch interval), JCAP, HELPERS, CKPT
//! (checkpoint once the log has this many MB), SYNC (wait for durability every n
//! writes), and to switch things off: NOHUGE, NOURING, NODIRECT, COW.

use kiban_pocket::{Config, Engine, Op, Session, Stats};
use std::arch::x86_64::{__rdtscp, _mm_lfence, _rdtsc};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k).map_or(d, |v| v.parse().unwrap())
}
fn config(mode: &str) -> Config {
    let on = |k: &str| std::env::var_os(k).is_none();
    let c = Config::default();
    Config {
        path: match mode {
            "off" => None,
            "journal" => Some(std::env::var("LOG").expect("LOG").into()),
            _ => panic!("mode?"),
        },
        pocket_bits: env("BITS", 22) as u32,
        huge_pages: on("NOHUGE"),
        journal_cap: env("JCAP", 1 << 16) as usize,
        interval: Duration::from_millis(env("MS", 5)),
        helpers: env("HELPERS", c.helpers as u64) as usize,
        checkpoint_log_bytes: Some(env("CKPT", 4096) << 20),
        io_uring: on("NOURING"),
        direct_io: on("NODIRECT"),
        nocow: on("COW"),
        ..c
    }
}
fn pct(name: &str, v: &mut [u32], sub: u32, scale: f64) {
    if v.is_empty() {
        return;
    }
    v.sort_unstable();
    let p = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)].saturating_sub(sub) as f64 * scale;
    println!("{name} p50={:.0} p99={:.0} p99.9={:.0} max={:.0} ns", p(0.5), p(0.99), p(0.999), p(1.0));
}
/// The first 8 bytes always carry the key in their low 24 bits.
fn value<const L: usize>(id: u64, ver: u64) -> [u8; L] {
    let mut v = [b'm'; L];
    v[..8].copy_from_slice(&(ver << 24 | id).to_le_bytes());
    v
}

fn ycsb<const L: usize>(a: &[String]) {
    let n = |i: usize| a[i].parse::<f64>().unwrap();
    let (keys, threads, m, w, batch) = (n(0) as u64, n(1) as usize, n(2) as usize, n(4) as u32, n(8) as usize);
    let raw = std::fs::read(&a[3]).unwrap();
    let ops: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    assert!(ops.len() >= threads * m);
    drop(raw);
    let sync = env("SYNC", 0);
    let eng = Engine::open(config(&a[7])).unwrap();
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for t in 0..8 {
            let eng = &eng;
            s.spawn(move || {
                let mut s = eng.session();
                let ids: Vec<u64> = (t..keys).step_by(8).collect();
                for c in ids.chunks(16) {
                    let mut b: Vec<Op<L>> = c.iter().map(|&id| Op::Put { key: id, val: value(id, 0) }).collect();
                    s.batch(&mut b).unwrap();
                }
            });
        }
    });
    if a[7] != "off" {
        eng.wait_durable(eng.epoch()).unwrap();
    }
    println!("load={:.2}s", t0.elapsed().as_secs_f64());
    let (phase, total, all) = (AtomicU8::new(0), AtomicU64::new(0), Mutex::new((Vec::new(), Vec::new())));
    let (mut span, mut from, mut to) = (0.0, Stats::default(), Stats::default());
    std::thread::scope(|s| {
        for t in 0..threads {
            let (eng, ops, phase, total, all) = (&eng, &ops[t * m..(t + 1) * m], &phase, &total, &all);
            s.spawn(move || {
                let mut s = eng.session();
                let (mut r, mut q, mut done, mut on, mut unsynced) = (Vec::new(), Vec::new(), 0u64, false, 0u64);
                let mut b = [Op::Delete { key: 0 }; 16];
                let mut c = 0usize;
                loop {
                    if c.is_multiple_of(64) {
                        match phase.load(Relaxed) {
                            2 => break,
                            1 if !on => (on, done) = (true, 0),
                            _ => {}
                        }
                    }
                    let mut wrote = 0;
                    for (i, o) in b[..batch].iter_mut().enumerate() {
                        let x = ops[(c + i) % m];
                        let id = (x & 0xFF_FFFF) as u64;
                        *o = if (x >> 24) < w {
                            wrote += 1;
                            Op::Put { key: id, val: value(id, (c + i) as u64 & 0xFF_FFFF_FFFF) }
                        } else {
                            Op::Get { key: id, out: [0; L], hit: false }
                        };
                    }
                    // Batched: every op's latency is its whole batch's.
                    let timed = on && (c / batch).is_multiple_of(127);
                    let t0 = timed.then(Instant::now);
                    if batch == 1 && L == 8 { single(&mut s, &mut b[0]) } else { s.batch(&mut b[..batch]).unwrap() }
                    if let Some(t0) = t0 {
                        let ns = t0.elapsed().as_nanos().min(u32::MAX as u128) as u32;
                        for o in &b[..batch] {
                            if matches!(o, Op::Get { .. }) { r.push(ns) } else { q.push(ns) }
                        }
                    }
                    for o in &b[..batch] {
                        if let Op::Get { key, out, hit } = o {
                            assert!(*hit && u64::from_le_bytes(out[..8].try_into().unwrap()) & 0xFF_FFFF == *key);
                        }
                    }
                    c += batch;
                    done += batch as u64;
                    unsynced += wrote;
                    if sync > 0 && unsynced >= sync {
                        unsynced = 0;
                        s.sync().unwrap();
                    }
                }
                total.fetch_add(done, Relaxed);
                let mut g = all.lock().unwrap();
                g.0.extend(r);
                g.1.extend(q);
            });
        }
        std::thread::sleep(Duration::from_secs_f64(n(5)));
        phase.store(1, Relaxed);
        from = eng.stats();
        let t0 = Instant::now();
        std::thread::sleep(Duration::from_secs_f64(n(6)));
        phase.store(2, Relaxed);
        to = eng.stats();
        span = t0.elapsed().as_secs_f64();
    });
    println!("ops/s={:.0}", total.load(Relaxed) as f64 / span);
    let g = &mut *all.lock().unwrap();
    pct("read", &mut g.0, 0, 1.0);
    pct("write", &mut g.1, 0, 1.0);
    let d = |f: fn(&Stats) -> u64| (f(&to) - f(&from)) as f64;
    let (e, o) = (d(|s| s.epochs), d(|s| s.ops));
    if e > 0.0 {
        println!(
            "epochs/s={:.0} writes/key/epoch={:.2} logB/write={:.2} logMB/s={:.0} syncs/s={:.0} sync_ms={:.2} uring={}",
            e / span, o / d(|s| s.distinct), d(|s| s.log_bytes) / o,
            d(|s| s.log_bytes) / span / 1e6, d(|s| s.syncs) / span, d(|s| s.sync_ns) / d(|s| s.syncs).max(1.0) / 1e6,
            eng.uses_io_uring()
        );
        println!(
            "per epoch: distinct={:.0} gather_us={:.0} chase_us={:.0} checkpoints={}",
            d(|s| s.distinct) / e, d(|s| s.gather_ns) / e / 1e3, d(|s| s.chase_ns) / e / 1e3, d(|s| s.checkpoints)
        );
    }
    println!("bits={} resizes={} arenaMB={}", eng.pocket_bits(), to.resizes, eng.arena_used() >> 20);
    std::process::exit(0);
}
#[inline(always)]
fn single<const L: usize>(s: &mut Session, o: &mut Op<L>) {
    match o {
        Op::Get { key, out, hit } => {
            if let Some(v) = s.get_u64(*key) {
                *hit = true;
                out[..8].copy_from_slice(&v.to_le_bytes());
            }
        }
        Op::Put { key, val } => drop(s.put_u64(*key, u64::from_le_bytes(val[..8].try_into().unwrap())).unwrap().epoch),
        Op::Delete { key } => drop(s.delete_u64(*key).unwrap().epoch),
    }
}

#[inline(always)]
fn start() -> u64 {
    // SAFETY: SSE2 / RDTSC exist on every x86-64.
    unsafe {
        _mm_lfence();
        let t = _rdtsc();
        _mm_lfence();
        t
    }
}
#[inline(always)]
fn stop() -> u64 {
    // SAFETY: RDTSCP exists on every CPU with AVX2.
    unsafe {
        let t = __rdtscp(&mut 0);
        _mm_lfence();
        t
    }
}

/// One pinned thread, every operation fenced and timed; the cost of an empty
/// measurement is subtracted. The untimed average is printed beside it.
fn lat(a: &[String]) {
    let keys: u64 = a[0].parse().unwrap();
    let eng = Engine::open(config(&a[1])).unwrap();
    let mut s = eng.session();
    for id in 0..keys {
        s.put_u64(id, id).unwrap();
    }
    let (t0, c0) = (Instant::now(), start());
    std::thread::sleep(Duration::from_millis(200));
    let ns = t0.elapsed().as_nanos() as f64 / (stop() - c0) as f64;
    const N: usize = 2_000_000;
    let mut empty: Vec<u32> = (0..100_000).map(|_| (-(start() as i64) + stop() as i64) as u32).collect();
    empty.sort_unstable();
    let base = empty[empty.len() / 2];
    println!("empty measurement = {:.1} ns (subtracted)", base as f64 * ns);
    let mut x = 88172645463325252u64;
    let mut cold = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x as u128 * keys as u128) >> 64) as u64
    };
    let hot = {
        let mut i = 0u64;
        move || {
            i += 1;
            i % 16 * 1001 % keys
        }
    };
    let mut hot2 = hot;
    let mut hot = hot;
    let mut run = |name: &str, key: &mut dyn FnMut() -> u64, put: bool| {
        let ks: Vec<u64> = (0..N).map(|_| key()).collect();
        let mut v = Vec::with_capacity(N);
        let mut acc = 0;
        for (i, &k) in ks.iter().enumerate() {
            let t = start();
            if put { acc ^= s.put_u64(k, i as u64).unwrap().old.0 } else { acc ^= s.get_u64(k).unwrap() }
            v.push((stop() - t) as u32);
        }
        pct(name, &mut v, base, ns);
        let ks: Vec<u64> = (0..N).map(|_| key()).collect();
        let t = Instant::now();
        for (i, &k) in ks.iter().enumerate() {
            if put { acc ^= s.put_u64(k, i as u64).unwrap().old.0 } else { acc ^= s.get_u64(k).unwrap() }
        }
        let one = t.elapsed().as_nanos() as f64 / N as f64;
        let mut b: Vec<[Op<8>; 16]> = ks
            .as_chunks::<16>().0.iter()
            .map(|c| c.map(|key| if put { Op::Put { key, val: [7; 8] } } else { Op::Get { key, out: [0; 8], hit: false } }))
            .collect();
        let t = Instant::now();
        b.iter_mut().for_each(|b| s.batch(b).unwrap());
        println!("    untimed loop {one:.1} ns/op, batch-16 {:.1} ns/op", t.elapsed().as_nanos() as f64 / N as f64);
        std::hint::black_box((acc, &b));
    };
    run("hot put ", &mut hot2, true);
    run("hot get ", &mut hot, false);
    run("cold put", &mut cold, true);
    run("cold get", &mut cold, false);
}

fn reopen<const L: usize>(a: &[String]) {
    let keys: u64 = a[0].parse().unwrap();
    let fill = |eng: &Engine, ids: std::ops::Range<u64>, ver: u64| {
        let mut s = eng.session();
        for c in ids.collect::<Vec<_>>().chunks(16) {
            let mut b: Vec<Op<L>> = c.iter().map(|&key| Op::Put { key, val: value(key, ver) }).collect();
            s.batch(&mut b).unwrap();
        }
        s.sync().unwrap();
    };
    let open = |what: &str| {
        let t = Instant::now();
        let eng = Engine::open(config("journal")).unwrap();
        println!("{what}: opened {} keys in {:.0} ms, {:?} epochs replayed", eng.len(), t.elapsed().as_secs_f64() * 1e3, eng.recovered().epochs);
        eng
    };
    let eng = open("empty");
    fill(&eng, 0..keys, 0);
    drop(eng);
    let eng = open("log only");
    let t = Instant::now();
    eng.checkpoint().unwrap();
    println!("checkpoint taken in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    drop(eng);
    let eng = open("checkpoint");
    fill(&eng, 0..keys / 5, 1);
    drop(eng);
    drop(open("checkpoint + tail of 1/5 of the keys"));
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match (a[0].as_str(), a.get(10).map(String::as_str)) {
        ("lat", _) => lat(&a[1..]),
        ("reopen", _) if a[2] == "64" => reopen::<64>(&a[1..]),
        ("reopen", _) => reopen::<8>(&a[1..]),
        ("ycsb", Some("64")) => ycsb::<64>(&a[1..]),
        ("ycsb", _) => ycsb::<8>(&a[1..]),
        _ => panic!("usage: see the top of this file"),
    }
}

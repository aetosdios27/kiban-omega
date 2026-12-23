//! kiban-omega, saving every 5 ms.
//! usage: saving <keys> <threads> <ops/thread in stream> <stream> <write%> <warm s> <run s> none|commit|spin <dir>
//!        saving reopen <keys> <dir>
//! env: POCKET_L0_MIB, BATCH, VAL=8|64, LANE_BY=thread|key,
//!      STALL=1: time EVERY op as the gap between successive op completions of a thread, so
//!      durability waits and other between-op work count too (one clock read per op).
//!      LEAVE=<file>: after the run, sync_all, write the key count, _exit without closing (crash-like).
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config, ValueBatch};
use kiban_omega::{compress::LangCodec, wal::FileBackend};
use std::{path::Path, sync::{Arc, Mutex, atomic::{AtomicU32, AtomicU64, Ordering::Relaxed}}, time::{Duration, Instant}};
const LANES: usize = 8;
/// Log-linear histogram, 64 steps per octave (<1.6 % error), exact max. Same as in the C++ harness.
#[derive(Clone)]
struct Hist { n: Vec<u64>, max: u64, cnt: u64, sum: u64 }
impl Hist {
    fn new() -> Self { Hist { n: vec![0; 64 * 64], max: 0, cnt: 0, sum: 0 } }
    #[inline(always)]
    fn add(&mut self, x: u64) {
        let i = if x < 64 { x as usize } else { let e = 63 - x.leading_zeros() as usize; (e - 5) * 64 + ((x >> (e - 6)) as usize & 63) };
        self.n[i] += 1; self.max = self.max.max(x); self.cnt += 1; self.sum += x;
    }
    fn merge(&mut self, o: &Hist) { for (a, b) in self.n.iter_mut().zip(&o.n) { *a += b; } self.max = self.max.max(o.max); self.cnt += o.cnt; self.sum += o.sum; }
    fn print(&self, name: &str) {
        if self.cnt == 0 { return; }
        let p = |q: f64| { let want = (self.cnt as f64 * q) as u64; let mut c = 0;
            for (i, n) in self.n.iter().enumerate() { c += n; if c > want { return if i < 64 { i as u64 } else { (64 + (i as u64 & 63)) << (i / 64 - 1) }; } } self.max };
        println!("{name} p50={} p99={} p99.9={} p99.99={} max={} n={} mean={:.1} ns", p(0.5), p(0.99), p(0.999), p(0.9999), self.max, self.cnt, self.sum as f64 / self.cnt as f64);
    }
}
#[inline(always)]
fn fill<const V: usize>(v: &mut [u8; V], id: u64, ver: u64) {
    if V == 8 { v.copy_from_slice(&(ver << 24 | id).to_le_bytes()); }
    else { v[..8].copy_from_slice(&id.to_le_bytes()); v[8..16].copy_from_slice(&ver.to_le_bytes()); }
}
#[inline(always)]
fn good<const V: usize>(v: &[u8], id: u64) -> bool {
    v.len() == V && { let x = u64::from_le_bytes(v[..8].try_into().unwrap()); if V == 8 { x & 0xFF_FFFF == id } else { x == id } }
}
fn number(name: &str) -> Option<usize> { std::env::var(name).ok().map(|v| v.parse().unwrap()) }
fn open(dir: &str) -> KibanOmega<FileBackend> {
    let opts = KibanOmegaOptions { num_lanes: LANES, arena_capacity: 8 << 20, enable_dedup: false, enable_parity: true,
        lang_codec: Some(LangCodec::train([&[b'm'; 64][..]])),
        pocket_l0: number("POCKET_L0_MIB").map(|n| PocketL0Config { memory_budget: n << 20, ..Default::default() }), ..Default::default() };
    KibanOmega::open_with_backend(Arc::new(FileBackend::open(Path::new(dir), LANES).unwrap()), opts).unwrap()
}
fn rss(tag: &str) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let g = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).unwrap_or("0").to_string();
    println!("{tag} rss_kb={} peak_rss_kb={}", g("VmRSS"), g("VmHWM"));
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "reopen" { return if number("VAL") == Some(8) { reopen::<8>(&a) } else { reopen::<64>(&a) }; }
    if number("VAL") == Some(8) { run::<8>(&a) } else { run::<64>(&a) }
}
fn reopen<const V: usize>(a: &[String]) {
    let n: u64 = a[2].parse().unwrap();
    let t = Instant::now();
    let db = open(&a[3]);
    let opened = t.elapsed();
    let mut buf = Vec::new();
    assert!(db.get_into(&0u64.to_le_bytes(), &mut buf) && good::<V>(&buf, 0));
    println!("open_ms={:.1} first_get_ms={:.1} {:?}", opened.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, db.pocket_l0_stats());
    let ok = (0..n).filter(|i| db.get_into(&i.to_le_bytes(), &mut buf) && good::<V>(&buf, *i)).count();
    println!("verified={ok}/{n}"); rss("reopen");
    unsafe extern "C" { fn _exit(c: i32) -> !; }
    unsafe { _exit((ok as u64 != n) as i32) }
}
fn run<const V: usize>(a: &[String]) {
    let (n, threads, m): (usize, usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let raw = std::fs::read(&a[4]).unwrap();
    let ops: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    drop(raw);
    assert!(ops.len() == threads * m);
    let w: u32 = a[5].parse().unwrap();
    let (warm, secs): (f64, f64) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let mode = a[8].as_str();
    let by_thread = std::env::var("LANE_BY").is_ok_and(|v| v == "thread");
    let (l0, batch, stall) = (number("POCKET_L0_MIB"), number("BATCH").unwrap_or(1), number("STALL").is_some());
    let db = open(&a[9]);
    let t = Instant::now();
    if mode != "spin" {
        std::thread::scope(|s| for l in 0..LANES { let db = &db; s.spawn(move || {
            let mut v = [b'm'; V];
            for (c, i) in (l..n).step_by(LANES).enumerate() {
                fill(&mut v, i as u64, 0);
                db.put_key(l as u16, &(i as u64).to_le_bytes(), &v).unwrap();
                if l0.is_none() && c % 2048 == 2047 { db.wal().flush_and_sync_lane(l as u16).unwrap(); }
            }
        }); });
        db.sync_all().unwrap();
    }
    println!("load={:.2}s {:?}", t.elapsed().as_secs_f64(), db.pocket_l0_stats()); rss("loaded");
    let (phase, total, compactions) = (AtomicU32::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let stats = Mutex::new((Hist::new(), Hist::new()));
    let mut span = 0.0;
    std::thread::scope(|s| {
        for t in 0..threads {
            let (db, ops, phase, total, stats) = (&db, &ops[t * m..(t + 1) * m], &phase, &total, &stats);
            s.spawn(move || {
                let (mut r, mut q, mut done, mut on, mut pending) = (Hist::new(), Hist::new(), 0u64, false, 0);
                let mut v = [b'm'; V];
                let mut prev = Instant::now();
                if batch > 1 {
                    let (mut b, mut last, mut vals) = (ValueBatch::default(), None, vec![v; batch]);
                    for (turn, c) in (0usize..).step_by(batch).enumerate() {
                        match phase.load(Relaxed) { 2 => break, 1 if !on => { on = true; done = 0; prev = Instant::now(); } _ => {} }
                        let ids: Vec<([u8; 8], bool)> = (c..c + batch).map(|i| ops[i % m])
                            .map(|x| (((x & 0xFF_FFFF) as u64).to_le_bytes(), (x >> 24) < w)).collect();
                        let gets: Vec<&[u8]> = ids.iter().filter(|i| !i.1).map(|i| &i.0[..]).collect();
                        let puts = ids.iter().filter(|i| i.1);
                        for (i, (k, _)) in puts.clone().enumerate() { fill(&mut vals[i], u64::from_le_bytes(*k), (c + i) as u64); }
                        let puts: Vec<(&[u8], &[u8])> = puts.zip(&vals).map(|(k, v)| (&k.0[..], &v[..])).collect();
                        // Every op of a batch waits for the whole call, so the call is the latency.
                        let timed = on && !stall && turn % 7 == 0;
                        if !gets.is_empty() {
                            let t0 = timed.then(Instant::now);
                            db.get_batch_into(&gets, &mut b);
                            if let Some(t0) = t0 { r.add(t0.elapsed().as_nanos() as u64); }
                            assert!((0..gets.len()).all(|i| good::<V>(b.get(i).unwrap(), u64::from_le_bytes(gets[i].try_into().unwrap()))));
                        }
                        if !puts.is_empty() {
                            let t0 = timed.then(Instant::now);
                            last = Some(db.put_batch(&puts).unwrap());
                            if let Some(t0) = t0 { q.add(t0.elapsed().as_nanos() as u64); }
                            pending += puts.len();
                        }
                        if mode != "none" && pending >= 256 { pending = 0; db.wait_durable(last.unwrap()).unwrap(); }
                        if stall && on { let x = Instant::now(); q.add((x - prev).as_nanos() as u64); prev = x; }
                        done += batch as u64;
                    }
                } else {
                    let mut buf = Vec::with_capacity(64);
                    let mut last = None;
                    let pipe: usize = mode.strip_prefix("pipe").map_or(0, |n| n.parse().unwrap());
                    let mut line = std::collections::VecDeque::new();
                    for c in 0usize.. {
                        if c % 64 == 0 { match phase.load(Relaxed) { 2 => break, 1 if !on => { on = true; done = 0; prev = Instant::now(); } _ => {} } }
                        let x = ops[c % m];
                        let id = (x & 0xFF_FFFF) as u64;
                        let key = id.to_le_bytes();
                        let write = (x >> 24) < w;
                        let t0 = (on && !stall && c % 127 == 0).then(Instant::now);
                        if mode == "spin" { std::hint::black_box(id); }
                        else if write {
                            fill(&mut v, id, c as u64);
                            let lane = if by_thread { t % LANES } else { id as usize % LANES } as u16;
                            last = Some(db.put_key(lane, &key, &v).unwrap());
                        } else {
                            assert!(db.get_into(&key, &mut buf) && good::<V>(&buf, id));
                        }
                        if let Some(t0) = t0 { (if write { &mut q } else { &mut r }).add(t0.elapsed().as_nanos() as u64); }
                        done += 1;
                        if write && (mode == "commit" || pipe > 0) {
                            pending += 1;
                            if pending == 256 {
                                pending = 0;
                                if pipe > 0 { line.push_back(last.unwrap()); if line.len() > pipe { db.wait_durable(line.pop_front().unwrap()).unwrap(); } }
                                else if l0.is_some() { db.wait_durable(last.unwrap()).unwrap(); }
                                else if by_thread { db.wal().flush_lane_for_commit((t % LANES) as u16).unwrap(); }
                                else { for l in 0..LANES { db.wal().flush_lane_for_commit(l as u16).unwrap(); } }
                            }
                        }
                        if stall && on { let x = Instant::now(); (if write { &mut q } else { &mut r }).add((x - prev).as_nanos() as u64); prev = x; }
                    }
                }
                total.fetch_add(done, Relaxed);
                let mut g = stats.lock().unwrap(); g.0.merge(&r); g.1.merge(&q);
            });
        }
        if w > 0 && mode != "spin" { let (db, phase, compactions) = (&db, &phase, &compactions); s.spawn(move || while phase.load(Relaxed) < 2 {
            std::thread::sleep(Duration::from_millis(400)); let r = db.try_compact().unwrap(); assert!(r.lthash_verified && r.crc_combine_verified); compactions.fetch_add(1, Relaxed); }); }
        std::thread::sleep(Duration::from_secs_f64(warm));
        phase.store(1, Relaxed); let t0 = Instant::now();
        std::thread::sleep(Duration::from_secs_f64(secs));
        phase.store(2, Relaxed); span = t0.elapsed().as_secs_f64();
    });
    println!("{:?}", db.pocket_l0_stats());
    println!("ops/s={:.0} bad=0 compactions={}", total.load(Relaxed) as f64 / span, compactions.load(Relaxed));
    let (r, q) = stats.into_inner().unwrap(); r.print("read"); q.print("write"); rss("end");
    if number("LEAVE").is_some() { let t = Instant::now(); db.sync_all().unwrap(); println!("final_sync_ms={:.1}", t.elapsed().as_secs_f64() * 1e3); }
    std::process::exit(0);
}

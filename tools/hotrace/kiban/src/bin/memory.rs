//! The hot tier on its own, saving nothing. Same streams, checks and timing as saving.rs.
//! usage: memory <keys> <threads> <ops/thread in stream> <stream> <write%> <warm s> <run s>; env VAL=8|64
use kiban_pocket::{Config, Engine};
use std::{sync::{Mutex, atomic::{AtomicU32, AtomicU64, Ordering::Relaxed}}, time::{Duration, Instant}};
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
fn rss(tag: &str) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let g = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).unwrap_or("0").to_string();
    println!("{tag} rss_kb={} peak_rss_kb={}", g("VmRSS"), g("VmHWM"));
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if std::env::var("VAL").is_ok_and(|v| v == "8") { run::<8>(&a) } else { run::<64>(&a) }
}
fn run<const V: usize>(a: &[String]) {
    let (n, threads, m): (usize, usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let raw = std::fs::read(&a[4]).unwrap();
    let ops: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    drop(raw);
    assert!(ops.len() == threads * m);
    let w: u32 = a[5].parse().unwrap();
    let (warm, secs): (f64, f64) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let db = Engine::open(Config::default()).unwrap();
    std::thread::scope(|s| for l in 0..8 { let db = &db; s.spawn(move || {
        let (mut v, mut s) = ([b'm'; V], db.session());
        for i in (l..n).step_by(8) { fill(&mut v, i as u64, 0); s.put(&(i as u64).to_le_bytes(), &v).unwrap(); }
    }); });
    rss("loaded");
    let (phase, total, stats) = (AtomicU32::new(0), AtomicU64::new(0), Mutex::new((Hist::new(), Hist::new())));
    let mut span = 0.0;
    std::thread::scope(|s| {
        for t in 0..threads {
            let (db, ops, phase, total, stats) = (&db, &ops[t * m..(t + 1) * m], &phase, &total, &stats);
            s.spawn(move || {
                let mut db = db.session();
                let (mut r, mut q, mut done, mut on, mut v, mut buf) = (Hist::new(), Hist::new(), 0u64, false, [b'm'; V], Vec::with_capacity(64));
                for c in 0usize.. {
                    if c % 64 == 0 { match phase.load(Relaxed) { 2 => break, 1 if !on => { on = true; done = 0; } _ => {} } }
                    let x = ops[c % m];
                    let id = (x & 0xFF_FFFF) as u64;
                    let (key, write) = (id.to_le_bytes(), (x >> 24) < w);
                    let t0 = (on && c % 127 == 0).then(Instant::now);
                    if write { fill(&mut v, id, c as u64); db.put(&key, &v).unwrap(); }
                    else { assert!(db.get_into(&key, &mut buf) && good::<V>(&buf, id)); }
                    if let Some(t0) = t0 { (if write { &mut q } else { &mut r }).add(t0.elapsed().as_nanos() as u64); }
                    done += 1;
                }
                total.fetch_add(done, Relaxed);
                let mut g = stats.lock().unwrap(); g.0.merge(&r); g.1.merge(&q);
            });
        }
        std::thread::sleep(Duration::from_secs_f64(warm));
        phase.store(1, Relaxed); let t0 = Instant::now();
        std::thread::sleep(Duration::from_secs_f64(secs));
        phase.store(2, Relaxed); span = t0.elapsed().as_secs_f64();
    });
    println!("ops/s={:.0} bad=0", total.load(Relaxed) as f64 / span);
    let (r, q) = stats.into_inner().unwrap(); r.print("read"); q.print("write"); rss("end");
    std::process::exit(0);
}

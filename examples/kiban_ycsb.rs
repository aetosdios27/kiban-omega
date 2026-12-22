//! usage: kiban_ycsb <keys> <threads> <ops/thread in stream> <stream> <write%> <warm s> <run s> none|commit|sync <dir>
//!
//! `POCKET_L0_MIB=<n>` puts a pocket L0 tier with that budget in front. Then `none` means
//! that writes become durable in the background, in epochs of 5 ms, and the others that
//! each thread waits for its writes to be durable, every 256.
//! `BATCH=<n>` uses `get_batch_into` and `put_batch` with that many operations.
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config, ValueBatch};
use kiban_omega::{compress::LangCodec, wal::FileBackend};
use std::{path::Path, sync::{Arc, atomic::{AtomicU32, AtomicU64, Ordering::Relaxed}}, time::{Duration, Instant}};
const LANES: usize = 8;
fn pct(n: &str, mut v: Vec<u32>) {
    if v.is_empty() { return; }
    v.sort_unstable();
    let p = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
    println!("{n} p50={} p99={} p99.9={} max={} ns", p(0.5), p(0.99), p(0.999), v[v.len() - 1]);
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (n, threads, m): (usize, usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let raw = std::fs::read(&a[4]).unwrap();
    let ops: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    drop(raw);
    assert!(ops.len() == threads * m);
    let w: u32 = a[5].parse().unwrap();
    let (warm, secs): (f64, f64) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let mode = a[8].as_str();
    let by_thread = std::env::var("LANE_BY").is_ok_and(|v| v == "thread");
    let number = |name: &str| std::env::var(name).ok().map(|v| v.parse::<usize>().unwrap());
    let (l0, batch) = (number("POCKET_L0_MIB"), number("BATCH").unwrap_or(1));
    std::fs::create_dir(&a[9]).unwrap();
    let opts = KibanOmegaOptions { num_lanes: LANES, arena_capacity: 8 << 20, enable_dedup: false, enable_parity: true,
        lang_codec: Some(LangCodec::train([&[b'm'; 64][..]])),
        pocket_l0: l0.map(|n| PocketL0Config { memory_budget: n << 20, ..Default::default() }), ..Default::default() };
    let db = KibanOmega::open_with_backend(Arc::new(FileBackend::open(Path::new(&a[9]), LANES).unwrap()), opts).unwrap();
    let t = Instant::now();
    std::thread::scope(|s| for l in 0..LANES { let db = &db; s.spawn(move || {
        let mut v = [b'm'; 64];
        for (c, i) in (l..n).step_by(LANES).enumerate() {
            v[..8].copy_from_slice(&(i as u64).to_le_bytes()); v[8..16].fill(0);
            db.put_key(l as u16, &(i as u64).to_le_bytes(), &v).unwrap();
            if l0.is_none() && c % 2048 == 2047 { db.wal().flush_and_sync_lane(l as u16).unwrap(); }
        }
    }); });
    db.sync_all().unwrap();
    println!("load={:.2}s {:?}", t.elapsed().as_secs_f64(), db.pocket_l0_stats());
    let (phase, total, compactions) = (AtomicU32::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let stats = std::sync::Mutex::new((Vec::new(), Vec::new()));
    let mut span = 0.0;
    std::thread::scope(|s| {
        for t in 0..threads {
            let (db, ops, phase, total, stats) = (&db, &ops[t * m..(t + 1) * m], &phase, &total, &stats);
            s.spawn(move || {
                let (mut r, mut q, mut done, mut on, mut pending) = (Vec::new(), Vec::new(), 0u64, false, 0);
                let mut v = [b'm'; 64];
                if batch > 1 {
                    let (mut b, mut last) = (ValueBatch::default(), None);
                    let mut vals = vec![v; batch];
                    for c in (0usize..).step_by(batch) {
                        match phase.load(Relaxed) { 2 => break, 1 if !on => { on = true; done = 0 } _ => {} }
                        let ids: Vec<([u8; 8], bool)> = (c..c + batch).map(|i| ops[i % m])
                            .map(|x| (((x & 0xFF_FFFF) as u64).to_le_bytes(), (x >> 24) < w)).collect();
                        let gets: Vec<&[u8]> = ids.iter().filter(|i| !i.1).map(|i| &i.0[..]).collect();
                        let puts = ids.iter().filter(|i| i.1);
                        for (i, (k, _)) in puts.clone().enumerate() { vals[i][..8].copy_from_slice(k); vals[i][8..16].copy_from_slice(&(c + i).to_le_bytes()); }
                        let puts: Vec<(&[u8], &[u8])> = puts.zip(&vals).map(|(k, v)| (&k.0[..], &v[..])).collect();
                        if !gets.is_empty() {
                            db.get_batch_into(&gets, &mut b);
                            assert!((0..gets.len()).all(|i| b.get(i).unwrap()[..8] == *gets[i]));
                        }
                        if !puts.is_empty() {
                            last = Some(db.put_batch(&puts).unwrap());
                            pending += puts.len();
                        }
                        if mode != "none" && pending >= 256 { pending = 0; db.wait_durable(last.unwrap()).unwrap(); }
                        done += batch as u64;
                    }
                    total.fetch_add(done, Relaxed);
                    return;
                }
                let mut buf = Vec::with_capacity(64);
                let mut last = None;
                for c in 0usize.. {
                    if c % 64 == 0 { match phase.load(Relaxed) { 2 => break, 1 if !on => { on = true; done = 0 } _ => {} } }
                    let x = ops[c % m];
                    let id = (x & 0xFF_FFFF) as u64;
                    let key = id.to_le_bytes();
                    let write = (x >> 24) < w;
                    let t0 = (on && c % 127 == 0).then(Instant::now);
                    if write {
                        v[..8].copy_from_slice(&key); v[8..16].copy_from_slice(&(c as u64).to_le_bytes());
                        let lane = if by_thread { t % LANES } else { id as usize % LANES } as u16;
                        last = Some(db.put_key(lane, &key, &v).unwrap());
                    } else {
                        assert!(db.get_into(&key, &mut buf) && buf[..8] == key);
                    }
                    if let Some(t0) = t0 { (if write { &mut q } else { &mut r }).push(t0.elapsed().as_nanos().min(u32::MAX as u128) as u32); }
                    done += 1;
                    if write && mode != "none" {
                        pending += 1;
                        if pending == 256 {
                            pending = 0;
                            if l0.is_some() { db.wait_durable(last.unwrap()).unwrap(); continue; }
                            // Every write of this thread is durable when this returns.
                            let lanes = if by_thread { t % LANES..t % LANES + 1 } else { 0..LANES };
                            if by_thread { for l in lanes { if mode == "sync" { db.wal().flush_and_sync_lane(l as u16).unwrap(); } else { db.wal().flush_lane_for_commit(l as u16).unwrap(); } } }
                            else { std::thread::scope(|_| for l in lanes { db.wal().flush_lane_for_commit(l as u16).unwrap(); }); }
                        }
                    }
                }
                total.fetch_add(done, Relaxed);
                let mut g = stats.lock().unwrap(); g.0.extend(r); g.1.extend(q);
            });
        }
        if w > 0 { let (db, phase, compactions) = (&db, &phase, &compactions); s.spawn(move || while phase.load(Relaxed) < 2 {
            std::thread::sleep(Duration::from_millis(400)); let r = db.try_compact().unwrap(); assert!(r.lthash_verified && r.crc_combine_verified); compactions.fetch_add(1, Relaxed); }); }
        std::thread::sleep(Duration::from_secs_f64(warm));
        phase.store(1, Relaxed); let t0 = Instant::now();
        std::thread::sleep(Duration::from_secs_f64(secs));
        phase.store(2, Relaxed); span = t0.elapsed().as_secs_f64();
    });
    println!("{:?}", db.pocket_l0_stats());
    println!("ops/s={:.0} compactions={}", total.load(Relaxed) as f64 / span, compactions.load(Relaxed));
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    println!("{}", status.lines().find(|l| l.starts_with("VmHWM")).unwrap_or("").replace('\t', " "));
    let (r, q) = stats.into_inner().unwrap(); pct("read", r); pct("write", q);
    std::process::exit(0);
}

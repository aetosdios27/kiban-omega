//! Times the paths that used to grow with the whole store: memory writes, reopening after a
//! crash or from a checkpoint, and compacting a store that has not changed.
//!
//! `cargo run --release --example reopen_and_compact [-- <scale> [<scenario>]]`
//!
//! Every scenario checks what it read back, so a run that lost data fails.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let root = std::env::var_os("KIBAN_BENCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = root.join(format!("kiban-reopen-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn opts() -> KibanOmegaOptions {
    KibanOmegaOptions { checkpoint_on_close: false, ..KibanOmegaOptions::default() }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Memories of one agent, written one after the other.
fn cognitive_puts(n: usize) {
    let dir = Dir::new("cog");
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    let t = Instant::now();
    for i in 0..n {
        db.put_memory_cognitive(1, "note", &[], &[], 1e-6, 1.0, i as f64, None).unwrap();
    }
    let total = ms(t);
    assert_eq!(db.recent_for_agent(1, 10).len(), 10);
    println!("cognitive_puts n={n} total_ms={total:.1} us_per_put={:.2}", total * 1e3 / n as f64);
}

/// A batch whose memories all have the same time and importance, then a crash.
fn batch_crash_reopen(n: usize) {
    let dir = Dir::new("batch");
    {
        let db = KibanOmega::open(&dir.0, opts()).unwrap();
        for i in 0..n {
            db.put_new(1, 1.0, 1000.0, format!("memory {i}").as_bytes()).unwrap();
        }
        db.sync_all().unwrap();
    }
    let t = Instant::now();
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    let total = ms(t);
    assert!(!db.loaded_from_checkpoint());
    assert_eq!(db.snapshot().live_keys, n);
    println!("batch_crash_reopen n={n} reopen_ms={total:.1}");
}

/// Many agents with a few memories each: a checkpoint, then `tail` writes, or deletes, after it.
fn agents_checkpoint_reopen(n: usize, tail: usize, deletes: bool) {
    let dir = Dir::new("agents");
    let per_agent = 5;
    let agents = n / per_agent;
    {
        let db = KibanOmega::open(&dir.0, opts()).unwrap();
        let ids: Vec<_> = (0..n)
            .map(|i| {
                let agent = (i % agents) as u32;
                (agent, db.put_new(agent, 1.0, i as f64, b"before the checkpoint").unwrap().0)
            })
            .collect();
        assert!(db.flush_checkpoint().unwrap().is_some());
        for i in 0..tail {
            if deletes {
                let (agent, id) = ids[i * (n / tail)];
                db.delete_memory(agent, id).unwrap().unwrap();
            } else {
                db.put_new((i % agents) as u32, 1.0, (n + i) as f64, b"after it").unwrap();
            }
        }
        db.sync_all().unwrap();
    }
    let t = Instant::now();
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    let total = ms(t);
    assert!(db.loaded_from_checkpoint());
    assert_eq!(db.snapshot().live_keys, if deletes { n - tail } else { n + tail });
    let op = if deletes { "deletes" } else { "puts" };
    println!("checkpoint_reopen n={n} tail_{op}={tail} reopen_ms={total:.1}");
}

/// Compacting again when nothing changed, and the longest a write waited meanwhile.
fn idle_compact(n: usize) {
    let dir = Dir::new("compact");
    let db = KibanOmega::open(&dir.0, opts()).unwrap();
    for i in 0..n {
        let value: Vec<u8> = (0..256u64).map(|j| (((i as u64 * 31 + j) * 0x9E37_79B9) >> 13) as u8).collect();
        db.put_key((i % 4) as u16, format!("k{i:08}").as_bytes(), &value).unwrap();
    }
    db.compact();
    let mut runs: Vec<f64> = (0..3)
        .map(|_| {
            let t = Instant::now();
            db.compact();
            ms(t)
        })
        .collect();
    runs.sort_by(f64::total_cmp);

    let done = AtomicBool::new(false);
    let (worst, puts) = std::thread::scope(|s| {
        let writer = s.spawn(|| {
            let (mut worst, mut puts) = (Duration::ZERO, 0usize);
            while !done.load(Ordering::Acquire) {
                let t = Instant::now();
                db.put_key((puts % 4) as u16, format!("k{:08}", puts % n).as_bytes(), &[7; 256]).unwrap();
                worst = worst.max(t.elapsed());
                puts += 1;
                std::thread::sleep(Duration::from_micros(100));
            }
            (worst, puts)
        });
        std::thread::sleep(Duration::from_millis(5));
        db.compact();
        done.store(true, Ordering::Release);
        writer.join().unwrap()
    });
    assert_eq!(db.snapshot().live_keys, n);
    println!(
        "idle_compact n={n} compact_ms={:.2} worst_put_us={:.1} puts={puts}",
        runs[1],
        worst.as_secs_f64() * 1e6
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let scale: f64 = args.next().map_or(1.0, |a| a.parse().expect("scale"));
    let only = args.next();
    let run = |name: &str| only.as_deref().is_none_or(|o| o == name);
    let sized = |n: usize| (n as f64 * scale) as usize;
    if run("cognitive") {
        cognitive_puts(sized(10_000));
    }
    if run("batch") {
        batch_crash_reopen(sized(20_000));
    }
    if run("checkpoint_puts") {
        agents_checkpoint_reopen(sized(50_000), sized(5_000), false);
    }
    if run("checkpoint_deletes") {
        agents_checkpoint_reopen(sized(50_000), sized(5_000), true);
    }
    if run("compact") {
        idle_compact(sized(50_000));
    }
}

//! Eight workers on one agent's memory, the way `aetosdios27/t3code` measures it (branch
//! `bench/kiban-omega-vs-sqlite`): six search without a pause, one writes every 10 ms and one
//! every 50 ms. Same embeddings, texts, ids and queries, but without Node.
//!
//! ```sh
//! cargo run --release --example shared_store -- [memories] [seconds] [normal|full] [low]
//! ```
//!
//! `normal` and `full` say what a write waits for: see `Durability`. `low` keeps values and
//! embeddings out of RAM: see `KibanOmegaOptions::low_memory`.
//!
//! It makes a new store under `TMPDIR` and removes it. Keep that off a RAM disk: writes would
//! cost nothing there.

use std::path::Path;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use kiban_omega::cognitive::HybridWeights;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::{Durability, FileBackend};

const AGENT: u32 = 1;
const DIM: usize = 384;
const READERS: usize = 6;
/// This one found note 4166 instead of itself.
const PROBE: usize = 81_990;

struct Row {
    term: String,
    text: String,
    embedding: Vec<f32>,
    t: f64,
}

fn row(id: usize) -> Row {
    let mut state = (id as u32 + 1).wrapping_mul(0x9e37_79b1);
    let mut embedding = Vec::with_capacity(DIM);
    let mut norm = 0.0f64;
    for _ in 0..DIM {
        state ^= state << 13;
        // `>>>` in the original, on the bits of an `i32`.
        state ^= state >> 17;
        state ^= state << 5;
        let x = (f64::from(state as i32) / 2_147_483_648.0) as f32;
        norm += f64::from(x) * f64::from(x);
        embedding.push(x);
    }
    let scale = 1.0 / norm.sqrt();
    embedding.iter_mut().for_each(|x| *x = (f64::from(*x) * scale) as f32);
    let term = format!("project{:04}", id % 2048);
    let text = format!("Agent note {id} recorded a deployment for {term} in the shared workspace.");
    Row { term, text, embedding, t: 1_700_000_000.0 + id as f64 }
}

type Db = KibanOmega<FileBackend>;

fn put(db: &Db, r: &Row) -> (MemoryId, kiban_omega::wal::DurabilityToken) {
    db.put_memory_cognitive(AGENT, &r.text, &r.embedding, &[], 0.0, 1.0, r.t, None).unwrap()
}

fn finds_itself(db: &Db, r: &Row) -> bool {
    let weights = HybridWeights::default();
    let hits = db.search_cognitive(AGENT, &r.term, &r.embedding, 1_800_000_000.0, 10, weights);
    db.get_id_with(hits[0].memory_id, |text| text == r.text.as_bytes()).unwrap() == Some(true)
}

fn status_mib(field: &str) -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix(field)).unwrap_or("0");
    let digits: String = line.chars().filter(char::is_ascii_digit).collect();
    digits.parse::<f64>().unwrap_or(0.0) / 1024.0
}

fn percentiles(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let at = |p: usize| ms[(ms.len() * p).div_ceil(100).max(1) - 1];
    format!("p50 {:.3}  p95 {:.3}  p99 {:.3} ms  ({} calls)", at(50), at(95), at(99), ms.len())
}

fn disk_mib(dir: &Path) -> f64 {
    use std::os::unix::fs::MetadataExt;
    let blocks = |e: std::io::Result<std::fs::DirEntry>| e.unwrap().metadata().unwrap().blocks();
    let named = std::fs::read_dir(dir).unwrap().map(blocks).sum::<u64>();
    // The unnamed file of `low_memory`, which is only among the open ones.
    let open = std::fs::read_dir("/proc/self/fd").into_iter().flatten().flatten();
    let scratch = open
        .filter(|fd| std::fs::read_link(fd.path()).is_ok_and(|to| to.to_string_lossy().contains(".kiban-scratch")))
        .filter_map(|fd| Some(std::fs::metadata(fd.path()).ok()?.blocks()))
        .sum::<u64>();
    (named + scratch) as f64 / 2048.0
}

fn main() {
    let (words, args): (Vec<_>, Vec<_>) = std::env::args().skip(1).partition(|a| a.parse::<usize>().is_err());
    let args: Vec<usize> = args.iter().map(|a| a.parse().unwrap()).collect();
    let durability = if words.iter().any(|w| w == "normal") { Durability::Normal } else { Durability::Full };
    let low_memory = words.iter().any(|w| w == "low");
    let n = args.first().copied().unwrap_or(100_000);
    let run = Duration::from_secs(args.get(1).copied().unwrap_or(3) as u64);
    let dir = std::env::temp_dir().join(format!("kiban-shared-store-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let opts = || KibanOmegaOptions { num_lanes: 1, enable_parity: false, low_memory, ..Default::default() };
    let db = KibanOmega::open(&dir, opts()).unwrap();
    println!("open       RSS {:.1} MiB", status_mib("VmRSS:"));

    let start = Instant::now();
    for id in 0..n {
        put(&db, &row(id));
    }
    db.sync_all().unwrap();
    println!(
        "seeded     RSS {:.1} MiB  peak {:.1} MiB  in {:.1} s",
        status_mib("VmRSS:"), status_mib("VmHWM:"), start.elapsed().as_secs_f64()
    );

    let barrier = Barrier::new(READERS + 2);
    let misses = AtomicUsize::new(0);
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    std::thread::scope(|s| {
        let worker = |index: usize| {
            let (db, barrier, misses) = (&db, &barrier, &misses);
            s.spawn(move || {
                let mut ms = Vec::new();
                let query = |i: usize| row((i * READERS + index) * 7919 % n);
                (0..3).for_each(|i| _ = finds_itself(db, &query(i)));
                barrier.wait();
                let start = Instant::now();
                let pace = Duration::from_millis(if index == READERS { 10 } else { 50 });
                for i in 0.. {
                    let r = if index < READERS {
                        query(i + 3)
                    } else {
                        std::thread::sleep((start + pace * i as u32).saturating_duration_since(Instant::now()));
                        row(n + 2 * i + index - READERS)
                    };
                    if start.elapsed() >= run {
                        break;
                    }
                    let call = Instant::now();
                    if index < READERS {
                        let found = finds_itself(db, &r);
                        ms.push(call.elapsed().as_secs_f64() * 1e3);
                        misses.fetch_add(usize::from(!found), Relaxed);
                    } else {
                        let (_, token) = put(db, &r);
                        db.commit(token, durability).unwrap();
                        ms.push(call.elapsed().as_secs_f64() * 1e3);
                    }
                }
                ms
            })
        };
        let workers: Vec<_> = (0..READERS + 2).map(worker).collect();
        for (index, w) in workers.into_iter().enumerate() {
            if index < READERS { &mut reads } else { &mut writes }.extend(w.join().unwrap());
        }
    });
    println!("search     {}  {} wrong first hits", percentiles(reads), misses.load(Relaxed));
    println!("write      {}", percentiles(writes));
    println!("end        RSS {:.1} MiB  peak {:.1} MiB", status_mib("VmRSS:"), status_mib("VmHWM:"));
    println!("disk       {:.1} MiB", disk_mib(&dir));

    let probe = row(PROBE % n);
    println!("probe      {}", if finds_itself(&db, &probe) { "found" } else { "MISSED" });
    let mut alone = Vec::new();
    for i in 0..300 {
        let r = row(i * 7919 % n);
        let call = Instant::now();
        finds_itself(&db, &r);
        alone.push(call.elapsed().as_secs_f64() * 1e3);
    }
    println!("one thread {}", percentiles(alone));

    drop(db);
    let start = Instant::now();
    let db = KibanOmega::open(&dir, opts()).unwrap();
    println!("reopened   in {:.2} s  peak {:.1} MiB", start.elapsed().as_secs_f64(), status_mib("VmHWM:"));
    println!("probe      {}", if finds_itself(&db, &probe) { "found" } else { "MISSED" });
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

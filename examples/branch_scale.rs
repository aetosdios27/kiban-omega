//! Cost of memory branches: forks, first writes, discards, RAM and durable merges.
//!
//! ```sh
//! cargo build --release --example branch_scale
//! branch_scale DIR forks 64 4096 65536 262144
//! branch_scale DIR ram 262144
//! branch_scale DIR merges
//! ```
//!
//! The modes `hot-fork`, `hot-shared-fork` and `hot-merge` do one thing for a profiler to look at.
//!
//! `DIR` has to be on a real disk for `merges`. Lines marked `// batch` use calls that older
//! versions lack: delete those lines to run the rest of this file against one of them.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::Relaxed};
use std::thread;
use std::time::Instant;

use kiban_omega::branch::BranchId;
use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::security::{ProvenanceDraft, TrustTier};
use kiban_omega::wal::{CausalTokenVec, FileBackend};

type Db = KibanOmega<FileBackend>;
const AGENT: u32 = 1;
const BASE: usize = 10_000;
const THREADS: usize = 64;

/// Counts live heap bytes, but only for `ram`, so that it costs the timings nothing.
struct Counted;
static COUNT: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicIsize = AtomicIsize::new(0);
// SAFETY: passes everything on to `System`.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            LIVE.fetch_add(l.size() as isize, Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if COUNT.load(Relaxed) {
            LIVE.fetch_sub(l.size() as isize, Relaxed);
        }
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static HEAP: Counted = Counted;

fn rss_kib() -> i64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmRSS:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn embedding(text: &str) -> Vec<f32> {
    let mut seed = [0; 64];
    blake3::Hasher::new().update(text.as_bytes()).finalize_xof().fill(&mut seed);
    seed.iter().map(|&b| f32::from(b) / 127.5 - 1.).collect()
}

fn open(dir: &Path) -> Db {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let opts = KibanOmegaOptions {
        // Keep the background flusher out of isolated synchronous durability timings.
        bg_flush_interval: std::time::Duration::from_secs(3600),
        ..Default::default()
    };
    let db = Db::open(dir, opts).unwrap();
    for i in 0..BASE {
        let text = format!("Observation {i} for route {}", i % 128);
        let entity = format!("route{}", i % 128);
        db.put_memory_cognitive(AGENT, &text, &embedding(&text), &["route", &entity], 0., 1., 1., None)
            .unwrap();
    }
    db.sync_all().unwrap();
    db
}

fn write(db: &Db, id: BranchId, fact: &str, text: &str, emb: &[f32]) {
    let draft = ProvenanceDraft::new(TrustTier::VerifiedAgent, "solver");
    db.put_memory_on_branch(
        id, "rollout", text, emb, &["trajectory"], 0., 1., 2., Some(fact), Bitemporal::point(2.), draft,
    )
    .unwrap();
}

/// Nanoseconds. The two clock reads cost about 20 of them.
fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn quantiles(mut v: Vec<u64>) -> String {
    v.sort_unstable();
    let at = |p: usize| v[(v.len() * p).div_ceil(100) - 1];
    format!("p50 {:>9} ns  p99 {:>9} ns  (n={})", at(50), at(99), v.len())
}

fn forks(db: &Db, live: usize) {
    println!("--- {live} live branches over {BASE} memories");
    let rounds = (16_384 / live).max(3);
    let names: Vec<String> = (0..live).map(|i| format!("trajectory-{i}")).collect();
    let per = |total: u64| total as f64 / (live * rounds) as f64;

    // Without a clock read per call.
    let (mut fork_ns, mut drop_ns) = (0, 0);
    let mut ids = Vec::with_capacity(live);
    for _ in 0..rounds {
        ids.clear();
        let t = Instant::now();
        ids.extend(names.iter().map(|n| db.fork_memory_branch(AGENT, n)));
        fork_ns += ns(t);
        let t = Instant::now();
        for &id in &ids {
            db.discard_memory_branch(id).unwrap();
        }
        drop_ns += ns(t);
    }
    println!(
        "fork, 1 thread, untimed loop       {:>9.1} ns each, {:.3} ms for all",
        per(fork_ns),
        fork_ns as f64 / rounds as f64 / 1e6
    );
    println!("discard, 1 thread, untimed loop    {:>9.1} ns each", per(drop_ns));

    let (mut fork, mut first, mut second, mut unwritten, mut written) =
        (vec![], vec![], vec![], vec![], vec![]);
    let (mut search, mut search_again) = (vec![], vec![]);
    let mut list = 0;
    let writes = live.min(4096);
    let emb = embedding("a discovery");
    for _ in 0..rounds {
        ids.clear();
        for n in &names {
            let t = Instant::now();
            let id = db.fork_memory_branch(AGENT, n);
            fork.push(ns(t));
            ids.push(id);
        }
        let t = Instant::now();
        assert_eq!(black_box(db.list_memory_branches(AGENT)).len(), live);
        list += ns(t);
        let chosen: Vec<BranchId> = ids.iter().copied().step_by(live / writes).take(writes).collect();
        for (out, fact) in [(&mut first, "winner"), (&mut second, "runner-up")] {
            for &id in &chosen {
                let t = Instant::now();
                write(db, id, fact, "Discovery squared equals four", &emb);
                out.push(ns(t));
            }
        }
        for out in [&mut search, &mut search_again] {
            // 256 are enough, as most of a search is spent in main.
            let some = if out.len() < 256 { 64.min(writes) } else { 0 };
            for &id in chosen.iter().step_by((writes / 64).max(1)).take(some) {
                let weights = HybridWeights::default();
                let t = Instant::now();
                black_box(db.search_memory_branch(id, "discovery", &emb, 2., 5, weights).unwrap());
                out.push(ns(t));
            }
        }
        for (i, &id) in ids.iter().enumerate() {
            let t = Instant::now();
            db.discard_memory_branch(id).unwrap();
            let spent = ns(t);
            let wrote = i % (live / writes) == 0 && i / (live / writes) < writes;
            if wrote { &mut written } else { &mut unwritten }.push(spent);
        }
    }
    println!("fork, 1 thread                     {}", quantiles(fork));
    println!("list all                           {:>9.3} ms", list as f64 / rounds as f64 / 1e6);
    println!("first write into a branch          {}", quantiles(first));
    println!("second write into a branch         {}", quantiles(second));
    println!("first search in a written branch   {}", quantiles(search));
    println!("second search in a written branch  {}", quantiles(search_again));
    if !unwritten.is_empty() {
        println!("discard, unwritten                 {}", quantiles(unwritten));
    }
    println!("discard, written                   {}", quantiles(written));

    let (mut fork, mut wall) = (vec![], 0);
    let chunk_size = live.div_ceil(THREADS).max(1);
    let active_threads = names.chunks(chunk_size).len();
    for _ in 0..rounds {
        let start = Barrier::new(active_threads);
        let got: Vec<_> = thread::scope(|s| {
            let handles: Vec<_> = names
                .chunks(chunk_size)
                .map(|mine| {
                    let start = &start;
                    s.spawn(move || {
                        let mut out = Vec::with_capacity(mine.len());
                        start.wait();
                        let begun = Instant::now();
                        for n in mine {
                            let t = Instant::now();
                            let id = db.fork_memory_branch(AGENT, n);
                            out.push((id, ns(t)));
                        }
                        (begun, Instant::now(), out)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let begun = got.iter().map(|g| g.0).min().unwrap();
        wall += got.iter().map(|g| (g.1 - begun).as_nanos() as u64).max().unwrap();
        for (id, t) in got.into_iter().flat_map(|g| g.2) {
            fork.push(t);
            db.discard_memory_branch(id).unwrap();
        }
    }
    println!("fork, {THREADS} threads                   {}", quantiles(fork));
    println!(
        "fork, {THREADS} threads, first to last    {:>9.1} ns each, {:.3} ms for all",
        per(wall),
        wall as f64 / rounds as f64 / 1e6
    );
    batch_forks(db, live, rounds); // batch
}
// batch begin
fn batch_forks(db: &Db, live: usize, rounds: usize) {
    let (mut fork, mut drop) = (0, 0);
    for _ in 0..rounds {
        let t = Instant::now();
        let ids = db.fork_memory_branches(AGENT, "trajectory-", live).unwrap();
        fork += ns(t);
        let t = Instant::now();
        for &id in &ids {
            db.discard_memory_branch(id).unwrap();
        }
        drop += ns(t);
    }
    println!(
        "fork, one batch call               {:>9.1} ns each, {:.3} ms for all",
        fork as f64 / (live * rounds) as f64,
        fork as f64 / rounds as f64 / 1e6
    );
    println!("discard after a batch fork         {:>9.1} ns each", drop as f64 / (live * rounds) as f64);
}
// batch end

fn ram(db: &Db, live: usize) {
    let names: Vec<String> = (0..live).map(|i| format!("trajectory-{i}")).collect();
    let mut ids = vec![0; live];
    // Warm up what the first fork ever sets up.
    let id = db.fork_memory_branch(AGENT, "warm");
    db.discard_memory_branch(id).unwrap();
    COUNT.store(true, Relaxed);
    let (heap, rss) = (LIVE.load(Relaxed), rss_kib());
    for (id, n) in ids.iter_mut().zip(&names) {
        *id = db.fork_memory_branch(AGENT, n);
    }
    let each = |b: isize, n: usize| b as f64 / n as f64;
    let forked = LIVE.load(Relaxed);
    println!(
        "{live} live branches: {:.1} heap bytes each, RSS +{} KiB",
        each(forked - heap, live),
        rss_kib() - rss
    );
    let writes = live.min(4096);
    let emb = embedding("a discovery");
    for &id in ids.iter().step_by(live / writes).take(writes) {
        write(db, id, "winner", "Discovery squared equals four", &emb);
    }
    println!("{writes} of them written once: {:.1} more heap bytes each", each(LIVE.load(Relaxed) - forked, writes));
    for &id in &ids {
        db.discard_memory_branch(id).unwrap();
    }
    println!("after discarding all: {} heap bytes left over", LIVE.load(Relaxed) - heap);
    COUNT.store(false, Relaxed);
}

/// `n` branches which won one new fact each.
fn winners(db: &Db, n: usize, run: &mut usize) -> Vec<BranchId> {
    *run += 1;
    (0..n)
        .map(|i| {
            let id = db.fork_memory_branch(AGENT, "winner");
            let text = format!("Discovery {i} of run {run}");
            write(db, id, &format!("run {run} slot {i}"), &text, &embedding(&text));
            id
        })
        .collect()
}

fn merges(db: &Db, dir: &Path) {
    let mut run = 0;
    let raw = std::fs::File::create(dir.join("raw-append")).unwrap();
    let mut at = 0;
    let (mut sync, mut put, mut one, mut one_batch) = (vec![], vec![], vec![], vec![]);
    for i in 0..300 {
        let t = Instant::now();
        raw.write_all_at(&[i as u8; 4096], at).unwrap();
        raw.sync_data().unwrap();
        sync.push(ns(t));
        at += 4096;

        let text = format!("Plain memory {i}");
        let emb = embedding(&text);
        let t = Instant::now();
        let (_, tok) = db.put_memory_cognitive(AGENT, &text, &emb, &[], 0., 1., 1., None).unwrap();
        db.wait_durable(tok).unwrap();
        put.push(ns(t));

        let id = winners(db, 1, &mut run)[0];
        let t = Instant::now();
        db.merge_memory_branch(id).unwrap();
        one.push(ns(t));

        let id = winners(db, 1, &mut run); // batch
        let t = Instant::now(); // batch
        db.merge_memory_branches(&id)[0].as_ref().unwrap(); // batch
        one_batch.push(ns(t)); // batch
    }
    println!("4 KiB append and fdatasync         {}", quantiles(sync));
    println!("one plain memory, durable          {}", quantiles(put));
    println!("merge of one branch, durable       {}", quantiles(one));
    if !one_batch.is_empty() {
        println!("batch merge of one branch          {}", quantiles(std::mem::take(&mut one_batch)));
    }
    one_batch.push(0);

    for (n, rounds) in [(64, 12), (1024, 3)] {
        println!("--- {n} branches with one new fact each, all durable at the end");
        let mut total: Vec<(&str, u64)> = vec![];
        let mut add = |name, spent| match total.iter_mut().find(|t| t.0 == name) {
            Some(t) => t.1 += spent,
            None => total.push((name, spent)),
        };
        for _ in 0..rounds {
            let ids = winners(db, n, &mut run);
            let t = Instant::now();
            for &id in &ids {
                db.merge_memory_branch(id).unwrap();
            }
            add("one durable merge after the other", ns(t));

            let ids = winners(db, n, &mut run);
            let t = Instant::now();
            thread::scope(|s| {
                for mine in ids.chunks(n / THREADS) {
                    s.spawn(move || mine.iter().for_each(|&id| drop(db.merge_memory_branch(id).unwrap())));
                }
            });
            add("durable merges from 64 threads", ns(t));

            let ids = winners(db, n, &mut run);
            let t = Instant::now();
            let mut causal = CausalTokenVec::empty();
            for &id in &ids {
                causal.record_token(db.merge_memory_branch_async(id).unwrap().1.unwrap());
            }
            add("async merges, before the gate", ns(t));
            db.output_gate(&causal, || ());
            add("async merges and one output gate", ns(t));

            let ids = winners(db, n, &mut run); // batch
            let t = Instant::now(); // batch
            assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok)); // batch
            add("one batch merge", ns(t)); // batch
        }
        for (name, spent) in total {
            let ms = spent as f64 / rounds as f64 / 1e6;
            println!("{name:<36} {ms:>9.3} ms in total, {:>8.2} us per branch", ms * 1e3 / n as f64);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, mode, counts @ ..] = args.as_slice() else {
        panic!("usage: branch_scale DIR forks|ram|merges [LIVE BRANCHES]...")
    };
    let dir = Path::new(dir);
    let db = open(dir);
    match mode.as_str() {
        "merges" => merges(&db, dir),
        "ram" | "forks" => {
            for n in counts {
                let n = n.parse().unwrap();
                if mode == "ram" { ram(&db, n) } else { forks(&db, n) }
            }
        }
        // For a profiler: one thing over and over.
        "hot-fork" => {
            let names: Vec<String> = (0..4096).map(|i| format!("trajectory-{i}")).collect();
            let t = Instant::now();
            while t.elapsed().as_secs() < 3 {
                let ids: Vec<_> = names.iter().map(|n| db.fork_memory_branch(AGENT, n)).collect();
                ids.iter().for_each(|&id| db.discard_memory_branch(id).unwrap());
            }
        }
        "hot-shared-fork" => thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    let t = Instant::now();
                    while t.elapsed().as_secs() < 3 {
                        let ids = [(); 64].map(|()| db.fork_memory_branch(AGENT, "trajectory"));
                        ids.iter().for_each(|&id| db.discard_memory_branch(id).unwrap());
                    }
                });
            }
        }),
        "hot-merge" => { // batch
            for mut run in 0..30 { // batch
                let ids = winners(&db, 1024, &mut run); // batch
                assert!(db.merge_memory_branches(&ids).iter().all(Result::is_ok)); // batch
            } // batch
            std::process::exit(0); // batch
        } // batch
        _ => panic!("unknown mode {mode}"),
    }
    drop(db);
    let _ = std::fs::remove_dir_all(dir);
}

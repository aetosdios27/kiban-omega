use kiban_omega::{
    db::{KibanOmega, KibanOmegaOptions},
    sim::SimBackend,
};
use std::{
    sync::{Arc, Barrier},
    time::Instant,
};
const N: usize = 32768;
use kiban_omega::wal::{FileBackend, StorageBackend};
use std::path::Path;

fn trial<B: StorageBackend>(work: &str, threads: usize, backend: Arc<B>, path: Option<&Path>) {
    let opts = KibanOmegaOptions {
        num_lanes: 8,
        arena_capacity: 8 << 20,
        ..Default::default()
    };
    let db = KibanOmega::open_with_backend(backend, opts.clone()).unwrap();
    let keys = if work != "overwrite" { N } else { 2048 };
    if work != "insert" {
        for k in 0..keys {
            db.put_key((k % threads) as u16, &k.to_le_bytes(), &[0; 64])
                .unwrap();
        }
        assert!(db.compact().lthash_verified);
    }
    let start = Barrier::new(threads + 1);
    let ready = Barrier::new(threads + 1);
    let mut latency = Vec::new();
    let elapsed = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|lane| {
                let (db, start, ready) = (&db, &start, &ready);
                scope.spawn(move || {
                    let mut times = Vec::with_capacity(N / threads);
                    ready.wait();
                    start.wait();
                    for i in (lane..N).step_by(threads) {
                        let k = (i % keys).to_le_bytes();
                        let v = [(i / keys + 1) as u8; 64];
                        let t = Instant::now();
                        db.put_key(lane as u16, &k, &v).unwrap();
                        if path.is_some() && (i / threads + 1).is_multiple_of(256) {
                            db.wal().flush_and_sync_lane(lane as u16).unwrap();
                        }
                        times.push(t.elapsed().as_nanos() as u64);
                    }
                    (Instant::now(), times)
                })
            })
            .collect();
        ready.wait();
        let t = Instant::now();
        start.wait();
        handles
            .into_iter()
            .map(|h| {
                let (end, mut samples) = h.join().unwrap();
                latency.append(&mut samples);
                end - t
            })
            .max()
            .unwrap()
    });
    for k in 0..keys {
        assert_eq!(
            db.get_key(&k.to_le_bytes()).unwrap(),
            [(N / keys) as u8; 64]
        );
    }
    drop(db);
    if let Some(path) = path {
        let reopened =
            KibanOmega::open_with_backend(Arc::new(FileBackend::open(path, 8).unwrap()), opts)
                .unwrap();
        for k in 0..keys {
            assert_eq!(reopened.get_key(&k.to_le_bytes()).unwrap(), [1; 64]);
        }
    }
    latency.sort_unstable();
    println!(
        "{work},{threads},{:.0},{},{}",
        N as f64 / elapsed.as_secs_f64(),
        latency[N / 2],
        latency[N * 99 / 100]
    );
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let work = &args[1];
    let threads = args[2].parse().unwrap();
    assert!(matches!(threads, 1 | 2 | 4 | 8));
    match work.as_str() {
        "file256" => {
            let path = Path::new(&args[3]);
            std::fs::create_dir(path).unwrap();
            trial(
                work,
                threads,
                Arc::new(FileBackend::open(path, 8).unwrap()),
                Some(path),
            );
        }
        "insert" | "overwrite" => trial(work, threads, Arc::new(SimBackend::new(8)), None),
        _ => panic!("expected insert, overwrite or file256"),
    }
}

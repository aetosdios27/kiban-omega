use kiban_omega::{
    db::{KibanOmega, KibanOmegaOptions},
    sim::SimBackend,
};
use std::{
    sync::{Arc, Barrier},
    time::Instant,
};
const N: usize = 32768;
fn trial(work: &str, threads: usize, wide: bool, round: usize) {
    let db = KibanOmega::open_with_backend(
        Arc::new(SimBackend::new(8)),
        KibanOmegaOptions {
            num_lanes: 8,
            arena_capacity: 8 << 20,
            ..Default::default()
        },
    )
    .unwrap();
    let keys = if work == "insert" { N } else { 2048 };
    if work != "insert" {
        for k in 0..keys {
            db.put_key((k % threads) as u16, &k.to_le_bytes(), &[0; 64])
                .unwrap();
        }
        assert!(db.compact().lthash_verified);
    }
    let put = if wide {
        KibanOmega::put_key
    } else {
        KibanOmega::narrow_control
    };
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
                        put(db, lane as u16, &k, &v).unwrap();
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
    latency.sort_unstable();
    println!(
        "{work},{threads},{round},{},{:.0},{},{}",
        if wide { "wide" } else { "narrow" },
        N as f64 / elapsed.as_secs_f64(),
        latency[N / 2],
        latency[N * 99 / 100]
    );
}
fn main() {
    println!("work,threads,round,scope,ops_s,p50_ns,p99_ns");
    for round in 0..=6 {
        for work in ["insert", "overwrite"] {
            for threads in [1, 2, 4, 8] {
                for wide in [round % 2 == 0, round % 2 != 0] {
                    trial(work, threads, wide, round);
                }
            }
        }
    }
}

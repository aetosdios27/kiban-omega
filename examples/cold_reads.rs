//! Lookups and scans in the cold tier's in-memory index, for several shapes of keys.
//!
//! `cargo run --release --example cold_reads [keys] [lanes] [shape]`. Prints the median time per
//! call in µs, and a checksum of all results: two builds did the same work if it agrees.
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::sim::SimBackend;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

fn mix(i: u64) -> u64 {
    let z = (i ^ (i >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Key number `i` of `n`.
fn key(shape: &str, i: u64, n: u64) -> Vec<u8> {
    match shape {
        // Every key has its own first 8 bytes.
        "spread" => format!("{:016x}", mix(i)),
        // Two values of the first 8 bytes in all.
        "prefixes" => format!("{}/{i:012}", ["messages", "sessions"][(i % 2) as usize]),
        // 8 bytes of user, 20 keys each; but the first user has 1% of all keys.
        "one-big" if i < n / 100 => format!("u:{:08}:{i:08}", 0),
        "one-big" => format!("u:{:08}:{i:08}", i / 20),
        _ => unreachable!(),
    }
    .into_bytes()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, or: u64| args.get(i).map_or(or, |a| a.parse().expect("a number"));
    let (n, lanes) = (number(0, 400_000), number(1, 4) as usize);
    let mut sum = 0u64;
    let mut time = |shape: &str, what: &str, calls: u64, f: &mut dyn FnMut(u64) -> u64| {
        let mut times: Vec<f64> = (0..calls)
            .map(|i| {
                let t = Instant::now();
                sum = sum.rotate_left(1) ^ black_box(f(i));
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        times.sort_unstable_by(f64::total_cmp);
        println!("{shape:9} {what:22} {:10.2}", times[times.len() / 2]);
    };
    for shape in ["spread", "prefixes", "one-big"] {
        if args.get(2).is_some_and(|only| only != shape) {
            continue;
        }
        let opts = KibanOmegaOptions { num_lanes: lanes, ..Default::default() };
        let db = KibanOmega::open_with_backend(Arc::new(SimBackend::new(lanes)), opts).unwrap();
        for i in 0..n {
            db.put(&key(shape, i, n), &[7; 64]).unwrap();
        }
        let any = |i: u64| key(shape, mix(i) % n, n);
        let rows = |r: Vec<(Vec<u8>, Vec<u8>)>| r.iter().map(|(k, v)| k[k.len() - 1] as u64 + v[0] as u64).sum::<u64>();

        // Nothing is compacted yet, so all keys are in the deltas.
        db.scan(b"", None, 1);
        time(shape, "put new, scan 10", 20, &mut |i| {
            db.put(&[&any(i)[..], b"+"].concat(), b"v").unwrap();
            rows(db.scan(&any(i), None, 10))
        });
        assert!(db.compact().lthash_verified);
        // Older versions kept the merged keys in their sorted list until the next new key.
        time(shape, "scan 1000, compacted", 10, &mut |i| rows(db.scan(&any(i), None, 1000)));
        for i in 0..1000 {
            db.put(&[&any(i)[..], b"#"].concat(), b"v").unwrap();
        }

        // 64 lookups per sample, as one is about as short as the clock can tell.
        time(shape, "64 gets", 2000, &mut |i| (0..64).map(|j| db.get(&any(i * 64 + j)).unwrap()[0] as u64).sum());
        time(shape, "64 gets, absent", 2000, &mut |i| {
            (0..64).map(|j| db.get(&[&any(i * 64 + j)[..], b"-"].concat()).is_some() as u64).sum()
        });
        time(shape, "get_batch 256", 500, &mut |i| {
            let keys: Vec<_> = (0..256).map(|j| any(i * 256 + j)).collect();
            let keys: Vec<_> = keys.iter().map(|k| &k[..]).collect();
            db.get_batch(&keys).iter().map(|v| v.as_ref().unwrap()[0] as u64).sum()
        });
        for (limit, calls) in [(1, 1000), (10, 500), (100, 100), (1000, 20), (10_000, 5)] {
            time(shape, &format!("scan {limit}"), calls, &mut |i| rows(db.scan(&any(i), None, limit)));
        }
        let keys: Vec<_> = (0..256).map(any).collect();
        let keys: Vec<_> = keys.iter().map(|k| &k[..]).collect();
        time(shape, "same get_batch 256", 500, &mut |_| {
            db.get_batch(&keys).iter().map(|v| v.as_ref().unwrap()[0] as u64).sum()
        });
        time(shape, "put over", 20_000, &mut |i| {
            db.put(&any(i), &[7; 64]).unwrap();
            0
        });
        time(shape, "put new", 20_000, &mut |i| {
            db.put(&[&any(i)[..], b"*"].concat(), &[7; 64]).unwrap();
            0
        });
        let stop = AtomicBool::new(false);
        let mut waits: Vec<f64> = std::thread::scope(|s| {
            s.spawn(|| {
                (0..).take_while(|_| !stop.load(Relaxed)).for_each(|i| drop(db.scan(&any(i), None, 10_000)))
            });
            let waits = (0..200_000).map(|i| {
                let t = Instant::now();
                db.put(&any(i), &[7; 64]).unwrap();
                t.elapsed().as_secs_f64() * 1e6
            });
            let waits = waits.collect();
            stop.store(true, Relaxed);
            waits
        });
        waits.sort_unstable_by(f64::total_cmp);
        println!("{shape:9} {:22} {:10.2}", "put p99.9, scanning", waits[waits.len() * 999 / 1000]);
        println!("{shape:9} {:22} {:10.2}", "put max, scanning", waits[waits.len() - 1]);
    }
    println!("checksum {sum:016x}");
}

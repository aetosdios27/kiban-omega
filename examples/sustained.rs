//! File-backed stress test. Pass a fresh directory, key count, value size,
//! operations per epoch, write percentage, and number of epochs.
use kiban_omega::{
    compress::LangCodec,
    db::{KibanOmega, KibanOmegaOptions},
    wal::FileBackend,
};
use std::{
    path::Path,
    sync::{Arc, Barrier},
    time::Instant,
};
const LANES: usize = 8;
fn key(n: usize) -> [u8; 11] {
    let mut k = *b"kv:00000000";
    k[3..].copy_from_slice(&(n as u64).to_le_bytes());
    k
}
fn fill(v: &mut [u8], id: usize, version: u64) {
    v[..8].copy_from_slice(&(id as u64).to_le_bytes());
    v[8..16].copy_from_slice(&version.to_le_bytes());
}
fn next(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as usize
}
fn stats(label: &str, mut times: Vec<u64>) {
    times.sort_unstable();
    let n = times.len();
    if n > 0 {
        println!(
            "{label} n={n} p50={} p99={} p999={} max={} ns",
            times[n / 2],
            times[n * 99 / 100],
            times[n * 999 / 1000],
            times[n - 1]
        );
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let [n, size, ops, pct, epochs]: [usize; 5] =
        std::array::from_fn(|i| args[i + 2].parse().unwrap());
    assert!(
        n >= LANES
            && n.is_multiple_of(LANES)
            && size >= 16
            && ops.is_multiple_of(LANES)
            && ops >= 8192
            && pct > 0
            && pct < 100
            && epochs > 0
    );
    std::fs::create_dir(path).unwrap();
    let template: Vec<u8> = b"memory: the quick brown fox jumped over the lazy dog. "
        .iter()
        .copied()
        .cycle()
        .take(size)
        .collect();
    let opts = KibanOmegaOptions {
        num_lanes: LANES,
        arena_capacity: 8 << 20,
        enable_dedup: false,
        enable_parity: true,
        lang_codec: Some(LangCodec::train([template.as_slice()])),
        ..Default::default()
    };
    let open = || {
        KibanOmega::open_with_backend(
            Arc::new(FileBackend::open(path, LANES).unwrap()),
            opts.clone(),
        )
        .unwrap()
    };
    let db = open();
    let mut versions = vec![vec![0u64; n / LANES]; LANES];
    let t = Instant::now();
    std::thread::scope(|s| {
        for lane in 0..LANES {
            let db = &db;
            let mut v = template.clone();
            s.spawn(move || {
                for j in 0..n / LANES {
                    let id = j * LANES + lane;
                    fill(&mut v, id, 0);
                    db.put_key(lane as u16, &key(id), &v).unwrap();
                    if j % 2048 == 2047 {
                        db.wal().flush_and_sync_lane(lane as u16).unwrap();
                    }
                }
            });
        }
    });
    db.sync_all().unwrap();
    println!(
        "loaded {n} keys {size}B in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    let mut elapsed = 0.;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut syncs = Vec::new();
    for epoch in 0..epochs {
        let gate = Barrier::new(LANES + 1);
        let ready = Barrier::new(LANES + 1);
        let (secs, compact, compressed) = std::thread::scope(|scope| {
            let workers: Vec<_> = versions
                .iter_mut()
                .enumerate()
                .map(|(lane, vs)| {
                    let (db, gate, ready) = (&db, &gate, &ready);
                    let mut value = template.clone();
                    scope.spawn(move || {
                        let mut seed = (epoch as u64 + 1) * 7919 + lane as u64;
                        let mut stats: [Vec<u64>; 3] = std::array::from_fn(|_| Vec::new());
                        let mut pending = 0;
                        ready.wait();
                        for i in 0..ops / LANES {
                            if i == ops / LANES / 4 {
                                gate.wait();
                            }
                            let j = next(&mut seed) % vs.len();
                            let id = j * LANES + lane;
                            let write = next(&mut seed) % 100 < pct;
                            vs[j] += write as u64;
                            fill(&mut value, id, vs[j]);
                            let k = key(id);
                            let op = Instant::now();
                            if write {
                                db.put_key(lane as u16, &k, &value).unwrap();
                                stats[1].push(op.elapsed().as_nanos() as u64);
                                pending += 1;
                                if pending == 256 {
                                    let t = Instant::now();
                                    db.wal().flush_and_sync_lane(lane as u16).unwrap();
                                    stats[2].push(t.elapsed().as_nanos() as u64);
                                    pending = 0;
                                }
                            } else {
                                let got = db.get_key(&k).unwrap();
                                stats[0].push(op.elapsed().as_nanos() as u64);
                                assert!(got == value, "bad read {id} epoch {epoch}");
                            }
                        }
                        stats
                    })
                })
                .collect();
            let start = Instant::now();
            ready.wait();
            gate.wait();
            let c = Instant::now();
            let report = db.compact();
            let compact = c.elapsed().as_secs_f64();
            assert!(
                report.lthash_verified
                    && report.crc_combine_verified
                    && report.cold_compressed_records > 0,
                "{report:?}"
            );
            let results: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            db.sync_all().unwrap();
            let secs = start.elapsed().as_secs_f64();
            for [r, w, f] in results {
                reads.extend(r);
                writes.extend(w);
                syncs.extend(f);
            }
            (secs, compact, report.cold_compressed_records)
        });
        elapsed += secs;
        println!(
            "epoch={epoch} elapsed={secs:.3}s compact={compact:.3}s compressed={compressed} ops/s={:.0}",
            ops as f64 / secs
        );
    }
    println!(
        "mixed ops/s={:.0} elapsed={elapsed:.3}s",
        (ops * epochs) as f64 / elapsed
    );
    stats("read", reads);
    stats("put", writes);
    stats("sync256", syncs);
    let mut seed = 991;
    for batch in [32, 256] {
        let mut times = Vec::new();
        let mut value = template.clone();
        for _ in 0..(262144 / batch) {
            let ids: Vec<_> = (0..batch).map(|_| next(&mut seed) % n).collect();
            let keys: Vec<_> = ids.iter().map(|&i| key(i)).collect();
            let refs: Vec<_> = keys.iter().map(|k| k.as_slice()).collect();
            let t = Instant::now();
            let results = db.get_batch_pipelined(&refs);
            times.push(t.elapsed().as_nanos() as u64);
            for (id, got) in ids.into_iter().zip(results) {
                fill(&mut value, id, versions[id % LANES][id / LANES]);
                assert!(got.as_ref() == Some(&value));
            }
        }
        stats(&format!("batch{batch}"), times);
    }
    let t = Instant::now();
    drop(db); // clean close: syncs and, by default, writes a checkpoint
    println!("close={:.3}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let recovered = open();
    println!("reopen={:.3}s", t.elapsed().as_secs_f64());
    let mut value = template.clone();
    for id in 0..n {
        fill(&mut value, id, versions[id % LANES][id / LANES]);
        assert!(
            recovered.get_key(&key(id)).as_ref() == Some(&value),
            "bad replay {id}"
        );
    }
    println!(
        "verified={n} {}",
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find(|l| l.starts_with("VmHWM"))
            .unwrap()
    );
}

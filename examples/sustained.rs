//! File-backed stress test. Pass a fresh directory, key count, value size,
//! operations per epoch, write percentage, and number of epochs.
//!
//! Optional environment settings:
//! - `KIBAN_COMMIT_MODE`:
//!   - `sync` / `flush_and_sync_lane` (default): inline `flush_and_sync_lane` every 256 writes
//!     (data + parity durable; max 256 unacknowledged writes per lane).
//!   - `commit` / `flush_lane_for_commit`: inline `flush_lane_for_commit` every 256 writes
//!     (one data fsync, parity synced later; max 256 unacknowledged writes per lane).
//!   - `overlap` / `overlapped` / `overlap_sync`: one helper thread per lane calls
//!     `flush_and_sync_lane` with at most one commit in flight while the worker keeps running
//!     (data + parity durable per commit; max 512 unacknowledged writes per lane).
//!   - `overlap_commit` / `overlapped_commit`: one helper thread per lane calls
//!     `flush_lane_for_commit` with at most one commit in flight while the worker keeps running
//!     (one data fsync, parity synced later; max 512 unacknowledged writes per lane).
use kiban_omega::{
    compress::LangCodec,
    db::{KibanOmega, KibanOmegaOptions},
    wal::FileBackend,
};
use std::{
    path::Path,
    sync::{Arc, Barrier, mpsc},
    time::Instant,
};

const LANES: usize = 8;
const SYNC_BATCH: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommitMode {
    Sync,
    Commit,
    OverlapSync,
    OverlapCommit,
}

impl CommitMode {
    fn from_env() -> Self {
        match std::env::var("KIBAN_COMMIT_MODE")
            .unwrap_or_else(|_| "sync".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "sync" | "flush_and_sync_lane" => Self::Sync,
            "commit" | "flush_lane_for_commit" => Self::Commit,
            "overlap" | "overlapped" | "overlap_sync" | "overlapped_sync" => Self::OverlapSync,
            "overlap_commit" | "overlapped_commit" => Self::OverlapCommit,
            other => panic!(
                "unknown KIBAN_COMMIT_MODE={other:?}; expected one of: \
                 sync (flush_and_sync_lane), commit (flush_lane_for_commit), \
                 overlap (overlapped), overlap_commit"
            ),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Commit => "commit",
            Self::OverlapSync => "overlap",
            Self::OverlapCommit => "overlap_commit",
        }
    }

    fn flush_fn_name(self) -> &'static str {
        match self {
            Self::Sync | Self::OverlapSync => "flush_and_sync_lane",
            Self::Commit | Self::OverlapCommit => "flush_lane_for_commit",
        }
    }

    fn parity_sync_note(self) -> &'static str {
        match self {
            Self::Sync | Self::OverlapSync => "inline",
            Self::Commit | Self::OverlapCommit => "deferred",
        }
    }

    fn is_overlapped(self) -> bool {
        matches!(self, Self::OverlapSync | Self::OverlapCommit)
    }

    fn max_unacked_per_lane(self) -> usize {
        if self.is_overlapped() {
            // Up to one 256-write batch in flight on the helper thread plus up to 256
            // newly buffered writes before the worker blocks waiting for the in-flight commit.
            SYNC_BATCH * 2
        } else {
            SYNC_BATCH
        }
    }

    fn flush_lane(self, db: &KibanOmega<FileBackend>, lane: u16) {
        match self {
            Self::Sync | Self::OverlapSync => {
                db.wal().flush_and_sync_lane(lane).unwrap();
            }
            Self::Commit | Self::OverlapCommit => {
                db.wal().flush_lane_for_commit(lane).unwrap();
            }
        }
    }
}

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

fn pct_idx(n: usize, num: u128, den: u128) -> usize {
    ((n as u128 * num / den) as usize).min(n - 1)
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

fn stats_with_p9999(legacy_label: &str, latency_label: &str, mut times: Vec<u64>) {
    times.sort_unstable();
    let n = times.len();
    if n > 0 {
        let p50 = times[n / 2];
        let p99 = times[pct_idx(n, 99, 100)];
        let p999 = times[pct_idx(n, 999, 1000)];
        let p9999 = times[pct_idx(n, 9999, 10_000)];
        let max = times[n - 1];
        println!("{legacy_label} n={n} p50={p50} p99={p99} p999={p999} max={max} ns");
        println!(
            "latency {latency_label} n={n} p50={p50} p99={p99} p99.9={p999} p99.99={p9999} max={max} ns"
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
    let commit_mode = CommitMode::from_env();
    println!(
        "commit_mode={} flush_fn={} max_unacked_per_lane={} parity_sync={}",
        commit_mode.name(),
        commit_mode.flush_fn_name(),
        commit_mode.max_unacked_per_lane(),
        commit_mode.parity_sync_note(),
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
    let mut steady_elapsed = 0.;
    let mut steady_epochs = 0usize;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut syncs = Vec::new();
    for epoch in 0..epochs {
        let gate = Barrier::new(LANES + 1);
        let ready = Barrier::new(LANES + 1);
        let (secs, compact, compressed, compact_start, compact_done, workers_done) =
            std::thread::scope(|scope| {
                let mut helpers = Vec::new();
                let workers: Vec<_> = versions
                    .iter_mut()
                    .enumerate()
                    .map(|(lane, vs)| {
                        let (db, gate, ready) = (&db, &gate, &ready);
                        let mut value = template.clone();
                        let overlap_ch = if commit_mode.is_overlapped() {
                            let (req_tx, req_rx) = mpsc::sync_channel::<()>(1);
                            let (done_tx, done_rx) = mpsc::sync_channel::<u64>(1);
                            let helper = scope.spawn(move || {
                                while req_rx.recv().is_ok() {
                                    let t = Instant::now();
                                    commit_mode.flush_lane(db, lane as u16);
                                    let _ = done_tx.send(t.elapsed().as_nanos() as u64);
                                }
                            });
                            helpers.push(helper);
                            Some((req_tx, done_rx))
                        } else {
                            None
                        };
                        scope.spawn(move || {
                            let mut seed = (epoch as u64 + 1) * 7919 + lane as u64;
                            let mut stats: [Vec<u64>; 3] = std::array::from_fn(|_| Vec::new());
                            let mut pending = 0;
                            let mut in_flight = false;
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
                                    if pending == SYNC_BATCH {
                                        if let Some((ref req_tx, ref done_rx)) = overlap_ch {
                                            if in_flight {
                                                stats[2].push(done_rx.recv().unwrap());
                                            }
                                            req_tx.send(()).unwrap();
                                            in_flight = true;
                                        } else {
                                            let t = Instant::now();
                                            commit_mode.flush_lane(db, lane as u16);
                                            stats[2].push(t.elapsed().as_nanos() as u64);
                                        }
                                        pending = 0;
                                    }
                                } else {
                                    let got = db.get_key(&k).unwrap();
                                    stats[0].push(op.elapsed().as_nanos() as u64);
                                    assert!(got == value, "bad read {id} epoch {epoch}");
                                }
                            }
                            if let Some((req_tx, done_rx)) = overlap_ch {
                                if in_flight {
                                    stats[2].push(done_rx.recv().unwrap());
                                }
                                drop(req_tx);
                            }
                            let finished_at = Instant::now();
                            (stats, finished_at)
                        })
                    })
                    .collect();
                let start = Instant::now();
                ready.wait();
                gate.wait();
                let c = Instant::now();
                let compact_start = c.saturating_duration_since(start).as_secs_f64();
                let report = db.compact();
                let compact_end = Instant::now();
                let compact = compact_end.saturating_duration_since(c).as_secs_f64();
                let compact_done = compact_end.saturating_duration_since(start).as_secs_f64();
                assert!(
                    report.lthash_verified
                        && report.crc_combine_verified
                        && report.cold_compressed_records > 0,
                    "{report:?}"
                );
                let results: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
                for h in helpers {
                    h.join().unwrap();
                }
                let max_worker_end = results
                    .iter()
                    .map(|(_, t)| *t)
                    .max()
                    .unwrap_or(start);
                let workers_done = max_worker_end
                    .saturating_duration_since(start)
                    .as_secs_f64();
                db.sync_all().unwrap();
                let secs = start.elapsed().as_secs_f64();
                for ([r, w, f], _) in results {
                    reads.extend(r);
                    writes.extend(w);
                    syncs.extend(f);
                }
                (
                    secs,
                    compact,
                    report.cold_compressed_records,
                    compact_start,
                    compact_done,
                    workers_done,
                )
            });
        elapsed += secs;
        if epoch >= 2 {
            steady_elapsed += secs;
            steady_epochs += 1;
        }
        println!(
            "epoch={epoch} elapsed={secs:.3}s compact={compact:.3}s compressed={compressed} ops/s={:.0}",
            ops as f64 / secs
        );
        let delta = compact_done - workers_done;
        println!(
            "epoch_timing={epoch} compact_start={compact_start:.3}s compact_done={compact_done:.3}s workers_done={workers_done:.3}s delta_compact_minus_workers={delta:+.3}s"
        );
    }
    println!(
        "mixed ops/s={:.0} elapsed={elapsed:.3}s",
        (ops * epochs) as f64 / elapsed
    );
    if steady_epochs > 0 {
        println!(
            "steady_state ops/s={:.0} elapsed={steady_elapsed:.3}s epochs={steady_epochs} (excluding first 2 epochs)",
            (ops * steady_epochs) as f64 / steady_elapsed
        );
    } else {
        println!("steady_state ops/s=n/a elapsed=0.000s epochs=0 (requires >2 epochs)");
    }
    stats_with_p9999("read", "get", reads);
    stats_with_p9999("put", "put", writes);
    stats_with_p9999("sync256", "sync", syncs);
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

# Open-loop mixed read/write benchmark

[examples/open_loop.rs](../examples/open_loop.rs) measures `KibanOmega` over
`FileBackend` at a fixed aggregate offered arrival rate with concurrent
`db.compact()`, explicit durability-sync modes, separate scheduled-arrival and
service latency distributions, and full reopen verification.

Unlike the closed-loop worker harness in
[examples/sustained.rs](../examples/sustained.rs), requests are scheduled on an
independent generator clock (`run_start + seq / rate`) and pushed into per-lane
FIFO queues without waiting for worker completion. When compaction or sync work
blocks a worker, arrivals continue queueing and the resulting backlog shows up
in `queue_wait` and `arrival` latency instead of being omitted.

## Build and smoke run

Run from the repository root on Linux using a fresh directory on a real
disk-backed filesystem (note: `/tmp` is often `tmpfs`, which hides real
`fdatasync` latency).

```sh
cargo build --release --example open_loop
BASE=$(mktemp -d target/open-loop-smoke-XXXXXX)
./target/release/examples/open_loop \
  --dir "$BASE/batch" \
  --lanes 4 --keys 4096 --value-size 256 \
  --rate 5000 --ops 4000 --write-pct 20 --seed 42 \
  --compactions 2 --sync-mode batch --sync-every 64
rm -rf "$BASE"
```

Pass `--help` for all flags. The target `--dir` must not already exist.

## Workload and oracle

- **Ownership and exactness**: Key `id` maps to lane `id % lanes`, and one
  dedicated worker thread drains each lane's FIFO queue in dispatch order.
  Because the generator updates the per-key version oracle when enqueueing,
  every read checks exact byte equality against the expected version with zero
  cross-lane races.
- **Payloads**: Each value stores `id (u64 LE) || version (u64 LE)` followed by
  repeating text. `LangCodec` trains on that text template (with dedup off and
  `GF(2^8)` parity on by default) so cold compaction exercises compression.
- **Preload**: All `--keys` are loaded at version `0` and synced with
  `db.sync_all()` outside the throughput window.
- **Concurrent compaction**: A separate thread triggers `--compactions` calls
  to `db.compact()` evenly across the offered window `(c + 1) / (C + 1)` without
  worker barriers. Every compaction must report `lthash=true` and `crc=true`;
  when `--compactions > 0` and `--value-size >= 64`, total
  `cold_compressed_records` across the run must be `> 0`.
- **Reopen verification**: After the workload drains and final `db.sync_all()`
  completes, the database is closed, reopened from disk via `FileBackend`, and
  every key `0..keys` is read back and compared byte-for-byte against the
  oracle. `frames_healed` and Linux `VmHWM` are reported alongside reopen and
  verify timings.

## Latency and throughput definitions

The aggregate backlog counts queued requests and the generator’s pending reservation. It excludes requests in service. Generator lag is sampled under the queue lock just before insertion. The original smoke table below predates this refinement and sampled generator lag before key selection. Arrival latency uses the same scheduled clock in both versions.

All latency percentiles use nearest-rank (`ceil(len * p / 1000) - 1`, reported
in microseconds with `mean`, `p50`, `p90`, `p95`, `p99`, `p999`, and `max`).

| Metric | Definition |
| --- | --- |
| `gen_lag` | `enqueued_at - scheduled_at`; confirms the generator kept up with `--rate`. |
| `queue_wait` | `dequeued_at - scheduled_at` (includes generator lag and queue backlog). |
| `service` | `done_at - dequeued_at` (execution time of the DB operation and any inline sync). |
| `arrival` | `done_at - scheduled_at` (`queue_wait + service`; full scheduled-arrival latency). |
| `write_put_service` | `db.put_key` time alone (in-memory WAL append + ordered shard update). |
| `write_sync_wait` | Time spent in `wait_durable` or `flush_and_sync_lane` during that write (`0` when buffered). |
| `sync_batch` | Per-call latency of periodic `flush_and_sync_lane` in `batch` mode. |
| `offered_ops_s` | Configured fixed arrival rate `--rate`. |
| `dispatch_ops_s` | `ops / dispatch_secs` (actual pacing rate achieved by generator). |
| `achieved_ops_s` | `ops / total_secs` (open-loop window plus queue drain, before final `sync_all`). |
| `achieved_with_sync_ops_s` | `ops / total_with_sync_secs` (includes waiting for compaction and final `sync_all`). |

`--max-queue` (default `262144`) bounds peak queued backlog so an unsustainable
rate fails explicitly instead of exhausting memory.

## Durability sync modes

The benchmark separates foreground buffered appends from durable syncs:

| `--sync-mode` | Foreground write path | Durability guarantee at write ack | End-of-run `db.sync_all()` |
| --- | --- | --- | --- |
| `buffered` | `put_key` only | None (in-memory WAL frame only; zero foreground `fdatasync`). | Makes all remaining data and parity durable. |
| `batch` | `put_key`; every `--sync-every` writes per lane calls `wal().flush_and_sync_lane(lane)` | Only the triggering write is data+parity durable at ack; others are buffered until the next batch sync, bg flusher, compaction, or final sync. | Covers remaining buffered writes and parity. |
| `commit` | `put_key` + `wal().wait_durable(tok)` (`flush_lane_for_commit`) | Data file `fdatasync` completed; parity is written but synced later by bg flusher or `sync_all`. | Syncs dirty parity files. |
| `full` | `put_key` + `wal().flush_and_sync_lane(lane)` | Both data and parity `fdatasync` completed. | No remaining dirty data or parity (`final_sync_ms` near `0`). |

Pass `--bg-flusher` (default: off) to start `wal().start_background_flusher()`
with `--bg-flush-ms` (default: `2`), matching `KibanOmega::open`. Because each
lane has one worker thread, `commit` mode executes one waiter at a time and
does not showcase multi-waiter leader-follower group commit batching.

## Observed smoke results (btrfs)

Measured on this machine over `btrfs` (`/dev/mapper/omarchy_root`, inside
`target/open-loop-smoke-*`, removed after each run) with `--lanes 4 --keys 4096
--value-size 256 --write-pct 20 --seed 42 --parity true --dedup false
--bg-flusher false`. Single unpinned runs on a shared desktop machine; treat as
smoke checks, not steady-state performance claims.

| Run | Rate | Ops | Compactions | Max pending (lane) | `all_service` p50 / p99 / max (µs) | `all_arrival` p50 / p99 / max (µs) | `write_sync_wait` p50 (µs) | Final sync (ms) | Reopen / verify (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `batch` (`every=64`) | 5000 | 4000 | 2 (43.8, 40.4 ms) | 215 (62) | 1.51 / 21.33 / 43720.28 | 7.61 / 38454.41 / 43723.72 | 0.00 (`sync_batch` 1994.62) | 6.92 | 23.94 / 0.71 |
| `buffered` | 5000 | 2000 | 1 (40.9 ms) | 200 (57) | 1.60 / 19.28 / 40768.22 | 8.60 / 36837.90 / 40774.20 | — | 13.42 | 22.76 / 0.69 |
| `commit` | 2000 | 500 | 1 (38.4 ms) | 73 (24) | 1.79 / 1951.00 / 37998.46 | 10.98 / 35876.72 / 38001.08 | 596.65 (data only) | 2.24 | 19.73 / 0.68 |
| `full` | 2000 | 500 | 1 (36.0 ms) | 74 (24) | 1.50 / 15482.27 / 33511.97 | 12.92 / 36519.31 / 40525.49 | 1237.80 (data+parity) | 0.00 | 19.04 / 0.67 |
| `batch` (no compact) | 5000 | 2000 | 0 | 22 (21) | 1.71 / 16.81 / 15287.95 | 7.47 / 1930.98 / 15292.25 | 0.00 (`sync_batch` 1922.38) | 5.68 | 14.41 / 0.67 |

Key observations from these smoke runs:

- **Scheduled-arrival tail vs service tail**: In the 2-compaction `batch` run,
  `all_service` p99 was `21.33 µs` while `all_arrival` p99 jumped to
  `38.45 ms` (1,803× higher) because `db.compact()` holds all ordered shard
  locks while ~215 requests queued up across the four lanes.
- **Generator stayed ahead**: `gen_lag` p99 was `0.07–0.50 µs` across all runs
  (max `167.58 µs`).
- **Durability cost distinction**: Foreground `write_put_service` p50 stayed
  `~6–9 µs` in every mode. Data-only commit sync (`commit`) had `596.65 µs` p50
  and left `2.24 ms` of parity sync for `final_sync_ms`; data+parity sync
  (`full`) had `1,237.80 µs` p50 and `0.00 ms` final sync.
- **Integrity and recovery**: All compactions passed `lthash=true` and
  `crc=true` (`cold_compressed=4096` on compaction 0, and `254` newly
  overwritten keys on compaction 1 in the 4,000-op run). Every run reopened and
  verified all `4096` keys with `frames_healed=0` and `VmHWM` under `28 MiB`.
- **Filesystem caveat**: The same smoke runs placed under `/tmp` (`tmpfs`)
  reported `~6–7 µs` `write_sync_wait` p50 in `commit` and `full` because
  `tmpfs` does not flush to persistent storage.

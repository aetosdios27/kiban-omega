# diskrace

Fair, reproducible out-of-memory benchmark harness comparing `kiban-omega` (`PocketL0Config::cold_on_disk = true`) against tuned RocksDB (`rocksdb = "=0.25.0"`) inside a memory-capped container where Linux page cache counts toward the memory limit.

## Build

```bash
cd tools/diskrace
cargo build --release -j 8
```

Standalone crate (`[workspace]` in `Cargo.toml`) so the main `kiban-omega` workspace does not pull in `rocksdb` or `clang`.

## Run

Inside Docker (`--memory=1g --memory-swap=1g --network none --security-opt seccomp=unconfined --user $(id -u):$(id -g) debian:stable-slim`):

```bash
./run.sh kiban   /path/to/empty-dir --memory 1g --keys 40000000 --value 100 --secs 5
./run.sh rocksdb /path/to/empty-dir --memory 1g --keys 40000000 --value 100 --secs 5 --preset balanced
```

Add `--settle` to wait for background compactions/merges before phase 2, and `--rest 20` to then leave the drive alone for a while. After a load it is hot and still busy with itself, and reads can take twice as long, of either engine.
`run.sh` passes `MALLOC_ARENA_MAX=2` to both engines by default so glibc on many-core hosts does not hoard ~150+ MiB of freed compaction/sort arenas inside small cgroup limits (override with `MALLOC_ARENA_MAX=`).
Set `DISKRACE_RUNNER=systemd` to run with an equivalent `systemd-run --user --scope` cgroup v2 cap (`MemoryMax` + `MemorySwapMax=0`) if Docker overlayfs is unavailable.

## Output

One JSON line per phase to stdout (`load`, optional `settle`, `get_1t`, `get_16t`, `absent_1t`, `absent_16t`, `scan_100`, `mixed_uniform`, `mixed_zipf`, `reopen`), reporting:

- `ops`, `ops_per_s`, `elapsed_s`
- `read_ops`, `read_ops_per_s`, `read_us` (`p50`, `p99`, `p999`, `p9999`, `max`)
- `write_ops`, `write_ops_per_s`, `write_us` (`p50`, `p99`, `p999`, `p9999`, `max`)
- `stall_ms` (sum of write durations > 100 us), `stall_1ms_ms` (> 1 ms), `engine_stall_ms` (RocksDB `rocksdb.stall.micros` delta; `null` for kiban)
- `rss_anon_mb`, `rss_file_mb`, `rss_total_mb`, `rss_peak_mb` (`/proc/self/status`)
- `io_read_bytes`, `io_write_bytes` (`/proc/self/io` delta)
- `dir_bytes` (recursive directory size)
- `extra` (engine-specific stats: `pocket_l0_stats`/`disk_stats` for kiban; SST/memtable/cache/compaction properties for RocksDB)

## Workload & Verification

- Keys are 8-byte bijective hashes (`mix(i).to_be_bytes()`) so load order is random with zero collisions, and absent keys (`mix(n + j + 2^50)`) are guaranteed disjoint.
- Values are incompressible and derived from `(key, version)`, with `version` masked into the first 8 bytes. Phases 2 and 4 verify `version == 0` and all remaining bytes; phases 5 and 6 verify `(key, version)` across concurrent overwrites. Any missing or mismatched value aborts the process.
- Phase 6 closes the store, calls `sync_data` + `posix_fadvise(..., POSIX_FADV_DONTNEED)` on every file in the data directory (evicts clean file page cache without root), reopens, and times the first get of a cold key (`id = n / 3`).

## Durability Promise & Where the Engines Still Differ

Both engines are configured for the same baseline durability target: **a write reaches stable storage within ~5 ms plus the `fdatasync` duration**.

- **kiban-omega**: `PocketL0Config::commit_interval = 5 ms`; `kiban-pocket` groups writes into epochs and calls `sync_data()` (`fdatasync`) on its journal (`crates/kiban-pocket/src/io.rs:210`).
- **RocksDB**: WAL enabled, `WriteOptions::sync = false`, `use_fsync = false` (`fdatasync`), with a dedicated background thread calling `db.flush_wal(true)` every 5 ms.

Where the promises still differ:

1. **Backoff under disk saturation**: When the disk falls behind, `kiban-pocket` stretches unwaited epochs from 5 ms up to **80 ms** (`crates/kiban-pocket/src/engine.rs:712`, `docs/pocket-l0.md`) so overwrites coalesce before syncing. RocksDB's flusher thread attempts `flush_wal(true)` every 5 ms unconditionally (bounded only by the `fdatasync` latency itself).
2. **Process crash vs power loss**: With RocksDB `manual_wal_flush = true` (used in tuned presets), uncommitted writes live in RocksDB's user-space WAL buffer until the 5 ms `flush_wal(true)`, matching `kiban-pocket`'s in-memory epoch queue: a `SIGKILL` loses up to 5 ms (or 80 ms under load for kiban). With `manual_wal_flush = false`, RocksDB issues a `write()` syscall per `put` into the OS page cache, so writes survive a process crash even before `flush_wal(true)`.
3. **Filesystem flags on btrfs**: `kiban-omega` sets `FS_NOCOW_FL` on its journal and `cold/*.run` files and writes them with `O_DIRECT`. RocksDB's files inherit the flags of the directory, so the measured runs set `chattr +C` on it for both engines.
4. **Per-write durability tokens & atomicity**: `kiban-omega` returns a `DurabilityToken` per write for `wait_durable` / `output_gate`, but its batch reads and scans are not atomic snapshots (`docs/pocket-l0.md`). RocksDB provides MVCC snapshot isolation by default (unless `--rocks-unordered-write 1` is enabled), without per-write async durability tokens.
5. **Reopen journal replay**: with `cold_on_disk`, `kiban-omega` checkpoints the hot tier once its journal is twice as long as the budget, and closing does not checkpoint, so a reopen replays up to that much. RocksDB's clean close leaves only unflushed memtables in the WAL to replay.

## RocksDB Presets

- `baseline`: Untuned RocksDB (no compression, 32 MiB LRU cache, 64 MiB x 2 write buffers, 2 bg jobs, 1 subcompaction, 10-bit bloom, static sizes, no pipelined write, `manual_wal_flush=0`, `bytes_per_sync=0`).
- `balanced` / `read`: Best all-around & read/absent/scan leveled preset (buffered reads + HyperClockCache + index/filter pinned outside cache + leveled dynamic compaction + `MinOverlappingRatio` + `l0_trigger=4` + pipelined & concurrent memtable writes + `manual_wal_flush=1` + 1 MiB `bytes_per_sync`; scales from 16 MiB HCC / `wb=16M×3` / `ribbon10` / 6 bg jobs at 256 MiB to `direct_flush=1` / 128 MiB HCC / `wb=64M×4` / `base=512M` / `hybrid12` / 8 bg jobs at 1 GiB).
- `write` / `universal`: Best load & Zipf-mixed preset (universal compaction + `direct_flush=1` + buffered reads + HyperClockCache + index/filter pinned outside cache + L0 triggers 8/24/40 + 4 write buffers + `manual_wal_flush=1`; uses `bloom10` / 16 MiB HCC / 6 bg jobs at 256 MiB and `bloom12` / 128 MiB HCC / 8 bg jobs at 1 GiB).
- `buffered`: Buffered-only leveled anchor (`direct_flush=0`, `ribbon10`, small HyperClockCache).
- `direct`: Direct I/O (`direct_reads=1`, `direct_flush=1`) + large HyperClockCache (`38%` of memory) + partitioned index/filter blocks cached with high priority and L0 pinned.

RocksDB Statistics are disabled by default (`--rocks-stats 0`) to avoid per-op atomic overhead; pass `--rocks-stats 1` to populate `engine_stall_ms`. Every individual option can be overridden via `--rocks-*` flags (run `diskrace --help`).

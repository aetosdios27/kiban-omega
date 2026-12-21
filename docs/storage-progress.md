# Kiban-Ω Storage Progress

Summary of core storage changes made in `src/db.rs` and `src/wal/**`, plus outstanding work on crash-safe generations and WAL batching.

## Completed in this pass

### 1. Eliminated swallowed recovery repair & compaction errors
- **`WalEngine::try_from_recovered`** ([src/wal/engine.rs](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs)):
  - Propagates `io::Result` from `backend.write_frame` (parity-repaired frame persistence), `backend.fdatasync_lane` (repair durability sync), and `backend.truncate_lane` (corrupt/torn tail truncation) instead of discarding them with `let _ = ...`.
  - Preserves existing `WalEngine::from_recovered` API (delegates to `try_from_recovered().expect(...)`).
- **`KibanOmega::open_with_backend`** ([src/db.rs](file:///home/aetos/Projects/kiban-omega/src/db.rs)):
  - Switched to `WalEngine::try_from_recovered(...)?` so recovery repair write/sync and tail truncation failures fail open cleanly.
- **`KibanOmega::try_compact`** ([src/db.rs](file:///home/aetos/Projects/kiban-omega/src/db.rs)):
  - Propagates `io::Result` from `WalEngine::compact_cold_records_verified` instead of swallowing failures via `.unwrap_or(0)` and reporting a clean `CompactReport`.
  - Preserves existing `KibanOmega::compact` API (delegates to `try_compact().expect(...)`).
- **Focused failure tests**:
  - `wal::engine::tests::try_from_recovered_propagates_repair_write_sync_and_truncate_errors`
  - `db::tests::open_with_backend_propagates_repair_sync_and_truncate_errors`
  - `db::tests::try_compact_propagates_sync_and_replace_errors`

### 2. Reduced foreground compaction stalls & global lock scope
- **Per-shard non-blocking `OrderedShard` rebuild** (`rebuild_shard_unlocked` in [src/db.rs](file:///home/aetos/Projects/kiban-omega/src/db.rs)):
  - Previously, `compact()` held all `self.ordered[0..S]` mutexes across `in_cold_lt`, all shard rebuilds, `compact_cold_records`, `aux.dedup.compact_and_rebase()`, `out_cold_lt`, and `CompactionProof::verify` (in [docs/sustained/final.txt](file:///home/aetos/Projects/kiban-omega/docs/sustained/final.txt), max read and put stalls matched full compaction time at 2.264 s).
  - Now each shard is rebuilt via:
    1. Brief single-shard lock: snapshot `live_ordered_lthash` and `ordered_map` entries in canonical order; arm `dirty_during_rebuild`.
    2. Outside all locks: compute chunked pre-/post-rebuild CRC32C, build `TransportIndex`, compute `out_lt`.
    3. Brief single-shard lock: drain `dirty_during_rebuild` and refresh any overwritten key already present in `transport` to its latest value in `ordered_map` (keys inserted after step 1 are absent from `transport` and fall back to `ordered_map`; `OrderedShard` has no deletes).
  - Zero `ordered` shard locks are held across `TransportIndex::build`, cold WAL compaction, dedup rebasing, or `CompactionProof::verify`.
  - `RebuildGuard` clears `dirty_during_rebuild` on unwind.
  - Because `in_lt` and `snapshot` come from the same single-shard critical section, `in_ordered_lt == out_ordered_lt` and `CRC32C-combine` remain exact even under concurrent `put_key` calls, while still detecting single-bit `ordered_map` corruption.
- **Reduced `WalEngine::compaction_lock.write()` scope & delta `LtHash` proof** (`compact_cold_records_verified` in [src/wal/engine.rs](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs)):
  - Phase 0 runs `sync_all()` outside `compaction_lock.write()` and shard locks.
  - Phase 1 snapshots only *uncompressed* candidate records under brief `shards[i].read()` locks, then runs rANS `encode()` + round-trip `decode()` verification completely outside all locks.
  - Phase 2 holds `compaction_lock.write()` only for in-place memcpy installs (verifying stored bytes match `enc` via byte comparison), consistent `WalRecord` snapshot, and `replace_lane_atomic`.
  - Phase 3 feeds `DedupManifold` in deterministic lane order outside `compaction_lock.write()` and only after all lane swaps succeed.
  - Fast path skips `compaction_lock.write()` and shard write locks completely when no record compresses smaller.
  - Returns `ColdCompactStats { compressed_records, in_lthash, out_lthash }` over modified records from the same snapshot, eliminating both full-DB `compute_logical_lthash()` scans during `try_compact()` and preventing false-positive `LtHash` mismatches when `put_key`/`put_new` run concurrently (as in `radahn`).
  - Strengthened `old_frame_lsn` to include `front.buffered_lsn >> REC_SHIFT` so concurrent buffered records present when Phase 2 starts always receive a strictly higher durable token after lane swap.
- **Regression tests**:
  - `db::tests::ordered_and_id_reads_proceed_while_cold_compaction_blocks_in_wal_replace` (deterministically pauses `try_compact()` inside `replace_lane_atomic` and verifies `get_key`, `get_batch_pipelined`, `get_id`, `top_important`, and `recent_for_agent` all complete without blocking).
  - `db::tests::concurrent_put_key_during_unlocked_ordered_rebuild_preserves_latest_values`.

### 3. Existing behavior preserved
- No changes made outside `src/db.rs`, `src/wal/engine.rs`, `src/wal/mod.rs`, and this document.
- Prior dirty working tree edits preserved untouched; no commits or privileged operations run.
- Existing sustained benchmark logs in [docs/sustained/final.txt](file:///home/aetos/Projects/kiban-omega/docs/sustained/final.txt) predate these changes and should be re-run before citing updated latency numbers.

---

## Outstanding work

### 1. Crash-safe multi-lane compaction generations
- **Current gap**:
  - `compact_cold_records_verified` calls `replace_lane_atomic(lane_id, ...)` sequentially for lanes `0..num_lanes` with no cross-lane generation manifest.
  - If lane 0 succeeds and lane 1 fails (or power loss occurs between lane renames), lanes on disk can straddle two compaction generations. Recovery remains consistent for individual records because `MemoryId`s are preserved and LSNs stay monotonic, but there is no single atomic generation cut across all lanes.
  - In Phase 2, `overwrite_compressed_in_place` mutates `st.manifold` before `replace_lane_atomic` succeeds. If `replace_lane_atomic` fails:
    - Live reads stay intact and reopening recovers the untouched pre-compaction WAL.
    - However, a subsequent `try_compact()` retry sees `was_compressed == true` in memory and skips compressing/rewriting disk for those records.
- **Recommended design**:
  - Write compacted lane data and parity into immutable generation-suffixed files (`wal_lane_XX.g<gen>.log` / `.par`), `fdatasync` all new files, then commit a single checksummed generation manifest (e.g., `kiban_omega.manifest.tmp` -> `fsync` -> atomic `rename` -> `sync_dir`).
  - Keep `st.manifold` unchanged (or track per-record `disk_compressed` state separately from `mem_compressed`) until the manifest commit succeeds so retrying a failed compaction always converges on disk.
  - On startup, open the highest valid manifest generation and garbage-collect unreferenced temp/old-generation files after `sync_dir`.
  - Extend `SimBackend` / fault-injection harnesses (outside `src/wal/**`) to inject crashes between lane writes, manifest temp write, manifest rename, and post-commit GC.

### 2. WAL batching & write-path compaction cutover
- **Current gap**:
  - `compact_cold_records_verified` still holds `compaction_lock.write()` while encoding frames/parity and running `replace_lane_atomic()` (temp file write + `fdatasync` + rename + `sync_dir` per lane). Foreground writers (`put_new`, `put_key`, `delete`) therefore still wait on the disk I/O portion of compaction even though reads, index rebuilds, and rANS encoding are unblocked.
  - `FileBackend::replace_lane_atomic` executes one `sync_dir` per lane sequentially (e.g., 8 directory fsyncs per compaction).
  - `IoUringBackend::write_fixed` and `fsync_fd` submit and wait on one SQE at a time (`submit_and_wait(1)` per 4 KiB frame).
- **Recommended design**:
  - **Two-phase non-blocking lane compaction**: extend `StorageBackend` (with backwards-compatible default methods) to stage compacted base frames outside `compaction_lock.write()`, append only the post-cutover delta under a short cutover lock, `fdatasync`, and swap atomically.
  - **Single `sync_dir` per compaction generation**: once generation manifests exist, replace per-lane `sync_dir` calls with one `sync_dir` after all renames in the generation.
  - **Batched WAL submission**:
    - `FileBackend`: batch contiguous sealed frames with vectored writes (`pwritev` / single contiguous buffer write) before a single `fdatasync`.
    - `IoUringBackend`: queue a batch of `WriteFixed` SQEs using multiple registered buffers and link or follow with one `Fsync(DATASYNC)` SQE per flush round.
  - **Benchmarking**: re-run `examples/sustained` on the target filesystem (`docs/sustained/README.md`) to compare before/after read max, put max, `sync256` p99, throughput, and peak RSS.

### 3. Minor follow-ups
- `KibanOmega::try_compact` currently holds `self.aux` across the whole compaction to serialize concurrent compactions. That blocks `dedup_stats()`, `on_llm_wait_hint()`, and `InlineRans` `put_new()` during compaction (`HotRawColdRans` hot paths are unaffected). Splitting a dedicated `compact_mu: Mutex<()>` from `aux` removes that coupling.
- Migrate callers in `examples/`, `tests/`, and `benches/` that want explicit I/O error handling from `compact()` / `from_recovered()` to `try_compact()` / `try_from_recovered()`.

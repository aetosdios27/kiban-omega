# Generation Races, Batch Duplicate Snapshots, and Lane Replacement Fault Tests

Adversarial black-box integration tests live in [`tests/generation_races.rs`](file:///home/aetos/Projects/kiban-omega/tests/generation_races.rs).
All tests use public APIs only, unprivileged backends (`SimBackend` wrapped by
`HookBackend`, plus temporary `FileBackend` directories), explicit barriers and
condvars with bounded timeouts (`WAIT_TIMEOUT = 10s`), and strict logical
assertions (`LtHash`, unique `live_keys`, exact payload bytes, self-describing
value decoding, and intra-batch duplicate-position equality).

## What Is Covered

| Test | Scenario | Key Assertions |
| --- | --- | --- |
| `repeated_overlapping_compaction_and_same_key_writes` | 6 rounds × (4 writers hammering `gen:00000` + hot keys across 4 lanes, 2 overlapping `try_compact()` callers, 2 batch/snapshot readers) | `CompactionProof` (`lthash_verified && crc_combine_verified`), `max_concurrent_replaces == 1`, zero torn/bleed values, intra-batch duplicate equality, live + post-`sync_all()` + crash/reopen agreement |
| `batch_snapshot_duplicate_positions_small_and_large_under_races` | `get_batch_pipelined` on empty, 1-item, pure-base `>64` (160 items), `<=64` (64 items across `TILE=16` boundaries), and `>64` grouped path (160 items forcing >16 lookups inside one shard) with repeated hot keys, dynamic unindexed keys, and repeated missing keys under concurrent writers + compaction | Every duplicate occurrence of the same key within a single batch call returns byte-identical `Option<Vec<u8>>`; pre-seeded keys never return `None`; missing keys stay `None`; post-race live + reopened maps match |
| `slow_lane_replacement_readers_progress_and_second_compact_waits` | Deterministically pauses `compact-1` inside `replace_lane_atomic(0)` via `Signal` | Readers (`get_key`, `get_batch_pipelined` with duplicates, `snapshot`, `get_id`) finish within 5s while paused; `compact-2` does not enter `replace_lane_atomic` or finish before release; both complete cleanly and reopen matches |
| `failing_lane_replacement_first_lane_then_retry_and_reopen` | Fails `replace_lane_atomic(0)` once, checks live state + immediate crash-reopen, retries with no new writes, then writes fresh overwrites, retries, syncs, and reopens | Error propagated; live state and immediate reopen remain exact; retry asserted; post-write retry replaces lane 0 and reopens intact |
| `failing_lane_replacement_mid_cycle_partial_commit_then_retry_and_reopen` | Allows `replace_lane_atomic(0)` to succeed, captures a mid-cycle crash image, fails `replace_lane_atomic(1)` once, verifies `output_gate` and token monotonicity, retries (without then with new writes), and reopens | Partial-commit crash cut recovers exact logical map + minted IDs; `output_gate` releases; next lane-1 token strictly increases; retry asserted; post-write retry replaces lane 1 and reopens intact |
| `concurrent_write_between_phase0_sync_and_failed_replace_survives` | Pauses Phase 0 at `fdatasync_lane(1)` (before lane installation), issues unflushed same-key overwrites on lanes 0 and 1, then fails `replace_lane_atomic(1)` | Both concurrent writes survive live, after immediate `sync_all()` + reopen (no retry), and after compaction retry + reopen |
| `failing_replace_with_cross_lane_delete_does_not_resurrect` | Direct `WalEngine`: write `v1` on lane 0, overwrite `v2` on lane 1, delete on lane 1, fail `replace_lane_atomic(1)`, reopen immediately, then add live key on lane 1, retry, and reopen | Deleted key never resurrects on immediate reopen or post-retry reopen; live key survives intact |
| `multi_generation_file_backend_overlapping_compaction_and_reopen` | 4 reopened generations on real `FileBackend` (temp dir) with 2 same-key writers, 2 overlapping `try_compact()` callers, and duplicate-position `>64` batch reader | No regressions across generations; final epoch matches every key; `LtHash`, `live_keys`, and duplicate batches match before and after final reopen |

## Observed Findings

### 1. Failed replacement now retries without new writes

The initial run found that failed lane swaps left records marked compressed.
The current WAL installs compressed bytes after a successful replacement.
Both fault tests require exactly one replacement of the failed lane on retry
and a positive compressed-record count, even without intervening writes.

### 2. Observed Results (Release & Debug)

Both runs passed all 8 tests with zero warnings in `tests/generation_races.rs`:

```text
cargo test --release --test generation_races -- --test-threads=4 --nocapture
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s

cargo test --test generation_races -- --test-threads=4 --nocapture
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.15s
```

The library emitted one pre-existing warning (`dead_code` for `OrderedGeneration.gen_id`
in `src/db.rs:134`). An earlier intermediate attempt hit a transient `E0502` borrow
error in the concurrently edited `src/maintenance.rs:1689`, which cleared on its own
before the final runs above; no existing dirty files were modified here.

## Limitations & Gaps

1. **Concurrent dirty worktree volatility:** Another process edited `src/lib.rs`,
   `src/db.rs` (introducing `OrderedGeneration`), and `src/maintenance.rs` during
   this run (briefly triggering `E0502` at `src/maintenance.rs:1689:25` before
   clearing). Results apply to the snapshot compiled during the final release and
   debug runs; no existing dirty files were modified here.
2. **One bounded negative-wait sleep in the slow-replace test:**
   `slow_lane_replacement_readers_progress_and_second_compact_waits` uses a
   single `thread::sleep(Duration::from_millis(50))` after signaling
   `compact-2` started to confirm it does *not* complete or enter
   `replace_lane_atomic` while `compact-1` is parked. All other
   synchronization uses explicit barriers and `Signal` condvars with bounded
   timeouts.
3. **Contract-compliant atomic failure model:** `HookBackend` models
   `replace_lane_atomic` failures as leaving the prior lane files untouched
   (matching the temp-file + `fdatasync` + `rename` contract). Partial-write,
   stale-temp-file, `ENOSPC` mid-rename, `dm-flakey`, `dm-log-writes`, and
   physical power-loss faults require separate fault-injection tooling and are
   out of scope here.
4. **No privileged access, Loom, or Miri:** These tests execute as normal
   multi-threaded Rust integration tests. They cannot exhaustively enumerate
   all thread interleavings the way Loom does, nor do they verify absence of
   undefined behavior under Miri.
5. **Small keysets / below parallel compaction threshold:** To keep runtime
   tight across debug and release builds, keysets stay below the 8,192
   physical-record threshold that enables multi-threaded shard rebuild and
   parallel WAL encoding inside `compact_cold_records_verified`.
6. **Writers are not parked during `slow_lane_replacement`:** In `src/db.rs`,
   `put_key` acquires `ordered[shard]` before entering `wal.put` (which takes
   `compaction_lock.read()`). Parking a writer on `compaction_lock.read()` while
   `replace_lane_atomic` holds `compaction_lock.write()` would block readers on
   that shard until replacement finishes, so the slow-replace test verifies
   reader progress without simultaneously pinning a writer on the same shard.
7. **Single-writer-per-call atomicity only:** Separate `put_key` calls are not
   atomic with each other; duplicate-position assertions enforce intra-batch
   consistency per key (and non-absence / valid decode / no cross-key bleed),
   not cross-key snapshot isolation across independent writes.
8. **No `delete()` through `KibanOmega`:** `KibanOmega` does not expose a
   public ordered-key delete API, so the cross-lane delete + failed-replace
   resurrection test exercises `WalEngine` directly.
9. **No mid-`OrderedGeneration` merge pause hook:** Because `OrderedGeneration`
   merging is purely in-memory with no public hook, black-box tests cannot
   deterministically park Phase 2 (`build_ordered_merge`) between Phase 1 seal
   and Phase 3 publish; overlapping compaction races rely on tight concurrent
   `Barrier`-released loops.

## Reproduce

Run from `/home/aetos/Projects/kiban-omega`:

```sh
cargo test --release --test generation_races -- --test-threads=4 --nocapture
cargo test --test generation_races -- --test-threads=4 --nocapture
```

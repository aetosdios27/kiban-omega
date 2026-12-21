# Contention, Cross-Lane Overwrite, Reopen, and Compaction Testing

Adversarial integration tests live in [`tests/contention.rs`](file:///home/aetos/Projects/kiban-omega/tests/contention.rs).
All tests use public APIs and unprivileged backends (`SimBackend` and temporary
`FileBackend` directories). No assertions are weakened, and no privileged device
or filesystem fault injection is required.

## Integration follow-up

The failures recorded below describe the pre-fix engine. All 14 cases passed in both debug and release after the following changes.

- All lanes allocate a monotonically increasing WAL tick from one atomic counter seeded above or at the maximum recovered tick, including deletes. The clock returns an error on exhaustion. Its shared cache line may cost throughput.
- Each lane retains deletion records during WAL replacement. Safe pruning awaits a generation-wide checkpoint. Delete-heavy workloads can therefore accumulate tombstones.
- Snapshot counts now resolve competing versions by stamp. This costs a temporary hash table and a scan under shard read locks. Internal parallelism decisions still use physical counts.

These changes do not provide atomic publication across multiple WAL files. The smoke results in [open-loop-storage.txt](sustained/open-loop-storage.txt) and [storage-small.txt](sustained/storage-small.txt) cover the combined changes without isolating individual costs.

## Reproduce

Run from `/home/aetos/Projects/kiban-omega`:

```sh
cargo test --release --test contention -- --test-threads=4
cargo test --test contention -- --test-threads=4 --skip rapid_overwrite_and_concurrent_compact_cycles_with_reopen
cargo test --test contention -- --exact rapid_overwrite_and_concurrent_compact_cycles_with_reopen
```

The final command is separated because it takes over 60 seconds in debug mode
(105.38s inside the full debug run; timed out at 15s when run in isolation).

## Observed Results (Current Dirty Worktree)

| Test | Release | Debug | Observed Outcome |
| --- | --- | --- | --- |
| `cross_lane_overwrite_survives_reopen_and_compact` | pass | pass | Sequential cross-lane overwrites (2/4 lanes, with/without codec) matched live, post-reopen, post-compact, and second reopen. |
| `cross_lane_overwrite_out_of_order_lane_flush_cuts` | pass | pass | Flushing lane 1 overwrite before lane 0's earlier write preserved valid cuts and converged to the newer value. |
| `cross_lane_overwrite_triggers_parallel_compaction_threshold` | pass | pass | 4,200 unique keys written on 2 lanes (8,400 shard-local live entries) passed `CompactionProof` and reopened intact. |
| `concurrent_competing_keys_across_lanes_and_compaction` | pass | pass | 8 seeds of 4 writers rotating lanes, 2 readers (`<=64` and `>64` batches), and a sync/compact worker produced zero torn/bleed reads and reopened cleanly. |
| `file_backend_cross_lane_overwrite_compact_reopen_consistency` | pass | pass | Single-session `FileBackend` cross-lane overwrites + `compact()` + reopen matched expected map. |
| `file_backend_single_reopen_cross_lane_overwrite` | pass | pass | Single-reopen `FileBackend` cross-lane overwrite passed. |
| `large_values_cross_lane_overwrite_compact_and_parity_heal` | pass | **FAIL** | Debug reverted `hot:00000` on final reopen from `(0, 3, 4, 1)` to `(0, 2, 3, 0)` after healing + post-heal overwrite (no sleep). Earlier debug snapshot reverted `hot:00003` from `(3, 3, 4, 0)` to `(3, 2, 3, 1)`. |
| `rapid_overwrite_and_concurrent_compact_cycles_with_reopen` | pass | **FAIL** | Passed data checks in release (`0.09s` total suite). In debug, exceeded the 60s bound (`105.38s` in suite; `timeout 15` returned `124` in isolation). |
| `cross_lane_overwrite_snapshot_live_keys_matches_unique_keys` | **FAIL** | **FAIL** | `live_keys changed across reopen: live=256 vs reopened=128 (unique=128)`. |
| `repeated_reopen_same_lane_overwrite_never_regresses` | **FAIL** | **FAIL** | `epoch2 on_open`: `hot:00000` reverted to `(0, 0, 1, 0)`, expected `(0, 1, 2, 0)`. |
| `repeated_reopen_cross_lane_overwrite_with_compact_never_regresses` | **FAIL** | **FAIL** | `epoch2 on_open`: `hot:00000` reverted to `(0, 0, 10, 0)`, expected `(0, 1, 11, 1)`. |
| `repeated_reopen_overwrite_file_backend_never_regresses` | **FAIL** | **FAIL** | `file epoch2 on_open`: `hot:00000` reverted to `(0, 0, 1, 0)`, expected `(0, 1, 2, 1)`. |
| `concurrent_file_backend_competing_keys_reopen_epochs` | **FAIL** | **FAIL** | Release `epoch 2 on_open`: `hot:00000` reverted to `(0, 0, 1000000, 0)`, expected `(0, 1, 1000001, 1)`. Debug `final reopen`: reverted to `(0, 2, 1000002, 2)`, expected `(0, 3, 1000003, 3)`. No artificial sleep. |
| `wal_cross_lane_overwrite_then_delete_does_not_resurrect_on_compact` | **FAIL** | **FAIL** | Deleted key `kv:resurrect` resurrected after cross-lane overwrite + `compact_cold_records` + reopen (`is_delete: false`, `locator: ValueLocator(0)`). |

Summary on the current dirty tree:
- Release (`cargo test --release --test contention -- --test-threads=4`): **8 passed; 6 failed** in `0.09s`.
- Debug excluding `rapid_overwrite_and_concurrent_compact_cycles_with_reopen`: **6 passed; 7 failed** in `0.51s`.
- Debug full run (captured immediately before the concurrent 17:27 edit to `src/db.rs` and `src/wal/engine.rs`): **6 passed; 8 failed** in `105.38s` (all 7 fast failures reproduced identically against the updated tree; `rapid_overwrite_and_concurrent_compact_cycles_with_reopen` was not re-run to completion after 17:27).

## Confirmed Defects

### 1. Reopen resets `epoch_start` and per-lane `CoreHlc`, reverting newer overwrites

- **Evidence:**
  - `repeated_reopen_same_lane_overwrite_never_regresses`: epoch 1 overwrite on lane 0 silently reverted to epoch 0 on reopen (`(0, 0, 1, 0)` vs expected `(0, 1, 2, 0)`).
  - `repeated_reopen_cross_lane_overwrite_with_compact_never_regresses`: same regression with cross-lane overwrites and compaction (`(0, 0, 10, 0)` vs expected `(0, 1, 11, 1)`).
  - `repeated_reopen_overwrite_file_backend_never_regresses`: same regression on real `FileBackend` (`(0, 0, 1, 0)` vs expected `(0, 1, 2, 1)`).
  - `large_values_cross_lane_overwrite_compact_and_parity_heal` (debug, **no sleep**): after healing torn frames and overwriting `hot:00000` with epoch 3, final reopen reverted to epoch 2 (`(0, 2, 3, 0)` vs `(0, 3, 4, 1)`).
  - `concurrent_file_backend_competing_keys_reopen_epochs` (debug & release, **no sleep**): concurrent epoch work pushed `epoch_start.elapsed()` past the next reopened session's watermark write, silently reverting `hot:00000` on reopen.
- **Root cause:**
  - [`src/wal/engine.rs:497`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L497) constructs fresh `LaneFront::new(i)` instances with `CoreHlc::last_ns = 0` without calling `observe(...)` with the maximum recovered `HlcStamp`.
  - [`src/wal/engine.rs:614`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L614) resets `epoch_start` to `Instant::now()`.
  - [`src/wal/engine.rs:783-786`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L783-L786), [`878-882`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L878-L882), and [`952-955`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L952-L955) stamp writes relative to `epoch_start`.
  - [`src/wal/engine.rs:2087`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L2087) replays all records across all lanes sorted globally by `r.stamp`. Any post-reopen write issued earlier in relative process time than a prior session's write gets a smaller `HlcStamp` and loses on replay.

### 2. Cross-lane overwrite followed by `delete()` resurrects the old value on compaction

- **Evidence:**
  - `wal_cross_lane_overwrite_then_delete_does_not_resurrect_on_compact` fails 100% deterministically in both debug and release.
  - Pre-compaction recovery correctly sees `kv:resurrect` as deleted.
  - After `wal.compact_cold_records(Some(&codec), None)` + `sync_all()` + crash/reopen, recovery reports:
    `Some(BaseEntry { key: [107, 118, 58, 114, 101, 115, 117, 114, 114, 101, 99, 116], stamp: HlcStamp(1884160), locator: ValueLocator(0), is_delete: false, rank_metric: None, field: None, decay_meta: None })` (release run; debug run reported the same entry with `stamp: HlcStamp(6819840)`).
- **Root cause:**
  - `put_flagged` inserts into `shards[lane_id].live_keys` without retiring prior live entries for the same key in other lane shards.
  - [`src/wal/engine.rs:959-972`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L959-L972) (`WalEngine::delete`) writes the tombstone only to `shards[memory_id.arena_id() % num_lanes]`, leaving lane 0's `is_delete: false` entry live.
  - `compact_cold_records` drops tombstones while re-emitting every shard's `is_delete: false` entries, resurrecting the superseded value from lane 0.

### 3. `snapshot().live_keys` double-counts cross-lane overwrites and drops on reopen

- **Evidence:**
  - `cross_lane_overwrite_snapshot_live_keys_matches_unique_keys` fails 100% deterministically in both debug and release:
    `live_keys changed across reopen: live=256 vs reopened=128 (unique=128)`.
- **Root cause:**
  - [`src/wal/engine.rs:649-650`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L649-L650) sums `shard.live_count` across all shards, and [`src/db.rs:893`](file:///home/aetos/Projects/kiban-omega/src/db.rs#L893) exposes that sum as `EngineSnapshot::live_keys`.
  - Recovery deduplicates keys globally in a `BTreeMap` and computes `recovered_live_count` from unique live keys ([`src/wal/engine.rs:2159`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L2159)), so the count silently changes across reopen.
  - The same inflated count gates parallel `compute_logical_lthash` ([`src/wal/engine.rs:697`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L697)) and parallel `compact_cold_records` ([`src/wal/engine.rs:1476`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs#L1476)).

### 4. Debug-mode latency blow-up under continuous compaction

- **Evidence:**
  - `rapid_overwrite_and_concurrent_compact_cycles_with_reopen` completed 10 cycles (1,000 total `put_key` writes) inside the `0.09s` release suite run with no correctness failures.
  - In debug mode, the test panicked at `tests/contention.rs:1001` (`start.elapsed() < Duration::from_secs(60)`) after `105.38s` in the full suite run and timed out at 15s (`exit=124`) when executed alone against the pre-17:27 debug binary.
- **Root cause:**
  - Tight-loop `compact()` repeatedly holds `aux`, all `ordered` shards, and `compaction_lock.write()`, running `sync_all()`, dual `compute_logical_lthash()` passes, transport index rebuilds, rANS encoding, and `replace_lane_atomic` across every lane on each cycle while duplicate cross-lane entries remain live. Unoptimized debug builds amplify the cost by ~1,000x relative to release.

## Notes on Concurrent Dirty Worktree & Scope

- During the initial debug run, pre-existing dirty files `src/db.rs` and `src/wal/engine.rs` were modified concurrently by another process at `2026-12-21 17:26:55`–`17:27:41` (briefly failing to compile with E0599/E0507 before returning to a clean `cargo check --lib`). None of those files were modified here; all pre-existing dirty work was preserved.
- No privileged tests (`dm-flakey`, `log-writes`, `sudo`) were executed. Physical power loss and cross-reboot block reordering remain outside the scope of this suite.
- Individual failure assertions in `tests/contention.rs` are deterministic where noted above; the `large_values_...` and `concurrent_file_backend_...` failures depend on relative session elapsed time because of Bug 1.

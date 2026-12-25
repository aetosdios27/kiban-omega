# Per-Lane Cold Compaction Barriers

Implementation: [`src/wal/engine.rs`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs)  
Scope: `WalEngine` only (`StorageBackend` trait and all public APIs are unchanged).

## Summary of Changes

1. **Per-lane compaction barriers + compactor serialization**
   - Replaced the single global `compaction_lock: RwLock<()>` with:
     - `compaction_mu: Mutex<()>` — serializes concurrent calls to `compact_cold_records_verified()` (never acquired by foreground reads, writes, or flushers).
     - `lane_compaction_locks: Vec<RwLock<()>>` — one reader-writer barrier per WAL lane.
   - Foreground `put_flagged()` and `put_minted_zero_alloc()` take `lane_compaction_locks[lane_id].read()`.
   - Foreground `delete()` takes `lane_compaction_locks[min(lane_id, shard)].read()` and (when `lane_id != shard`) `lane_compaction_locks[max(lane_id, shard)].read()` in strict ascending lane order, holding both guards across both the `shards[shard]` mutation and the `fronts[lane_id]` append + tombstone insertion.
   - Cold compaction holds `lane_compaction_locks[lane_idx].write()` for **one lane at a time**, allowing writers and flushers on all other lanes to progress during a slow `replace_lane_atomic(lane_idx, ...)`.
   - `shards[lane_idx]` and `fronts[lane_idx]` locks are **not** held across `replace_lane_atomic`, so readers on the compacting lane also proceed unblocked (seeing the valid pre-compaction uncompressed bytes until publication).
   - Lanes with zero compressible candidates (or zero planned installs once under the barrier) are skipped without acquiring their write barrier or rewriting disk.

2. **Strict Global Lock Order (DAG)**
   ```text
   compaction_mu
     -> lane_compaction_locks[0] < lane_compaction_locks[1] < ... < lane_compaction_locks[N-1]
     -> shards[i]
     -> io_states[i]
     -> fronts[i]
     -> durability[i].wait_lock
   ```
   - `flush_lane()` touches only `io_states[i] -> fronts[i]` and `durability[i].wait_lock` (never `compaction_mu`, `lane_compaction_locks`, or `shards`).
   - `compact_single_lane(i)` acquires `lane_compaction_locks[i].write()`, briefly reads and drops `shards[i]`, locks `io_states[i]`, briefly locks and drops `fronts[i]`, builds and verifies the lane image, calls `replace_lane_atomic`, briefly writes and drops `shards[i]`, updates `io_states[i]`, briefly locks and drops `fronts[i]`, then notifies `durability[i].wait_lock`.
   - Ascending acquisition in `delete()` prevents AB-BA deadlocks between opposite-direction cross-lane deletes and compaction.

3. **Verify Before Publication & Closing the Retry Gap**
   - `compact_single_lane()` no longer mutates `ValueManifold` before `replace_lane_atomic()`.
   - Phase 1 still encodes and round-trip verifies (`codec.decode(&enc) == Some(raw)`) outside all locks, surfacing any mismatch via `failed_in_lt`.
   - Under `lane_compaction_locks[lane_idx].write()` and a brief `shards[lane_idx].read()`, `compact_single_lane()` builds `records` and `planned: Vec<PlannedInstall>`, pre-checking `fits_in_place_slack(raw_len, enc_len)` (mirroring `ValueManifold::overwrite_compressed_in_place`'s `RECORD_HEADER_LEN = 28`, `GRANULE_SIZE = 16`, `FLAG_SLACK_SHIFT = 4` limit of `65,520` slack bytes).
   - `build_compacted_lane_frames()` encodes the compacted WAL frames starting at `old_frame_lsn + 1` (preserving retained `fronts[lane_idx].tombstones`) and computes `GF(2^8)` parity stripes.
   - `verify_compacted_lane_image()` validates the serialized lane image **before** calling `replace_lane_atomic()`:
     - Frame magic, CRC32C, bounds, flags, and record decoding (`decode_frame`)
     - `lane_id`, strictly sequential LSNs starting at `old_frame_lsn + 1`, `prev_chain_hash`, and `stripe_id`
     - Multi-frame large-record reassembly (`FLAG_LARGE_START` / `FLAG_LARGE_CONT`) and `record_count` rules
     - Exact decoded record count (`records.len() + tombstones.len()`) and final `chain_hash`
     - Exact parity stripe count and byte-for-byte `GF(2^8)` parity match (or empty parity when disabled)
   - Only **after** `replace_lane_atomic()` returns `Ok(())` does the engine:
     1. Install planned compressed payloads into `shards[lane_idx].manifold` and verify readback via `get_at_locator` before updating `out_lt`.
     2. Update `io_states[lane_idx]` (`next_frame_idx`, `chain_hash`, `open = None`, `parity_dirty = false`, `stripes.seed(...)`).
     3. Clear `fronts[lane_idx]` pending/ready batches and advance `next_lsn` and `buffered_lsn`.
     4. Advance `durability[lane_idx].durable_lsn` (`fetch_max`) and notify waiters.
   - If `verify_compacted_lane_image()` or `replace_lane_atomic()` fails, `shards[lane_idx].manifold`, `io_states[lane_idx]`, `fronts[lane_idx]`, and `durable_lsn` remain completely untouched. Retrying compaction sees the lane's records still uncompressed and compacts them on disk and in memory.
   - Phase 3 (`feed_dedup_read_only`) runs only if the caller passes a `DedupManifold`, which `KibanOmega::compact()` does not, and only after `compaction_mu` and all lane barriers are released and only when every compacted lane succeeded.

## Invariants Preserved

- **Tokens**: `old_frame_lsn` takes the max of `durable_lsn >> REC_SHIFT`, `front.buffered_lsn >> REC_SHIFT`, and `front.next_lsn.saturating_sub(1)`, so compacted frames start strictly higher and acknowledged/buffered `DurabilityToken`s remain valid and monotonic.
- **Tombstones**: `fronts[lane_idx].tombstones` is snapshotted and re-emitted into the compacted lane image and never cleared on compaction.
- **Parity**: Full and partial `GF(2^8)` stripes are encoded, verified before replacement, persisted atomically, and re-seeded into `LaneIoState::stripes`.
- **Global stamp**: `last_tick: AtomicU64` is untouched; cross-lane replay ordering by `HlcStamp` is preserved.
- **Recovery**: Existing `WalEngine::recover` and `try_from_recovered` semantics (including parity healing and tail truncation) are unchanged.

## Regression Tests Added (`src/wal/engine.rs`)

- `independent_lane_writers_and_readers_progress_during_blocked_lane_replace`: pauses `replace_lane_atomic` on lane 0; verifies lane 0 readers stay unblocked (seeing uncompressed bytes), lane 1/2 writers + `put_minted_zero_alloc` + `flush_and_sync_lane` + `wait_durable` complete unblocked, lane 0 writer blocks on `lane_compaction_locks[0]`, a second compactor blocks on `compaction_mu`, tokens stay monotonic after release, and crash recovery preserves all records.
- `failed_replace_keeps_memory_uncompressed_and_retry_compacts_disk`: fails `replace_lane_atomic` on lane 1 only; verifies error propagation, `dedup` untouched, lane 0 compressed on disk and memory, lane 1 still uncompressed on disk and memory, pre-retry recovery intact, and subsequent retry compresses lane 1 only (`compressed_records == lane1.len()`) on both memory and disk and populates `dedup`.
- `cross_lane_delete_under_compaction_barrier_and_tombstone_preservation`: pauses lane 1 replacement; verifies cross-lane delete `(lane=0, shard=1)` blocks on lane 1's barrier while independent lane 0 and lane 2 writers keep progressing; runs opposite-direction cross-lane deletes alongside compaction without deadlock; verifies parity-healed recovery on compacted lane 1 with zero resurrections.
- `verify_compacted_lane_image_rejects_corruption_and_accepts_large_records`: tests normal + multi-frame large records + tombstones through `build_compacted_lane_frames` and `verify_compacted_lane_image`; confirms rejection of LSN regression, record count mismatch, chain hash mismatch, corrupt data CRC, corrupt parity byte, wrong parity count, and unexpected parity when disabled; checks `fits_in_place_slack` boundary (`65,520` vs `65,536`).

## Remaining Limits

1. **No cross-lane atomic generation manifest**: Lanes are replaced sequentially via `replace_lane_atomic`. If lane 0 succeeds and lane 1 fails (or power loss occurs between lane replacements), lane 0 is compacted on both disk and memory while lane 1 stays uncompressed on both disk and memory. Record-level recovery stays consistent, and retrying finishes lane 1, but there is no atomic cross-lane generation cut.
2. **Same-lane writers still wait on `replace_lane_atomic`**: Only independent lanes (`j != lane_idx`) and readers (including on `lane_idx`) stay unblocked during WAL replacement. Non-blocking same-lane writes would require two-phase staged base + delta cutover.
3. **Cross-lane `delete()` coupling**: A cross-lane delete blocks if either `lane_id` or `shard` is currently compacting. If blocked on the higher-indexed lane, it holds the shared read lock on the lower-indexed lane while waiting (other writers on the lower lane still progress).
4. **Skipped lanes are not rewritten for space reclamation**: Lanes with zero planned compressed installs skip `replace_lane_atomic`, so stale/deleted entries on those lanes stay on disk until that lane has compressible cold records (recovery still resolves the latest stamp and tombstones accurately).
5. **Tombstone retention growth**: `fronts[lane].tombstones` accumulates across compactions until a generation-wide checkpoint exists to prune retired deletes safely.
6. **Post-replacement in-memory install window**: `fits_in_place_slack` pre-checks the granule slack limit assuming `!was_compressed` records have `existing_slack == 0`. If `overwrite_compressed_in_place` unexpectedly returned `false` after a successful disk swap, disk would hold the compressed bytes and memory the uncompressed bytes for the same logical value (no corruption, skipped from `compressed_count`/`in_lt`/`out_lt`).
7. **Unchanged `StorageBackend` overhead**: `FileBackend::replace_lane_atomic` still performs one `sync_dir` per replaced lane, and `IoUringBackend` submission remains unbatched.
8. **Verification scope**: Tested with deterministic `SimBackend` fault/pause injection and unprivileged Cargo tests (`wal`, `db`, `sim`, `contention`). No `dm-flakey`, physical power-loss, Loom, or Miri runs were performed. `verify_compacted_lane_image` validates framing, LSNs, chain hash, large-record reassembly, record counts, and parity; `LangCodec` round-trip validation runs in Phase 1 and is not repeated inside `verify_compacted_lane_image`.

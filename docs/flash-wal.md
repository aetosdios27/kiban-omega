# Cold Lane Rewrite and Ordered WAL Put Optimizations

Scope: [`src/wal/engine.rs`](file:///home/aetos/Projects/kiban-omega/src/wal/engine.rs) only (no public API, `StorageBackend`, `db.rs`, `frame.rs`, or codec changes).

## Changes

### 1. Foreground ordered `put_flagged` / `delete` / `flush_lane`
- Replaced the double `BTreeMap` lookup + double `key.to_vec()` allocation in `put_flagged()` and `delete()` with in-place `st.live_keys.get_mut(key)` updates on overwrites and deletes of existing keys. Existing `slot.field` buffers are cleared and reused when both old and new fields are `Some`.
- Passed the already-computed `enc_len` from `WalRecord::validate_slices()` into `append_slices_front_with_len()` to avoid computing encoded length twice in `put_flagged()`, `put_minted_zero_alloc()`, and `delete()`.
- Removed the extra `WalRecord` clone in `delete()` by appending from borrowed slices and inserting the constructed tombstone record once into `front.tombstones`.
- Replaced the per-frame `still_touched: Vec<u64>` heap allocation in `flush_lane()` with a fixed `[u64; 2]` stack array (matching `StripeCache`'s 2-stripe retention bound) and returned one emptied sealed payload buffer to `front.spare_payload` after a successful flush so `LaneFront::seal_pending()` reuses it when capacity permits.

### 2. Contiguous Phase 1 encoding (`PackedEnc`)
- Replaced `Vec<(MemoryId, Vec<u8>)>` in `encode_cold_lane()` with a single contiguous `raw_buf: Vec<u8>` plus `(MemoryId, offset, len)` descriptors.
- Replaced `HashMap<MemoryId, Vec<u8>>` between Phase 1 and Phase 2 with `PackedEnc` (one contiguous `data: Vec<u8>` plus `HashMap<MemoryId, (usize, u32)>`, pre-sized to `candidates.len()`).
- Added early `fits_in_place_slack()` filtering *after* `LangCodec` round-trip verification so round-trip failures are still surfaced via `failed_in_lt`, while non-slack-fitting entries do not consume map space or trigger no-op lane barriers.

### 3. Zero-record-allocation streaming frame builder & bounded intra-lane parallelism
- Added `CompactedFrameBuilder` and `CompactedFrameMeta` to stream live records, minted records, and retained tombstones straight from borrowed slices into 4 KiB frame payloads without allocating `Vec<WalRecord>`, cloning `key`/`prefix`/`field`/`value`/`tombstones`, or building `ReadyBatch` staging buffers.
- Added `finalize_compacted_lane_frames()` to write 48-byte headers, running `chain_hash`, and `compute_frame_crc()` in place on each frame (also setting `stripe_id = (idx / PARITY_STRIPE_K) as u32` unconditionally, fixing a latent mismatch in the old `build_compacted_lane_frames()` when `enable_parity == false`).
- For lanes with `>= 8192` live + minted records (`PARALLEL_BUILD_KEYS`), fanned out compacted frame payload assembly across up to 8 scoped worker threads (`MAX_LANE_WORKERS`) using read-only `PackedEnc::get()` lookups for memory-level parallelism over `entry.key`, `ValueManifold`, and `PackedEnc`, merging finished chunk frames/metas in order without re-encoding records.
- Captured each planned install's uncompressed `raw` bytes once during build so post-replace publication skips the second pre-overwrite `get_at_locator` + copy under `shards[lane_idx].write()`.
- Parallelized `GF(2^8)` parity encoding across up to 8 workers when stripe count `>= 64` (`PARALLEL_PARITY_STRIPES`).

### 4. Zero-allocation, stripe-aligned parallel verification
- Replaced `decode_frame()` inside `verify_compacted_lane_image()` with `verify_frame_in_place()` + `verify_data_frame_records()`, which verify magic, full `compute_frame_crc()`, `used_bytes <= FRAME_MAX_PAYLOAD`, `lane_id`, sequential `lsn`, `stripe_id`, `prev_chain_hash`, valid `WalOp` (`1 | 2`), checked record length arithmetic, and exact `cursor == payload.len()` without allocating `Vec<WalRecord>` or per-field `Vec<u8>`s.
- For images with `>= 128` frames (`PARALLEL_VERIFY_FRAMES`), fanned out verification across stripe-aligned chunks (up to 8 workers) so each worker validates its data frames and matching `GF(2^8)` parity frames together, then stitched inter-chunk `prev_chain_hash`, final `chain_hash`, and total record count on the calling thread.
- Preserved full sequential multi-frame large-record reassembly (`FLAG_LARGE_START` / `FLAG_LARGE_CONT`, interleaving, bounds, `record_count` 0/1, and `WalRecord::decode_from` checks) whenever any chunk frame is present.

### 5. Single-pass `LtHash` computation (parallelized outside shard lock)
- Eliminated duplicate `LtHash::from_kv()` calls during post-replace installation: each installed record is hashed once into `elem`, added to `in_lt`, and added to `out_lt` only when readback verification succeeds.
- For lanes with `>= 2048` planned installs (`PARALLEL_COMPACT_ITEMS`), moved `LtHash::from_kv()` reduction outside `shards[lane_idx].write()` across up to 8 scoped worker threads (`reduce_verified_lthash`).

## Invariants Preserved
- **Compaction cadence & barrier semantics**: `compaction_mu` still serializes compactors; `lane_compaction_locks[lane_idx].write()` is still held for one lane at a time; independent lanes and readers on the compacting lane keep progressing across `replace_lane_atomic`.
- **Serialized `replace_lane_atomic` calls**: Strictly one lane replacement runs at a time, in lane order, with in-memory mutation (`ValueManifold`, `LaneIoState`, `LaneFront`, `durable_lsn`) occurring only after `replace_lane_atomic()` returns `Ok(())`.
- **Full verification & retry safety**: Every frame CRC, chain hash, LSN, `stripe_id`, record boundary, large-record reassembly, and parity stripe is verified prior to `replace_lane_atomic`. Failed verification or replacement leaves disk and memory untouched for clean retry.
- **Stable IDs, HLC, tombstones, monotone tokens, errors, public APIs**: All preserved unchanged.

## Benchmark Results (`examples/sustained.rs`, release, tmpfs, `800000 64 1048576 10 4`)

Note: `/tmp` is `tmpfs` (22 logical CPUs). Runs were measured on the same machine with the workspace's concurrent `frame.rs` SSE4.2 CRC32C change already present before optimization.

| Metric | Baseline | After | Change |
|---|---:|---:|---:|
| `epoch=0 compact` | `1.072s` | `0.484s` | **2.21× faster (-55%)** |
| `epoch=1 compact` | `0.533s` | `0.268s` | **1.99× faster (-50%)** |
| `epoch=2 compact` | `0.514s` | `0.260s` | **1.98× faster (-49%)** |
| `epoch=3 compact` | `0.538s` | `0.273s` | **1.97× faster (-49%)** |
| Total `elapsed` | `3.234s` | `1.764s` | **1.83× faster (-45%)** |
| `mixed ops/s` | `1,296,761` | `2,377,818` | **+83.4%** |
| `read p50` | `1,088 ns` | `798 ns` | -27% |
| `read max` | `127.3 ms` | `38.3 ms` | **3.3× lower** |
| `put p50` | `4,179 ns` | `4,501 ns` | within run-to-run noise |
| `put max` | `126.8 ms` | `38.3 ms` | **3.3× lower** |
| `VmHWM` | `1,416,920 kB` | `1,286,004 kB` | **-131 MB (-9.2%)** |

Intermediate profiling before parallelizing `compact_single_lane` build showed Phase 2 on lane 0 (`frames=2633`, `planned=14010`, steady-state): `build=18.8 ms`, `fin=0.7 ms`, `par=1.4 ms`, `ver=0.5 ms`, `rep=4.0 ms`, `inst=2.5 ms` (and in epoch 0 with `planned=96053`: `build=40.8 ms`, `inst=20.1 ms`). Parallelizing `build` across 8 threads with read-only `PackedEnc::get()` and captured `raw` bytes produced the bulk of the final gain.

## Tests Added (`src/wal/engine.rs`)
- `streaming_compacted_builder_matches_reference_byte_for_byte` — verifies byte-for-byte parity against `build_compacted_lane_frames` for normal, large multi-frame, and tombstone records with both `enable_parity = true` and `false` (also caught and fixed the `stripe_id` bug in the `#[cfg(test)]` reference helper when parity is disabled).
- `parallel_verify_and_parity_catch_data_seam_parity_and_record_faults` — exercises `>= PARALLEL_VERIFY_FRAMES` and `>= PARALLEL_PARITY_STRIPES`; confirms rejection of corrupted data frame in a later parallel chunk, corrupted parity frame, and invalid `WalOp` with valid frame CRC/chain hash.
- `parallel_lthash_reduction_and_large_lane_compaction_match_reference` — verifies `reduce_verified_lthash` matches sequential `LtHash::insert_kv` bit-for-bit (including `ok = false`) and runs end-to-end single-lane compaction + parity-healed recovery with `>= PARALLEL_COMPACT_ITEMS` records.
- `foreground_inplace_overwrite_and_field_transitions_preserve_state_and_recovery` — exercises `None -> Some -> longer Some -> shorter Some -> None`, delete, re-insert, monotone tokens, `live_count`, and crash recovery.

## Remaining Limits
1. `LangCodec::encode()` / `decode()` inside `src/compress/lang_codec.rs` still allocate per record and dominate Phase 1.
2. Parallel chunked `build` seals up to `MAX_LANE_WORKERS - 1` partial trailing frames per lane (~0.25% space overhead on 2,600-frame lanes).
3. `replace_lane_atomic` calls remain serialized across lanes (no cross-lane atomic generation cut); `FileBackend::replace_lane_atomic` is owned outside this change.
4. No physical NVMe / `dm-flakey` soak was run here; benchmarks above ran on `tmpfs`.

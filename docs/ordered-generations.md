# Per-Shard Immutable Ordered Generations

Scope: [`src/db.rs`](file:///home/aetos/Projects/kiban-omega/src/db.rs) only (no WAL changes).

## Problem

Previously, each `OrderedShard` maintained:
- `ordered_map: BTreeMap<Vec<u8>, Vec<u8>>` (full heap copy of every live key and value),
- `ordered_keys: Vec<(Vec<u8>, Vec<u8>)>` (second full heap copy of every live key and value),
- a temporary `snapshot: Vec<(Vec<u8>, Vec<u8>)>` cloned under the shard mutex during `rebuild_shard_unlocked` (third full copy during rebuild),
- in-place mutation of `ordered_keys[loc].1` on overwrites and `dirty_during_rebuild` replay on publish.

## Design

Each `OrderedShard` now separates immutable sorted state from sparse writes using shared immutable payloads (`type SharedBytes = Arc<[u8]>`, `type OrderedDelta = BTreeMap<SharedBytes, SharedBytes>`):

1. **`base: Arc<OrderedGeneration>`**
   - `entries: Box<[(SharedBytes, SharedBytes)]>` in canonical sorted byte order, deduplicated.
   - `transport: TransportIndex` pointing into `entries`.
   - `gen_id: u64` monotonic per-shard generation identifier.
   - At steady state after recovery or compaction, `active` and `sealed` are empty and every committed ordered key and value resides in a single `Arc<[u8]>` allocation inside `base`.
2. **`sealed: Vec<Arc<OrderedDelta>>`**
   - Immutable sparse deltas awaiting merge, ordered oldest → newest.
   - Empty at steady state and after publication.
3. **`active: OrderedDelta`**
   - Sparse mutable delta containing only inserts/overwrites since the last seal.
   - On overwrite of a key already in `active`, replaces the value `Arc` in place without allocating a key.
   - On overwrite of a key already in `sealed` or `base`, clones the existing key `Arc` (zero key byte copy) and inserts only the new value `Arc` into `active`.
   - Only brand-new keys allocate a new key `Arc<[u8]>` and increment `live_count`.
4. **Metadata**
   - `live_count: usize` tracks unique live keys across `base`, `sealed`, and `active` in O(1) (used by `try_compact()` to size parallel shard rebuilds).
   - `next_gen_id: u64` advances on seal and on published base replacement.
   - `merge_in_flight: bool` enforces at most one merge per shard, backed by `MergeGuard` to clear the flag on unwind without discarding `sealed` or `active`.
   - `syndrome: SyndromeSketch<64>` and `live_ordered_lthash: LtHash` maintain exact membership and logical-set integrity semantics.

### Read precedence & batch lookups

Read precedence is strictly newest → oldest:

1. `active`
2. `sealed` (iterated in reverse, newest → oldest)
3. `base` (via `TransportIndex`)

- `get_key` clones the matching `Arc<[u8]>` under the shard mutex and materializes the caller's `Vec<u8>` after releasing the lock.
- `get_batch_pipelined` (both `<= 64` tiled and `> 64` grouped paths) keeps the existing ascending multi-shard lock order for the same consistent cut. When a shard has deltas, delta hits are resolved before `base.transport` probes so immutable `base` entries never shadow newer deltas; caller `Vec<u8>` copies run after dropping shard guards.
- When `has_deltas()` is `false`, batch lookups probe `base.transport` directly.

### Write path & WAL coordination

- `put_ordered` still acquires the key's ordered shard mutex and calls `self.wal.put(lane_id, b"kv:", key, value, None, None)?` before mutating any in-memory state.
- WAL APIs and durability guarantees are unchanged; failed or rejected WAL writes leave `active`, `sealed`, `base`, `live_count`, `syndrome`, and `live_ordered_lthash` untouched.
- `open_with_backend` inserts recovered ordered entries directly into `shard.active` and consumes them via `rebuild_initial_base()` (`std::mem::take`, zero byte copies) so recovery finishes with empty `active` and `sealed`.

### Cheap seal → off-lock merge → safe atomic publication

`rebuild_shard_unlocked` is split into three explicit phases:

1. **Phase 1 — `begin_ordered_merge` (under `shard_mutex`)**
   - Verifies `!shard.merge_in_flight`, sets `shard.merge_in_flight = true`, and arms `MergeGuard`.
   - Calls `seal_active()`: O(1) `std::mem::take(&mut shard.active)` wrapped in `Arc::new` and pushed onto `shard.sealed` (zero key/value clones).
   - Captures immutable `Arc` handles to `base` and `sealed[..sealed_count]`, plus point-in-time `live_ordered_lthash` (`in_lt`), then releases `shard_mutex`.
2. **Phase 2 — `build_ordered_merge` (zero locks held)**
   - **No-delta fast path (`deltas.is_empty()`):** verifies `base.entries` directly for chunked CRC32C and `out_lt` without allocating a new `entries` array or rebuilding `TransportIndex`. Silent bit flips in `base` are still detected by `CompactionProof::verify`.
   - **Merge path (`!deltas.is_empty()`):** performs a sorted two-way merge (`base` + single delta directly, or `base` + borrowed coalesced `BTreeMap` across multiple deltas oldest → newest), cloning only 16-byte `Arc` handles (zero key/value byte copies). Computes pre-build chunked CRC32C, builds `TransportIndex` from `&[u8]` slices borrowing `merged`, and computes post-build chunked CRC32C and `out_lt`.
3. **Phase 3 — `publish_ordered_merge` (under `shard_mutex`)**
   - Disarms `MergeGuard` and clears `merge_in_flight`.
   - Asserts `Arc::ptr_eq` identity of `shard.base` and the `shard.sealed[..sealed_count]` prefix.
   - Atomically swaps `shard.base = new_base` and drains only `shard.sealed[..sealed_count]`. Any delta sealed after Phase 1 and all concurrent writes in `active` remain intact and continue to shadow `new_base`.

If Phase 2 panics before publication, `MergeGuard::drop` clears `merge_in_flight` while leaving `sealed` and `active` intact so reads stay correct and a subsequent `try_compact()` merges the retained deltas.

## Tests

Added in `src/db.rs`:
- `ordered_generations_single_copy_shared_payloads_and_sparse_delta`
- `ordered_generations_multiple_sealed_deltas_and_shadowing`
- `ordered_generations_delta_sealed_during_merge_survives_publish`
- `ordered_generations_corruption_in_delta_detected_by_compaction_proof`
- `ordered_generations_panic_during_merge_preserves_sealed_data_and_recovers`

Updated in `src/db.rs`:
- `compaction_proof_detects_single_bit_corruption` (flips 1 bit in a copied `Arc<[u8]>` inside `shard.base` via `Arc::make_mut` without updating `live_ordered_lthash`).

### Test results

Verified with:
- `cargo check --lib`: clean (zero warnings from `src/db.rs`).
- `cargo test --lib db::tests`: **26 passed; 0 failed**.
- `cargo test --test bosses`: **7 passed; 0 failed** (`27.68s` debug).
- `cargo test --test contention -- --test-threads=4 --skip rapid_overwrite_and_concurrent_compact_cycles_with_reopen`: **13 passed; 0 failed** (`0.58s` debug).
- `cargo test --release --test contention -- --test-threads=4`: **14 passed; 0 failed** (`0.09s` release).

`rapid_overwrite_and_concurrent_compact_cycles_with_reopen` was skipped in debug mode because of the known >60 s unoptimized runtime noted in [`docs/contention.md`](file:///home/aetos/Projects/kiban-omega/docs/contention.md), and passed in release mode.

## Precise Limits

- **WAL-side duplication is unchanged.** Because this work owns only `src/db.rs` and does not modify `src/wal/**`, ordered KV entries are still also retained in WAL `ValueManifold` / `live_keys`, and single-copy ordered values apply specifically to `KibanOmega`'s in-memory ordered tier (`OrderedShard`).
- **Public API still returns owned `Vec<u8>`.** `get_key` and `get_batch_pipelined` copy out of `Arc<[u8]>` (outside shard mutexes) to preserve existing public signatures.
- **No deletes on `OrderedShard`.** As before, `OrderedShard` has no delete path or tombstone entries.
- **Per-shard mutex still covers `put_ordered` (including `self.wal.put`) and `base` reads.** Readers do not yet use lock-free `ArcSwap`/epoch reclamation for `base` + deltas; however, `Vec<u8>` materialization happens outside the shard mutex and merges run completely off-lock.
- **Serialization of `try_compact()` via `self.aux`.** As noted in `docs/storage-progress.md`, `try_compact()` still holds `self.aux` across compaction (separate from ordered shard mutexes).
- **No-delta verification still scans `base` bytes.** On clean compactions with zero deltas, `entries` allocation and `TransportIndex::build` are skipped, but CRC32C and `LtHash` still scan `base.entries` so silent in-memory corruption in `base` continues to be caught by `CompactionProof::verify`.
- **Single-shard memory during active merge.** While a merge is in flight, both the old `base` and the newly built `entries` vector exist simultaneously as arrays of 16-byte `Arc` handles (payload bytes themselves are shared, not duplicated, except for keys overwritten in `active`/`sealed` since Phase 1).
- **No on-disk checkpoint/generation manifest.** Ordered generations are strictly in-memory; crash recovery still replays the WAL and builds each shard's initial `base` generation.
- **Existing dirty edits & external repo changes.** No WAL edits, commits, delegation, or privileged tests were performed.

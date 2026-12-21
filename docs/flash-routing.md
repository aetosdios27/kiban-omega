# Flash Routing: Word-Local Delta Membership Gates & Continuous Batch Pipeline

Scope: owned files only — [`src/db.rs`](file:///home/aetos/Projects/kiban-omega/src/db.rs) and `docs/flash-routing.md`. No WAL, transport, or benchmark files were modified; all pre-existing dirty work was preserved; no commits, delegation, or privileged commands were run.

## Problem

After introducing immutable per-shard generations (`base`, `sealed`, `active`) in [`docs/ordered-generations.md`](file:///home/aetos/Projects/kiban-omega/docs/ordered-generations.md), every read checked `active` and every `sealed` delta `BTreeMap` before probing `base.transport`, even when ~95% of lookups hit `base`. In [`docs/sustained/flash-soak.txt`](file:///home/aetos/Projects/kiban-omega/docs/sustained/flash-soak.txt) vs [`docs/sustained/storage-soak.txt`](file:///home/aetos/Projects/kiban-omega/docs/sustained/storage-soak.txt):

- `read` p50 regressed from `659 ns` to `1,211 ns`
- `batch32` p50 regressed from `6,064 ns` to `19,542 ns` (3.2x slower)
- `batch256` p50 regressed from `46,577 ns` to `167,495 ns` (3.6x slower)
- `mixed ops/s` regressed from `930,043` to `796,620`

Additionally, [`docs/batch-strategy.md`](file:///home/aetos/Projects/kiban-omega/docs/batch-strategy.md) documented two batch-routing regressions in `get_batch_pipelined`:
1. Tiny-batch (`n=1`) dispatch overhead from initializing 64-element routing/guard arrays.
2. A cliff at `n > 64` where `get_batch_grouped` allocated per-shard `Vec` groups, `guards`, and per-shard `local`/`miss_ids`/`miss_keys`/`locs` vectors and drained the 16-way prefetch pipeline at every shard boundary.

Meanwhile, [`examples/delta_gate.rs`](file:///home/aetos/Projects/kiban-omega/examples/delta_gate.rs) and [`docs/sustained/delta-gate.txt`](file:///home/aetos/Projects/kiban-omega/docs/sustained/delta-gate.txt) showed that a 256 KiB word-local 3-bit Bloom gate skips **94.421%** of reads on the 2M-key, 24-epoch soak trace (only 0.59% false positives; 128 KiB = 92.310%, 512 KiB = 94.881%).

## Design Implemented in `src/db.rs`

### 1. Safe Word-Local `DeltaGate` (`examples/delta_gate.rs` semantics)

- Budget: `DELTA_GATE_TOTAL_BYTES = 256 * 1024`, sized per shard via `delta_gate_words_for_shards(shard_count)` clamped to power-of-two `512..=1024` `u64` words (8 KiB/shard at `<= 32` shards = 256 KiB at 32 shards; 4 KiB/shard at 64 shards = 256 KiB total).
- Hash-bit independence: `shard_hash_shift(shard_count)` shifts off the low `ceil(log2(shard_count))` bits used by shard routing (`hash % shard_count`), so every word-index bit is independent within a shard (including non-power-of-two shard counts such as 12).
- Word-local mask: identical 3-probe 64-bit word mask as `examples/delta_gate.rs`:
  ```rust
  (1u64 << ((hash >> 32) & 63))
      | (1u64 << ((hash >> 38) & 63))
      | (1u64 << ((hash >> 44) & 63))
  ```
- Reuses the shard-routing hash `hash_key_64(key).max(1)` directly — zero extra hashing for delta gating.
- Lazy memory & exact fallback: `words: Box<[u64]>` is empty (0 bytes) at rest after recovery or compaction and allocates only on the first insert into a delta. An empty backing slice represents the exact-fallback wildcard ("may contain any key"), guaranteeing zero false negatives under both normal operation and forced collisions/wildcards.

### 2. Lifecycle Across `active`, `sealed`, Recovery, Concurrent & Panic Publication

Each `OrderedShard` holds:
- `active_gate: DeltaGate` paired with `active: OrderedDelta`.
- `sealed: Vec<Arc<SealedDelta>>`, where `SealedDelta { entries: OrderedDelta, gate: DeltaGate }` keeps each sealed delta's gate immutable alongside its entries.
- `sealed_gate: DeltaGate` holding the OR-union of all `sealed` gates **only when `sealed.len() >= 2`**.

Transitions:
- **Recovery (`open_with_backend` → `rebuild_initial_base`)**: recovered keys go directly into `base` with empty `active`, `sealed`, `active_gate`, and `sealed_gate` (0 bytes gate memory).
- **Writes (`put_ordered` → `upsert_active_hashed`)**:
  - WAL write still executes first; rejected/failed WAL writes mutate neither `active` nor `active_gate`.
  - Checks `active_gate` before `active.get_mut(key)` so first-time overwrites and new keys (~90% of writes in the soak trace) skip the `active` `BTreeMap` lookup.
  - Checks `sealed_gate` / per-delta `gate` before searching `sealed` for existing key `Arc` reuse and shadowed `old_val`.
  - Calls `active_gate.insert_hash(hash)` *before* inserting into `active` and incrementing `live_count`.
  - Repeat overwrites of a key already in `active` do not touch `active_gate` at all.
- **Seal (`seal_active`)**: performs fallible `Vec::reserve` / `sealed_gate.reserve` before taking `active` and `active_gate`. The `0 -> 1` transition moves `(active, active_gate)` into `Arc<SealedDelta>` with **zero gate copy** (`sealed_gate` stays empty and readers probe `sealed[0].gate` directly). Transitions `1 -> 2` and `>= 2` maintain the OR-union in `sealed_gate`.
- **Merge & publish (`begin_ordered_merge` → `build_ordered_merge` → `publish_ordered_merge`)**:
  - Phase 2 merges `deltas[i].entries` off-lock without copying payloads or gates.
  - Phase 3 drains `sealed[..input.sealed_count]` and calls `rebuild_sealed_gate()`, which clears `sealed_gate` back to 0 bytes when `<= 1` sealed delta remains, or ORs the remaining `sealed[..]` gates when `>= 2` remain.
  - `union_with` treats an empty slice as the wildcard top element of the join-semilattice, so unioning with a wildcard never drops entries.
- **Panic/unwind (`MergeGuard::drop`)**: clears `merge_in_flight` and leaves `sealed`, `sealed_gate`, `active`, and `active_gate` intact; reads remain exact and the next `try_compact()` drains and frees them.

### 3. Point Lookup & Continuous 16-Way Batch Pipeline

- **`get_key`**: computes `hash = hash_key_64(key).max(1)` once and passes it through `get_shared_hashed` → `get_delta_shared_hashed`:
  - `active` (gated by `active_gate`) → `sealed` newest-to-oldest (single delta probed via `sealed[0].gate`; `>= 2` gated by `sealed_gate` then per-delta `gate`) → `base.get_value(key)`.
- **`get_batch_pipelined`**:
  - Fast-paths `n == 0` (`Vec::new()`) and `n == 1` (`vec![self.get_key(keys[0])]`).
  - Stack-allocates `(routes, hashes)` for `n <= 256` (and `out_shared` for `n <= 64`) and uses a single `Vec` pair for `n > 256`.
  - Acquires all `touched` shard locks once in ascending bitmask order (`u64::trailing_zeros`) via `lookup_batch_locked`, preserving atomic intra-batch duplicate reads across all batch sizes.
  - Replaces `get_batch_grouped` and per-tile `TILE = 16` drains with a **single continuous 16-slot sliding-window ring buffer** across all shards: delta hits (filtered by `active_gate` / `sealed_gate`) resolve immediately into `out_shared` without touching `base.transport`, while misses launch `prefetch_key(key)` immediately.
  - Copies owned `Vec<u8>` outputs after dropping all shard guards.
  - Removes the unused `batch_transport_pipelined` import from `src/db.rs`.

## Regression Tests Added in `src/db.rs`

- `delta_gate_bit_independence_and_no_false_negatives_across_shard_counts`: tests `shard_count` in `[4, 8, 12, 16, 32, 64]` (including non-power-of-two `12`), confirming zero false negatives and `>95%` skip rate on 10,000 disjoint keys routed to the same shard.
- `delta_gate_exact_fallback_on_forced_collision_and_wildcard`: fills `active_gate`, `sealed[0].gate`, and `sealed_gate` with `u64::MAX`, verifies exact reads/overwrites/batches, then clears gates to the empty wildcard sentinel and verifies join-semilattice `union_with` preservation and `CompactionProof`.
- `delta_gate_lifecycle_active_sealed_concurrent_panic_and_recovery`: verifies empty gates on open/recovery, no gate mutation on rejected oversized WAL write, `0 -> 1 -> 2 -> 3` seal transitions, `MergeGuard` drop (unwind/panic simulation) preserving all gates/data, partial-prefix publication clearing `sealed_gate` for a single remaining sealed delta, and final compaction + crash/reopen leaving gates empty.
- `get_batch_pipelined_edge_sizes_and_atomic_duplicates_with_deltas`: verifies batch lengths `[0, 1, 2, 15, 16, 17, 32, 63, 64, 65, 128, 256, 257, 513]` mixing `base`, `sealed[0]`, `sealed[1]`, `active`, duplicate positions, and missing keys.
- `delta_gate_concurrent_writes_reads_and_compaction_preserve_exactness`: 4 writers (with periodic `seal_active()`), 2 batch readers (`[32, 65, 256, 300]` with duplicate/missing assertions), and 1 `try_compact()` loop, followed by final empty-gate check and crash/reopen verification.

## Verification Results

Observed runs:
- `cargo test --lib db::tests`: **31 passed; 0 failed** (`5.20s` debug, zero warnings from `src/db.rs`; pre-existing unused-import/dead-code warnings in `src/wal/engine.rs`).
- `cargo test --release --test generation_races -- --test-threads=4`: **8 passed; 0 failed** (`0.06s` release; pre-existing dead-code warnings in `src/wal/engine.rs`).
- `cargo test --release --test contention -- --test-threads=4`: **14 passed; 0 failed** (`0.10s` release; ran after another owner resolved a transient `E0425` missing `hash_key_64` import in `src/transport/pockets.rs`).
- `cargo test --release --test bosses`: **7 passed; 0 failed** (`2.07s` release).
- Directional `cargo run --release --example batch_strategy -- --repeats 3` check (partial `db` stdout only; shared dirty worktree with concurrent `src/transport/pockets.rs` edits):
  - `uniform_hit`: `bs=1` `1.00×` (vs `0.67×` in `docs/batch-strategy.md`), `bs=64` `109.9 ns (1.20×)`, `bs=65` `109.8 ns (1.18×)` (vs `0.98×` cliff previously), `bs=128` `112.3 ns (1.17×)`, `bs=256` `113.9 ns (1.23×)`, `bs=512` `112.7 ns (1.20×)`, `bs=1024` `112.8 ns (1.21×)`.
  - `hot_skew`: `bs=1` `0.99×` (vs `0.58×` previously), `bs=64` `98.4 ns (1.13×)`, `bs=65` `98.2 ns (1.13×)` (vs `0.89×` cliff previously), `bs=128` `99.7 ns (1.13×)`, `bs=256` `99.0 ns (1.16×)`.
  - Note: absolute ns/op in that run are higher than `docs/batch-strategy.md` (`point_get_key` `~130 ns` vs `~90 ns`) on this active shared host with concurrent `src/transport/pockets.rs` edits, so treat ratios/cliff removal as directional only.

## Honest Gaps & Remaining Risks

1. **No isolated `sustained` soak / `flash_compare.py` run yet.** Benchmarks are owned by another agent and this session ran on a shared dirty worktree (including concurrent edits to `src/transport/pockets.rs` and `src/wal/engine.rs`), so end-to-end recovery of `batch32` (`19,542 ns`), `batch256` (`167,495 ns`), `read` p50 (`1,211 ns`), and `put` p50 (`4,325 ns`) on the 2M-key `sustained` soak remains to be measured cleanly.
2. **External `batch_strategy` run was piped through `head -n 60`.** Only `uniform_hit` and `hot_skew` `db` rows were printed; the remaining localities (`sorted_seq`, `same_shard`, `mixed_miss`, `uncompacted`) and `prim`/`route` suites were not inspected in full.
3. **Concurrent `src/transport/pockets.rs` edits.** `src/transport/pockets.rs` was modified externally during this session (briefly hitting `E0425` before clearing). `src/db.rs` reuses its routing hash for `DeltaGate` only; it does not pass hashes into `TransportIndex` because `src/transport/` is outside ownership.
4. **Gate sizing is fixed to 256 KiB total budget (512–1024 words/shard).** Very large deltas (>10K unique keys in one shard between compactions) will experience higher FPR (still exact via fallback to `BTreeMap`). Dynamic resizing is not implemented.
5. **No lock-free reads or WAL deduplication.** `OrderedShard` mutexes still cover `put_ordered` and lookups, and `get_key` / `get_batch_pipelined` still clone bytes into owned `Vec<u8>` outside shard locks to preserve existing public APIs.
6. **Direct internal mutation of `shard.active` bypasses `active_gate`.** Safe because `active` is private to `src/db.rs` and only mutated via `upsert_active_hashed` and recovery's immediate `rebuild_initial_base()`; any future internal mutator must update `active_gate` or clear it to the wildcard sentinel.
7. **Concurrent `try_compact()` still serializes on `self.aux`.** Unchanged from prior work.
8. **No Loom, Miri, or privileged fault-injection runs.** Unprivileged unit/integration tests only.
9. **First-write 8 KiB zeroed allocation per epoch per shard.** Amortized across writes in sustained epochs, though a tiny single-write-then-compact shard pays one 8 KiB allocation per seal cycle.
10. **Tiny-batch `bs=4` overhead remains.** At `bs=4` (`uniform_hit` `0.92×`, `hot_skew` `0.84×`), route/hash/guard setup still costs slightly more than 4 individual `get_key` calls when keys scatter across shards.


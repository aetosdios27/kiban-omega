# Memory and recovery profiling

Probe: [`examples/memory_profile.rs`](../examples/memory_profile.rs)

```sh
cargo build --release --example memory_profile
./target/release/examples/memory_profile \
  --workload kv --keys 16384 --value-bytes 512 --lanes 8 --arena-kib 4096 \
  --codec trained --dedup off --parity on --overwrite-pct 25
```

## Methodology and caveats

- **Process isolation.** `--phase all` runs three separate child processes via
  `current_exe()` so each phase reports an uncontaminated `/proc/self/status`
  `VmHWM` (peak RSS) alongside `VmRSS`, `RssAnon`, `RssFile`, `VmData`, and
  `VmSize`:
  1. `write` — open empty DB, load, `sync_all`, optional standalone raw
     `compute_logical_lthash` reference, `compact()`, optional overwrite +
     `sync_all` + second `compact()`, full bit-exact live verify, `drop(db)`.
  2. `reopen-wal` — `FileBackend::open` -> `WalEngine::recover` ->
     `WalEngine::from_recovered` -> WAL manifold verification -> `drop(wal)`.
  3. `reopen-db` — `KibanOmega::open_with_backend` -> full public-API
     verification (`get_key` for `kv`; `get_id` + `top_important` +
     `recent_for_agent` for `minted`) -> `drop(db)`.
- **Zero-RAM oracle.** Payloads embed `(key_id, version)` plus a repeating
  compressible template (`TEMPLATE` from `examples/sustained.rs`). Expected
  versions are computed arithmetically in `kv` mode. `minted` mode writes a
  compact 28 B/key `(MemoryId, agent_id, key_idx)` manifest to a sibling file
  outside the DB directory and logs RSS after loading it.
- **No checkpoint file exists today.** On disk, `FileBackend` only stores
  `kiban_omega.meta`, `wal_lane_XX.log`, and `wal_lane_XX.par`. `compact()`
  acts as the log-rewrite boundary. Its internal stages are opaque outside
  `src/db.rs`, so `after_lthash_ref` is a standalone pre-compact *raw* 1×
  `compute_logical_lthash` reference (not subtracted from `compact()` time).
- **No background flusher.** Like `examples/sustained.rs`, the probe uses
  `KibanOmega::open_with_backend` so `after_load` and `after_sync` boundaries
  are deterministic.
- **Warm page cache and glibc retention.** Reopen phases run on the same host
  without dropping OS page cache. `RssAnon` / `VmRSS` include pages glibc keeps
  in allocator freelists after `free()` (visible in `after_drop` for 512 B
  values vs 4 KiB values). On Linux `7.3.6-17-omarchy`, `VmHWM` dipped ~1.1–1.5
  MiB between `after_verify_live` and `after_drop` in `write` phases; peak
  values below quote the highest stage observed before `drop`.
- **Single-run smoke measurements.** No CPU pinning; host had 22 logical CPUs
  and ~18 GiB available RAM.

## Smoke run results

All runs used `lanes=8`, `parity=on`, `sieve_kib=32768`,
`CompressionPolicy::HotRawColdRans`. Every run passed `lthash_ok=true`,
`crc_combine_ok=true`, live verification, WAL verification, and full reopen
verification.

### Write and compaction stages

| Run | Workload / Config | Logical | Open empty | After load (rate) | Sync disk | Compact 1 (disk after) | Overwrite + Compact 2 (disk) | Steady RSS (`×` payload) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `kv` 16,384 × 512 B, `trained`, `dedup=off`, ow=25% | 8.00 MiB | 10.04 MiB | 42.20 MiB (30.8 ms, 532k/s) | 11.47 MiB (1.43×) | 61.34 MiB, 31.9 ms (4.47 MiB, 0.56×) | 63.82 MiB, 28.9 ms (4.47 MiB, 0.56×) | 63.82 MiB (7.98×) |
| 2 | `kv` 16,384 × 512 B, `trained`, `dedup=on`, ow=0% | 8.00 MiB | 10.20 MiB | 42.36 MiB (26.7 ms, 613k/s) | 11.47 MiB (1.43×) | 65.04 MiB, 56.3 ms (4.47 MiB, 0.56×) | — | 65.04 MiB (8.13×) |
| 3 | `kv` 16,384 × 512 B, `none`, `dedup=off`, ow=0% | 8.00 MiB | 7.26 MiB | 39.66 MiB (24.6 ms, 667k/s) | 11.47 MiB (1.43×) | 50.68 MiB, 8.5 ms (11.47 MiB, 1.43×) | — | 50.68 MiB (6.34×) |
| 4 | `minted` 16,384 × 512 B, `trained`, `dedup=off` | 8.00 MiB | 10.03 MiB | 30.84 MiB (11.9 ms, 1.38M/s) | 13.38 MiB (1.67×) | 39.36 MiB, 24.2 ms (5.00 MiB, 0.63×) | — | 39.38 MiB (4.92×) |
| 5 | `kv` 4,096 × 4,096 B, `trained`, `dedup=off`, `arena=8 MiB`, ow=25% | 16.00 MiB | 10.10 MiB | 60.36 MiB (26.7 ms, 153k/s) | 40.00 MiB (2.50×) | 65.49 MiB, 223.3 ms (5.00 MiB, 0.31×) | 70.16 MiB, 232.5 ms (5.00 MiB, 0.31×) | 70.16 MiB (4.39×) |

### Isolated reopen cost breakdown

| Run | `backend_open` | `WalEngine::recover` | `from_recovered` | WAL total / HWM | `KibanOmega::open` / HWM | Inferred `db.rs` overlay | Post-open steady RSS (`×` payload) | Verify (DB / WAL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.04 ms | 23.86 ms (28.78 MiB) | 11.71 ms | 35.62 ms / 38.95 MiB | 94.20 ms / 57.66 MiB | **~58.6 ms (62%)**, +18.7 MiB | 46.38 MiB (5.80×) | 4.91 ms / 35.07 ms |
| 2 | 0.04 ms | 23.97 ms (26.70 MiB) | 12.19 ms | 36.21 ms / 34.87 MiB | 90.67 ms / 53.71 MiB | **~54.5 ms (60%)**, +18.8 MiB | 44.29 MiB (5.54×) | 4.33 ms / 38.41 ms |
| 3 | 0.05 ms | 28.10 ms (29.24 MiB) | 10.84 ms | 39.00 ms / 37.98 MiB | 52.45 ms / 52.45 MiB | **~13.5 ms (26%)**, +14.5 MiB | 44.23 MiB (5.53×) | 4.41 ms / 1.41 ms |
| 4 | 0.06 ms | 24.07 ms (26.32 MiB) | 11.35 ms | 35.48 ms / 34.46 MiB | 35.32 ms / 38.11 MiB | ~0 ms, +3.7 MiB | 28.67 MiB (3.58×)* | 41.28 ms* / 0.50 ms |
| 5 | 0.06 ms | 17.16 ms (30.13 MiB) | 10.38 ms | 27.60 ms / 49.81 MiB | 157.28 ms / 83.73 MiB | **~129.7 ms (82%)**, +33.9 MiB | 64.05 MiB (4.00×) | 1.94 ms / 116.71 ms |

\*In Run 4 (`minted`), `get_id` verification decoded all 16,384 cold-compressed
records and filled `cold_sieve_cache` (+9.02 MiB, bringing RSS to 37.69 MiB /
4.71× payload).

### Notable structural observations confirmed by the probe

1. **Multi-copy steady state for `put_key`.** Every live ordered KV entry is
   kept in:
   - `WalEngine::shards[lane].live_keys` (`BTreeMap<Vec<u8>, BaseEntry>`,
     `src/wal/engine.rs:362`)
   - `WalEngine::shards[lane].manifold` (`ValueManifold`, 28 B header +
     16 B-aligned payload, `src/manifold/arena.rs:25,306`)
   - `KibanOmega::ordered[s].ordered_map` (`BTreeMap<Vec<u8>, Vec<u8>>` storing
     uncompressed values, `src/db.rs:124`)
   - `KibanOmega::ordered[s].ordered_keys` (full clone built on `compact()` /
     reopen, `src/db.rs:123,142`)
   - `KibanOmega::ordered[s].transport` (`TransportIndex`, 64 B pocket per 8
     keys = 8 B/key plus spline/radix tables, `src/transport/pockets.rs:23`)
   - Optional `ColdAuxiliaryState::dedup` (`DedupManifold` keeps a separate
     copy of every unique value in RAM and is never read or persisted,
     `src/db.rs:189,878`). In Run 2, `dedup=on` raised `compact1` from 31.9 ms
     to 56.3 ms (+76%), added +3.7 MiB RSS, reported `wa=1.425` (16,376
     near-dup hits, 16,362 rebased) on compressed bytes, and provided no disk
     or reopen benefit.
2. **Overwrites leak dead records in `ValueManifold`.** In Run 1, overwriting
   4,096 keys (25%) raised `manifold_live_records` from `16,384` to `20,480`
   while `live_count` remained `16,384`; in Run 5 it rose from `4,096` to
   `5,120`. `put_key` appends a new record in `ValueManifold` without
   tombstoning the old locator (`src/db.rs:540`), and `compact()` never calls
   `gc_relocate_arena()`. `overwrite_compressed_in_place` also leaves slack
   granules allocated inside `arena.data` (`src/manifold/arena.rs:558-572`).
   This compounds heavily across sustained overwrite epochs (consistent with
   `docs/sustained/final.txt`'s `large` 2.68 GiB and `soak` 4.07 GiB `VmHWM`).
3. **Full log rewrite + double rANS decode dominates `compact()`.** In Run 5
   (4,096 × 4 KiB), `compact1` compressed 4,096 keys in 223.3 ms and `compact2`
   only compressed 1,024 new keys yet took **232.5 ms**. Two causes:
   - `compact()` calls `compute_logical_lthash()` twice (`src/db.rs:847,895`).
     Pre-compact `lthash_ref` on raw bytes took only 6.46 ms, whereas decoding
     all 4,096 compressed 4 KiB records took 116.71 ms (`wal_verify` in Run 5).
     Once records are compressed, `compact2` pays ~117 ms × 2 just for
     verification decoding.
   - `compact_cold_records` gates parallelism on `total_live_count() >= 8192`
     (`src/wal/engine.rs:1495`), so 4,096 × 4 KiB ran single-threaded.
   - `compact_cold_records` clones every live record into `Vec<WalRecord>`,
     stages into `ReadyBatch`es, and materializes full
     `compacted_data`/`compacted_parity` frame arrays per lane before calling
     `replace_lane_atomic` (`src/wal/engine.rs:1394-1604`).
4. **Reopen doubles peak memory and converts `minted_log` into `BTreeMap`.**
   - `WalEngine::recover()` collects all records from all lanes into
     `all_records: Vec<WalRecord>`, replays into a single-shard `ValueManifold`
     + `live_keys` + `key_prefix`, clones into `final_entries`, and builds a
     `CrystalRegistry` (`src/wal/engine.rs:1886-1956`).
   - `WalEngine::from_recovered()` discards that `CrystalRegistry`, copies all
     live entries into per-lane shards *while `recovered.state.manifold` is
     still live*, rebuilds `crystals` again, and `seal_after_recovery()`
     doubles `manifold_arenas` (`8 -> 16` in every run,
     `src/wal/engine.rs:518-574`).
   - `KibanOmega::open_with_backend()` populates `ordered_map`, `ordered_keys`,
     `TransportIndex`, and `decay_crystals` *before* handing `recovered` to
     `from_recovered` (`src/db.rs:278-357`), so decoded KV data and recovered
     WAL state overlap at peak `VmHWM` (`57.7 MiB` vs `38.9 MiB` in Run 1;
     `83.7 MiB` vs `49.8 MiB` in Run 5).
   - For `minted` (`put_new`), Run 4 confirms `live_keys_btree=0,
     minted_log=16384` before close becomes **`live_keys_btree=16384,
     minted_log=0`** after reopen (`src/wal/engine.rs:1908,535`).
5. **Fixed baseline overheads.** Empty `open` allocated ~7.3 MiB RSS with
   `codec=none` (~3.5 MiB for `decay_fast_slots`: 8,192 × 448 B
   `AtomicSeqlock<DecaySlot10, 52>` in `src/db.rs:196,223` plus lane/arena
   setup) and ~10.0 MiB with `codec=trained` (~2.8 MiB for `LangCodec` tables).
   `compute_logical_lthash` spawning 8 scoped OS threads jumped `VmSize` from
   70 MiB to 611 MiB in Run 1 (thread stacks + per-thread glibc arenas).
6. **Glibc retention vs mmap.** After `drop(db)` in `reopen-db`, the 4 KiB
   workload returned to 7.76 MiB RSS (`-57.6 MiB`), while the 512 B workload
   retained 32.22 MiB (`-14.5 MiB`) inside glibc arenas.

## Assessment of the checkpoint approach

Today `kiban-omega` does **not** have a checkpoint or snapshot-segment layer;
durability is 100% WAL + `GF(2^8)` parity files rewritten atomically per lane
via `compact_cold_records()` -> `replace_lane_atomic()`.

**Strengths:**
- Simple crash model: hash-chained 4 KiB frames, alternating open-frame slots,
  per-stripe `GF(2^8)` parity healing, atomic temp -> `fdatasync` -> `rename` ->
  dir `fsync` swap.
- `LtHash` + `CRC32C-combine` verifies compaction equivalence end to end.
- On-disk compression ratio is strong when values are compressible (0.31×–0.56×
  of logical payload for `kv`, 0.63× for `minted`).

**Limits:**
- **Reopen is `O(total live state)` with rANS decoding and multi-pass cloning.**
  There is no checkpoint manifest, prebuilt sorted run, or `mmap`-able snapshot
  segment to skip WAL replay and index reconstruction.
- **Compaction rewrites every live record on every call**, even when only a
  small fraction changed (e.g., 25% overwrite in Run 1/5 still rewrote 100% of
  every lane and re-hashed every record). With `codec=none`, compaction does not
  reclaim overwritten WAL frames at all (disk stays 1.43× and grows unboundedly
  under overwrites).
- **`ValueManifold` is coupled to WAL framing.** Replaying compressed records
  at original `(arena_id, offset)` leaves sparse zeroed slack gaps in
  `arena.data` after reopen, and `overwrite_compressed_in_place` never shrinks
  RAM.
- **Single-process-wide `compaction_lock.write()`** pauses all foreground
  writes while rewriting every lane.

## Prioritized memory and recovery improvements

1. **Deduplicate `put_key` value storage (highest RAM win).**
   - `ordered_map` + `ordered_keys` + `shards[lane].manifold` + `live_keys`
     store 3–4 copies of every live value (plus keys). Make `ordered` reference
     the single canonical store (e.g., `ValueManifold` locators or immutable
     sorted run slices + small delta `BTreeMap`) instead of cloning `(k, v)`
     into both `ordered_map` and `ordered_keys`.
   - Tombstone or recycle superseded `ValueManifold` entries on `put_key`
     overwrite (or separate `put_key` from `ValueManifold` once it has its own
     canonical store) so `manifold_live_records` tracks live keys instead of
     cumulative writes.
2. **Eliminate redundant reopen allocations and preserve `minted_log`.**
   - Don't build `CrystalRegistry` inside `WalEngine::recover()` when
     `from_recovered()` immediately discards and rebuilds it per shard (or move
     it directly into single-lane/sharded state without cloning).
   - Stream/decode WAL frames per lane directly into sharded `WiredState` (or
     drop `recovered.state.manifold` shard-by-shard) instead of holding both
     the unified `recovered` manifold and sharded manifolds live at once.
   - Reconstruct `put_new` records into `minted_log: Vec<MintedMeta>` on reopen
     instead of converting them into heap-allocated `BTreeMap<Vec<u8>, BaseEntry>`
     nodes.
   - Avoid pre-allocating a new empty arena per shard in `seal_after_recovery()`
     if the last recovered arena has headroom (or size it lazily).
3. **Stop paying full rANS decode + full rewrite on every `compact()`.**
   - Maintain per-record/per-shard incremental `LtHash` on logical bytes (or
     verify physical bytes during rewrite and logical bytes only when encoding
     new raw records), removing the `2×` full rANS-decode `compute_logical_lthash`
     pass (`~230 ms` in Run 5).
   - Stream compacted frames directly to the temp file (`BufWriter`) instead of
     buffering `Vec<WalRecord>` + `ReadyBatch` + full `compacted_data` /
     `compacted_parity` vectors in RAM.
   - Parallelize `compact_cold_records` by byte volume, not just
     `total_live_count() >= 8192`.
   - Allow WAL compaction even when `lang_codec` is `None`, so overwrites and
     deletes are reclaimed without enabling rANS.
4. **Move toward a real checkpoint + delta WAL design.**
   - Periodically write an immutable, checksummed **checkpoint snapshot** (or
     segmented SST-like runs with persisted `TransportIndex` pockets + footer
     `LtHash` + lane LSN watermark vector).
   - On reopen, load/mmap checkpoint metadata + only replay WAL frames after
     the checkpoint LSN watermark. That cuts reopen from `O(entire DB)` to
     `O(delta WAL)` and enables true `mmap`/paged cold storage without keeping
     all values in RAM.
   - Add a persisted `manifest` pointer swapped atomically so old checkpoints
     and compacted WAL prefixes can be truncated safely.
5. **Re-examine `DedupManifold` wiring and fixed baselines.**
   - Either wire `aux.dedup` into actual physical storage + persistence (and
     dedup *before* rANS, not after, where Run 2 hit `wa=1.425`), or default it
     off / make it purely opt-in telemetry until persisted. Done: it is off by
     default, and `compact()` no longer feeds it even with `dedup=on`.
   - Consider lazy allocation of `decay_fast_slots` (currently 3.5 MiB fixed
     even for pure KV DBs with zero agents) and reusing a small worker pool
     instead of spawning OS threads per `compact()` / `compute_logical_lthash()`.
   - Run `gc_relocate_arena()` (or compact in-place to right-sized buffers)
     when arena slack or tombstone density crosses a threshold.

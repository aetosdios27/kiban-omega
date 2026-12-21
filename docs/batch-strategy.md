# Kiban-Ω Read-Path & Batch Strategy Experiment

Standalone reproducible experiment comparing read-path batch strategies across
batch sizes and key locality regimes, with exact output verification against
point reads.

Owned files for this task:

- [`examples/batch_strategy.rs`](../examples/batch_strategy.rs)
- `docs/batch-strategy.md` (this file)

No library code (`src/`) was modified.

## Environment and Measurement Caveat

This smoke run was executed on a **dirty shared checkout** with parallel host
activity:

- CPU: Intel(R) Core(TM) Ultra 9 185H (16 cores / 22 logical CPUs, 24 MiB L3)
- Rust: `rustc 1.100.0` / `cargo 1.100.0`
- Smoke-run host load: `loadavg_start=[3.53 1.51 0.64]`, `loadavg_end=[3.53 1.51 0.64]`
- Seed: `13437691742616813569`

Treat all timings below as **directional diagnostics only**. Do not cite them as
absolute performance numbers or production claims; re-run on an isolated, quiet
host (and with larger `--prim-n` for cold DRAM-bound runs) before committing any
threshold change.

Notice one visible noise artifact during the smoke run: in `prim mixed_miss
bs=256`, `transport_pt` spiked to `125.5 [81.0..127.0] ns/op` (vs `~45 ns/op` at
neighboring batch sizes) and `btree_get` spiked to `163.6 ns/op`. That row is
excluded from break-even conclusions below.

## Reproduce

Default smoke run (executed here; in-cache working sets):

```sh
cargo run --release --example batch_strategy
```

CSV output for plotting/post-processing:

```sh
cargo run --release --example batch_strategy -- --csv
```

Optional cold >LLC primitive/routing run (not executed in this smoke run;
`n=6,000,000` is ~96 MiB for `u64` keys + 64B pockets, >= 4× the 24 MiB L3):

```sh
cargo run --release --example batch_strategy -- --prim-n 6000000 --prim-q 65536 --repeats 5
```

All CLI flags (`--db-n`, `--db-q`, `--lanes`, `--prim-n`, `--prim-q`,
`--repeats`, `--seed`, `--csv`) are documented via `--help`.

## Experiment Design & Correctness Verification

The harness runs three suites with randomized strategy ordering per repeat and
reports median `[min..max]` ns/op plus `point_ns / strategy_ns` (`> 1.0x`
faster, `< 1.0x` regression):

1. **`db` (end-to-end `KibanOmega` over `SimBackend`)**: `n=16,384` compacted
   keys (64B values), 64 post-compact overwrites, `4,096` uncompacted fresh
   keys (`BTreeMap` fallback), `q=4,096`, `lanes=4` (16 ordered shards),
   `repeats=3`.
   - Strategies: `point_get_key` (oracle), `batch_api` (`db.get_batch_pipelined`,
     which switches at `keys.len() > 64` in `src/db.rs:640`), `batch_chunk64`
     (forces the `<= 64` tiled-16 path for larger batches), `batch_chunk16`
     (single-tile chunks).
   - Batch sizes: `1, 4, 8, 16, 32, 64, 65, 128, 256, 512, 1024`.
   - Localities: `uniform_hit`, `hot_skew` (80% in top 1%), `sorted_seq`,
     `same_shard` (all keys hash to shard 0), `mixed_miss` (50% absent),
     `uncompacted` (100% post-compact `BTreeMap` fallback).
2. **`prim` (lock-free sorted `u64` run)**: `n=262,144` (~4.0 MiB keys +
   `TransportIndex` pockets, `spline=0.278 bpk`, `max_err=2`), `q=16,384`,
   `repeats=3`.
   - Strategies: `transport_pt` (oracle), `transport_pipe16`
     (`batch_transport_pipelined`), `sort_sweep_u64`
     (`batch_galloping_sweep_u64`), `binary_search`, `btree_get`.
   - Batch sizes: `4, 16, 64, 128, 256, 1024`.
   - Localities: `uniform_hit`, `hot_skew` (Zipf-like `u^3 * n`), `clustered`
     (64-key contiguous windows), `sorted_seq`, `mixed_miss` (50% odd-key
     misses).
3. **`route` (lock-free sharded `TransportIndex` routing)**: `n=262,144`,
   `shards=16`, `q=16,384`, `repeats=3`. Mirrors `src/db.rs`'s `<= 64` tiled-16
   vs `> 64` grouped allocation/scatter without `Mutex` or `Vec<u8>` clones.
   - Strategies: `route_point` (oracle), `route_tiled16`, `route_grouped`.
   - Batch sizes: `16, 32, 64, 65, 128, 256, 512, 1024`.
   - Localities: `uniform_hit`, `same_shard`, `mixed_miss`.

**Correctness result**: all assertions passed in the smoke run.

- `db`: explicit edge cases checked at lengths `0, 1, 2, 15, 16, 17, 32, 63,
  64, 65, 66, 86` mixing hits, misses, duplicates, post-compact overwrites, and
  uncompacted keys. Every `(locality, bs, strategy)` matched `db.get_key`
  element-by-element before timing and matched the exact position-weighted
  oracle checksum on every timed repeat.
- `prim`: `TransportIndex::get` matched `binary_search` and `BTreeMap::get` on
  every query; `transport_pipe16` and `sort_sweep_u64` matched exact oracle
  slices on every chunk and checksums on every repeat.
- `route`: `route_tiled16` and `route_grouped` matched `route_point` on every
  chunk and checksums on every repeat.

Note on timing scope: timed loops include the identical position-weighted
verification checksum pass for every strategy in the same suite.

## Observed Smoke-Run Break-Evens & Regressions

### 1. Tiny-batch overhead in `KibanOmega::get_batch_pipelined` (`db`)

| Locality | `bs=1` (`batch_api` vs point) | `bs=4` | `bs=8` | `bs=16` | `bs=64` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform_hit` | 0.67× (124.8 vs 83.5 ns) | 0.95× | 1.10× | 1.25× | 1.30× |
| `hot_skew` | 0.58× (107.2 vs 62.1 ns) | 0.92× | 1.01× | 1.12× | 1.23× |
| `sorted_seq` | 0.62× (109.0 vs 67.1 ns) | 0.92× | 1.01× | 1.11× | 1.08× |
| `same_shard` | 0.64× (104.0 vs 66.2 ns) | 1.10× | 1.16× | 1.26× | 1.25× |
| `mixed_miss` | 0.73× (139.6 vs 101.4 ns) | 0.98× | 1.00× | 1.15× | 1.17× |
| `uncompacted` | 0.78× (177.4 vs 138.4 ns) | 0.95× | 1.01× | 1.01× | 1.08× |

- **Regression at `bs=1` and `bs=4`**: route array, bitmask scan, guard array,
  and tile loop cost more than saving lock cycles unless all keys hit one shard
  (`same_shard` at `bs=4` is 1.10×).
- **Break-even**: around `bs=8` for scattered workloads; consistent gains over
  `point_get_key` appear at `bs=16..64`.

### 2. Cliff at `keys.len() > 64` (`get_batch_grouped`, `src/db.rs:640,683-710`)

Comparing `batch_api` (switches to `get_batch_grouped` at `bs=65`) against
`batch_chunk64` (keeps calling the `<= 64` tiled-16 path):

| Locality | `bs=64` `batch_api` | `bs=65` `batch_api` | `bs=65` `chunk64` | `bs=128` `batch_api` | `bs=128` `chunk64` | `bs=512` `batch_api` vs `chunk64` | `bs=1024` `batch_api` vs `chunk64` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_hit` | 70.2 (1.30×) | **99.3 (0.98×)** | 77.8 (1.25×) | **101.0 (0.96×)** | 77.3 (1.25×) | 90.0 vs 80.4 | 83.8 vs 78.3 |
| `hot_skew` | 63.4 (1.23×) | **95.1 (0.89×)** | 70.2 (1.20×) | **88.8 (0.98×)** | 70.9 (1.23×) | 75.5 vs 71.6 | 72.4 vs 71.8 |
| `sorted_seq` | 76.2 (1.08×) | **96.8 (0.89×)** | 72.1 (1.20×) | 85.6 (1.00×) | 70.0 (1.23×) | 71.1 vs 71.9 | 68.7 vs 70.9 |
| `same_shard` | 64.1 (1.25×) | 71.0 (1.16×) | 66.2 (1.25×) | 72.9 (1.13×) | 66.8 (1.23×) | 71.0 vs 68.1 | 71.5 vs 68.8 |
| `mixed_miss` | 93.4 (1.17×) | **126.8 (0.89×)** | 97.7 (1.15×) | **124.2 (0.92×)** | 99.8 (1.14×) | 104.6 vs 95.9 | 100.2 vs 97.5 |
| `uncompacted` | 139.6 (1.08×) | **171.5 (0.90×)** | 147.8 (1.04×) | **167.7 (0.94×)** | 152.5 (1.04×) | 144.0 vs 147.8 | 141.9 vs 146.3 |

- Across 5 of 6 localities, switching to `get_batch_grouped` at `bs=65` **drops
  below `point_get_key`** (`0.89×–0.98×`) and stays slower than `batch_chunk64`
  through `bs=256`.
- `batch_api` only catches or slightly edges past `batch_chunk64` around
  `bs=512..1024` on `sorted_seq`, `hot_skew`, and `uncompacted`, and still
  trails `batch_chunk64` at `bs=1024` on `uniform_hit`, `same_shard`, and
  `mixed_miss`.
- Suite 3 (`route`) confirms the lock-free cause: `get_batch_grouped` allocates
  `vec![Vec::new(); shards]` plus per-shard `local` and `locs` vectors and
  scatters results back.
  - On `route uniform_hit`, `route_grouped` only breaks even with `route_point`
    at `bs=64..65` (`0.99×` → `1.02×`) and trails `route_tiled16` across the
    whole sweep (`48.5` vs `44.4 ns/op` at `bs=1024`).
  - On `route same_shard` (only 1 non-empty shard group), `route_grouped`
    crosses `route_tiled16` around `bs=512` (`38.6` vs `39.9 ns/op`).
  - On `route mixed_miss`, `route_grouped` regresses vs `route_point` at every
    tested size (`0.57×` at `bs=16`, `0.68×` at `bs=65`, `0.91×` at `bs=1024`),
    while `route_tiled16` stays at `1.27×–1.34×`. Note that `bs:miss:` fails
    the LCP check in `TransportIndex` immediately, so allocation overhead is a
    large fraction of total per-op time in this synthetic miss pattern.

### 3. `sort_sweep_u64` locality reversal & radix cutoff (`prim`, 4.0 MiB in-cache)

- **Scattered queries (`uniform_hit`, `hot_skew`, `mixed_miss`)**:
  - `transport_pipe16` consistently beats `transport_pt` (`1.23×–1.76×`,
    excluding the noisy `mixed_miss bs=256` point).
  - `sort_sweep_u64` regresses vs `transport_pt` (`0.47×–0.91×`, excluding the
    noisy `mixed_miss bs=256` point), improving gradually as batch size grows
    (`uniform_hit`: `103.4 ns/op` at `bs=4` down to `56.5 ns/op` at `bs=1024`).
  - At this 4.0 MiB (in-cache) size, `binary_search` tracks closely with
    `transport_pipe16` (`~34–40 ns/op` on `uniform_hit`, `~31–33 ns/op` on
    `hot_skew`). This does **not** test the cold >LLC regime where
    `benches/read_path_core.rs` evaluates DRAM miss hiding.
- **High spatial locality (`clustered`, `sorted_seq`)**:
  - `sort_sweep_u64` beats every other strategy at `bs=16`: **`5.7 ns/op`
    (3.80×)** on `sorted_seq` and **`8.1 ns/op` (2.81×)** on `clustered`.
  - **Regression cliff above `n=32`**: at `bs=64`, `sort_sweep_u64` jumps from
    `5.7` to `18.3 ns/op` on `sorted_seq` (and `8.1` to `19.9 ns/op` on
    `clustered`). That matches `radix_sort_pairs_u64`'s cutoff in
    `src/exec/pipeline.rs:66`: `n <= 32` uses insertion sort (linear on
    already-sorted runs), while `n > 32` enters the 8-pass histogram radix sort
    and `scratch.resize(n, (0, 0))` with no pre-sorted check.

## Follow-Up Hypotheses to Verify on a Quiet Host

None of these are implemented here (read-only experiment task):

1. Raising the `get_batch_pipelined` threshold from `64` (or replacing
   `get_batch_grouped`'s per-call `Vec` allocations with a stack/counting-sort
   partition) should eliminate the `bs=65..256` regression cliff.
2. Fast-pathing `keys.len() <= 4` (or `<= 1`) directly to `get_key` avoids the
   small-batch dispatch overhead when a single shard isn't guaranteed.
3. Adding an `O(n)` already-sorted check (before `scratch.resize` and radix
   passes) in `radix_sort_pairs_u64` should preserve the `bs=16` speed on
   sorted/clustered batches for `n > 32`.
4. Re-run with `--prim-n 6000000 --prim-q 65536 --repeats 5` on an idle host to
   separate cold >LLC DRAM-bound break-evens from the 4.0 MiB in-cache smoke
   run above.

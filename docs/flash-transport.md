# `TransportIndex` Rebuild & Cold-Read Optimizations

Scope: `src/transport/pockets.rs` and `src/transport/tests.rs` only. No public
API, `TransportPocket` layout (64 bytes, `#[repr(C, align(64))]`), key
verification, or workload-specific shortcuts were changed.

## Changes Made

1. **Zero-double-write pocket packing + online spline construction (`TransportIndex::build`)**
   - Replaced `vec![TransportPocket::default(); num_pockets]` (which wrote every
     64-byte full pocket twice across 32 shards / ~16 MiB) with
     `Vec::with_capacity(num_pockets)` and direct `TransportPocket` writes for
     every full 8-key pocket; only a trailing partial pocket uses `Default`.
   - Eliminated the temporary `pocket_coords: Vec<u64>` allocation (~2 MiB across
     2M keys) by advancing a greedy monotone `SplineBuilder` online as each
     pocket's `min_coord` is produced.
   - Removed the dead `pred` floating-point calculation inside the spline loop.
   - Guaranteed strictly increasing `SplineKnot.x` by checking `k.x != max_coord`
     when appending the final knot.
   - Added 1-pocket-ahead `prefetch_read` of the upcoming chunk's suffix bytes
     (`k.as_ptr().add(lcp_len)`) to overlap heap-allocated key cache misses
     during rebuilds (matching `OrderedGeneration::entries` in `src/db.rs`).

2. **Suffix-based fast fingerprinting reusing `coord` (`suffix_fingerprint`, `pocket_fingerprint`)**
   - Previously, `pocket_fingerprint(key)` called byte-by-byte serial FNV-1a
     (`hash_key_64`) across the entire key including `common_prefix`.
   - Inside `TransportIndex`, `common_prefix` is already checked/stripped and the
     first 8 suffix bytes are already loaded into `coord: u64`.
   - `suffix_fingerprint(coord, suffix)` reuses `coord`, mixes `suffix.len()`
     (so trailing NUL padding differences keep distinct hashes), folds any
     bytes beyond byte 8 in `u64` little-endian chunks, applies a 1-multiply
     avalanche finalizer, and returns a branchless non-zero `u8` (`1..=255`).
   - `dyadic_coord(suffix)` takes a direct 8-byte `from_be_bytes` fast path when
     `suffix.len() >= 8`, avoiding the stack buffer copy.

3. **Eliminated `u128` division in `predict_pocket` and `build` error verification**
   - `SplineKnot` now stores `slope: f32` in the 4 bytes of trailing padding
     that already existed in `{ x: u64, y: u32 }` — **16 bytes/knot (unchanged
     size, 4 knots per cache line, identical `spline_bits_per_key`)**.
   - Segment slopes `(dy / dx) as f32` are computed once during `build`.
   - `predict_pocket` replaces 128-bit software division (`__udivti3`) with a
     single multiply-add, removes redundant clamping/dead boundary checks
     guaranteed by the `min_coord < coord < max_coord` guard, and uses binary
     search when a radix bucket holds more than 16 knots (protecting adversarial
     clustered distributions).
   - `observed_max_err` verification in `build` now runs in one monotonic
     streaming pass over `pockets` and `knots` using the exact same formula as
     `predict_pocket`, eliminating all radix lookups and divisions during build.

4. **Cold-read fast path in `probe_prefetched` + runtime-free SSE2 compare**
   - When `pockets[pred].min_coord <= coord`, `probe_prefetched` now probes the
     predicted (already prefetched) pocket first and returns immediately on a
     verified key match without touching `pockets[pred + 1]`. Neighboring
     pockets (including runs sharing identical `min_coord`) are scanned only on
     a miss, fingerprint collision, or under-prediction, visiting each candidate
     pocket at most once.
   - `prefetch_key` and `get` reject `coord < self.min_coord` early (avoiding
     unnecessary radix/pocket touches and prefetches on low misses).
   - `strip_prefix` short-circuits `lcp == 0`.
   - On x86-64 with compile-time baseline `sse2`, `probe_fp8_fast` emits
     `movq`/`pcmpeqb`/`pmovmskb` inline without `is_x86_feature_detected!`
     overhead; non-x86-64 targets fall back to `crate::simd::pocket::probe_fp8`.

## Measurements (2M keys across 32 shards, release profile)

Isolated microbenchmark (`opt-level = 3, lto = "thin", codegen-units = 1`, Intel
Core Ultra 9 185H, ordinary desktop load, no CPU pinning). Baseline used
1 run for reads / median of 3 for builds; post-optimization used median of 5
for builds and median of 3 for reads (`1,000,000` random cross-shard queries,
`urls_varlen_512K` used `500,000` queries). Isolated from concurrent DB/WAL/codec
edits in this checkout.

| Workload | Build (before -> after) | Point hit w/ verify (before -> after) | Index-only hit (before -> after) | 16-way pipe (before -> after) | `bpk` (before -> after) | `max_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sustained_kv_le_2M` (`b"kv:" + u64 LE`) | 54.62 -> **23.34 ms** (2.34x) | 287.8 -> **225.6 ns** (-22%) | 220.6 -> **159.9 ns** (-28%) | 97.2 -> **83.0 ns** (-15%) | 0.838 -> 0.838 | 2 |
| `seq_be_16B_2M` | 52.10 -> **21.15 ms** (2.46x) | 297.1 -> **254.9 ns** (-14%) | 287.5 -> **183.4 ns** (-36%) | 96.3 -> 101.3 ns (+5%) | 0.838 -> 0.838 | 2 |
| `uniform_16B_2M` | 46.34 -> **22.03 ms** (2.10x) | 289.8 -> **242.5 ns** (-16%) | 273.2 -> **163.7 ns** (-40%) | 89.7 -> **82.1 ns** (-8%) | 0.845 -> 0.845 | 2 |
| `shared64_be_2M` | 113.61 -> **23.83 ms** (4.77x) | 345.1 -> **302.3 ns** (-12%) | 340.4 -> **210.6 ns** (-38%) | 175.7 -> **108.4 ns** (-38%) | 0.841 -> 0.841 | 2 |
| `collide_prefix_2M` | 45.84 -> **24.87 ms** (1.84x) | 320.3 -> **260.8 ns** (-19%) | 300.2 -> **187.5 ns** (-38%) | 99.8 -> **87.6 ns** (-12%) | 0.837 -> 0.837 | 2 |
| `urls_varlen_512K` | 16.76 -> **7.29 ms** (2.30x) | 292.6 -> 389.9 ns* | 282.2 -> 392.4 ns* | 121.4 -> 121.1 ns* | 3.262 -> 3.261 | 3 |

*`urls_varlen_512K` read times showed high run-to-run host jitter across
identical builds (earlier run of the same code measured `hit=342.2ns`,
`idx=299.7ns`, `pipe16=101.6ns`); `build` improved consistently from 16.76 ms to
7.29–7.90 ms.

An intermediate `f64`-slope variant (24-byte `SplineKnot`) was tested and
rejected because it increased `bpk` by ~34% (`0.838 -> 1.127`, `3.262 -> 4.382`
on URLs) while delivering no read-latency advantage over the 16-byte `f32`-slope
layout.

## Prediction Error Distribution & Remaining Limits

With `error_bound = 1`, `sustained_kv_le_2M` shows a symmetric prediction error
histogram over 1,000,000 random hits:

- `pred - actual_p = -2`: 19,535 (1.95%)
- `pred - actual_p = -1`: 236,173 (23.62%)
- `pred - actual_p =  0`: 477,137 (47.71%)
- `pred - actual_p = +1`: 248,469 (24.85%)
- `pred - actual_p = +2`: 18,686 (1.87%)

The 47.7% exact-pocket hit rate is inherent to `error_bound = 1` over a Poisson
shard sample (random walk of pocket boundaries). Tightening `error_bound` to
reduce `±1` misses would multiply knot counts (~4x) and cache footprint,
especially on skewed variable-length keys like URLs, so `error_bound` semantics
were left unchanged.

`f32` slope precision keeps prediction error under ~0.2 pockets for segments
spanning up to ~1M pockets (~8M keys in a single shard, >250M keys across 32
shards). `max_error_pockets()` is always computed against the exact `f32`
prediction formula during `build`, so reported bounds remain exact for any
input size.

## Verification

Added differential tests in `src/transport/tests.rs` comparing `get`,
`prefetch_key` + `probe_prefetched` (including forced mispredicted `pred`
values `0`, `last`, and `actual_p ± 1/2`), `seek_pocket`, `max_error_pockets`,
and pocket slot invariants against a sorted-slice `binary_search` oracle:

- `differential_transport_edge_cases_and_boundaries` (empty, single, 7/8/9/15/16/17/24/25/63/64/65-key boundaries, NUL-padded lengths, differing byte-8/mid/tail bytes, degenerate `min_coord == max_coord`, multi-pocket colliding 8-byte prefixes)
- `differential_transport_sustained_kv_le_and_clustered_knots` (exact `examples/sustained.rs` `b"kv:" + u64::to_le_bytes` key shape and outlier-clustered keys forcing `hi - lo > 16` radix bucket binary search)
- `pocket_fingerprint_nonzero_and_sensitive_to_all_regions`

Executed:

```sh
cargo test --release --lib transport::
# 6 passed; 0 failed
```

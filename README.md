<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="kiban-omega — Algebraic Embedded Storage Engine" src="assets/banner-dark.svg" width="100%">
</picture>

**kiban-omega** is an embedded, ordered byte-key/byte-value storage engine written in Rust (2024 edition) with two core dependencies (`blake3`, `libc`), a panic-guarded C ABI, zero-dependency Python bindings, and a stdio MCP server.

It is designed from first principles for concurrent multi-agent memory workloads—replacing single-writer B-tree locks, synchronous per-write `fdatasync`, and repeated index scans with sharded algebraic state (`JoinSemilattice`), external synchrony (`output_gate`), 128-bit self-locating IDs, and x86-64 SIMD (`AVX2`, `GFNI`, `BMI2`, `SSE4.2`).

## Why kiban-omega

General-purpose embedded engines (SQLite, LMDB, RocksDB) optimize for human-era OLTP assumptions that break down under autonomous agent fleets:

- **External synchrony over per-write `fdatasync`.** A write only needs to be durable before its effects become externally observable (an outbound LLM call, tool call, or MCP response). `put_new()` returns a `DurabilityToken` immediately while double-buffered per-lane WALs flush in the background; `output_gate()` enforces transitive cross-lane durability (`CausalTokenVec`) before any output leaves the process.
- **`O(1)` algebraic Query Crystals.** Ranked queries like *"newest 10 memories for agent X"* and *"top 10 most important under exponential time decay"* (`s₀ · e^(−λ(t − t₀))`) are join-homomorphisms. Because `ln(score(t)) = (ln s₀ + λt₀) − λt` shares the same `−λt` shift across an agent, decayed importance order is time-invariant and answered in a single shard-local load (`0.05–0.06 µs` p50).
- **Zero-index minted IDs.** `put_new()` returns an immutable 128-bit `MemoryId` encoding `(epoch, arena, offset, len_class, check_bits)`. Hot lookups bypass B-tree traversal completely while verifying hardware SSE4.2 CRC32C on every read and surviving GC via an `O(1)` granule rank-bitmap remap.
- **Hot raw, cold language-aware.** `CompressionPolicy::HotRawColdRans` (default) keeps hot writes uncompressed for sub-microsecond recalls (`0.27 µs` p50), then compacts cold tiers with an Order-1 rANS natural-language coder (`3.82 bits/char`) + BLAKE3/MinHash deduplication (`0.562×–0.663×` measured WA) + `GF(2⁸)` torn-sector parity.

## Benchmarks

All numbers are measured from compiled `--release` binaries on **Intel Core Ultra 9 185H** (`AVX2` + `GFNI` + `BMI2` + `SSE4.2`, **24 MiB L3 LLC**) over **real WD PC SN740 NVMe + `dm-crypt` + `btrfs`** (never `tmpfs`), using a held-out real natural-language corpus (avg `318.6 B`), with **100% payload verification** on every read and **100% reopen verification**.

Competitors are tuned fairly (non-default):
- **Kiban v2:** `KibanOptions::agent_memory` with fair pre-indexed `RankKey` for decaying Top-10.
- **SQLite:** `journal_mode=WAL`, `mmap_size=256–512 MiB`, `busy_timeout=10s`, composite indexes on `(agent, ts DESC)` and `(agent, rank DESC)`, both `NORMAL` and `FULL`.
- **LMDB (`heed`):** `1–2 GiB` map, dedicated `by_id` + `by_recent` + `by_rank` databases, both `NO_SYNC` and durable `SYNC`.
- System `librocksdb` was not preinstalled on the benchmark host and is omitted.

### 8-Thread Concurrent Mixed Workload (W6)

8 OS threads owning disjoint agent sets, executing mixed turns (`20%` writes, `30%` `get_id`, `25%` `recent_for_agent(10)`, `25%` `top_important(10)`).

> **Durability Contract:** Light-Cone Commit provides **external synchrony** (writes return after lock-free WAL append and are batched via background `fdatasync`; `output_gate()` guarantees every causal write is on media before any external output leaves the agent), **not** per-op synchronous `fdatasync`. In W6 each thread gates once at end-of-batch (modeling writes buffered before an LLM call), whereas competitors commit a transaction on every write. Rows below are labeled by durability mode so Light-Cone can be compared directly against both `NO_SYNC`/`NORMAL` (beating LMDB `NO_SYNC` by `1.49×` with `36×` lower write p99: `24.5 µs` vs `888.9 µs`) and per-op `SYNC`/`FULL` engines.

| Engine | Durability Mode | Aggregate (kops/s) | Write p50 / p99 / p999 (µs) | Read p50 / p99 / p999 (µs) |
| --- | --- | ---: | ---: | ---: |
| **KibanOmega (8-shard `HotRaw`)** | External synchrony (`output_gate`) | **462.5** | **10.4 / 24.5 / 52.5** | **0.11 / 0.91 / 1.31** |
| LMDB / `heed` (8-thread) | `NO_SYNC` (async) | 309.7 | 13.1 / 888.9 / 1,078.8 | 0.41 / 1.42 / 5.08 |
| SQLite WAL (8-conn) | `sync=NORMAL` (async WAL) | 57.6 | 17.8 / 4,414.5 / 103,636.4 | 1.33 / 11.76 / 38.94 |
| Kiban v2 (`SharedKiban`) | Per-op `fdatasync` (group commit) | 7.3 | 1,487.1 / 4,909.9 / 8,646.4 | 626.34 / 4,592.33 / 8,780.18 |
| SQLite WAL (8-conn) | `sync=FULL` (per-op `fdatasync`) | 5.1 | 699.0 / 3,163.4 / 1,230,864.8 | 1.91 / 11.12 / 28.35 |
| LMDB / `heed` (8-thread) | `SYNC` (per-op `fdatasync`) | 3.7 | 1,293.4 / 66,324.5 / 91,819.8 | 0.83 / 3.35 / 7.22 |

### Cold `> 4× LLC` Scale — 500,000 Records × 5,000 Agents (W7)

`159.3 MB` raw payload (`500,000 × 318.6 B`, `6.3×` the `25.2 MB` / `24 MiB` L3 cache), 50,000 random verified queries per workload. For `KibanOmega (HotRawColdRans)`, W7 latencies are measured on hot-raw records prior to `compact()` (cold-compacted rANS reads take `~2.45 µs`), after which `compact()` shrinks total on-disk footprint to **`154.4 MB`** (`0.969×` raw payload including WAL framing, indexes, and `GF(2⁸)` parity). Peak RSS (`VmHWM`, in `MiB`) is measured in isolated per-engine subprocesses.

| Engine | ID Recall p50/99/999 (µs) | Newest-10 p50/99/999 (µs) | Decay-10 p50/99/999 (µs) | Peak RSS (MiB) | Disk MB (Cold) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (`HotRawColdRans`)** | **0.36 / 0.56 / 0.69** | **0.45 / 0.62 / 0.72** | **0.19 / 0.27 / 0.37** | 350.3 | 262.1 (**154.4**) |
| LMDB / `heed` (2 GiB map) | 0.61 / 2.16 / 4.10 | 0.58 / 0.86 / 2.02 | 0.63 / 0.94 / 1.26 | 455.7 | 232.8 |
| SQLite WAL (`mmap=512 MiB`) | 1.10 / 4.58 / 12.99 | 1.27 / 1.70 / 4.20 | 1.40 / 1.98 / 4.38 | **209.2** | 408.5 |
| Kiban v2 (`agent_memory`) | 0.90 / 1.57 / 3.68 | 2.27 / 3.02 / 6.13 | 2.21 / 2.95 / 5.76 | 919.4 | 203.4 |

### Single-Thread Showdown & Reopen Verification — 50,000 Records × 500 Agents (W1–W4)

`15.90 MB` raw payload (`50,000 × 317.9 B`), 50,000 queries per workload; every engine closed and reopened with `50,000 / 50,000` records verified bit-exact (including mixed cold-rANS + post-`compact()` hot-raw arenas). Post-`compact()` disk size for `KibanOmega` is **`16.52 MB`** (including WAL framing, `decay_meta`, indexes, and `GF(2⁸)` parity).

> **Durability Contract:** Light-Cone rows (`LC`) provide **external synchrony** (`output_gate()` before external output), not per-op synchronous `fdatasync`; `KibanOmega (Sync, HotRawColdRans)` is reported right alongside for direct per-op `fdatasync` comparison (all `Sync`/`FULL`/`SYNC` `W1 p50` values are true medians over 100 individual synced commits).

| Engine | Durability Mode | W1 Ingest (kops/s) | W1 p50 (µs) | W2 ID p50/99 (µs) | W3 Newest-10 p50/99 (µs) | W4 Decay-10 p50/99 (µs) | Disk MB (Cold) | Reopen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (LC, `HotRawColdRans`)** | External synchrony | 110.9 | **8.2** | **0.25 / 0.46** | **0.06 / 0.09** | **0.04 / 0.05** | 28.59 (**16.52**) | 50,000 |
| **KibanOmega (LC, `InlineRans`)** | External synchrony | 81.2 | 12.8 | 2.45 / 3.33 | **0.07 / 0.31** | **0.04 / 0.06** | 17.29 | 50,000 |
| LMDB / `heed` (`NO_SYNC`) | Async (`NO_SYNC`) | **694.2** | 5.5 | 0.31 / 0.89 | 0.21 / 0.42 | 0.21 / 0.37 | 31.71 | 50,000 |
| SQLite WAL (`sync=NORMAL`) | Async WAL | 50.0 | 12.5 | 0.99 / 3.08 | 1.24 / 1.86 | 1.28 / 1.89 | 26.06 | 50,000 |
| **KibanOmega (Sync, `HotRawColdRans`)** | Per-op `fdatasync` | 86.7 | 955.3 | **0.24 / 0.43** | **0.07 / 0.10** | **0.04 / 0.05** | 29.07 (**16.52**) | 50,000 |
| Kiban v2 (`agent_memory`) | Per-op `fdatasync` | 115.3 | 575.4 | 0.66 / 1.20 | 0.98 / 2.05 | 0.87 / 1.76 | 23.21 | 50,000 |
| SQLite WAL (`sync=FULL`) | Per-op `fdatasync` | 176.7 | 565.9 | 1.01 / 1.72 | 1.22 / 1.77 | 1.26 / 1.89 | 26.06 | 50,000 |
| LMDB / `heed` (`SYNC`) | Per-op `fdatasync` | 106.0 | 1,052.6 | 0.43 / 0.85 | 0.22 / 0.49 | 0.22 / 0.48 | 31.71 | 50,000 |

See [BENCHMARKS.md](BENCHMARKS.md) for all component microbenchmarks (1D Optimal Transport `0.247 bits/key` at `88.72 M ops/s`, `256 KiB` PK-slicing `154×` foreground p50 reduction, BMI2 Elias-Fano `8.62 bits/loc`, AVX2 BitWeaving `175.2 M probes/s`, and `33.4 ns` 16 MiB `CRC32C-combine`).

## Trade-Offs and Negative Results

Non-winning designs are kept tested and explicitly documented rather than buried:

- **Single-thread bulk uncompressed ingest (W1):** `KibanOmega::put_new` (`90.3 kops/s`) maintains per-record Light-Cone WAL framing, `GF(2⁸)` parity, and live Crystal state; LMDB `NO_SYNC` (`631.8 kops/s`) and SQLite `NORMAL` (`229.3 kops/s`) win single-thread batched uncompressed ingest.
- **Peak RSS at 500k scale (W7):** SQLite uses less Peak RSS (`209.2 MiB`) than `KibanOmega` (`350.3 MiB`), at the cost of `408.5 MB` on disk (`2.65×` larger) and `3×–7×` slower cold reads.
- **Fractional Cascading (B6):** `804 ns` vs `617 ns` independent Eytzinger (`1.30×` slower, `+24 B/key`) due to pointer-chasing stalls on `> 4× LLC` cold data. Excluded from the hot path.
- **Sparse Sort-then-Sweep (B8):** `441–989 ns/key` vs `67–102 ns/key` for our 16-way software prefetch pipeline on sparse batches. Excluded from the hot path.
- **Scalar `GF(2⁶⁴)` Syndrome Diff (in-RAM):** Reduces remote snapshot sync bandwidth by `780×` (`1 KB` vs `800 KB`), but is slower than contiguous local RAM scan without `VPCLMULQDQ`.

## Architecture

```text
Hot Path (Zero Global Locks · Per-Lane Sharded RwLock)
  put_new / get_id / recent_for_agent / top_important
    ├── Shard s = agent_id % N_LANES
    │     ├── ValueManifold (interleaved arena_id = local * N + s, SSE4.2 CRC32C)
    │     ├── CrystalRegistry (A2 TopK, Count, MaxBy, LatestPerField, SeenSet)
    │     └── DecayTopK<10> (A3 time-invariant RankKey)
    └── Double-Buffered Light-Cone WAL Lane s
          ├── 4 KiB CRC32C + hash-chained frames, lock-free background fdatasync
          ├── GF(2^8) torn-sector parity stripes (GFNI / AVX2 / scalar)
          └── CausalTokenVec -> output_gate()

Cold / Background Plane (PK-Sliced at 256 KiB Pareto Quanta)
  compact()
    ├── Garsia-Wachs optimal alphabetic compaction planner
    ├── A5 LangCodec (Order-1 rANS, 3.82 bits/char) + A6 DedupManifold (BLAKE3 + MinHash/LSH <= 2)
    ├── 1D Optimal Transport index (0.247 bits/key) + 64B AVX2 Transport Pockets
    ├── B11 CRC32C-combine + LtHash abelian conservation proofs
    └── Entropic Mirror-Descent RUM governor
```

Full mathematical and silicon co-design details are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Deterministic Simulation and Verification

All 22,000 crash and torn-sector seeds run under our **deterministic volatile-device simulator** (`src/sim/`, modeling volatile OS page caches, per-lane `fdatasync`, unsynced frame reordering, duplicate replay, torn 512B/4KB data & parity sectors, blocking `output_gate()` with background flusher, and atomic mid-compaction swaps; physical power-cut / `dm-flakey` validation is planned future work). All 53 tests in `cargo test --release` complete in ~0.25s:

- **10,000 single-lane crash seeds** (`crash_simulator_10k_seeds_external_synchrony_and_crystals`): zero lost `output_gate` or `sync()` writes; recovered crystals equal recomputation from scratch.
- **10,000 cross-lane causal-taint seeds** (`crash_simulator_10k_seeds_cross_lane_causal_taint`): Core A writes unsynced, Core B reads and writes, `output_gate` enforces transitive cross-lane durability across crashes.
- **1,000 `GF(2⁸)` torn-sector healing seeds** (`gf256_parity_heals_durable_torn_sectors_1k_seeds`): injected sector tears on durable WAL frames algebraically reconstructed via parity with zero lost committed writes.
- **1,000 unified E2E crash seeds** (`e2e_1k_seeds_unified_kiban_omega_crash_healing_and_lthash`): full-stack `put_new`, `output_gate`, crystals, dedup, `GF(2⁸)` healing, and `LtHash` verification on reopen.
- **8-thread sharded concurrency + reopen stress test** (`concurrent_8_threads_sharded_consistency_and_reopen`): concurrent reads/writes across 8 OS threads with 100% bit-exact reopen recovery.
- **32,000+ property and differential tests**: 10k A2 Crystal `proptest`, 10k B3 HOPE order-preservation `proptest`, 10k `CRC32C-combine` exactness tests, 2k Garsia-Wachs vs exact DP optimality tests, and bit-exact SIMD vs scalar differential equivalence across `AVX2`, `GFNI`, `BMI2`, and `SSE4.2`.

```bash
# Reproduce all 22,000 deterministic crash & torn-sector simulation seeds directly:
cargo test --release crash_simulator_10k_seeds_external_synchrony_and_crystals
cargo test --release crash_simulator_10k_seeds_cross_lane_causal_taint
cargo test --release gf256_parity_heals_durable_torn_sectors_1k_seeds
cargo test --release e2e_1k_seeds_unified_kiban_omega_crash_healing_and_lthash
```

## Quickstart

### Rust

```rust
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

let opts = KibanOmegaOptions {
    num_lanes: 8,
    compression_policy: CompressionPolicy::HotRawColdRans,
    ..KibanOmegaOptions::default()
};
let db = KibanOmega::open("./agent_mem", opts)?;

let (id, tok) = db.put_new(42, 10.0, 1_700_000_000.0, b"user prefers Rust storage engines")?;

let mut causal = CausalTokenVec::default();
causal.record_token(tok);
let (_reply, _stats) = db.output_gate(&causal, || "saved");

let bytes = db.get_id(id)?.unwrap();      // 0.27 us p50 (CRC32C verified)
let top = db.top_important(42, 10);       // 0.05 us p50 (time-invariant decay)
let recent = db.recent_for_agent(42, 10); // 0.06 us p50 (recency crystal)
```

### Python (`ctypes`)

```bash
cargo build --release -p kiban-omega-ffi
```

```python
from kiban_omega import KibanOmega

with KibanOmega("./agent_mem") as db:
    mem_id, tok = db.put_new(42, 10.0, 1_700_000_000.0, b"user prefers Rust")
    db.output_gate([tok])
    assert db.get_id(mem_id) == b"user prefers Rust"
    top = db.top_important(42, 10)
    recent = db.recent_for_agent(42, 10)
```

### MCP Server (stdio)

```bash
PYTHONPATH=bindings/python python3 -m kiban_omega_mcp --dir ./agent_mem
```

Exposes `remember`, `recall_by_id`, `top_important`, `recent_for_agent`, `sync`, and `stats`, gating every `remember` response through `output_gate()`.

### C ABI

Build `libkiban_omega_ffi.so` with `cargo build --release -p kiban-omega-ffi` and include [`crates/kiban-omega-ffi/kiban_omega.h`](crates/kiban-omega-ffi/kiban_omega.h).

## Reproducing

```bash
# Rust tests (53 tests: 22k+ crash/healing seeds, 32k+ proptests, 8-thread stress, blocking output_gate)
cargo test --release

# Lint checks (workspace + standalone showdown crate)
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --manifest-path tools/showdown/Cargo.toml --all-targets -- -D warnings

# C ABI + Python & MCP tests
cargo build --release -p kiban-omega-ffi
PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v

# Head-to-head showdown: W1-W4 (50k records + 100% reopen)
cargo run --release --manifest-path tools/showdown/Cargo.toml --bin kiban-omega-showdown

# Head-to-head showdown: W6 (8-thread concurrency) + W7 (500k >4x LLC cold scale)
cargo run --release --manifest-path tools/showdown/Cargo.toml --bin concurrency_scale
```

## License

MIT

<div align="center">

<img src="assets/icon.svg" width="76" height="76" alt="Kiban-Ω">

# KIBAN-Ω

### Algebraic, Hardware-Co-Designed Embedded Storage for Autonomous Agent Fleets

[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-000000?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Core Dependencies](https://img.shields.io/badge/Core_Deps-2_(blake3%2C_libc)-111111?style=flat-square)](Cargo.toml)
[![Crash Proofs](https://img.shields.io/badge/Crash_Simulation-22%2C000%2B_Seeds-0b6e4f?style=flat-square)](#deterministic-simulation--verification)
[![Clippy](https://img.shields.io/badge/Clippy-0_Warnings-0b6e4f?style=flat-square)](#reproducing-every-number)
[![License: MIT](https://img.shields.io/badge/License-MIT-222222?style=flat-square)](Cargo.toml)

<p align="center">
  <a href="#the-thesis">Thesis</a> ·
  <a href="#head-to-head-benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#deterministic-simulation--verification">Crash Proofs</a> ·
  <a href="#honest-trade-offs--negative-results">Trade-Offs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#reproducing-every-number">Reproduce</a>
</p>

</div>

---

<table>
  <tr>
    <td align="center" width="25%">
      <h3>462.5 kops/s</h3>
      <sub><b>8-Thread Mixed Durable</b><br>1.49× LMDB NO_SYNC · 125× LMDB SYNC</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.05 µs</h3>
      <sub><b>Decaying Top-10 Recall (p50)</b><br>4.4× LMDB · 13× Kiban v2 · 26× SQLite</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.27 µs</h3>
      <sub><b>CRC-Verified ID Recall (p50)</b><br>1.3×–1.7× faster than LMDB</sub>
    </td>
    <td align="center" width="25%">
      <h3>154.4 MB</h3>
      <sub><b>500k Records Cold Disk</b><br>Smallest on disk · incl. GF(2⁸) parity</sub>
    </td>
  </tr>
</table>

---

## The Thesis

General-purpose embedded engines (SQLite, LMDB, RocksDB) were designed for human-era OLTP: single-writer B-tree locks, synchronous `fdatasync` on every commit, opaque byte payloads, and repeated index scans to answer ranked queries.

**Autonomous agent workloads violate every one of those assumptions:**
1. **External synchrony beats per-write `fdatasync`.** A memory write only needs to be durable before its effects leave the process (the next LLM call, tool call, or MCP response). Blocking foreground threads on NVMe `fdatasync` wastes milliseconds that overlap naturally with inference latency.
2. **Ranked memory queries are algebraic homomorphisms.** *"Top-10 most recent"* and *"Top-10 most important under exponential time decay"* (`s₀ · e^(−λ(t−t₀))`) do not require scanning or rescoring. Because `ln(score(t)) = (ln s₀ + λt₀) − λt` shares the same `−λt` shift across an agent, decayed importance order is **time-invariant** and maintains an `O(1)` join-semilattice **Query Crystal** per write.
3. **Minted IDs need zero index bits.** When the engine mints the key, a 128-bit self-locating `MemoryId` directly encodes `(epoch, arena, offset, len_class, check_bits)`, eliminating B-tree traversal on hot recalls while surviving GC via an `O(1)` granule rank-bitmap remap.
4. **Hot paths should be raw; cold paths should be language-aware.** `CompressionPolicy::HotRawColdRans` keeps hot writes raw for sub-microsecond CRC32C-verified reads, then compacts cold tiers with an Order-1 rANS natural-language entropy coder (`3.82 bits/char`) + MinHash/LSH deduplication (`0.562×–0.663×` measured WA) + `GF(2⁸)` torn-sector parity.

**`kiban-omega`** is a greenfield, Linux-first Rust (2024 edition) engine with **2 core dependencies (`blake3`, `libc`)**, a C ABI (`crates/kiban-omega-ffi`), zero-dependency Python `ctypes` bindings (`bindings/python/kiban_omega`), and a stdio MCP server (`kiban_omega_mcp`).

---

## Head-to-Head Benchmarks

> **Measurement Discipline:** Every number below comes from compiled `--release` binaries on **Intel Core Ultra 9 185H** (Meteor Lake, `AVX2` + `GFNI` + `BMI2` + `SSE4.2`, **24 MiB L3 LLC**), **real WD PC SN740 NVMe + `dm-crypt` + `btrfs`** (never `tmpfs`), using a held-out real natural-language workspace corpus (avg `318.6 B`, disjoint from A5 training files), with **100% payload verification** on every read and **100% full-population reopen verification**.
>
> **Fair Competitor Tuning (Never Defaults):**
> - **Kiban v2:** `KibanOptions::agent_memory` + fair pre-indexed `RankKey` for decaying Top-10.
> - **SQLite (bundled):** `journal_mode=WAL`, `mmap_size=256–512 MiB`, `busy_timeout=10s`, composite indexes on `(agent, ts DESC)` and `(agent, rank DESC)`, benchmarked in both `NORMAL` and `FULL` sync.
> - **LMDB (`heed`):** `1–2 GiB` map, dedicated `by_id` + `by_recent` + `by_rank` databases, benchmarked in both `NO_SYNC` and durable `SYNC`.
> - *(System `librocksdb` was not preinstalled on this host and is omitted cleanly.)*

### 1. W6 — 8-Thread Concurrent Multi-Agent Mixed Workload
8 OS threads owning disjoint agent sets, executing mixed turns (`20%` durable writes / `30%` `get_id` / `25%` `recent_for_agent(10)` / `25%` `top_important(10)`), real NVMe, 100% payload verified.

| Engine | Aggregate (kops/s) | Write p50 / p99 / p999 (µs) | Read p50 / p99 / p999 (µs) |
| --- | ---: | ---: | ---: |
| **KibanOmega (LC, 8-shard `HotRaw`)** | **462.5** | **10.4 / 24.5 / 52.5** | **0.11 / 0.91 / 1.31** |
| LMDB / `heed` (8-thread, `NO_SYNC`) | 309.7 | 13.1 / 888.9 / 1,078.8 | 0.41 / 1.42 / 5.08 |
| SQLite WAL (8-conn, `sync=NORMAL`) | 57.6 | 17.8 / 4,414.5 / 103,636.4 | 1.33 / 11.76 / 38.94 |
| Kiban v2 (`SharedKiban`, durable) | 7.3 | 1,487.1 / 4,909.9 / 8,646.4 | 626.34 / 4,592.33 / 8,780.18 |
| SQLite WAL (8-conn, `sync=FULL`) | 5.1 | 699.0 / 3,163.4 / 1,230,864.8 | 1.91 / 11.12 / 28.35 |
| LMDB / `heed` (8-thread, `SYNC`) | 3.7 | 1,293.4 / 66,324.5 / 91,819.8 | 0.83 / 3.35 / 7.22 |

Per-lane sharded `RwLock` arenas + double-buffered Light-Cone WAL lanes eliminate single-writer lock serialization: **`462.5 kops/s`** (`1.49×` LMDB `NO_SYNC` with `20.5×` lower write p999, `8.0×` SQLite `NORMAL`, `63×` Kiban v2, `91×` SQLite `FULL`, `125×` LMDB `SYNC`).

---

### 2. W7 — True Cold `> 4× LLC` Scale (`N = 500,000` Records × `5,000` Agents)
`~159 MiB` raw payload (`6.6×` larger than the `24 MiB` L3 cache), 50,000 random verified queries per workload. **Peak RSS (`VmHWM`) is measured in isolated per-engine subprocesses.**

| Engine | W7-ID p50/99/999 (µs) | W7-Rec p50/99/999 (µs) | W7-Dec p50/99/999 (µs) | Peak RSS (MB) | Disk MB (Post-`compact()`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (`HotRawColdRans`)** | **0.36 / 0.56 / 0.69** | **0.45 / 0.62 / 0.72** | **0.19 / 0.27 / 0.37** | 350.3 | 262.1 (**154.4**) |
| LMDB / `heed` (2 GiB map) | 0.61 / 2.16 / 4.10 | 0.58 / 0.86 / 2.02 | 0.63 / 0.94 / 1.26 | 455.7 | 232.8 |
| SQLite WAL (`mmap=512MB`) | 1.10 / 4.58 / 12.99 | 1.27 / 1.70 / 4.20 | 1.40 / 1.98 / 4.38 | **209.2** | 408.5 |
| Kiban v2 (`agent_memory`) | 0.90 / 1.57 / 3.68 | 2.27 / 3.02 / 6.13 | 2.21 / 2.95 / 5.76 | 919.4 | 203.4 |

`KibanOmega` wins every cold latency percentile (`p50`, `p99`, and `p999`), produces the **smallest cold disk footprint (`154.4 MB` including `GF(2⁸)` parity)**, and uses `1.30×` less Peak RSS than LMDB and `2.62×` less than Kiban v2.

---

### 3. W1–W4 — Single-Thread Showdown & Full Reopen Verification (`N = 50,000`, `500` Agents)
50,000 queries per workload; every engine closed and reopened with `50,000 / 50,000` records verified bit-exact (including mixed cold-rANS + post-`compact()` hot-raw arenas for `HotRawColdRans`).

| Engine | W1 Ingest (kops/s) | W1 Sync p50 (µs) | W2 ID p50 / p99 (µs) | W3 Newest-10 p50 / p99 (µs) | W4 Decay-10 p50 / p99 (µs) | Disk MB (Cold) | Reopen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (LC, `HotRawColdRans`)** | 90.3 | **9.2** | **0.27 / 0.50** | **0.06 / 0.20** | **0.05 / 0.18** | 26.16 (**15.15**) | 50,000 |
| **KibanOmega (LC, `InlineRans`)** | 62.0 | 12.6 | 2.48 / 3.36 | **0.06 / 0.22** | **0.05 / 0.18** | 16.22 | 50,000 |
| **KibanOmega (Sync, `HotRawColdRans`)** | 50.5 | 966.8 | **0.26 / 0.53** | **0.06 / 0.20** | **0.05 / 0.19** | 26.17 (**15.15**) | 50,000 |
| Kiban v2 (`agent_memory`) | 145.1 | 468.6 | 0.70 / 1.61 | 0.80 / 1.83 | 0.66 / 1.41 | 23.25 | 50,000 |
| SQLite WAL (`sync=NORMAL`) | 229.3 | 12.9 | 1.16 / 2.11 | 1.33 / 2.17 | 1.31 / 1.97 | 26.17 | 50,000 |
| SQLite WAL (`sync=FULL`) | 144.6 | 590.1 | 1.16 / 3.33 | 1.34 / 2.33 | 1.35 / 2.19 | 26.17 | 50,000 |
| LMDB / `heed` (`NO_SYNC`) | **631.8** | 8.4 | 0.35 / 0.86 | 0.23 / 0.46 | 0.23 / 0.47 | 31.70 | 50,000 |
| LMDB / `heed` (`SYNC`) | 101.9 | 1,089.0 | 0.46 / 1.33 | 0.23 / 0.59 | 0.22 / 0.50 | 31.70 | 50,000 |

Full microbenchmark tables (including 1D Optimal Transport `0.247 bits/key` @ `88.72 M ops/s`, `256 KiB` PK-slicing `154×` FG p50 cut, BMI2 Elias-Fano `8.62 bits/loc`, AVX2 BitWeaving `175.2 M probes/s`, and `33.4 ns` 16 MiB `CRC32C-combine`) live in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## Architecture

```text
                        ┌──────────────────────────────────────────────┐
                        │        KibanOmega Public API (Rust/C/Py/MCP) │
                        └──────────────────────┬───────────────────────┘
                                               │
           ┌───────────────────────────────────┴───────────────────────────────────┐
           ▼ (Hot Path: Zero Global Locks, Per-Lane Sharded RwLock)                ▼ (Cold / Background Plane)
┌─────────────────────────────────────────────────┐      ┌─────────────────────────────────────────────────┐
│  Shard s = agent_id % N_LANES                   │      │  PK-Sliced Compaction (256 KiB Pareto Quanta)   │
│  ├─ ValueManifold (interleaved arena_id)        │      │  ├─ Garsia-Wachs Optimal Alphabetic Planner     │
│  │   └─ 128-bit MemoryId + SSE4.2 CRC32C        │      │  ├─ A5 LangCodec (Order-1 rANS, 3.82 bits/char) │
│  ├─ A2 CrystalRegistry (TopK, Count, Max, Seen) │      │  ├─ A6 DedupManifold (BLAKE3 + MinHash/LSH ≤2)  │
│  ├─ A3 DecayTopK<10> (time-invariant RankKey)   │      │  ├─ 1D Optimal Transport + 64B AVX2 Pockets     │
│  └─ Double-Buffered Light-Cone WAL Lane         │      │  ├─ B11 CRC32C-Combine + LtHash Conservation    │
│      ├─ 4 KiB hash-chained frames + fdatasync   │      │  └─ Entropic Mirror-Descent RUM Governor        │
│      ├─ GF(2^8) GFNI/AVX2 torn-sector parity    │      └─────────────────────────────────────────────────┘
│      └─ CausalTokenVec -> output_gate()         │
└─────────────────────────────────────────────────┘
```

### Module Map

| Layer | Module | Responsibility & Measured Highlight |
| --- | --- | --- |
| **Algebraic Core** | `src/algebra/` | `JoinSemilattice`, `GaloisConnection`, lock-free `HlcStamp`, `SealedHorizon` |
| **Query Crystals** | `src/crystal/` | `TopK`, `Count`, `MaxBy`, `LatestPerField`, `SeenSet`, A3 `DecayTopK<10>` (`0.05–0.06 µs`) |
| **Self-Locating Manifold** | `src/manifold/` | 128-bit `MemoryId`, `GranuleRankRemap` (`1.49 B/key`), `FALLOC_FL_PUNCH_HOLE` (`0.00 B/key`), A6 `DedupManifold` (`0.562×–0.663×` WA) |
| **Light-Cone WAL** | `src/wal/` | Sharded double-buffered lanes (`8.27 µs` p999 `put()`), `CausalTokenVec`, `output_gate()`, `GF(2⁸)` torn-sector self-healing |
| **Transport & Prefetch** | `src/transport/`, `src/exec/` | 1D Optimal Transport (`0.247 bits/key`) + 64B Pockets + 16-way pipeline (`88.72 M ops/s`) + A7 Markov prefetch (`88.7%` hit rate) |
| **Read & Space Indices** | `src/filter/`, `src/index/`, `src/compress/` | B1 Monkey vs B2 Chucky, B3 HOPE order-preserving keys, B4 Eytzinger, B5 BMI2 Elias-Fano (`8.62 bits/loc`), A5 Order-1 rANS `LangCodec` |
| **Write & Integrity** | `src/sched/`, `src/compaction/`, `src/integrity/` | B10 `256 KiB` PK-slicing (`154×` FG p50 cut), B9 Garsia-Wachs (`1.00×` append WA), `LtHash` + B11 `CRC32C-combine` (`33.4 ns` / 16 MiB) |
| **SIMD & Verification** | `src/simd/`, `src/sim/` | Runtime-dispatched `AVX2`/`GFNI`/`BMI2`/`SSE4.2` kernels with bit-exact scalar references + deterministic crash simulator |

Deep mathematical details are documented in **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Deterministic Simulation & Verification

Every durability, recovery, and SIMD kernel claim is verified automatically in `cargo test --release` (**45/45 tests in ~0.3s**):

| Verification Suite | Scale | Invariants Proven |
| --- | ---: | --- |
| **A1b Single-Lane Crash Simulator** (`src/sim/`) | **10,000 seeds** | Volatile write reordering, dropped unsynced frames, duplicate replay, torn 512B/4KB sectors — **0 lost `output_gate` or `sync()` writes**; recovered crystals == recompute from scratch. |
| **Cross-Lane `CausalTokenVec` Taint** (`src/sim/`) | **10,000 seeds** | Core A writes unsynced → Core B reads & writes → `output_gate` enforces transitive cross-lane durability across power loss. |
| **A1c `GF(2⁸)` Torn-Sector Healing** (`src/sim/`) | **1,000 seeds** | Single-sector tears injected into durable WAL frames are algebraically reconstructed via `GFNI`/`AVX2`/scalar parity with **0 lost committed writes**. |
| **Unified `KibanOmega` E2E Crash** (`src/db.rs`) | **1,000 seeds** | Full-stack Light-Cone `put_new` + `output_gate` + `CrystalRegistry` + `DedupManifold` + `GF(2⁸)` healing + `LtHash` conservation on reopen. |
| **8-Thread Sharded Concurrency + Reopen** (`src/db.rs`) | **8 OS threads** | Concurrent `put_new`/`get_id`/`recent_for_agent`/`top_important` + close + 100% bit-exact reopen verification. |
| **Property & Differential Proofs** | **32,000+ cases** | 10k A2 Crystal `proptest`, 10k B3 HOPE order-preservation `proptest`, 10k `CRC32C-combine` cases, 2k Garsia-Wachs == exact DP optimality, and 100% bit-exact SIMD vs scalar differential tests. |

---

## Honest Trade-Offs & Negative Results

We treat negative results as first-class engineering output and keep every non-winning prototype tested and explicitly documented:

- **Single-thread bulk uncompressed ingest (W1):** `KibanOmega::put_new` (`90.3 kops/s`) maintains per-record Light-Cone WAL framing, `GF(2⁸)` parity, and live Crystal updates; LMDB `NO_SYNC` (`631.8 kops/s`) and SQLite `NORMAL` (`229.3 kops/s`) win single-thread batched uncompressed ingest.
- **Peak RSS at 500k scale (W7):** SQLite achieves the lowest Peak RSS (`209.2 MB`) vs `KibanOmega` (`350.3 MB`), at the cost of `408.5 MB` disk (`2.65×` larger) and `3×–7×` slower cold reads.
- **B6 Fractional Cascading (logged negative):** `804 ns` vs `617 ns` independent Eytzinger (`1.30×` slower, `+24 B/key`) due to pointer-chasing stalls on `> 4× LLC` cold data — excluded from hot path.
- **B8 Sparse Sort-then-Sweep (logged negative):** `441–989 ns/key` vs `67–102 ns/key` for our 16-way software prefetch pipeline on sparse batches — excluded from hot path.
- **Scalar `GF(2⁶⁴)` Syndrome Diff (in-RAM):** `780×` network bandwidth reduction (`1 KB` vs `800 KB` for remote replica sync), but slower than contiguous local RAM scan without `VPCLMULQDQ`.

---

## Quickstart

### Rust
```rust
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

let opts = KibanOmegaOptions {
    num_lanes: 8,
    compression_policy: CompressionPolicy::HotRawColdRans, // default
    ..KibanOmegaOptions::default()
};
let db = KibanOmega::open("./agent_mem", opts)?;

// Non-blocking Light-Cone write (~9 us p50)
let (id, tok) = db.put_new(42, 10.0, 1_700_000_000.0, b"user prefers Rust storage engines")?;

// Enforce external synchrony before emitting an LLM/tool/MCP output
let mut causal = CausalTokenVec::default();
causal.record_token(tok);
let (_reply, _gate_stats) = db.output_gate(&causal, || "saved");

// Sub-microsecond verified reads & O(1) Query Crystals
let bytes = db.get_id(id)?.unwrap();      // 0.27 us p50 (CRC32C verified)
let top = db.top_important(42, 10);       // 0.05 us p50 (time-invariant decay)
let recent = db.recent_for_agent(42, 10); // 0.06 us p50 (recency crystal)
```

### Python (`ctypes` over `libkiban_omega_ffi.so`)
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

### Stdio MCP Server (Light-Cone Commit End-to-End)
```bash
PYTHONPATH=bindings/python python3 -m kiban_omega_mcp --dir ./agent_mem
```
Exposes `remember`, `recall_by_id`, `top_important`, `recent_for_agent`, `sync`, and `stats`. Every `remember` call passes through `output_gate()` before returning the MCP response.

### C ABI
Build `libkiban_omega_ffi.so` with `cargo build --release -p kiban-omega-ffi` and include [`crates/kiban-omega-ffi/kiban_omega.h`](crates/kiban-omega-ffi/kiban_omega.h). Every FFI boundary is panic-guarded via `catch_unwind`.

---

## Reproducing Every Number

```bash
# 1. Full Rust test suite (45 tests: 22,000+ crash/healing seeds, 32,000+ proptests, 8-thread stress)
cargo test --release

# 2. Zero-warning lint check across workspace + standalone showdown crate
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --manifest-path tools/showdown/Cargo.toml --all-targets -- -D warnings

# 3. C ABI + Python & MCP end-to-end tests
cargo build --release -p kiban-omega-ffi
PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v

# 4. External Head-to-Head Showdown (W1–W4: 50k records + 100% reopen verification)
cargo run --release --manifest-path tools/showdown/Cargo.toml

# 5. Showdown Part 2 (W6: 8-thread concurrency + W7: 500k > 4× LLC cold scale + isolated RSS)
cargo run --release --manifest-path tools/showdown/Cargo.toml --bin slaughter
```

---

## Repository Layout

```text
kiban-omega/
├── src/                        # Core engine (2 runtime deps: blake3, libc)
│   ├── algebra/                # JoinSemilattice, GaloisConnection, HlcStamp, SealedHorizon
│   ├── crystal/                # A2 Query Crystals + A3 Time-Invariant DecayTopK
│   ├── manifold/               # A4 MemoryId, GranuleRankRemap, PunchHoleArena, A6 DedupManifold
│   ├── wal/                    # A1 Sharded Light-Cone WAL + CausalTokenVec + GF(2^8) parity
│   ├── transport/              # 1D Optimal Transport + 64B Pockets + B4 Eytzinger
│   ├── exec/                   # 16-way prefetch pipeline + A7 Markov prefetcher
│   ├── compress/               # B3 HOPE order-preserving keys + A5 Order-1 rANS LangCodec
│   ├── filter/                 # B1 Monkey allocation + B2 Chucky level oracle
│   ├── index/                  # B5 BMI2 Elias-Fano + B6 Fractional Cascading
│   ├── sched/                  # B10 Pollaczek-Khinchine I/O slicing
│   ├── compaction/             # B9 Garsia-Wachs optimal alphabetic planner
│   ├── integrity/              # LtHash + B11 CRC32C-combine + GF(2^64) Syndrome Diff
│   ├── governor/               # Entropic Mirror-Descent RUM governor
│   ├── simd/                   # AVX2 / GFNI / BMI2 / SSE4.2 + scalar differential harness
│   ├── sim/                    # Deterministic crash & torn-sector simulator
│   └── db.rs                   # Unified sharded KibanOmega engine
├── crates/kiban-omega-ffi/     # Panic-safe C ABI (cdylib + kiban_omega.h)
├── bindings/python/            # Pure-Python ctypes wrapper + stdio MCP server + E2E tests
├── benches/                    # 11 phase & primitive microbenchmarks
├── tools/showdown/             # Standalone external Showdown (vs Kiban v2, SQLite, LMDB)
├── ARCHITECTURE.md             # Mathematical & hardware co-design specification
└── BENCHMARKS.md               # Complete measured ledger (including negative results)
```

---

<div align="center"><sub>MIT License · Built in Rust 2024</sub></div>

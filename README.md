<img src="assets/icon.svg" width="64" height="64" alt="">

# kiban-omega (`Kiban-Ω`)

An embedded, agent-native algebraic storage engine in **Rust (2024 edition, Linux-first)** with C ABI (`crates/kiban-omega-ffi`), Python bindings (`bindings/python/kiban_omega`), and a stdio MCP server (`kiban_omega_mcp`).

Instead of treating agent memory as a generic OLTP table, `kiban-omega` co-designs algebraic data structures (`JoinSemilattice`, Query Crystals, time-invariant decay ranking, Light-Cone external synchrony) with x86-64 silicon (`AVX2`, `GFNI`, `BMI2`, `SSE4.2`) and honest, verifiable crash safety.

---

## External Head-to-Head Showdown

Measured on **Intel Core Ultra 9 185H** (24 MiB LLC, `AVX2` + `GFNI`), **real WD PC SN740 NVMe + `dm-crypt` + `btrfs`**, `N = 50,000` records across `500` agents from `12,961` held-out real workspace natural-language chunks (avg `318.6 B`), `50,000` queries per workload, **100% payload verification**, and **100% full-population (`50,000/50,000`) reopen verification**.

All competitors are fairly tuned (non-default):
- **Kiban v2:** `KibanOptions::agent_memory` + fair pre-indexed `RankKey` for W4.
- **SQLite:** WAL mode, `mmap_size=256 MiB`, composite indexes on `(agent, ts DESC)` and `(agent, rank DESC)`, tested in both `NORMAL` and `FULL` sync.
- **LMDB (`heed`):** `1 GiB` map, dedicated `by_id` + `by_recent` + `by_rank` databases, tested in both `NO_SYNC` and durable `SYNC`.
- *(System `librocksdb` was not preinstalled on this host and is omitted cleanly.)*

| Engine | W1 Ingest (kops/s) | W1 Sync p50 (µs) | W2 Recall by ID p50 / p99 (µs) | W3 Newest-10 p50 / p99 (µs) | W4 Decaying Top-10 p50 / p99 (µs) | Disk MB (Post-`compact()`) | Reopen Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (LC, `HotRawColdRans`)** | 90.3 | **9.2** | **0.27 / 0.50** | **0.06 / 0.20** | **0.05 / 0.18** | 26.16 (**15.15**) | 50,000 / 50,000 |
| **KibanOmega (LC, `InlineRans`)** | 62.0 | 12.6 | 2.48 / 3.36 | **0.06 / 0.22** | **0.05 / 0.18** | 16.22 | 50,000 / 50,000 |
| **KibanOmega (Sync, `HotRawColdRans`)** | 50.5 | 966.8 | **0.26 / 0.53** | **0.06 / 0.20** | **0.05 / 0.19** | 26.17 (**15.15**) | 50,000 / 50,000 |
| Kiban v2 (`agent_memory`) | 145.1 | 468.6 | 0.70 / 1.61 | 0.80 / 1.83 | 0.66 / 1.41 | 23.25 | 50,000 / 50,000 |
| SQLite WAL (`sync=NORMAL`) | 229.3 | 12.9 | 1.16 / 2.11 | 1.33 / 2.17 | 1.31 / 1.97 | 26.17 | 50,000 / 50,000 |
| SQLite WAL (`sync=FULL`) | 144.6 | 590.1 | 1.16 / 3.33 | 1.34 / 2.33 | 1.35 / 2.19 | 26.17 | 50,000 / 50,000 |
| LMDB / `heed` (`NO_SYNC`) | **631.8** | 8.4 | 0.35 / 0.86 | 0.23 / 0.46 | 0.23 / 0.47 | 31.70 | 50,000 / 50,000 |
| LMDB / `heed` (`SYNC`) | 101.9 | 1,089.0 | 0.46 / 1.33 | 0.23 / 0.59 | 0.22 / 0.50 | 31.70 | 50,000 / 50,000 |

### Brutally Honest Summary
- **Where `KibanOmega` (`HotRawColdRans`, default) sweeps the board:**
  - **Recall by ID (W2):** `0.26–0.27 µs` p50 (`0.50 µs` p99) — **1.3×–1.7× faster than LMDB** (`0.35–0.46 µs`), **2.6× faster than Kiban v2** (`0.70 µs`), and **4.3× faster than SQLite** (`1.16 µs`), while still running hardware SSE4.2 CRC32C verification on every read.
  - **Newest-10 per agent (W3):** `0.06 µs` p50 (`0.20 µs` p99) — **3.8× faster than LMDB**, **13.3× faster than Kiban v2**, **22× faster than SQLite**.
  - **Decaying Top-10 importance (W4):** `0.05 µs` p50 (`0.18 µs` p99) — **4.4×–4.6× faster than LMDB**, **13.2× faster than Kiban v2**, **26×–27× faster than SQLite** (even against fair pre-indexed competitor B-trees).
  - **Smallest cold disk footprint:** `15.15 MB` post-`compact()` (including `GF(2^8)` torn-sector parity) — **1.53× smaller than Kiban v2**, **1.73× smaller than SQLite**, **2.09× smaller than LMDB**; mixed cold-rANS + post-`compact()` hot-raw arenas recover 100% (`50,000/50,000`) on reopen.
  - **Light-Cone durable `put_new` p50:** `9.2 µs` (**51×–118× faster** than synchronous durable engines) with external synchrony enforced via `output_gate()`.
- **Honest trade-off:**
  - **Bulk batched ingest (W1):** `KibanOmega::put_new` runs per-record Light-Cone WAL framing + `GF(2^8)` parity + live Crystal updates (`90.3 kops/s` `HotRawColdRans` / `62.0 kops/s` `InlineRans`), whereas LMDB `NO_SYNC` (`631.8 kops/s`), SQLite `NORMAL` (`229.3 kops/s`), and Kiban v2 (`145.1 kops/s`) perform batched uncompressed transaction commits. Use `CompressionPolicy::InlineRans` for tight-RAM edge deployments where immediate `16.22 MB` footprint outweighs hot `get_id()` latency (`2.48 µs`).

---

## Showdown Part 2 — 8-Thread Concurrency (W6) & Cold `> 4× LLC` Scale (W7)

### W6 — 8-Thread Concurrent Multi-Agent Mixed Workload
8 OS threads × 1,000 mixed ops (`20%` durable writes, `30%` `get_id`, `25%` `recent_for_agent(10)`, `25%` `top_important(10)`), real NVMe + `dm-crypt` + `btrfs`, 100% payload verified.

| Engine | Aggregate (kops/s) | Write p50 / p99 / p999 (µs) | Read p50 / p99 / p999 (µs) |
| --- | ---: | ---: | ---: |
| **KibanOmega (LC, 8-shard `HotRaw`)** | **462.5** | **10.4 / 24.5 / 52.5** | **0.11 / 0.91 / 1.31** |
| LMDB / `heed` (8-thread, `NO_SYNC`) | 309.7 | 13.1 / 888.9 / 1,078.8 | 0.41 / 1.42 / 5.08 |
| SQLite WAL (8-conn, `sync=NORMAL`) | 57.6 | 17.8 / 4,414.5 / 103,636.4 | 1.33 / 11.76 / 38.94 |
| Kiban v2 (`SharedKiban`, durable) | 7.3 | 1,487.1 / 4,909.9 / 8,646.4 | 626.34 / 4,592.33 / 8,780.18 |
| SQLite WAL (8-conn, `sync=FULL`) | 5.1 | 699.0 / 3,163.4 / 1,230,864.8 | 1.91 / 11.12 / 28.35 |
| LMDB / `heed` (8-thread, `SYNC`) | 3.7 | 1,293.4 / 66,324.5 / 91,819.8 | 0.83 / 3.35 / 7.22 |

### W7 — True Cold `> 4× LLC` Scale (`N = 500,000`, `5,000` Agents, `~159 MiB` Raw `> 24 MiB` LLC)
50,000 random verified queries per workload; Peak RSS (`VmHWM`) measured in isolated per-engine subprocesses.

| Engine | W7-ID p50/99/999 (µs) | W7-Rec p50/99/999 (µs) | W7-Dec p50/99/999 (µs) | Peak RSS (MB) | Disk MB (Post-`compact()`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (`HotRawColdRans`)** | **0.36 / 0.56 / 0.69** | **0.45 / 0.62 / 0.72** | **0.19 / 0.27 / 0.37** | 350.3 | 262.1 (**154.4**) |
| LMDB / `heed` (2 GiB map) | 0.61 / 2.16 / 4.10 | 0.58 / 0.86 / 2.02 | 0.63 / 0.94 / 1.26 | 455.7 | 232.8 |
| SQLite WAL (`mmap=512MB`) | 1.10 / 4.58 / 12.99 | 1.27 / 1.70 / 4.20 | 1.40 / 1.98 / 4.38 | **209.2** | 408.5 |
| Kiban v2 (`agent_memory`) | 0.90 / 1.57 / 3.68 | 2.27 / 3.02 / 6.13 | 2.21 / 2.95 / 5.76 | 919.4 | 203.4 |

*(Note: SQLite achieves the lowest Peak RSS at `209.2 MB`, at the cost of `408.5 MB` disk and `3×–7×` slower cold reads; `KibanOmega` beats LMDB and Kiban v2 on Peak RSS, beats all 3 competitors on every cold latency metric p50/p99/p999, and produces the smallest cold disk footprint at `154.4 MB`.)*

---

## 22,000+ Deterministic Crash & Torn-Sector Proofs

Every durability and recovery claim is verified under a deterministic volatile-page-cache + torn-sector simulator (`src/sim/`):

- **10,000 single-lane crash seeds** (`A1b`): volatile write reordering, dropped unsynced writes, duplicate replay, torn 512B/4KB sectors — 0 lost `output_gate`-released or `sync()`-acknowledged writes; crystals after recovery == recompute from scratch.
- **10,000 cross-lane causal-taint seeds** (`CausalTokenVec`): Core A writes unsynced → Core B reads & writes → `output_gate` guarantees transitive cross-lane durability.
- **1,000 `GF(2^8)` torn-sector self-healing seeds** (`A1c`): injected 512B/4KB tears on durable frames algebraically reconstructed via `GFNI`/`AVX2`/scalar parity stripes with 0 lost committed writes.
- **1,000 full-engine E2E crash seeds** (`db.rs`): Light-Cone `put_new` + `output_gate` + `CrystalRegistry` + `DedupManifold` + `GF(2^8)` healing + `LtHash` verification on reopen.
- **32,000+ property & differential tests**: 10k A2 Crystal `proptest` cases, 10k B3 HOPE order-preserving compression `proptest` cases, 10k `CRC32C-combine` cases, 2k Garsia-Wachs == exact DP optimality cases, and 100% bit-exact differential SIMD tests (`LtHash`, `GF(2^8)`, `CRC32C`, `probe_fp8`, `PDEP`/`TZCNT`, `BitWeaving`).

---

## Architecture & Logged Negative Results

See [ARCHITECTURE.md](ARCHITECTURE.md) for the mathematical design and [BENCHMARKS.md](BENCHMARKS.md) for every measured table (including cold `> 4× LLC` working sets, hardware specs, and negative results).

| Component | Module | Headline Measured Result |
| --- | --- | --- |
| Light-Cone Commit + `CausalTokenVec` | `src/wal/` | `8.27 µs` p999 `put()`, 99% pre-satisfied gates at 10 ms LLM overlap |
| Query Crystals + Time-Invariant Decay | `src/crystal/` | `0.05–0.10 µs` Top-10 reads; zero-alloc hot writes |
| Self-Locating `MemoryId` + Granule Rank GC | `src/manifold/` | `0.00 B/key` remap (`FALLOC_FL_PUNCH_HOLE`) / `1.49 B/key` (in-RAM) |
| 1D Optimal Transport + 64B Pockets + 16-way Prefetch | `src/transport/`, `src/exec/` | `0.247 bits/key` index overhead, `88.72 M ops/s` cold pipelined |
| Sub-Unity WA Dedup + Order-1 rANS `LangCodec` | `src/manifold/dedup.rs`, `src/compress/` | `0.562×–0.663×` WA, `3.82 bits/char`, `3.28×` RAM capacity |
| PK-Sliced I/O (`256 KiB`) + Garsia-Wachs Compaction | `src/sched/`, `src/compaction/` | `154×` FG p50 cut at `8.59 GB/s` BG; `1.00×` WA on appends |
| BMI2 Elias-Fano + AVX2 BitWeaving + `CRC32C-combine` | `src/index/`, `src/simd/`, `src/integrity/` | `8.62 bits/loc`, `175.2 M probes/s`, `33.4 ns` 16 MiB CRC combine |

**Logged Negative Results (kept tested & excluded from default hot paths):**
- **B6 Fractional Cascading:** `804 ns` vs `617 ns` independent Eytzinger (`1.30×` slower + `+24 B/key`) due to pointer-chasing stalls on `> 4× LLC` cold data.
- **B8 Sparse Sort-then-Sweep:** `441–989 ns/key` vs `67–102 ns/key` for 16-way software prefetch pipeline on sparse batches.
- **Scalar `GF(2^64)` Syndrome Diff (in-RAM):** `780×` network bandwidth reduction (`1 KB` vs `800 KB`), but slower than local contiguous RAM scan without `VPCLMULQDQ`.

---

## Quickstart

### Rust
```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

let db = KibanOmega::open("./agent_mem", KibanOmegaOptions::default())?;
let (id, tok) = db.put_new(b"agent:alpha", 10.0, 1_700_000_000.0, b"remember user prefers Rust")?;

// Wait for external synchrony before sending an LLM/tool response:
let mut causal = CausalTokenVec::default();
causal.observe(tok);
db.output_gate(&causal)?;

let value = db.get_id(id)?;
let top = db.top_important(b"agent:alpha", 10);
let recent = db.recent_for_agent(b"agent:alpha", 10);
```

### Python (`ctypes` over `libkiban_omega_ffi.so`)
```bash
cargo build --release -p kiban-omega-ffi
```
```python
from kiban_omega import KibanOmega

with KibanOmega("./agent_mem") as db:
    mem_id, tok = db.put_new("agent:alpha", 10.0, 1_700_000_000.0, b"user prefers Rust")
    db.output_gate([tok])
    assert db.get_id(mem_id) == b"user prefers Rust"
    top = db.top_important("agent:alpha", 10)
    recent = db.recent_for_agent("agent:alpha", 10)
```

### Stdio MCP Server (with `output_gate` Light-Cone Commit)
```bash
PYTHONPATH=bindings/python python3 -m kiban_omega_mcp --dir ./agent_mem
```
Exposes MCP tools: `remember`, `recall_by_id`, `top_important`, `recent_for_agent`, `sync`, and `stats`. Every `remember` call passes through `output_gate()` before returning the tool response.

---

## Reproducing All Tests & Benchmarks

```bash
# Full Rust test suite (43/43 tests including 22,000+ crash/healing seeds & 32,000+ proptests)
cargo test --release

# Zero-warning lint check across the entire workspace
cargo clippy --workspace --all-targets -- -D warnings

# Build C ABI + run Python & MCP end-to-end tests
cargo build --release -p kiban-omega-ffi
PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v

# External Head-to-Head Showdown (vs Kiban v2, SQLite, LMDB on real NVMe)
cargo run --release --manifest-path tools/showdown/Cargo.toml

# Showdown Part 2: W6 (8-thread concurrency) + W7 (500k >4x LLC cold scale)
cargo run --release --manifest-path tools/showdown/Cargo.toml --bin slaughter
```

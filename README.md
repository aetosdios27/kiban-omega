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

| Engine | W1 Ingest (kops/s) | W1 Sync p50 (µs) | W2 Recall by ID p50 / p99 (µs) | W3 Newest-10 p50 / p99 (µs) | W4 Decaying Top-10 p50 / p99 (µs) | Final Disk (MB) | Reopen Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (Light-Cone)** | 71.3 | **13.3** | 2.44 / 5.09 | **0.10 / 0.30** | **0.05 / 0.18** | **16.17** | 50,000 / 50,000 |
| **KibanOmega (Classic Sync)** | 45.6 | 933.5 | 2.44 / 3.58 | **0.09 / 0.25** | **0.05 / 0.18** | **15.97** | 50,000 / 50,000 |
| Kiban v2 (`agent_memory`) | 182.8 | 488.8 | 0.54 / 1.54 | 0.72 / 1.91 | 0.66 / 1.52 | 23.25 | 50,000 / 50,000 |
| SQLite WAL (`sync=NORMAL`) | 239.3 | 13.0 | 1.08 / 3.40 | 1.20 / 1.89 | 1.34 / 1.92 | 26.17 | 50,000 / 50,000 |
| SQLite WAL (`sync=FULL`) | 163.5 | 526.4 | 1.09 / 1.88 | 1.31 / 1.83 | 1.30 / 1.98 | 26.17 | 50,000 / 50,000 |
| LMDB / `heed` (`NO_SYNC`) | **606.0** | 5.5 | **0.32 / 0.72** | 0.21 / 0.52 | 0.21 / 0.38 | 31.70 | 50,000 / 50,000 |
| LMDB / `heed` (`SYNC`) | 114.5 | 1,085.3 | 0.43 / 0.69 | 0.22 / 0.57 | 0.22 / 0.48 | 31.70 | 50,000 / 50,000 |

### Brutally Honest Summary
- **Where `KibanOmega` dominates:**
  - **Newest-10 per agent (W3):** `0.09–0.10 µs` p50 — **2.2× faster than LMDB**, **7.2× faster than Kiban v2**, **12×–13× faster than SQLite**.
  - **Decaying Top-10 importance (W4):** `0.05 µs` p50 (`0.18 µs` p99) — **4.2× faster than LMDB**, **13.2× faster than Kiban v2**, **26× faster than SQLite** (even against fair pre-indexed competitor B-trees).
  - **Smallest disk footprint:** `15.97–16.17 MB` including `GF(2^8)` torn-sector parity — **1.44×–1.96× smaller** than every competitor (`0.562×–0.663×` measured Write Amplification on realistic agent memory).
  - **Light-Cone durable writes:** `13.3 µs` p50 foreground `put_new()` (**37×–82× faster** than synchronous durable engines) while guaranteeing external synchrony via `output_gate()` before any LLM/tool/MCP output leaves the process.
- **Where competitors win (honest trade-offs):**
  - **Uncompressed point reads (W2):** `KibanOmega::get_id` runs Order-1 rANS decompression + hardware CRC32C verification on every read (`2.44 µs` p50), whereas LMDB (`0.32 µs`), Kiban v2 (`0.54 µs`), and SQLite (`1.08 µs`) return raw uncompressed bytes. *(Uncompressed `MemoryId` lookup in `kiban-omega` is `0.026 µs` warm / `0.312 µs` >4× LLC cold.)*
  - **Bulk uncompressed ingest (W1):** `KibanOmega::put_new` runs per-record rANS encoding + BLAKE3/MinHash dedup + WAL + Crystal updates (`71.3 kops/s`), whereas LMDB `NO_SYNC` (`606 kops/s`), SQLite `NORMAL` (`239 kops/s`), and Kiban v2 (`183 kops/s`) do batched uncompressed inserts.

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
```

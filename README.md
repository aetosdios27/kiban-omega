<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="kiban-omega — Algebraic Embedded Storage Engine" src="assets/banner-dark.svg" width="100%">
</picture>

<br/>

**An embedded Rust storage engine that beats Microsoft FASTER by 1.8×–5.2× on durable writes — while calling `fdatasync` every 5 ms.**

<p>
  <img src="https://img.shields.io/badge/Rust-2024%20Edition-black?style=flat-square&logo=rust" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%C2%B7%20GFNI%20%C2%B7%20BMI2%20%C2%B7%20SSE4.2-111111?style=flat-square" alt="SIMD" />
  <img src="https://img.shields.io/badge/Tests-388%20Passing%20%C2%B7%2022k%20Crash%20Seeds-0a7f5a?style=flat-square" alt="Tests" />
  <img src="https://img.shields.io/badge/License-MIT-black?style=flat-square" alt="MIT" />
</p>

[Architecture](ARCHITECTURE.md) · [Pocket L0 Tier](docs/pocket-l0.md) · [`kiban-pocket`](crates/kiban-pocket/README.md) · [Deep Benchmarks](BENCHMARKS.md)

</div>

---

<div align="center">

| **235M ops/s** | **208M / 109M ops/s** | **16 ns / 8 ns** | **0.57 s** |
| :---: | :---: | :---: | :---: |
| Single-op 16T reads<br/>*(265M batched, 64 B)* | Durable 8 B `z5` / `z50`<br/>*(`fdatasync` every 5 ms)* | Hot `put` / `get` median<br/>*(`kiban-pocket`, 1 cache line)* | Cold reopen of 5M keys<br/>*(64 B, page cache evicted)* |

</div>

---

## The Core Idea: First-Touch Epoch Journaling

Every storage engine since the 1970s forces a brutal trade-off:

- **Per-operation WAL** *(RocksDB, SQLite, LMDB)* — tight crash bounds, but every single write hits a serialized log and floods the SSD under skew.
- **Periodic fuzzy checkpoints** *(Microsoft FASTER, Redis)* — fast in memory, but checkpointing cuts throughput in half and still risks **1+ second** of data on a crash.

**kiban-omega** breaks that trade-off with a new hot L0 tier ([`crates/kiban-pocket`](crates/kiban-pocket)) sitting in front of a crash-proof segmented cold store:

1. **Quotiented 1-Cacheline Inline Pockets.** Keys and values `<= 8 B` live directly inside their home 64-byte cache line (99.2% home-line hit rate) — **one DRAM trip** instead of FASTER's two (hash bucket → log record). Larger keys and values spill to an epoch-reclaimed slab with zero allocation on the inline path.
2. **Atomic First-Touch Epoch CAS.** Every slot carries a wide epoch tag. On `put(k, v)`, a single atomic swap transitions `(val, epoch_tag)`. Only the **exact one thread globally** that first touches `k` in the current 5 ms epoch emits a compact 16-byte journal entry; writes #2 through #500 to `k` across all 16 cores do **zero logging at all**.
3. **Parallel Epoch Commit + Segmented Cold Store.** Every 5 ms, background encoders serialize only the distinct keys touched in that epoch and `fdatasync` one contiguous buffer — collapsing skewed traffic down to **2.96 bytes written to disk per write** — and drain cold entries into immutable, emptiest-first compacted cold segments.

> **Honest Negative Result — Why We Killed the XOR-IBLT**
>
> We originally built a homomorphic telescoping XOR-IBLT (`(v₀⊕v₁) ⊕ (v₁⊕v₂) = v₀⊕v₂`) to cancel hot-key writes algebraically across cores. The math worked; bare-metal physics killed it. Merging 16 private sketches dragged **~1.4 KB of cross-core L3 traffic per distinct key**, capping the committer 3–4× below the exact first-touch journal we built as its fallback (`24.5M` vs `88M` ops/s on Zipf; `17.6 B` vs `2.96 B` on disk). We deleted the sketch and kept the exact journal.

---

## Head-to-Head: Full Kiban vs. Microsoft FASTER & F2

**16 threads · 5M keys · 3 interleaved repeats (276/276 valid runs, zero bad reads)** on an **Intel Core Ultra 9 185H** (`AVX2` + `GFNI` + `BMI2` + `SSE4.2`) over real **WD PC SN740 NVMe + `dm-crypt` + `btrfs`**.

- **Full `bg`:** Kiban with `pocket_l0` enabled, `fdatasync`ing the journal every **5 ms** (stronger durability than FASTER).
- **FASTER `ck1000`:** Checkpointing every **1 s** via `O_DIRECT` with **no `fsync`**; threads never wait.
- **FASTER `ck0` / F2 `ck0`:** Pure memory-only, zero durability (F2 crashed with checkpoints enabled).

### 64-Byte Values *(Median M ops/s · single-op like-for-like)*

| Engine / Mode | `z0` (100% R) | `z5` (95/5 Zipf) | `z50` (50/50 Zipf) | `u50` (50/50 Unif) | Crash Loss Bound |
| --- | ---: | ---: | ---: | ---: | --- |
| **Full Kiban (`bg`, 5 ms `fdatasync`)** | **121.7** | **98.1** | **65.5** | **29.2**¹ | **~5 ms + sync** |
| **Full Kiban (`bg`, batch 32)** | **265.7** | **173.8** | 63.4 | 29.7 | **~5 ms + sync** |
| FASTER (`ck1000`, durable) | – | 52.7 | 36.3 | 15.5 | 1 s+ (no `fsync`) |
| FASTER (`ck0`, memory-only) | 93.5 | 89.6 | 63.5 | **47.6** | Everything |
| F2 (`ck0`, memory-only) | 77.7 | 75.0 | 60.7 | 47.5 | Everything |
| Old Kiban (L0 off, commit) | 45.0 *(no sync)* | 8.5 | 1.7 | 1.4 | 0 (synced) |

### 8-Byte Values *(Median M ops/s · single-op like-for-like)*

| Engine / Mode | `z0` | `z5` | `z50` | `u50` | vs. FASTER `ck1000` |
| --- | ---: | ---: | ---: | ---: | --- |
| **Full Kiban (`bg`, 5 ms `fdatasync`)** | **235.5** | **208.3** | **108.7** | **83.4** | **3.0× – 5.2× faster** |
| FASTER (`ck1000`, durable) | – | 63.1 | 36.0 | 16.0 | 1.0× |
| FASTER (`ck0`, memory-only) | 106.2 | 100.5 | 85.0 | 59.7 | *(volatile)* |

### Latency, Reopen & Memory *(64 B, every op timed)*

| Metric | Full Kiban (`bg`) | FASTER (`ck1000`) | Old Kiban (commit) |
| --- | ---: | ---: | ---: |
| `z50` Read p50 / p99 / p99.9 | **272 ns / 688 ns / 1.0 µs** | 444 ns / 1.8 µs / 3.3 µs | 672 ns / 2.3 µs / 35 µs |
| `z50` Write p50 / p99 / p99.9 | **256 ns / 624 ns / 2.7 µs** | 472 ns / 2.4 µs / 4.5 µs | 3.3 µs / 137 µs / 2.1 ms |
| Cold reopen after load *(5M keys, cache evicted)* | **0.57 s** | – | 24.4 s *(42× slower)* |
| Cold reopen after 5 s `z50` writes | **1.34 s** | – | 28.2 s *(21× slower)* |
| Peak RSS (`z5` / `z50` / `u50`) | **1.0 / 2.3 / 2.1 GB** | 1.3 / 1.4 / 2.0 GB | 6.3 / 6.6 / 7.4 GB |

*¹ 64 B `u50` is currently unstable: 5 of 11 disk runs dipped to 10–18M ops/s while the rest hit 29–35M.*

---

## Honest Limits & Trade-Offs

We don't hide the rough edges:

- **64 B Uniform Random (`u50`) stalls & variance:** Full Kiban loses to memory-only FASTER/F2 here (`29.2M` vs `47.6M`) and hits a real **128–162 ms** worst-case stall (which also appears at ~120 ms on `tmpfs`, pointing to an internal housekeeping stall we are investigating next).
- **Not bigger-than-RAM yet:** `pocket_l0` bounds hot-tier memory and drains cleanly to the cold tier, but Kiban's cold tier still keeps its keys and values in memory. True larger-than-RAM requires a disk-backed cold reader.
- **Synchronous per-thread waiting (`wait` mode):** Blocking every thread for `fdatasync` every 256 writes caps 50/50 throughput at **6.1–7.8M ops/s** (hardware NVMe sync floor; still 4.5× faster than old Kiban).
- **Platform:** `pocket_l0` requires `x86_64` Linux with `AVX2` (non-x86 falls back cleanly to the cold tier).

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Hot L0 Tier — crates/kiban-pocket (x86_64 AVX2 · Zero Global Locks)         │
│    put / get / delete / batch_get / batch_put                                │
│      ├── 64B Quotiented Inline Pockets (99.2% 1-DRAM-trip · inline bury)     │
│      ├── Atomic Epoch-Tagged CAS (1st toucher/epoch logs once; 0x write-amp) │
│      ├── Parallel Epoch Encoder + 5 ms fdatasync Journal + Checkpointing     │
│      └── Epoch-Safe Arena Reclamation · Live Table Growth · Cold Drain       │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ drain_to_cold() (cold synced BEFORE hot evict)
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Ordered Cold Tier & Algebraic Engine — kiban-omega                          │
│    ├── Sharded Ordered Index + 1D Optimal Transport (0.247 bits/key)         │
│    ├── Immutable Segmented Cold Store (emptiest-segment rewrite compaction)  │
│    ├── Multi-Lane Light-Cone WAL + GF(2⁸) Torn-Sector Self-Healing           │
│    ├── O(1) Algebraic Query Crystals & Tropical Multi-λ Decay (0.04–0.32 µs) │
│    └── Cognitive Retrieval: TurboQuant+QJL · Seismic BM25 · HippoRAG-2 PPR   │
└──────────────────────────────────────────────────────────────────────────────┘
```

Only three minimal core dependencies (`blake3`, `libc`, Linux `io-uring`), plus a panic-guarded C ABI, zero-dependency Python bindings, and a stdio MCP server. Full mathematical and silicon co-design details live in [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/pocket-l0.md](docs/pocket-l0.md).

---

## Crash Safety & Verification

**388 tests pass** across the workspace (`cargo test --workspace --release`) with clean `clippy -D warnings`:

- **Real crash & power-loss coverage:** 70 `kill -9` rounds/run in `kiban-pocket`, 40 random `kill -9` rounds + 16 fixed mid-drain kills in `pocket_l0`, and injected cold-tier `fsync` failures / simulated power loss verifying zero lost acknowledged writes and zero resurrected deletes.
- **22,000 deterministic simulation seeds (`src/sim/`):** 10k single-lane external-synchrony seeds, 10k cross-lane causal-taint seeds, 1k `GF(2⁸)` torn-sector self-healing seeds, and 1k unified E2E crash + `LtHash` conservation seeds.
- **32,000+ property & differential tests:** bit-exact SIMD vs. scalar equivalence across `AVX2`, `GFNI`, `BMI2`, and `SSE4.2`.
- **Backward compatibility:** databases written by prior Kiban builds reopen cleanly with zero wrong values.

---

## Quickstart

### Rust — High-Speed KV with Pocket L0

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};

let opts = KibanOmegaOptions {
    pocket_l0: Some(PocketL0Config::default()), // 5 ms fdatasync epoch journal
    ..KibanOmegaOptions::default()
};
let db = KibanOmega::open("./kiban_data", opts)?;

let tok = db.put(b"user:42", b"rust-systems")?;
assert_eq!(db.get(b"user:42")?.as_deref(), Some(&b"rust-systems"[..]));

db.wait_durable(tok)?; // or let background 5 ms epochs commit continuously
```

### Rust — Agent Memory & External Synchrony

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

let bytes = db.get_id(id)?.unwrap();      // CRC32C-verified zero-index recall
let top = db.top_important(42, 10);       // 0.04 us p50 (time-invariant decay)
let recent = db.recent_for_agent(42, 10); // 0.06 us p50 (recency crystal)
```

### Python (`ctypes`) & MCP Server

```bash
cargo build --release -p kiban-omega-ffi
PYTHONPATH=bindings/python python3 -m kiban_omega_mcp --dir ./agent_mem
```

```python
from kiban_omega import KibanOmega

with KibanOmega("./agent_mem") as db:
    mem_id, tok = db.put_new(42, 10.0, 1_700_000_000.0, b"user prefers Rust")
    db.output_gate([tok])
    assert db.get_id(mem_id) == b"user prefers Rust"
```

---

## Reproducing

```bash
# Full workspace test suite (388 tests: crash, power-loss, SIMD differential, Pocket L0)
cargo test --workspace --release

# Standalone kiban-pocket latency & throughput benchmark
RUSTFLAGS="-C target-cpu=native" cargo run --release -p kiban-pocket --example pocket_bench -- lat 5000000

# Full Kiban YCSB benchmark (with Pocket L0)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example kiban_ycsb -- --help

# Lint checks
cargo clippy --workspace --all-targets -- -D warnings
```

---

<div align="center">
  <sub>MIT License · Built in Rust</sub>
</div>

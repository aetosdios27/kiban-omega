<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="kiban-omega" src="assets/banner-dark.svg" width="100%">
</picture>

<br/><br/>

### Stop choosing between 16 nanoseconds and surviving a power cut.

Every storage engine since 1970 sold you the same lie: log every write and crawl, or checkpoint once a second and pray.

**kiban-omega** breaks the trade-off — **208M durable ops/sec** on one laptop, **16 ns** hot writes, **0.57 s** cold reopen, real **`fdatasync` every 5 ms**.

<br/>

[Architecture](ARCHITECTURE.md) &nbsp;·&nbsp; [Pocket L0 Spec](docs/pocket-l0.md) &nbsp;·&nbsp; [`kiban-pocket`](crates/kiban-pocket/README.md) &nbsp;·&nbsp; [Benchmarks](BENCHMARKS.md)

</div>

<br/>

<picture>
  <img alt="Kiban-Omega vs Microsoft FASTER Durable Throughput" src="assets/benchmark-hero.svg" width="100%">
</picture>

<br/>

## Why it works

Light travels **5 meters** in 16 nanoseconds. In that time, `kiban-pocket` hashes an arbitrary key, probes a single 64-byte cache line, atomically swaps the value across 16 competing cores, and decides whether this core owns the epoch log entry.

Three ideas do the heavy lifting:

- **One trip to RAM, not two.** Microsoft FASTER chases a pointer from hash bucket to log record. We pack quotiented `<= 8 B` keys and values straight into their home 64-byte cache line (**99.2%** home-line hit rate). Larger payloads spill cleanly into an epoch-reclaimed slab.
- **First-touch epoch journaling.** Every slot carries a wide epoch tag. A single atomic CAS elects **the one core globally** that first touched a key in the current 5 ms window. That core writes one 16-byte entry. Writes `#2` through `#500` across all 16 cores log **nothing** — collapsing skewed traffic down to **2.96 bytes on disk per write**.
- **Real `fdatasync`, 200× tighter than FASTER.** FASTER takes an unsynced `O_DIRECT` checkpoint once a second and loses half its speed doing it. We encode dirty keys in parallel and `fdatasync` every **5 ms**, then drain cold entries into immutable, emptiest-first compacted segments.

> **We killed our own clever math.**
>
> We built a homomorphic telescoping XOR-IBLT first (`(v₀⊕v₁) ⊕ (v₁⊕v₂) = v₀⊕v₂`) to cancel hot writes algebraically across cores. The math was airtight; silicon killed it. Merging 16 private sketches dragged **1.4 KB of cross-core L3 traffic per dirty key**, making it 3–4× slower than the exact first-touch journal we built as its fallback (`24.5M` vs `88M` ops/s). We deleted the IBLT and kept what won on bare metal.

<br/>

<picture>
  <img alt="Kiban-Omega Two-Tier Architecture" src="assets/architecture.svg" width="100%">
</picture>

<br/>

## The Numbers

Measured on an **Intel Core Ultra 9 185H** (`AVX2 · GFNI · BMI2 · SSE4.2`) over real **WD PC SN740 NVMe + `dm-crypt` + `btrfs`**. 16 threads, 5M keys, 3 interleaved runs (**276 / 276 valid**, zero bad reads).

| Workload | Kiban-Ω `bg` *(5 ms `fdatasync`)* | FASTER `ck1000` *(1s unsynced)* | FASTER `ck0` *(memory-only)* | Old Kiban *(commit)* |
| --- | ---: | ---: | ---: | ---: |
| **8 B · `z0`** *(100% read)* | **235.5M** | – | 106.2M | – |
| **8 B · `z5`** *(95/5 Zipf)* | **208.3M** *(3.3×)* | 63.1M | 100.5M | – |
| **8 B · `z50`** *(50/50 Zipf)* | **108.7M** *(3.0×)* | 36.0M | 85.0M | – |
| **8 B · `u50`** *(50/50 Unif)* | **83.4M** *(5.2×)* | 16.0M | 59.7M | – |
| **64 B · `z0`** *(100% read)* | **121.7M** *(265.7M batch 32)* | – | 93.5M | 45.0M |
| **64 B · `z5`** *(95/5 Zipf)* | **98.1M** *(1.9×)* | 52.7M | 89.6M | 8.5M |
| **64 B · `z50`** *(50/50 Zipf)* | **65.5M** *(1.8×)* | 36.3M | 63.5M | 1.7M |
| **64 B · `u50`** *(50/50 Unif)* | **29.2M** *(unstable)* | 15.5M | **47.6M** | 1.4M |

<details>
<summary><b>Every-op latency, cold reopen &amp; memory breakdown</b></summary>

<br/>

| Metric *(64 B, 16T, 5M keys)* | Kiban-Ω `bg` | FASTER `ck1000` | Old Kiban |
| --- | ---: | ---: | ---: |
| `z50` Read `p50 / p99 / p99.9` | **272 ns / 688 ns / 1.0 µs** | 444 ns / 1.8 µs / 3.3 µs | 672 ns / 2.3 µs / 35 µs |
| `z50` Write `p50 / p99 / p99.9` | **256 ns / 624 ns / 2.7 µs** | 472 ns / 2.4 µs / 4.5 µs | 3.3 µs / 137 µs / 2.1 ms |
| Cold reopen after load *(cache evicted)* | **0.57 s** | – | 24.4 s *(42×)* |
| Cold reopen after 5 s `z50` writes | **1.34 s** | – | 28.2 s *(21×)* |
| Peak RSS (`z5` / `z50` / `u50`) | **1.0 / 2.3 / 2.1 GB** | 1.3 / 1.4 / 2.0 GB | 6.3 / 6.6 / 7.4 GB |

Standalone `kiban-pocket` single-thread median latency (8 B): **8 ns** hot get · **16 ns** hot put · **147 ns** cold get (**18 ns** batched) · **155 ns** cold put (**23 ns** batched).

</details>

<br/>

## What's still broken

No marketing gloss — here is where it still loses today:

- **64 B uniform random (`u50`).** Loses to memory-only FASTER/F2 (`29.2M` vs `47.6M`), 5 of 11 disk runs dipped to 10–18M, and it hits a real **128–162 ms** housekeeping stall (present on `tmpfs` too). Next bug on the chopping block.
- **Bigger-than-RAM.** `pocket_l0` bounds the hot tier and drains cleanly, but the cold tier still holds its keys and values in RAM. True 1 TB-on-16 GB needs a disk-backed cold reader.
- **Per-256-write synchronous `wait`.** Blocking writer threads on `fdatasync` caps 50/50 throughput at **6.1–7.8M ops/s** (physics of NVMe sync).
- **Platform.** `pocket_l0` targets `x86_64` Linux with `AVX2`; other platforms fall back to the cold tier.

<br/>

## Crash-tested, not wishful thinking

**388 tests passing** (`cargo test --workspace --release`, clean `clippy -D warnings`):

- **126 `kill -9` rounds** across `kiban-pocket`, `io_uring`, checkpoints, and mid-drain transitions.
- **Simulated power loss & injected `fsync` failures** in the cold tier — zero lost acknowledged writes, zero resurrected deletes.
- **22,000 deterministic simulation seeds** (`src/sim/`) covering external synchrony, cross-lane causal taint, `GF(2⁸)` torn-sector self-healing, and `LtHash` conservation.
- **32,000+ property & SIMD differential tests** verifying bit-exact equivalence across `AVX2`, `GFNI`, `BMI2`, `SSE4.2`, and scalar.

<br/>

## Quickstart

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};

let db = KibanOmega::open("./data", KibanOmegaOptions {
    pocket_l0: Some(PocketL0Config::default()), // 5 ms fdatasync epoch journal
    ..Default::default()
})?;

let tok = db.put(b"user:42", b"rust-systems")?;
assert_eq!(db.get(b"user:42")?.as_deref(), Some(&b"rust-systems"[..]));

db.wait_durable(tok)?; // or let 5 ms background epochs flush continuously
```

<details>
<summary><b>Agent memory (<code>output_gate</code> + crystals), Python, C ABI &amp; MCP server</b></summary>

<br/>

**Rust — Agent Memory & External Synchrony**
```rust
use kiban_omega::db::{CompressionPolicy, KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

let db = KibanOmega::open("./agent_mem", KibanOmegaOptions {
    num_lanes: 8,
    compression_policy: CompressionPolicy::HotRawColdRans,
    ..Default::default()
})?;

let (id, tok) = db.put_new(42, 10.0, 1_700_000_000.0, b"user prefers Rust storage engines")?;

let mut causal = CausalTokenVec::default();
causal.record_token(tok);
db.output_gate(&causal, || "saved");

let bytes  = db.get_id(id)?.unwrap();      // CRC32C-verified zero-index recall
let top    = db.top_important(42, 10);     // 0.04 us p50 (time-invariant decay)
let recent = db.recent_for_agent(42, 10);  // 0.06 us p50 (recency crystal)
```

**Python (`ctypes`) & stdio MCP Server**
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

</details>

```bash
# Run all 388 tests (crash, power-loss, SIMD differential, Pocket L0)
cargo test --workspace --release

# Standalone kiban-pocket latency & throughput
RUSTFLAGS="-C target-cpu=native" cargo run --release -p kiban-pocket --example pocket_bench -- lat 5000000
```

<br/>

<div align="center">
  <sub>MIT · Built in Rust with 3 core dependencies (<code>blake3</code>, <code>libc</code>, <code>io-uring</code>)</sub>
</div>

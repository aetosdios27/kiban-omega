# Kiban-Ω (`kiban-omega`) Benchmarks & Hardware Log

## Current Runnable Suites (`190facb`+)

Every headline benchmark in the current tree can be reproduced directly on Linux:

```sh
# 1. Single-pass AVX2 secret scanner (prose, code, URLs, JSON, 0/83/500 known secrets)
cargo run --release --example secret_scan_bench

# 2. 262,144-branch CoW fork scaling & durable group-commit merges
cargo run --release --example branch_scale -- /tmp/kiban-branch-scale

# 3. Verified raw-disk purge_deleted() (2K and 100K stores)
cargo run --release --example purge_bench -- /tmp/kiban-purge-bench

# 4. Four-suite torture harness (secret-leak, taint-quarantine, cow-fork, purge-scan)
(cd tools/kiban_chaos && cargo run --release -- --base-memories 10000)

# 5. Unmodified 500-question LongMemEval-S + 120q dense /bench board
#    See tools/bench_board/README.md for exact reproduction commands and recorded JSON.
```

All measurements below are from a single developer laptop unless noted otherwise; treat them as single-host evidence, not universal guarantees.

## Host Hardware & Toolchain Profile

- **CPU:** Intel(R) Core(TM) Ultra 9 185H (Meteor Lake, 16 physical cores / 22 logical threads, 1 socket)
- **CPU Cache Hierarchy (`lscpu -C`):**
  - L1d: 48 KiB/core (544 KiB total, 12-way)
  - L1i: 64 KiB/core (896 KiB total, 16-way)
  - L2: 2 MiB/cluster (18 MiB total, 16-way)
  - **L3 (LLC): 24 MiB shared (12-way)** → `4× LLC = 96 MiB` minimum for cold-cache benchmarks
- **Relevant ISA Flags:**
  - `avx2`: **yes**
  - `gfni`: **yes** (`VGF2P8AFFINEQB` / `VGF2P8MULB` on 256-bit `ymm`)
  - `bmi1`, `bmi2`, `popcnt`, `pclmulqdq`, `vaes`, `vpclmulqdq`, `avx_vnni`, `clwb`, `clflushopt`: **yes**
  - `avx512f`, `avx512bw`: **no** (compiled and dispatched at runtime; inactive on Meteor Lake)
- **Detected Runtime SIMD Tier:** `avx2+gfni`
- **Memory:** 30 GiB RAM
- **Storage:** WD PC SN740 NVMe SSD (1 TB) behind `dm-crypt` (`omarchy_root`), `btrfs`
- **Rust Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0`

---

## Phase 0 — Algebraic Core & Differential SIMD Kernels

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench simd_kernels`

| Kernel / Operation | Measured (Dispatched `avx2+gfni`) | Scalar Reference | Speedup | Target / Notes |
| --- | ---: | ---: | ---: | --- |
| `LtHash::add_assign` (2048 B, 64× `VPADDW`) | **19.23 ns/op** | 29.90 ns/op | 1.55× | Target < 20 ns; LLVM auto-vectorizes scalar to SSE2 |
| `LtHash::from_kv` (16 B key + 64 B val XOF) | **129.6 ns/op** | — | — | Kept at flush/compaction/checkpoint boundaries (off hot `put()`) |
| `GF(2^8)` `gf256_mul_acc` (4 KB stripe, L1) | **60.01 GB/s** | 3.93 GB/s | 15.3× | `VGF2P8AFFINEQB` (1 uop / 32 B) |
| `GF(2^8)` `gf256_mul_acc` (64 KB stripe, L2) | **45.90 GB/s** | 4.32 GB/s | 10.6× | `VGF2P8AFFINEQB` |
| `GF(2^8)` LDC 8-stripe reconstruct (4 KB) | **46.41 GB/s** scan / **5.80 GB/s** out | — | — | 100% reconstructed payload verified |
| `GF(2^8)` LDC 8-stripe reconstruct (64 KB) | **52.87 GB/s** scan / **6.61 GB/s** out | — | — | 100% reconstructed payload verified |
| `TopKLattice<10>::insert` (write-side update) | **4.30 ns/op** | — | — | Zero heap allocation |
| `TopKLattice<10>::join` (read-side merge) | **21.22 ns/op** | — | — | Zero heap allocation; strictly descending dedup merge |

### Verification Status
- `cargo test --release`: **8/8 passed** (semilattice axioms, Galois homomorphism `α(c1 ⊔ c2) == α(c1) ⊔ α(c2)`, `HlcStamp` strict total order, multi-threaded `SealedHorizon` + GC watermark pinning, `LtHash` compaction conservation & single-bit fault detection, exhaustive `GF(2^8)` field inverses + SIMD differential equivalence across all 256 coefficients and 16 buffer lengths).
- `cargo clippy --all-targets -- -D warnings`: **0 warnings**.

### Bottlenecks & Mathematical Trade-offs Noted
1. **`LtHash` boundary placement:** While `VPADDW` digest accumulation is 19.23 ns (AVX2), expanding `(key, value)` into a 2048-byte digest costs ~129.6 ns with our sponge XOF (and would be even higher with BLAKE3). Computing `LtHash` at flush, compaction, and checkpoint boundaries keeps the foreground `put()` path free of this overhead while preserving end-to-end algebraic conservation checks.
2. **Meteor Lake ISA:** Without AVX-512, `LtHash` uses 256-bit AVX2 (64 `VPADDW` ops vs 32 on AVX-512), still clearing the < 20 ns target; `GF(2^8)` benefits massively from Meteor Lake's `GFNI` (`VGF2P8AFFINEQB` on `ymm`), achieving 46–60 GB/s/core.

---

## Part A — Item 1: A3 (Time-Invariant Decay Ranking) + A2 (Query Crystals)

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench query_crystals`
**Protocol:** Pre-generated interleaved op stream (10 reads : 1 write); batched timing (`batch = 64` ops, reported as per-op ns); every read copies ALL `K = 10` entries (all fields: `s0`, `t0`, `rank`, `stamp`, `locator` / `key`) into a caller buffer and folds every field into a checksum verified 100% identical between crystal and fair baseline.
**Durability scope note:** Crystals are not yet wired to durable WAL writes; current tests verify **rebuild-from-base** and **snapshot-at-HLC** equivalence. True crash-recovery testing arrives with A1 + the crash simulator.

### A3 Warm (1 agent, 10R:1W interleaved, batch = 64, full 10-entry copy-out)

| N | Implementation | Read p50 / p99 / p999 | Write p50 / p99 / p999 | Memory | vs Fair `BTreeMap` |
| ---: | --- | ---: | ---: | ---: | --- |
| 1,000 | Fair `BTreeMap` (primary baseline) | 62.0 / 67.7 / 141.0 ns | 161.7 / 226.3 / 226.3 ns | ~302 KB | 1.00× |
| 1,000 | **`DecayTopK<10>` Crystal** | **36.2 / 36.4 / 41.1 ns** | **45.2 / 61.5 / 61.5 ns** | **416 B** | **1.71× read, 3.58× write, 726× smaller** |
| 1,000 | Naive Rescore + Heap (secondary) | 9,650 / 13,398 / 26,599 ns | — | — | — |
| 10,000 | Fair `BTreeMap` (primary baseline) | 32.4 / 39.8 / 78.5 ns | 107.2 / 157.3 / 157.3 ns | ~878 KB | 1.00× |
| 10,000 | **`DecayTopK<10>` Crystal** | **21.6 / 22.2 / 112.3 ns** | **25.8 / 29.5 / 29.5 ns** | **416 B** | **1.50× read, 4.16× write, 2,111× smaller** |
| 10,000 | Naive Rescore + Heap (secondary) | 41,503 / 49,498 / 49,498 ns | — | — | — |
| 100,000 | Fair `BTreeMap` (primary baseline) | 34.6 / 36.9 / 80.2 ns | 133.4 / 186.5 / 186.5 ns | ~6.64 MB | 1.00× |
| 100,000 | **`DecayTopK<10>` Crystal** | **21.5 / 21.9 / 22.5 ns** | **25.7 / 30.8 / 30.8 ns** | **416 B** | **1.60× read, 5.19× write, 15,957× smaller** |
| 100,000 | Naive Rescore + Heap (secondary) | 409,099 / 426,436 / 426,436 ns | — | — | — |

### A3 Cold (100,000 agents × 16 memories, random agent/op, 10R:1W, batch = 64)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 / p999 | Total Memory | vs Fair `BTreeMap` |
| --- | ---: | ---: | ---: | --- |
| Fair `BTreeMap` (primary baseline) | 530.9 / 632.6 / 2,469.9 ns | 457.8 / 552.4 / 552.4 ns | ~102.4 MB | 1.00× |
| **`DecayTopK<10>` Crystal** | **193.4 / 240.5 / 277.9 ns** | **189.0 / 243.2 / 243.2 ns** | **41.6 MB** | **2.74× read (8.9× p999), 2.42× write** |

### A2 Warm (1 agent, `N = 10,000`, all 6 views, 10R:1W interleaved, batch = 64)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 / p999 | Memory / agent | vs Fair Indexed |
| --- | ---: | ---: | ---: | --- |
| Fair Indexed (`2× BTreeMap + u64 + HashMap + Bloom`) | 96.6 / 126.8 / 139.4 ns | 255.9 / 450.7 / 450.7 ns | ~1.76 MB | 1.00× |
| **`CrystalBundle` (zero-alloc write path)** | **84.9 / 122.3 / 165.2 ns** | **99.7 / 107.8 / 107.8 ns** | **3,000 B** | **1.14× read, 2.57× write, 585× smaller** |
| Scratch Recompute (secondary) | 924,040 / 1,028,456 / 1,028,456 ns | — | — | — |

### A2 Cold (100,000 agents × 12 memories, random agent/op, all 6 views, 10R:1W, batch = 64)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 / p999 | vs Fair Indexed |
| --- | ---: | ---: | --- |
| Fair Indexed | 875.0 / 964.9 / 1,172.6 ns | 653.2 / 731.5 / 731.5 ns | 1.00× |
| **`CrystalBundle`** | **534.2 / 606.2 / 665.2 ns** | **704.3 / 793.9 / 793.9 ns** | **1.64× read, 0.93× write (negative on tiny N/agent)** |

### Verification & Notes
- `cargo test --release`: **13/13 passed** including **10,000-case `proptest`** (`proptest_a2_crystal_vs_recompute_10k_cases`) over arbitrary write/overwrite/delete/snapshot interleavings, 350-step underflow regression test, and 10-year monthly-rebase `f64` precision test.
- `cargo clippy --all-targets -- -D warnings`: **0 warnings**.
- **Zero-alloc win:** Replacing `Vec<TopKItem>`/`Vec<u8>` with inline `Copy` `TopKSummary<K, CAP>` + `InlineKey` cut warm A2 write maintenance from **561 ns → 99.7 ns** p50 (5.6× faster).
- **Honest cold-write negative result (0.93×):** At 100k agents with only 12 keys/agent, `CrystalBundle` is 3,000 B inline (~47 cache lines) so a cold write touching all 6 views pulls more cold cache lines than two 12-entry single-node `BTreeMap`s (653 ns vs 704 ns). Reads are still 1.64× faster cold, and as N/agent grows, `BTreeMap` deepens while `CrystalBundle` stays fixed at 3,000 B.

---

## Part A — Item 2: A4 (Self-Locating Minted IDs & Value Manifold)

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench minted_ids`
**Protocol:** 64-byte payloads, 64,000 random reads per regime, batched timing (`batch = 64`), 100% payload checksum + `stored_id` + hardware CRC32C verification on every read.

### A4 Warm (`N = 10,000`, 64 B payloads, `batch = 64`)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 | Index Bytes / Key | vs Baseline |
| --- | ---: | ---: | ---: | --- |
| `BTreeMap<[u8; 16], _>` + Manifold | 73.6 / 275.0 / 478.2 ns | 101.7 / 141.4 ns | ~48.00 B/key | 1.00× |
| `HashMap<[u8; 16], _>` + Manifold | 30.4 / 81.3 / 402.6 ns | 41.9 / 451.7 ns | ~40.00 B/key | 2.42× vs BTree |
| **`Minted MemoryId` (zero index)** | **26.2 / 63.6 / 250.0 ns** | **36.9 / 76.0 ns** | **0.0024 B/key (24 B remap)** | **2.82× vs BTree, 1.16× vs Hash** |

### A4 Cold (`N = 500,000`, 64 B payloads, >L3 working set, `batch = 64`)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 | Index Bytes / Key | vs Baseline |
| --- | ---: | ---: | ---: | --- |
| `BTreeMap<[u8; 16], _>` + Manifold | 474.3 / 571.9 / 728.7 ns | 106.8 / 288.2 ns | ~48.00 B/key | 1.00× |
| `HashMap<[u8; 16], _>` + Manifold | 280.4 / 340.9 / 399.4 ns | 449.3 / 906.0 ns | ~40.00 B/key | 1.69× vs BTree |
| **`Minted MemoryId` (zero index)** | **124.8 / 169.3 / 235.3 ns** | **37.6 / 87.4 ns** | **0.0031 B/key (1,536 B remap)** | **3.80× vs BTree, 2.25× vs Hash** |

### A4 Post-GC Relocated (`N = 50,000`, 50% deleted + 4 arenas GC-compacted, `batch = 64`)

| Implementation | Read p50 / p99 / p999 | Write p50 / p99 | Index Bytes / Key | vs Baseline |
| --- | ---: | ---: | ---: | --- |
| `BTreeMap<[u8; 16], _>` + Manifold | 156.7 / 235.5 / 343.5 ns | 91.7 / 110.0 ns | ~48.00 B/key | 1.00× |
| `HashMap<[u8; 16], _>` + Manifold | 110.3 / 181.0 / 229.7 ns | 60.4 / 82.3 ns | ~40.00 B/key | 1.42× vs BTree |
| **`Minted MemoryId` (1-hop remap)** | **66.5 / 134.9 / 177.1 ns** | **20.6 / 25.4 ns** | **31.47 B/key (786 KB remap)** | **2.36× vs BTree, 1.66× vs Hash** |

### Verification & Notes
- `cargo test --release`: **16/16 passed** (SSE4.2 vs scalar CRC32C differential test, 128-bit single-bit-flip forgery rejection, payload corruption detection, and multi-generation GC relocation with 100% immutable `MemoryId` resolution).
- `cargo clippy --all-targets -- -D warnings`: **0 warnings**.
- **Trade-off noted:** Un-relocated arenas achieve **0.003 B/key** index overhead and **3.80×** cold speedup over `BTreeMap` (1 DRAM miss instead of tree traversal + value miss). Relocated arenas currently store `Vec<(u64, u32, u64)>` (24 B/moved entry + Vec growth slack → 31.47 B/key in the 50%-relocated test); `shrink_to_fit()` + 32-bit arena-relative offsets can cut relocated remap memory to 8 B/moved key when needed.

---

## Part A — A4 Upgrade (`GranuleRankRemap` + `PunchHoleArena`, 4×-LLC, 100k per-op samples, 5 randomized repeats)

**Command:** `cargo bench --bench a4_minted_ids`
**Protocol:** 100,000 individual per-op samples (no batch averaging for p99/p999), 5 randomized run-order repeats reporting `median [min..max]`, 100% `stored_id` + hardware CRC32C + payload checksum verified.

### A4 Cold (`N = 1,200,000`, 64 B payloads → `115.2 MiB > 96 MiB = 4× LLC`)

| Implementation | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` | Index Bytes / Key |
| --- | ---: | ---: | ---: | ---: |
| `BTreeMap` + Manifold | 732 `[712..742]` ns | 1,082 `[988..1,142]` ns | 1,651 `[1,499..1,701]` ns | ~48.00 B/key |
| `HashMap` + Manifold | 581 `[506..586]` ns | 782 `[772..787]` ns | 1,084 `[1,062..1,105]` ns | ~40.00 B/key |
| **`Minted MemoryId`** | **312 `[311..314]` ns** | **455 `[454..543]` ns** | **617 `[588..678]` ns** | **0.0015 B/key (1.8 KB)** |

### A4 Post-GC `GranuleRankRemap` (`N = 100,000`, 50% deleted, order-preserving 16B-granule rank1 bitmap)

| Implementation | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` | Index / Remap Bytes / Key |
| --- | ---: | ---: | ---: | ---: |
| `BTreeMap` + Manifold | 166 `[157..174]` ns | 439 `[383..509]` ns | 626 `[493..755]` ns | ~48.00 B/key |
| `HashMap` + Manifold | 106 `[102..202]` ns | 357 `[342..470]` ns | 488 `[455..598]` ns | ~40.00 B/key |
| **`Minted MemoryId` (`GranuleRankRemap`)** | **60 `[60..61]` ns** | **293 `[286..303]` ns** | **338 `[323..354]` ns** | **1.4858 B/key** (down from 31.47 B/key, **21.2× smaller**) |

### A4 `PunchHoleArena` Prototype (Real Linux `FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`, 0 relocation)
- `4,096 × 256 B` records, 50% deleted: physical disk blocks shrank **1,200,128 B → 602,112 B** (`146` 4-KiB holes punched).
- **Remap bytes/key:** **`0.0000 B/key`**; per-block live-count metadata: **`0.4292 B/live_key`**.

### A2 Hot/Cold Lazy Bundle Layout Note
- Moving cold views behind `Option<Box<T>>` cuts unregistered prefix memory to 64–128 B (1–2 cache lines) when only a subset of views is enabled.
- **Honest negative trade-off when ALL 6 views are registered on every agent (cold 100k agents, batch=64):** `Option<Box<T>>` indirection adds extra pointer-chase cache misses, moving cold all-6-views read `534 → 703 ns` (still 1.32× faster than Fair Indexed `925 ns`) and cold write `704 → 809 ns` (0.89× vs Fair Indexed `721 ns`).

---

## Part A — Item 3: A1 (Light-Cone Commit + Multi-Lane WAL + 10k Crash Sim + `GF(2^8)` Torn-Sector Healing)

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench a1_light_cone`
**Storage target:** Real WD PC SN740 NVMe + `dm-crypt` + `btrfs` (`target/a1_bench_nvme_*`, NOT `tmpfs`).

### Visible `put()` Latency: Light-Cone Token Mode vs Classic Durable `put_durable()`
| Mode | Samples | Per-op p50 | Per-op p99 | Per-op p999 | Speedup (p50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classic `put_durable()` (sync `fdatasync`) | 100 | 1,022,453 ns (1.022 ms) | 2,227,660 ns | 2,227,660 ns | 1.0× |
| **Light-Cone `put()` (double-buffered lock-free flush, 4 lanes, 2 ms bg batch)** | 20,000 | **490 ns (0.0005 ms)** | **2,349 ns** | **8,266 ns** (down from 513 µs, **62× tighter**) | **2,086.6×** |

### `fdatasync` → `output_gate` Release Delay (Blocking Path, `n = 60`)
- `fsync_done -> gate_release` wake latency: **p50 = 5,046 ns (5.05 µs)**, **p99 = 10,963 ns (10.96 µs)**.
- Total blocked wait (5 ms background flush interval + NVMe `fdatasync`): p50 = **6.07 ms**, p99 = **7.79 ms**.

### `output_gate()` Pre-Satisfaction Rate Under Synthetic Outbound LLM Delays
| Synthetic LLM Delay | Trials | Gates Already Satisfied | Max Gate Wait |
| ---: | ---: | ---: | ---: |
| 50 ms | 10 | **100.0%** | **0 ns** |
| 300 ms | 5 | **100.0%** | **0 ns** |
| 1,000 ms | 3 | **100.0%** | **0 ns** |

### Real-Disk WAL Recovery Time (`ValueManifold` + `CrystalRegistry` rebuilt from WAL, 100% verified)
| Durable Records | WAL Size (Frames) | Recovery Time | Throughput |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.15 MB (36) | **0.83 ms** | 177.8 MB/s (1.21M rec/s) |
| 10,000 | 1.33 MB (324) | **10.34 ms** | 128.3 MB/s (967k rec/s) |
| 50,000 | 6.62 MB (1,616) | **59.22 ms** | 111.8 MB/s (844k rec/s) |

### Crash Simulation & Parity Self-Healing Verification
- `cargo test --release`: **19/19 passed**, `cargo clippy --all-targets -- -D warnings`: **0 warnings**.
- **A1b (20,000 deterministic crash seeds: 10k single-lane + 10k cross-lane `CausalTokenVec` taint):** 100% of `output_gate`/`output_gate_causal`-released and `sync()`-acknowledged writes recovered in `ValueManifold` (exact payloads) and `live_keys`; recovered `CrystalRegistry` matches scratch recompute on every seed; duplicate recovery replay is 100% idempotent.
- **A1c (1,000 durable torn-sector seeds):** 100% of single-frame 512B/4KB torn sectors algebraically reconstructed via `GF(2^8)` parity (`avx2+gfni` `VGF2P8AFFINEQB`) with **0 lost committed writes**.

---

## Part B — Item 4: Read-Path Core (B1, B2, B3, B4, 1D Optimal Transport + 64B Pockets, B8)

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench read_path_core`
**Protocol:** Cold regimes use working sets `>= 4× LLC` (`>= 96 MiB` on 24 MiB L3); 100,000 per-op samples across 5 randomized repeats (`median [min..max]`), 100% rank/payload verified.

### 1. B1 (Monkey) vs B2 (Chucky) vs Uniform Bloom (`5.555M` keys, 4 levels: `5k/50k/500k/5M`)
- Memory: Uniform `1.25 B/key` (6.9 MB), Monkey `1.25 B/key` (6.9 MB; `L0=23.85, L1=19.05, L2=14.26, L3=9.47` bpk), Chucky `3.02 B/key` (16.8 MB, `overflow = 0`).

| Workload | Implementation | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` | Extra-Level FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Point Misses | Uniform Bloom | 76 `[74..77]` ns | 228 `[221..231]` ns | 328 `[304..333]` ns | 36.946% |
| Point Misses | **B1 Monkey** | **76 `[73..79]` ns** | **226 `[118..234]` ns** | **310 `[211..340]` ns** | **28.847%** (same RAM) |
| Point Misses | **B2 Chucky** | 170 `[60..171]` ns | 237 `[192..243]` ns | 337 `[286..352]` ns | **0.019%** (**1,518×** lower) |
| Point Hits | Uniform Bloom | 71 `[67..72]` ns | 226 `[96..229]` ns | 325 `[199..342]` ns | 23.912% |
| Point Hits | **B1 Monkey** | **71 `[68..71]` ns** | **224 `[212..229]` ns** | **324 `[279..332]` ns** | **15.092%** (**37%** fewer FPs) |
| Point Hits | **B2 Chucky** | 174 `[66..175]` ns | 241 `[198..248]` ns | 348 `[287..353]` ns | **0.002%** (**7,546×** lower) |

- **Trade-off note:** B2 Chucky's 16.8 MB unified cuckoo table incurs ~95 ns extra RAM probe latency vs 6.9 MB blocked Bloom, but eliminates >99.9% of false-positive disk reads (massive net win on NVMe-backed runs where each FP costs ~50–100 µs).

### 2. B3 (HOPE Order-Preserving Key Compression on 100k realistic 35 B agent keys)
- Compression: **3.90 MB → 2.25 MB** (**1.73× ratio**, **4.62 bits/byte**).
- Encode: **58.9 ns/key**; `memcmp`: raw `2.28 ns` vs HOPE `2.90 ns`.
- Verified `a < b ⇔ enc(a) < enc(b)` across **10,000 `proptest` cases** (empty keys, 64B shared prefixes, non-ASCII bytes).

### 3. B4 (Eytzinger) vs 1D Optimal Transport + 64B Pockets vs `BTreeMap` vs `Binary Search`
**Cold `> 4× LLC` (`N = 4,000,000` uniform `u64`, 100k per-op samples, 5 randomized repeats; Transport spline = `0.247 bits/key`, `max_err = 2` pockets):**

| Implementation | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` |
| --- | ---: | ---: | ---: |
| `BTreeMap` | 419 `[417..432]` ns | 764 `[751..781]` ns | 1,139 `[1,092..1,157]` ns |
| `Binary Search` | 377 `[285..378]` ns | 867 `[554..876]` ns | 1,454 `[740..1,602]` ns |
| **B4 Eytzinger** | **357 `[347..358]` ns** | **616 `[491..617]` ns** | **895 `[690..909]` ns** |
| **1D Transport + 64B Pockets** | **316 `[312..326]` ns** | **467 `[457..484]` ns** | **690 `[592..837]` ns** |

**Adversarial 64B Shared-Prefix + Zipfian Queries (`N = 200,000`, `lcp = 69 B`, spline = `0.005 bits/key`):**
- `Binary Search`: p50 `478` | p99 `1,476` | p999 `2,252` ns
- **1D Transport + 64B Pockets:** p50 **`252`** | p99 **`534`** | p999 **`681`** ns (**1.90× p50**, **3.3× tighter p999**)

### 4. B8 (Sort-then-Sweep vs 16-Way Prefetch Pipeline) on `> 4× LLC` Cold (`N = 6,000,000` = `96 MiB`)

| Batch Size | Naive `BinSearch` | B8 Sort-then-Sweep (negative) | Unpipelined Transport | **16-Way Prefetch Pipeline** |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 256.6 ns (3.90 M/s) | 989.4 ns (1.01 M/s) | 292.8 ns (3.41 M/s) | **67.0 ns (14.92 M/s)** |
| 64 | 229.3 ns (4.36 M/s) | 843.0 ns (1.19 M/s) | 282.6 ns (3.54 M/s) | **87.3 ns (11.46 M/s)** |
| 256 | 218.1 ns (4.58 M/s) | 662.1 ns (1.51 M/s) | 281.3 ns (3.55 M/s) | **86.7 ns (11.53 M/s)** |
| 1024 | 209.8 ns (4.77 M/s) | 441.0 ns (2.27 M/s) | 302.8 ns (3.30 M/s) | **101.8 ns (9.82 M/s)** |

- **Multi-Core (16 threads, `batch = 256`, `> 4× LLC` cold, 16-way Pipelined Transport):** **`88.72 M ops/s`** (100% verified).
- **Honest Negative Result (B8 Sort-then-Sweep on sparse random batches):** At `batch = 16..1024` over `N = 6M`, consecutive sorted queries are still ~6k–375k keys apart, so galloping pays `~13–19` dependent DRAM hops plus radix-sort overhead (~50–80 ns/key). In contrast, the 16-way prefetch pipeline hides 16 DRAM misses in parallel with zero sort overhead (**3.83×–4.37× faster**). Sort-then-sweep is retained for dense/clustered batches; `batch_transport_pipelined` is our default batch-get engine.

---

## Part B — Item 5: Write Path — B10 (Pollaczek-Khinchine I/O Slicing) + B9 (Garsia-Wachs Compaction)

**Commands:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench b10_pk_io && cargo bench --bench b9_compaction`

### 1. B10 — Pollaczek-Khinchine Background I/O Slice Sweep (Real NVMe + `dm-crypt` + `btrfs`, 16 MiB BG SSTs)
Concurrent 1,500 foreground 4 KiB random reads vs continuous 16 MiB background compaction copies:

| Slice Size | FG p50 (µs) | FG p99 (µs) | FG p999 (µs) | BG Throughput (MB/s) | BG Yields |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | **3.7** | 64.6 | **359.3** | 5,832.9 | 1,322 |
| **64 KiB** | **7.1** | **15.9** | 1,608.9 | 7,965.4 | 1,484 |
| **256 KiB (Pareto knee)** | **20.9** | **45.2** | **633.4** | **8,589.7** | 1,469 |
| 1 MiB | 29.5 | 201.2 | 378.0 | 7,496.2 | 1,371 |
| 4 MiB | 366.0 | 587.6 | 759.9 | 6,715.2 | 1,125 |
| Unsliced 16 MiB (baseline) | 3,212.1 | 3,742.2 | 4,414.3 | 4,390.0 | 1 |

- **Pareto knee (`64 KiB – 256 KiB`):** `256 KiB` cuts foreground p50 by **154×** (`3,212 → 20.9 µs`), p99 by **83×** (`3,742 → 45.2 µs`), and p999 by **7.0×** (`4,414 → 633.4 µs`), while simultaneously achieving the highest background throughput (`8.59 GB/s` cached-page / NVMe copy) because 256 KiB buffers stay resident in L2 cache. Below 64 KiB, per-slice syscall/mutex overhead begins reducing background throughput.

### 2. B9 — Garsia-Wachs Optimal Compaction Planner vs Leveled & Size-Tiered (100k writes × 1 KB = 100 MB logical)
- **Correctness:** `garsia_wachs_plan(w).weighted_path_length == optimal_alphabetic_dp(w)` verified across **2,000+ randomized & adversarial weight vectors** (`N = 1..=12`).

| Workload | Policy | Measured WA | Device Bytes Written | Avg Runs (Max) | Compactions (Disjoint) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1. Uniform Random (4× overwrites) | Classical Leveled (`T=4`) | 5.31× | 543.3 MB | 2.21 (3) | 57 (0) |
| 1. Uniform Random (4× overwrites) | Size-Tiered (`min=4`) | **2.86×** | **293.0 MB** | 4.38 (8) | 30 (0) |
| 1. Uniform Random (4× overwrites) | **B9 Garsia-Wachs (`k<=4`)** | 4.82× | 493.5 MB | 5.53 (6) | 65 (0) |
| 2. Zipfian Hot-Key (80/10 skew) | Classical Leveled (`T=4`) | 3.40× | 348.2 MB | 2.11 (3) | 44 (0) |
| 2. Zipfian Hot-Key (80/10 skew) | Size-Tiered (`min=4`) | **2.05×** | **209.9 MB** | 3.47 (6) | 27 (0) |
| 2. Zipfian Hot-Key (80/10 skew) | **B9 Garsia-Wachs (`k<=4`)** | 2.61× | 267.3 MB | 5.48 (6) | 55 (0) |
| 3. Time-Ordered Agent Append | Classical Leveled (`T=4`) | 7.35× | 752.2 MB | 2.61 (4) | 60 (0) |
| 3. Time-Ordered Agent Append | Size-Tiered (`min=4`) | 3.62× | 370.8 MB | 4.53 (9) | 31 (0) |
| 3. Time-Ordered Agent Append | **B9 Garsia-Wachs (`k<=4`)** | **1.00×** | **102.4 MB** | 5.85 (6) | 92 (92) |

- **Honest trade-off noted:** B9 Garsia-Wachs beats Classical Leveled on **all 3 workloads** and achieves **exact `1.00×` WA** on time-ordered agent-memory appends (92/92 zero-rewrite disjoint splices). On random/Zipfian overwrites, Size-Tiered achieves lower WA (`2.86×` / `2.05×` vs `4.82×` / `2.61×`) because online `max_runs = 6` triggers a 2-way merge on every flush once saturated, whereas Size-Tiered waits for 4 equal-sized runs and merges all 4 at once (at the cost of higher peak run count `8–9`).

---

## Part B — Item 6: Space & Seek Refinements — B5 (Elias-Fano) + B6 (Fractional Cascading) + B7 (BitWeaving)

**Commands:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench space_seek_b5_b6_b7`

### 1. B5 — Elias-Fano Monotone Locators (BMI2 `PDEP`/`TZCNT` vs `Vec<u64>` vs `Vec<u32>`, `N = 4,000,000`, 100k per-op samples, 5 repeats)

| Implementation | Space (bits/locator) | Total Size | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Vec<u64>` | 64.00 b/loc | 32.0 MB | 142 `[140..142]` ns | 170 `[167..220]` ns | 306 `[302..319]` ns |
| `Vec<u32>` | 32.00 b/loc | 16.0 MB | 139 `[136..141]` ns | 166 `[165..183]` ns | 296 `[295..311]` ns |
| **B5 Elias-Fano (`PDEP`/`TZCNT`)** | **8.62 b/loc** (**7.43×** vs u64) | **4.3 MB** | **44 `[43..48]` ns** (**3.23× faster**) | 178 `[176..293]` ns | **218 `[202..425]` ns** |

- **Why B5 wins on BOTH space AND speed:** Compressing 32 MB (`> 24 MiB` L3) down to **4.3 MB** keeps the entire locator array resident in L3 cache, turning DRAM misses into L3 hits + 2-instruction BMI2 `PDEP`/`TZCNT` decode.

### 2. B6 — Fractional Cascading vs Per-Level `BinSearch` vs Per-Level `Eytzinger` (`L = 6`, `N = 4,200,000`, `> 4× LLC` cold) — **HONEST NEGATIVE RESULT**

| Implementation | Total Memory (Extra vs Raw) | Per-op p50 `[min..max]` | Per-op p99 `[min..max]` | Per-op p999 `[min..max]` |
| --- | ---: | ---: | ---: | ---: |
| Per-Level `BinSearch` (`O(L log n)`) | 33.6 MB (+0.00 B/k) | 617 `[508..620]` ns | 1,510 `[867..2,794]` ns | 2,921 `[1,067..4,123]` ns |
| **Per-Level `B4 Eytzinger` (winner)** | 50.4 MB (+4.00 B/k) | **617 `[594..660]` ns** | **1,048 `[948..1,096]` ns** | **1,477 `[1,251..1,608]` ns** |
| B6 Fractional Cascading (`O(log n + L)`) | 88.9 MB (+13.17 B/k) | 804 `[690..810]` ns (`0.77×`) | 1,278 `[972..1,570]` ns | 2,423 `[1,185..2,438]` ns |

- **Cause of negative result:** On `L = 6` levels in cold DRAM, 16-byte `CascadeNode`s + `1/4`-promoted bridges inflate memory 2.65× (`88.9 MB`), expand top catalogue `M_0` ~10×, and force 5 dependent cold DRAM pointer chases (~80–100 ns each). Per-level `B4 Eytzinger` keeps upper levels L2/L3-hot and prefetches 4 levels ahead, winning on p50, p99, p999, AND memory. `FractionalCascade` is kept tested/verified (10k seeks) but not selected as the default range-seek path.

### 3. B7 — BitWeaving AVX2 Vertical Fingerprint Probing vs Horizontal `probe_fp8` vs Scalar

| Slots | Scalar Loop | Horizontal `probe_fp8` | **B7 BitWeaving (AVX2)** | Throughput | Slots / ns | vs Horiz / Scalar |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 24.99 ns | 16.85 ns | **5.71 ns** | **175.2 M probes/s** | 44.8 | **2.95× / 4.38×** |
| 512 | 47.83 ns | 34.75 ns | **10.57 ns** | **94.6 M probes/s** | 48.4 | **3.29× / 4.52×** |
| 4,096 | 362.44 ns | 264.40 ns | **73.88 ns** | **13.5 M probes/s** | 55.4 | **3.58× / 4.91×** |

---

## Part A — Item 7: Storage Efficiency — A6 (Sub-Unity WA) + A5 (Language-Aware Coding + Surprise Signal)

**Commands:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench storage_eff_a6_a5`

### Documented Real Corpus (Zero Synthetic Random Bytes)
- **Source:** All `.md` docs, changelogs, release notes, and `.rs` source files across `kiban-omega` and sibling `../kiban` (595 files total), chunked into 128–512 B memory records (avg `505.5 B`).
- **Strict Disjoint File Split (even files = Train, odd files = Held-Out Eval):**
  - **Train:** `298` files, `4,644` records, `2,331.13 KB`
  - **Held-Out Eval:** `297` files, `8,017` records, `4,052.94 KB`

### 1. A5 — Language-Aware Order-1 rANS Coding (Evaluated on Held-Out Split, 100% Bit-Exact Verified)

| Codec | Bits / Char | Compression Ratio | Encode Throughput | Decode Throughput | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Raw Baseline | 8.00 | 1.00× | — | — | Uncompressed |
| LZ77 Baseline | 6.92 | 1.16× | 338.9 MB/s | 1,030.5 MB/s | 512 B chunks too short for LZ window |
| **A5 `LangCodec` (Order-1 rANS)** | **3.82** | **2.09×** | **204.6 MB/s** | **148.0 MB/s** | Pre-trained context model compresses from byte 0 |
| **A5 `AdaptiveBlockCodec`** | **3.84** | **2.08×** | — | — | Picks: `LangRans = 7,998`, `LZ = 19`, `Raw = 0` |

- **Novelty Signal wired into A3 `DecayTopK`:** Verified via unit test (`a5_lang_rans_and_lz_exact_roundtrip_plus_novelty_outranks_boilerplate`) that high-surprise anomalies outrank low-surprise boilerplate repeats at identical base `s0` and `t0`.

### 2. A6 — Sub-Unity Write Amplification (`DedupManifold`: BLAKE3 + MinHash/LSH + Depth `<= 2` Delta + Compaction)

| Workload | Measured WA (incl. headers & compaction) | Exact Hit % | Near-Dup Hit % | Write p50 / p99 | Read p50 / p99 (Raw / Exact / Delta-d1 / Delta-d2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Agent Sessions** (`30%` exact / `40%` near-dup / `30%` unique, `334 KB` compaction) | **`0.663×`** (`1.03 MB` dev / `1.55 MB` log) | 27.2% | 34.1% | 2.6 / 5.9 µs | `0.04/0.18` / `0.03/0.15` / `0.11/0.39` / `0.04/0.17` µs |
| **Unique-Only Control** (`8,017` distinct held-out chunks) | **`0.764×`** (`3.18 MB` dev / `4.17 MB` log) | 0.0% | 33.0% | 2.9 / 6.9 µs | 100% verified (real code/docs share natural near-dups) |

- Note: On truly non-overlapping incompressible unique records with 0% near-dup hits, per-record header overhead is `24 B / 505.5 B = +4.7%` (`WA = 1.047×`).

### 3. Effective Capacity in a Fixed 64 MiB RAM Budget (Avg Held-Out Record = 505.5 B)
- **Raw (uncompressed):** `132,746` memories (`1.00×`)
- **A5 (`AdaptiveBlockCodec`):** **`276,641`** memories (**`2.08×`**)
- **A5 + A6 (Combined):** **`435,564`** memories (**`3.28×`**)

---

## Item 8A — Remaining Primitives (`A7 + B11 + GF(2^64) Syndrome Diff + Mirror-Descent Governor`)

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench item8a_primitives`

### 1. A7 — Precognitive Markov Prefetch (Disjoint Train vs Held-Out Eval Trace, 128 MiB `> 4× LLC`)
- **Held-out prediction hit rate `h`:** **`88.7%`** (100 agents, `672 B/agent` total Markov table).
- **Effective foreground read latency:** `14.2 ns` (no prefetch) → **`11.3 ns`** (`on_llm_wait_hint`, **1.26×** speedup).

### 2. B11 — `CRC32C` Combine over `GF(2)` (Precomputed Shift Matrices) vs Full Hardware CRC32C Re-Hash
- Verified 100% bit-exact across **10,000 random cases**; paired with `LtHash` (`CompactionProof`) catches **100% of single-bit faults** in both verbatim-copied and rewritten blocks.

| Block Size | Full `CRC32C` Re-Hash | **B11 `CRC32C-combine`** | Speedup |
| ---: | ---: | ---: | ---: |
| 64 KiB | 10,645.3 ns | **24.1 ns** | **442.0×** |
| 1 MiB | 171,289.1 ns | **31.4 ns** | **5,458.5×** |
| 16 MiB | 2,943,420.2 ns | **33.4 ns** | **88,017.5×** |

### 3. `GF(2^64)` Power-Sum Syndrome Diffing (100,000-key Snapshots) — **Honest In-RAM Negative / Network-Sync Win**
- Verified 100% exact key recovery at `diff = 1, 5, 20, 50` (constant **`1,024 B`** sketch vs `800 KB` full snapshot = **780× less bandwidth** for remote replica sync).
- **In-RAM CPU latency (scalar `GF(2^64)` Cantor-Zassenhaus):**
  - `diff = 5`: `652.8 µs` vs `397.4 µs` local `BTreeSet` scan (`0.6×`)
  - `diff = 20`: `7,047.9 µs` vs `351.4 µs` local scan (`0.05×`)
  - `diff = 50`: `35,491.1 µs` vs `346.7 µs` local scan (`0.01×`)
- **Cause:** Local RAM scan touches contiguous cache lines while scalar `GF(2^64)` polynomial squaring in Cantor-Zassenhaus is CPU-bound; best used for **remote/replica snapshot diffing** (where 1 KB vs 800 KB network transfer dominates) or accelerated with `VPCLMULQDQ`.

### 4. Entropic Mirror-Descent Governor vs Static `(1/3, 1/3, 1/3)` (3-Phase Workload Shift)
- Cumulative 3-phase RUM loss: static `450.0` → **Mirror-Descent `378.9`** (**15.8% reduction**), converging smoothly to `(R=0.23, W=0.51, C=0.26)` in Write Burst, `(R=0.51, W=0.26, C=0.23)` in Point-Read Storm, and `(R=0.26, W=0.23, C=0.51)` in Compaction/Range Storm.

---

## Item 8B — Grand Finale: Unified `KibanOmega` Engine (`src/db.rs`) & End-to-End Multi-Turn Agent Race

**Commands:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench e2e_agent_turn`
**Storage & Corpus:** Real WD PC SN740 NVMe + `dm-crypt` + `btrfs`; real held-out workspace corpus (297 files, disjoint from A5 training files); 1,000 agents × 20 seeded memories (20,000 total) + 100 measured multi-turn rounds (each turn = 3 writes + top-10 decay + top-10 recent + 16 ID reads 100% verified + durability gate with 10 ms simulated LLM overlap).

| Engine | Turn p50 (µs) | Turn p99 (µs) | Verified Reads | Pre-Satisfied Gates | Measured A6 WA | Disk WAL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Baseline (sync WAL + `BTreeMap` + naive decay) | 1,393.3 | 5,398.9 | 1,600 / 1,600 | — | 1.000× | — |
| Fair Indexed Baseline (sync WAL + `BTreeMap` + `RankTree`) | 1,652.9 | 7,772.7 | 1,600 / 1,600 | — | 1.000× | — |
| **Unified `KibanOmega` (Light-Cone + `MemoryId` + A2/A3/A5/A6/A7)** | **151.2** (**9.2×–10.9× faster**) | 14,068.0 *(1/100 btrfs fsync > 10 ms)* | **1,600 / 1,600** | **99 / 100 (99.0%)** | **`0.562×`** | 9.02 MB (incl. `GF(2^8)` parity) |

### End-to-End Verification Summary
- `cargo test --release`: **43/43 passed** (`0.26s`) — including **22,000+ deterministic crash & torn-sector seeds** (10k single-lane A1b + 10k cross-lane `CausalTokenVec` taint + 1k `GF(2^8)` durable torn-sector healing + 1k unified `KibanOmega` E2E crash/healing/`LtHash` seeds), **20,000 `proptest` cases** (10k A2 crystals + 10k B3 HOPE), **10,000 `CRC32C-combine` cases**, **2,000 Garsia-Wachs == DP exact optimality cases**, and 100% bit-exact differential SIMD tests across `LtHash`, `GF(2^8)`, `CRC32C`, `probe_fp8`, `PDEP`/`TZCNT`, and `BitWeaving`.
- `cargo clippy --all-targets -- -D warnings`: **0 warnings**.


---

## Item 9B — External Head-to-Head Showdown (`tools/showdown/`)

**Command:** `cargo run --release --manifest-path tools/showdown/Cargo.toml --bin kiban-omega-showdown`
**Environment:** Intel Core Ultra 9 185H (Meteor Lake, AVX2 + GFNI, 24 MiB LLC), real WD PC SN740 NVMe + `dm-crypt` + `btrfs`.
**Corpus & Protocol:** `N = 50,000` records across `500` agents from `12,961` held-out real workspace chunks (avg `318.6 B`, disjoint from A5 training files), `50,000` queries per workload, **100% payload verification**, and **100% full-population (`50,000/50,000`) reopen verification** after closing every engine.
**Competitor Tuning (Fair, Non-Default):**
- **Kiban v2:** `KibanOptions::agent_memory(prefix_len)` with fair pre-indexed `RankKey` for W4.
- **SQLite (bundled):** `journal_mode=WAL`, `mmap_size=268435456`, composite indexes on `(agent, ts DESC)` and `(agent, rank DESC)`, benchmarked in both `synchronous=NORMAL` and `synchronous=FULL`.
- **LMDB (`heed`):** `1 GiB` map, dedicated `by_id` + `by_recent` + `by_rank` databases, benchmarked in both `NO_SYNC` and durable `SYNC`.
- **RocksDB:** System `librocksdb` not preinstalled on host; omitted cleanly without stalling.

**Durability Contract (W1):** Light-Cone Commit (`LC`) provides **external synchrony** (writes return after lock-free WAL append and are batched via background `fdatasync`; `output_gate()` guarantees every causal write is on media before any external output leaves the agent), **not** per-op synchronous `fdatasync`. `KibanOmega (Sync, HotRawColdRans)` is included alongside for direct per-op `fdatasync` comparison (all `Sync`/`FULL`/`SYNC` `W1 p50` values are true medians over 100 individual synced commits). Raw payload is `15.90 MB` (`50,000 × 317.9 B`); post-`compact()` cold disk size is **`16.52 MB`** (including WAL framing, `decay_meta`, indexes, and `GF(2^8)` parity).

| Engine | Durability Mode | W1 Ingest (kops/s) | W1 p50 (µs) | W2 Recall by ID p50 / p99 (µs) | W3 Newest-10 p50 / p99 (µs) | W4 Decaying Top-10 p50 / p99 (µs) | Disk MB (Post-`compact()`) | Reopen Verified |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (LC, `HotRawColdRans`)** | External synchrony | 125.4 | **7.9** | **0.25 / 0.46** | **0.06 / 0.14** | **0.04 / 0.04** | 28.68 (**16.29**) | 50,000 / 50,000 |
| **KibanOmega (LC, `InlineRans`)** | External synchrony | 81.1 | 11.6 | 2.64 / 3.89 | **0.07 / 0.32** | **0.04 / 0.04** | 17.08 | 50,000 / 50,000 |
| LMDB / `heed` (`NO_SYNC`) | Async (`NO_SYNC`) | **671.2** | 5.6 | 0.29 / 0.83 | 0.22 / 0.47 | 0.23 / 0.38 | 31.70 | 50,000 / 50,000 |
| SQLite WAL (`sync=NORMAL`) | Async WAL | 243.2 | 12.4 | 0.99 / 1.40 | 1.26 / 1.87 | 1.28 / 2.01 | 26.18 | 50,000 / 50,000 |
| **KibanOmega (Sync, `HotRawColdRans`)** | Per-op `fdatasync` | 75.0 | 970.2 | 0.29 / 0.60 | **0.07 / 0.31** | **0.04 / 0.04** | 29.25 (**16.29**) | 50,000 / 50,000 |
| Kiban v2 (`agent_memory`) | Per-op `fdatasync` | 256.5 | 498.6 | 0.66 / 1.16 | 0.70 / 2.13 | 0.75 / 1.78 | 23.25 | 50,000 / 50,000 |
| SQLite WAL (`sync=FULL`) | Per-op `fdatasync` | 154.6 | 595.0 | 1.09 / 1.65 | 1.27 / 1.90 | 1.29 / 2.07 | 26.18 | 50,000 / 50,000 |
| LMDB / `heed` (`SYNC`) | Per-op `fdatasync` | 104.4 | 1,204.0 | 0.29 / 0.64 | 0.22 / 0.41 | 0.23 / 0.39 | 31.70 | 50,000 / 50,000 |

### Honest Analysis of Wins & Trade-Offs
- **Decisive Wins (`KibanOmega` with `CompressionPolicy::HotRawColdRans`, default):**
  - **W2 Recall by ID (`get_id`):** `0.25 µs` p50 (`0.46 µs` p99) — **10.6× faster than `InlineRans`** (`2.64 µs`), **1.16× faster p50 / 1.80× tighter p99 than LMDB** (`0.29 / 0.83 µs`), **2.6× faster than Kiban v2** (`0.66 µs`), and **4.0× faster than SQLite** (`0.99 µs`) — with hardware SSE4.2 CRC32C verification on every read.
  - **W3 Newest-10 (`recent_for_agent`):** `0.06 µs` p50 (`0.14 µs` p99) — **3.7× faster than LMDB**, **11.7× faster than Kiban v2**, and **21× faster than SQLite** via `O(1)` A2 Query Crystals.
  - **W4 Decaying Top-10 (`top_important`):** **`0.04 µs` p50 / `0.04 µs` p99** — **5.8× faster than LMDB**, **18.8× faster than Kiban v2**, and **32× faster than SQLite** via A3 time-invariant rank keys + lock-free `AtomicSeqlock` cache.
  - **Smallest Cold Disk Footprint:** `28.68 MB` hot → **`16.29 MB` post-`compact()`** (including `GF(2^8)` torn-sector parity stripes) — **1.43× smaller than Kiban v2**, **1.61× smaller than SQLite**, and **1.95× smaller than LMDB**; mixed cold-rANS + post-`compact()` hot-raw arenas pass 100% (`50,000/50,000`) reopen verification.
  - **Light-Cone Durable `put_new` Latency:** `7.9 µs` p50 vs `498.6–1,204.0 µs` for synchronous durable engines (**63×–152× faster**) while guaranteeing external synchrony via `output_gate()`.
- **Honest Trade-Off:**
  - **W1 Bulk Single-Thread Ingest:** `KibanOmega::put_new` (`125.4 kops/s` `HotRawColdRans`, `81.1 kops/s` `InlineRans`) runs per-record Light-Cone WAL framing + `GF(2^8)` parity + live Crystal maintenance, whereas LMDB `NO_SYNC` (`671.2 kops/s`), Kiban v2 (`256.5 kops/s`), and SQLite `NORMAL` (`243.2 kops/s`) perform batched uncompressed transaction commits. `CompressionPolicy::InlineRans` remains available as an opt-in space-first profile (`17.08 MB` immediately, `2.64 µs` `get_id()`).


---

## Showdown Part 2 — W6 (8-Thread Concurrency) & W7 (500,000-Record `> 4× LLC` Cold Scale)

**Command:** `cargo run --release --manifest-path tools/showdown/Cargo.toml --bin concurrency_scale`
**Architecture Upgrade:** Sharded `WalEngine` (`Vec<RwLock<WiredState>>` with interleaved `arena_id = local_idx * num_lanes + shard_id`), flat `Vec<MintedMeta>` hot write path (F1.1), and lock-free `AtomicSeqlock` crystal cache (F1.2). Verified under 8-thread concurrent stress + reopen (`db::tests::concurrent_8_threads_sharded_consistency_and_reopen`).

### W6 — 8-Thread Concurrent Multi-Agent Mixed Workload (Real NVMe + `dm-crypt` + `btrfs`)
8 OS threads × 1,000 mixed ops (`20%` writes / `30%` `get_id` / `25%` `recent_for_agent(10)` / `25%` `top_important(10)`), 100% payload verified.
**Durability Contract (W6):** Light-Cone Commit provides **external synchrony** (writes return after lock-free WAL append and are batched via background `fdatasync`; `output_gate()` guarantees every causal write is on media before any external output leaves the agent), **not** per-op synchronous `fdatasync`.

| Engine | Durability Mode | Aggregate (kops/s) | Write p50 / p99 / p999 (µs) | Read p50 / p99 / p999 (µs) |
| --- | --- | ---: | ---: | ---: |
| **KibanOmega (8-shard `HotRaw`)** | External synchrony (`output_gate`) | **347.4** | **10.4 / 19.5 / 42.4** | **0.11 / 0.63 / 0.88** |
| LMDB / `heed` (8-thread) | `NO_SYNC` (async) | 245.6 | 18.5 / 1,684.7 / 3,373.4 | 0.46 / 1.65 / 4.70 |
| SQLite WAL (8-conn) | `sync=NORMAL` (async WAL) | 69.2 | 17.7 / 3,075.8 / 78,584.4 | 1.49 / 10.82 / 39.87 |
| Kiban v2 (`SharedKiban`) | Per-op `fdatasync` (group commit) | 7.4 | 1,475.8 / 4,287.3 / 5,842.6 | 730.22 / 4,084.76 / 33,946.09 |
| SQLite WAL (8-conn) | `sync=FULL` (per-op `fdatasync`) | 5.4 | 672.9 / 2,498.6 / 1,130,818.8 | 1.54 / 8.53 / 24.39 |
| LMDB / `heed` (8-thread) | `SYNC` (per-op `fdatasync`) | 3.7 | 1,294.2 / 68,184.8 / 107,755.4 | 0.84 / 3.35 / 8.21 |

### W7 — True Cold `> 4× LLC` Scale (`N = 500,000`, `5,000` Agents, `159.3 MB` Raw `> 25.2 MB` / `24 MiB` LLC)
50,000 random verified queries per workload; W7 latencies for `KibanOmega` are measured on hot-raw records prior to `compact()` (cold-compacted rANS reads drop from `1.07 µs` uncached to **`0.07 µs` p50** under the F3.1 SIEVE cache), after which `compact()` shrinks cold disk to **`162.5 MB`** (including WAL framing, `decay_meta`, indexes, and `GF(2^8)` parity). Peak RSS (`VmHWM`, in `MiB`) is measured in isolated per-engine subprocesses — dropping **`100.5 MiB`** (`350.3 → 249.8 MiB`) after F1.1 flat `MintedMeta`.

| Engine | W7-ID p50/99/999 (µs) | W7-Rec p50/99/999 (µs) | W7-Dec p50/99/999 (µs) | Peak RSS (MiB) | Disk MB (Post-`compact()`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **KibanOmega (`HotRawColdRans`)** | **0.36 / 0.51 / 0.65** | **0.38 / 0.57 / 0.68** | **0.06 / 0.24 / 0.34** | 249.8 | 286.6 (**162.5**) |
| LMDB / `heed` (2 GiB map) | 0.61 / 2.12 / 3.94 | 0.56 / 0.89 / 2.09 | 0.61 / 0.92 / 1.52 | 457.5 | 232.8 |
| SQLite WAL (`mmap=512 MiB`) | 1.10 / 4.53 / 8.43 | 1.26 / 1.71 / 4.09 | 1.37 / 1.93 / 4.24 | **210.4** | 410.3 |
| Kiban v2 (`agent_memory`) | 0.89 / 1.55 / 2.92 | 2.29 / 3.10 / 5.85 | 2.25 / 3.05 / 5.65 | 921.7 | 203.8 |

---

## Low-Level Primitives & Data Structure Microbenchmarks

**Command:** `cargo bench --bench micro_primitives`
All benchmarks compiled with `--release` (`opt-level = 3, lto = "thin"`), 100% result/payload verified.

### Zero-UB `AtomicSeqlock` + Zero-Copy Reads (200,000 queries)
| Operation | Baseline (`Vec` / `RwLock`) | Zero-Alloc / `AtomicSeqlock` | Speedup |
| --- | ---: | ---: | ---: |
| `top_important` vs `top_important_into` | 29.4 ns/op | **16.7 ns/op** | **1.76×** |
| `recent_for_agent` vs `recent_for_agent_into` | 47.3 ns/op | **42.7 ns/op** | **1.11×** |
| `get_id` vs `get_id_with` (zero-copy) | 27.1 ns/op | **22.5 ns/op** | **1.20×** |

### F2.1 — Tropical Geometry Kinetic Multi-`λ` Decay vs Bucketed-`λ` (16 buckets) vs Naive `O(N)`
Continuous heterogeneous half-lives spanning `10 min` to `1 year`; 100% exactness verified against `brute_force_top_k`.
| `N` Memories | Tropical Build | Naive `O(N)` | Bucketed-16 (`DecayTopK<10>`) | **Exact Tropical Kinetic Top-10** | Speedup vs Naive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.13 ms | 25.91 µs | 0.88 µs (90.0% recall) | **0.29 µs (100% exact)** | **88.2×** |
| 10,000 | 1.77 ms | 355.74 µs | 0.85 µs (95.0% recall) | **0.32 µs (100% exact)** | **1,122.3×** |
| 100,000 | 19.37 ms | 6,297.45 µs | 0.88 µs (98.5% recall) | **0.32 µs (100% exact)** | **19,833.5×** |

### F2.2 — Rateless IBLT (SIGCOMM '24) vs `GF(2^64)` Syndrome vs `BTreeSet` (`N = 100,000`)
| Diff `d` | Rateless IBLT Symbols (`× d`) | **Rateless IBLT Decode** | `GF(2^64)` Syndrome Decode | `BTreeSet` Full Scan |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 5 (`1.00× d`) | **1.6 µs** | 560.1 µs | 296.8 µs |
| 20 | 24 (`1.20× d`) | **6.6 µs** | 6,194.1 µs | 293.5 µs |
| 100 | 133 (`1.33× d`) | **24.8 µs** | N/A (`d > 64`) | 305.3 µs |
| 1,000 | 1,355 (`1.35× d`, 32.5 KiB wire) | **310.9 µs** | N/A (`d > 64`) | 317.5 µs |

### F2.3 — BMI2 `PEXT` + AVX2 `FusionIndex` vs Eytzinger B4 vs Binary Search (`N = 4,000,000` cold)
| Structure | p50 (ns) | p99 (ns) | p999 (ns) | Notes |
| --- | ---: | ---: | ---: | --- |
| Binary Search (`partition_point`) | **349** | 734 | 911 | Branch mispredictions inflate tail |
| Eytzinger B4 | 355 | 591 | **781** | Best p999 on 24 MiB LLC |
| **FusionIndex (`BMI2 PEXT` + AVX2)** | 394 | **585** | 829 | Height 6 (`266,669` nodes); beats Binary Search p99 by 20%, trails Eytzinger slightly on p50 (honest mixed result) |

### F2.4a (`BinaryFuse8` vs `BlockedBloom`) & F2.4b (`PtrHash` vs `HashMap`) (`N = 1,000,000`)
| Structure | Space (bits/key) | FPR / Build | Lookup Latency | Throughput |
| --- | ---: | ---: | ---: | ---: |
| **`BinaryFuse8` (Graf & Lemire '22)** | **9.044** | **0.387%** | **3.0 ns/op** | **333 M/s** (3.03× faster, 33.9× lower FPR than Bloom) |
| `BlockedBloom` | 10.000 | 13.127% | 9.1 ns/op | 110 M/s |
| **`PtrHash` (SEA '25 MPHF)** | **3.115** | 105.5 ms build | **17.6 ns/op** | **56.78 M q/s** (3.74× faster, 61.6× smaller than `HashMap`) |
| `std::collections::HashMap` | ~192.0 | — | 65.9 ns/op | 15.18 M q/s |

### F3.1 — SIEVE (NSDI '24) Cold-Read Decompression Cache over rANS Arenas (Zipfian `s = 1.05`)
| Configuration (10,000 compacted rANS records, 50,000 Zipfian reads) | p50 (µs) | p99 (µs) | p999 (µs) |
| --- | ---: | ---: | ---: |
| Uncached Cold rANS (`sieve_cache_bytes = 0`) | 1.07 | **1.40** | 2.85 |
| **SIEVE Cache (`sieve_cache_bytes = 32 MiB`)** | **0.07** (**15.3× faster**) | 1.55 | **2.17** |

### F3.2 — Linux `io_uring` Fixed-Buffer WAL Backend (`SqPollFixedBuffers`) vs `FileBackend` (Real NVMe)
| Backend (Real WD PC SN740 NVMe + `dm-crypt` + `btrfs`) | 4 KiB + `fdatasync` p50 / p99 / p999 (µs) | 64 KiB Batch + `fdatasync` |
| --- | ---: | ---: |
| `FileBackend` (`pwrite` + `fdatasync`, default) | **508.1** / 3,013.3 / 4,533.4 | **97.0 MB/s** (644.4 µs/batch) |
| `IoUringBackend` (`SqPollFixedBuffers`) | 575.4 / **2,451.1** / **3,141.7** | 74.5 MB/s (838.5 µs/batch) |

*Honest F3.2 takeaway:* On single-lane synchronous `write + fdatasync` over `dm-crypt + btrfs`, NVMe media flush (~500+ µs) dominates syscall savings (~1 µs), so `IoUringBackend` tightens `p99`/`p999` tail latency (`-19%` / `-31%`) while trailing `FileBackend` slightly on `p50` and single-lane 64 KiB batch throughput. `FileBackend` remains default; `IoUringBackend` is available opt-in for Linux `SQPOLL` / tail-latency deployments.

### Deterministic Crash-Simulation Scope & Reproduction
All 22,000 crash & torn-sector seeds run under our **deterministic volatile-device simulator** (`src/sim/`; physical power-cut / `dm-flakey` validation is planned future work):
```bash
cargo test --release crash_simulator_10k_seeds_external_synchrony_and_crystals
cargo test --release crash_simulator_10k_seeds_cross_lane_causal_taint
cargo test --release gf256_parity_heals_durable_torn_sectors_1k_seeds
cargo test --release e2e_1k_seeds_unified_kiban_omega_crash_healing_and_lthash
```

---

## Cognitive Retrieval Suite (Phases V1–V4)

### V1 — TurboQuant + QJL (ICLR '26) + Extended RaBitQ (SIGMOD '25) (`N = 100,000`, `> 4× LLC` Cold)
**Command:** `cargo bench --bench v1_turboquant`
Zero-training, 100% online FWHT + analytical Lloyd-Max scalar quantization + 1-bit QJL/RaBitQ unbiased residual sketch + AVX2 `VPSHUFB` 32-vector FastScan.

#### `d = 384` (`146.5 MiB` raw `f32` `> 24 MiB` LLC)
| Method | Bytes/Vec | Compression | `|Bias|` | RMSE | Raw Recall@10 | Top-64 Rerank@10 | p50 / p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact `f32` Brute-Force (AVX2) | 1,536.0 | 1.0× | 0.00000 | 0.0000 | 100.00% | 100.00% | 6,770 / 7,016 |
| Naive Binary (1b, no QJL) | 68.0 | 22.6× | 0.00044 | 0.0281 | 20.80% | 54.10% | **472** / **766** |
| **TurboQuant 1b+QJL (`2 b/dim`)** | 136.0 | **11.3×** | 0.00026 | 0.0201 | 44.90% | 67.30% | 568 / 905 |
| **TurboQuant 2b+QJL (`3 b/dim`, default)** | 200.0 | **7.7×** | 0.00012 | 0.0114 | 66.60% | **98.30%** | **1,310** / 2,348 |
| TurboQuant 3b+QJL (`4 b/dim`, scalar unpack) | 264.0 | 5.8× | **0.00002** | **0.0062** | **79.70%** | **100.00%** | 23,065 / 23,810 |

#### `d = 768` (`293.0 MiB` raw `f32` `> 24 MiB` LLC)
| Method | Bytes/Vec | Compression | `|Bias|` | RMSE | Raw Recall@10 | Top-64 Rerank@10 | p50 / p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact `f32` Brute-Force (AVX2) | 3,072.0 | 1.0× | 0.00000 | 0.0000 | 100.00% | 100.00% | 13,646 / 22,162 |
| Naive Binary (1b, no QJL) | 132.0 | 23.3× | 0.00026 | 0.0201 | 23.00% | 56.10% | **901** / **1,208** |
| **TurboQuant 1b+QJL (`2 b/dim`)** | 264.0 | **11.6×** | 0.00013 | 0.0144 | 45.90% | 68.30% | 1,001 / 1,337 |
| **TurboQuant 2b+QJL (`3 b/dim`, default)** | 392.0 | **7.8×** | 0.00006 | 0.0082 | 67.70% | **98.30%** | **2,347** / 2,590 |
| TurboQuant 3b+QJL (`4 b/dim`, scalar unpack) | 520.0 | 5.9× | **0.00005** | **0.0043** | **80.80%** | **100.00%** | 46,161 / 51,542 |

*Honest V1 trade-off & memory accounting:* `TurboQuantIndex` (`2b+QJL`, `3 b/dim`) alone is `200 B/vec` at `d=384` (`7.7×` smaller) and `392 B/vec` at `d=768` (`7.8×` smaller). Full end-to-end `search + top-64 exact f32 rerank` adds only `12–23 µs` (`1,012 µs` p50 at `d=384` and `2,141 µs` p50 at `d=768` for `N=100k`, `5.96×–6.42×` faster than AVX2 `f32` brute-force at `98.3%` Recall@10). Note that `AgentCognitiveIndex` in `src/cognitive.rs` now uses centered 2-bit `TurboQuantIndex` without Stage-2 QJL (`enable_qjl = false`, since it already rescores candidates against its in-RAM `f16` copy at `2 * dim` bytes/vec) plus exact `f32` embeddings persisted in the WAL; `AgentCognitiveIndex::vector_ram_bytes()` reports the actual `TurboQuantIndex::memory_bytes()` alongside the `f16` rerank store. `3b+QJL` hits `100.0%` Rerank@10 but currently uses scalar 3-bit unpacking (`22–45 ms`).

### V2 — Seismic (SIGIR '24) + HippoRAG-2 PPR (ICML '25) + MUVERA (NeurIPS '24)
**Command:** `cargo bench --bench v2_retrieval`
- **V2.1 Seismic (`N = 100,000` docs over B5 Elias-Fano, sealed in `29.3 ms`):** `979.6 µs` p50 / `1,173.6 µs` p99 vs `1,455.6 µs` / `1,704.0 µs` full BM25 scan (**`64.9%` block skip-rate**, **`1.49×` faster**).
- **V2.2 HippoRAG-2 Sparse PPR (`50,000` nodes / `199,961` edges, 10 iterations):** `2,878.3 µs` p50 / `3,368.6 µs` p99 using flat zero-hash active-frontier buffers (`8.0×` faster than `HashMap`-based PPR).
- **V2.3 MUVERA FDE (`d_out = 1,024`):** Pearson correlation with exact `MaxSim` = **`0.9167`** vs `0.7908` for single mean-pooled vectors.

### V4 — 5-Category `LongMemEval`-Format Cognitive Suite (`tools/longmemeval`)
**Command:** `cargo run --release --manifest-path tools/longmemeval/Cargo.toml -- --ollama-url http://127.0.0.1:11434 --model qwen2.5:3b`
2,640 multi-session agent memories (100 structured queries across 5 categories + 2,500 background session distractors, `d = 384`, identical deterministic embeddings across all 3 engines, real NVMe).
- **Verified Live `qwen2.5:3b` QA + Light-Cone `output_gate()` (20 sampled turns across all 5 categories):**
  - **`output_gate()` pre-satisfied under real LLM inference:** **`20/20 (100.0%)`** (zero foreground durability wait — background WAL flusher always beat real LLM generation).
  - **Live `qwen2.5:3b` QA Accuracy:** **`15/20` strict (`75.0%`) / `16/20` semantic (`80.0%`)**, at **`87.9 µs` p50** storage+retrieval latency and **`0.91 MiB`** index RAM.

| Engine | Extraction (@5) | Multi-Hop (@5) | Temporal (@1) | Know-Update (@1) | Abstention | **Macro@5** | **Macro@10** | p50 / p99 (µs) | Index RAM | Disk (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KibanOmega` Cognitive** | **100.0%** | **85.0%** | **100.0%** | **100.0%** | **100.0%** | **97.0%** | **100.0%** | 96.8 / **261.3** | **0.91 MiB** | 6.50 |
| Exact `f32` + SQLite WAL | 95.0% | 25.0% | 0.0% | 0.0% | 100.0% | 44.0% | 68.0% | 86.6 / 365.0 | 3.87 MiB | **5.18** |
| HNSW (`M=16`) + SQLite WAL | 25.0% | 25.0% | 0.0% | 5.0% | 100.0% | 31.0% | 50.0% | **78.5** / **154.3** | 4.19 MiB | **5.18** |

*Honest V4 notes:* `KibanOmega` Cognitive achieves `97.0%` Macro@5 / `100.0%` Macro@10 using **`4.25×–4.60×` less index RAM** (`0.91 MiB` vs `3.87–4.19 MiB`) and 100% reopen verification, while using slightly more disk (`6.50 MB` vs `5.18 MB`) due to Light-Cone WAL framing and `GF(2^8)` parity stripes.

#### Real 768-dim `nomic-embed-text` + Live `qwen2.5:3b` Pass
**Command:** `cargo run --release --manifest-path tools/longmemeval/Cargo.toml -- --embed-model nomic-embed-text --ollama-url http://127.0.0.1:11434 --model qwen2.5:3b`
Identical 768-dim `nomic-embed-text` embeddings cached on disk and shared across all 3 engines (2,640 docs, 100 queries, real NVMe):
- **Live `qwen2.5:3b` QA Accuracy:** **`19/20` strict (`95.0%`) / `20/20` semantic (`100.0%`)** (sole string-match miss: asked about flight `LX39`, model answered `"Terminal G"`).
- **Live `output_gate()` pre-satisfaction under real `qwen2.5:3b` inference:** **`20/20 (100.0%)`** (zero durability stall).

| Engine (`d = 768`, `nomic-embed-text`) | Extraction | Multi-Hop | Temporal (@1) | Know-Update (@1) | Abstention | **Macro@5** | **Macro@10** | p50 / p99 (µs) | Index RAM | Disk (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KibanOmega` Cognitive** | **100.0%** | **100.0%** | **95.0%** | **100.0%** | 50.0% | **89.0%** | **90.0%** | 170.5 / 582.1 | **1.39 MiB** | 12.99 |
| Exact `f32` + SQLite WAL | **100.0%** | **100.0%** | 90.0% | 20.0% | 50.0% | 72.0% | **90.0%** | 302.7 / 768.7 | 7.73 MiB | **10.34** |
| HNSW (`M=16`) + SQLite WAL | 25.0% | 80.0% | 55.0% | 20.0% | **55.0%** | 47.0% | 63.0% | **116.6** / **161.9** | 8.06 MiB | **10.34** |

---

## "Everyone on the Block" Agent-Memory Showdown (`tools/block_showdown`)

**Command:** `tools/block_showdown/.venv/bin/python tools/block_showdown/run_showdown.py`
Same machine, real NVMe, identical 10,000-record text corpus (`B-W1`–`B-W3`, `B-W5`) and identical cached 768-dim `nomic-embed-text` vectors (`B-W4`, 2,640 docs / 100 queries), 100% payload & reopen verified.

| System | B-W1 Ingest (kops/s) | B-W1 p50/99 (µs) | B-W2 ID p50/99 (µs) | B-W3 Rec/Dec p50 (µs) | B-W4 `nomic` Rec@5 / p50 | B-W5 8-Thread (kops/s) | Disk (MB) | Reopen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KibanOmega` (Python `ctypes`, LC)** | 70.32 | 9.3 / 17.2 | 1.9 / 3.0 | 7.2 / 7.0 | 73.4% / **167 µs** | **80.82** (`p999=1.16 ms`) | 3.02 | 10,000/10,000 |
| `SQLite WAL` (Python, `sync=NORMAL`) | 34.58 | 10.9 / 45.5 | 1.5 / 2.3 | 3.5 / 3.5 | N/A | 5.74 (`p999=631.0 ms`) | 1.91 | 10,000/10,000 |
| `LMDB 3.0` (Python, `NO_SYNC`) | **140.38** | **6.7 / 10.1** | **0.3 / 0.8** | **1.5 / 1.5** | N/A | N/A (single writer) | **1.75** | 10,000/10,000 |
| `ChromaDB 1.5.9` (`PersistentClient`) | 0.10 | 10,471 / 17,638 | 184.1 / 289.2 | N/A | 94.0% / 631 µs | N/A | 11.66 | 2,640/2,640 |
| `Qdrant Local 1.20` (Mem0 backend) | 0.40 | 2,322 / 4,576 | 3.1 / 5.9 | N/A | **100.0%** / 3,639 µs | N/A | 20.73 | 2,640/2,640 |
| `Mem0 OSS 2.2.1` (`qwen2.5:3b`+Qdrant) | 0.00003 | **29,192.7 ms** (`add`) | N/A | N/A | 15,337 µs (`search`) | N/A | 0.01 (5 facts) | — |
| `KibanOmega MCP` (stdio JSON-RPC) | — | 3,884 µs (`remember`+gate) | — | — | — | — | — | — |

**External / Hosted Systems (No Fabricated Numbers):**
- **Supermemory / HydraDB / Zep Cloud:** Hosted cloud APIs with no local embedded mode — skipped transparently when API keys (`SUPERMEMORY_API_KEY`, `HYDRADB_API_KEY`, `ZEP_API_KEY`) are unset.

### Strict Per-Write `fsync` Head-to-Head: `KibanOmega` (Durable Ack) vs. `HelixDB 2.3.5` (Idle CPU)
**Command:** `tools/block_showdown/.venv/bin/python tools/block_showdown/run_showdown.py --only kiban_durable,helix`
Idle machine (~89% CPU idle), real WD PC SN740 NVMe + `dm-crypt` + `btrfs`. Every write in both engines is durably flushed to disk before acknowledgement (`KibanOmega` uses leader-follower group commit, off-path parity sync, and alternating two-slot frame packing; verified by 3,000-seed mid-rewrite crash sweeps and 180/180 8-thread reopen stress runs).

| System (Strict Per-Write `fsync`) | B-W1 Ingest (kops/s) | B-W1 p50 / p99 (µs) | B-W2 ID p50 / p99 (µs) | B-W3 Rec/Dec p50 (µs) | B-W5 8-Thread (kops/s) | B-W5 Write p99 / p999 (µs) | Disk (MB) | Reopen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`KibanOmega` (Python `ctypes`, durable ack)** | **1.18** (`11.8×`) | **859.1 / 1,691.4** | **2.0 / 3.3** | **7.0 / 6.9** | **26.84** (`21.8×`) | **18,874.7 / 19,909.3** | **4.89** (`5.8×` smaller) | 10,000/10,000 |
| `HelixDB 2.3.5` (HTTP loopback, LMDB `sync`) | 0.10 | 4,126.1 / 158,686.2 | 100.3 / 732.8 | 238.2 / N/A | 1.23 | 101,592.9 / 114,591.2 | 28.57 | 10,000/10,000 |

*(HelixDB HTTP loopback transport floor (`Noop`): `81.4 µs` p50 / `549.0 µs` p99. Raw NVMe single-file `fdatasync` floor on this host: `~600 µs`.)*

---

## Finding what changed (`tools/templama/run_changes.py`)

**Command:** `python tools/templama/run_changes.py --split test`

[TempLAMA](https://github.com/google-research/language/tree/master/language/templama) has facts from Wikidata with their value in every year from 2010 to 2020. We store one memory per fact and year, and ask for the changes: who joined or left O, when did S change, and what changed in two given years. An answer is a pair, the version before and the one after, and it counts if the object really changed. The facts and changes are real. The wordings (four per relation, so that an unchanged fact is said in other words from year to year) and the questions are templates from the script.

The held-out subjects have 13,850 memories, 12,334 pairs of neighbouring versions and 2,300 real changes. MRR over the first 10 answers, `nomic-embed-text`:

| | joined (250) | left (250) | when did S change (250) | in two years (45) | p50 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `search_cognitive`, all versions | 0.753 | 0.041 | 0.478 | 0.281 | 1.06 / 2.20 ms |
| the same, and the caller walks to the next versions | 0.723 | 0.459 | 0.487 | 0.333 | 1.29 / 2.46 ms |
| `search_cognitive_changes` | 0.744 | **0.744** | **0.938** | **0.818** | **0.68 / 0.93 ms** |

The first two get 200 hits per question, the last one 50, which is part of why it is faster. With 95% intervals from resampling the questions, it is ahead of the better of the other two by 0.286 [0.237, 0.334], 0.450 [0.406, 0.495] and 0.485 [0.372, 0.589]. On "who joined" there is no difference.

What does it: how far the embedding moved tells real changes from other wordings (AUC 0.986, against 0.850 for the share of different words). The direction in which it moved did not help. An index of all these differences, ranked by their direction or by both sides, was worse than the hybrid search over the versions, so there is none. All of this was measured with one embedding model.

## Salesforce HERB Enterprise Retrieval Benchmark (`tools/herb/run_herb.py`)

**Command:** `tools/block_showdown/.venv/bin/python tools/herb/run_herb.py`
Real Salesforce HERB benchmark (`arXiv:2506.23139`): **30 enterprise products**, **38,600 workplace artifacts** (Slack threads, PRs & code reviews, meeting transcripts, meeting chats, docs, URLs), **41,315 chunks**, and **815 answerable questions** (`product_rag` setting). All three arms use identical chunks and identical cached `nomic-embed-text` embeddings; **24 of 30 products are held out untouched** (zero tuning).

The tables are from before words were matched by their stems. The README has the later numbers.

### 24 Held-Out Test Products (Zero Tuning, Zero External Metadata, Pure Engine Defaults)
| Arm | `cite@10` | `cover@10` | `cite@20` | `cover@20` | `cite@50` | `cover@50` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector RAG (exact `f32` cosine) | 5.1% | 25.2% | 8.7% | 33.1% | 16.9% | 42.6% |
| Hybrid RAG (exact `f32` + BM25 RRF) | 6.7% | 27.9% | 11.2% | 41.2% | 20.1% | 55.2% |
| **`KibanOmega` Cognitive (3-way RRF, `entities=[]`: 2-bit TurboQuant + Seismic + HippoRAG-2 PPR)** | **7.0%** | **30.4%** | **12.4%** | **43.3%** | **22.6%** | **57.7%** |

### All 30 Products (815 Answerable Questions)
| Arm | `cite@10` | `cover@10` | `cite@20` | `cover@20` | `cite@50` | `cover@50` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector RAG (exact `f32` cosine) | 5.3% | 26.0% | 9.0% | 34.0% | 17.2% | 44.1% |
| Hybrid RAG (exact `f32` + BM25 RRF) | 7.0% | 28.7% | 11.5% | 42.2% | 20.6% | 56.2% |
| **`KibanOmega` Cognitive (3-way RRF, `entities=[]`)** | **7.4%** | **31.0%** | **12.9%** | **44.8%** | **23.1%** | **58.5%** |

*Honest HERB notes:* All three arms receive byte-for-byte identical raw text chunks and identical cached `nomic-embed-text` embeddings (`entities=[]`, zero external workspace metadata, pure engine defaults). Switching `AgentCognitiveIndex` from linear `/max` normalization to scale-invariant 3-way Reciprocal Rank Fusion (`k = 60`, matching `Hybrid RAG`'s `rrf_k = 60`) prevented flat cosine bands from drowning out power-law HippoRAG-2 PPR hop scores. On the 24 held-out products, `KibanOmega` beats exact `f32` Vector RAG by `+15.1` pts on `cover@50` (`+42.5%` relative `cite@20`) and beats exact `f32` + BM25 Hybrid RAG by `+2.5` pts on `cover@10` and `cover@50`, `+2.1` pts on `cover@20`, and `+12.4%` relative on `cite@50` — using `TurboQuant 2b+QJL` (`392 B/vec` quantized index + `1,536 B/vec` `f16` exact rerank store = `1,928 B/vec` combined, `1.59×` smaller than `f32`). For `company` set-valued questions (`n = 101` held-out), literal company-name string matching scores `0.0%` across all three arms because HERB artifacts reference `CUST-XXXX` IDs rather than company names.

*Honest Block Showdown takeaways:*
- **Correction:** the ingest and `B-W4` columns above are not like for like. `KibanOmega` stored text only there, while `ChromaDB` and `Qdrant Local` also stored a vector, and its search ranked by the entity graph and age too, which costs agreement with a pure vector ranking (`73.4%`). [`memories.py`](tools/block_showdown/memories.py) gives everyone the same text and vectors, stored one at a time, and searches by vector only. Median of 3 runs in turns:

| System | Add p50 | Adds/s | Search p50 | Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| `KibanOmega` | 88 µs | **7,801** | 762 µs | **100.0%** |
| `KibanOmega`, `output_gate` after each add | 730 µs | 1,063 | 769 µs | **100.0%** |
| `ChromaDB 1.5.9` | 10,529 µs | 95 | **584 µs** | 93.2% |
| `Qdrant Local 1.20` | 2,500 µs | 379 | 3,489 µs | **100.0%** |

- `Mem0 OSS 2.2.1` runs synchronous LLM fact-extraction inside `add()` (`29.2 s/write` on local `qwen2.5:3b`) and `15.3 ms` `search()`, illustrating why separating the storage engine (`KibanOmega`, `9.3 µs` write / `167 µs` search) from asynchronous LLM extraction is essential for real-time agent fleets.

### Ordered put_key lock scope (Core Ultra 9 185H)

Run `python3 tools/lock-scope.py > docs/lock-scope.csv` from the repo root.
The control moves the aux lock after WAL insertion in a temporary build.
Both paths refresh existing transport slots. Only use the control for timing.
Each thread owns disjoint keys on one lane. Eight lanes configured, simulated
backend, buffered writes, no concurrent compaction or disk sync. Each trial
times 32,768 writes of 64 bytes and verifies all final live values afterward.
Overwrites cycle through 2,048 pre-indexed keys. Round 0 warms up. Rounds 1–6
alternate order. Columns report medians across rounds, including the median
of per-round p99s. Change is the ratio of median throughputs minus one.

| Work | Writers | Narrow ops/s | Current ops/s | Change | Narrow p99 µs | Current p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| insert | 1 | 120791 | 123079 | 1.9% | 12.3 | 11.6 |
| insert | 2 | 113046 | 106548 | -5.7% | 253.2 | 109.7 |
| insert | 4 | 94202 | 95999 | 1.9% | 656.2 | 778.2 |
| insert | 8 | 76244 | 86922 | 14.0% | 1386.2 | 1957.5 |
| overwrite | 1 | 124008 | 122192 | -1.5% | 11.4 | 11.5 |
| overwrite | 2 | 111571 | 113188 | 1.4% | 361.3 | 227.1 |
| overwrite | 4 | 89834 | 95303 | 6.1% | 782.4 | 790.9 |
| overwrite | 8 | 76650 | 86218 | 12.5% | 1620.8 | 2148.2 |

At eight writers the current scope won throughput in every pair while
median p99 rose for both workloads. Both versions scaled down as writers
increased. These data do not measure durable commits or same-key races.

### Sharded ordered writes and PCLMUL power sums

The control is the preceding wide-lock implementation with transport slot
refresh. Both binaries ran the same release example on a Core Ultra 9 185H.
Eight lanes, one lane per writer, disjoint keys, 64-byte values, 32,768
operations per trial. One warmup round, six measured rounds alternating
order (3,932,160 measured puts). Median ops/s and median of per-run p99s.
Other local work including builds overlapped some trials. See
[all samples](docs/ordered-scaling.csv) for variability.

| Work | Threads | Control/s | Sharded/s | Ratio | Control p99 µs | Sharded p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| insert | 1 | 103033 | 694018 | 6.74× | 14.43 | 4.22 |
| insert | 2 | 92373 | 1081294 | 11.71× | 18.51 | 4.94 |
| insert | 4 | 88270 | 1557087 | 17.64× | 22.51 | 8.37 |
| insert | 8 | 80715 | 2135454 | 26.46× | 29.18 | 14.22 |
| overwrite | 1 | 110388 | 1051627 | 9.53× | 12.30 | 2.68 |
| overwrite | 2 | 105954 | 1477293 | 13.94× | 22.54 | 3.58 |
| overwrite | 4 | 100765 | 2069578 | 20.54× | 129.06 | 4.83 |
| overwrite | 8 | 93517 | 3054473 | 32.66× | 1678.08 | 9.14 |
| file256 | 1 | 62575 | 128762 | 2.06× | 22.65 | 6.53 |
| file256 | 8 | 73038 | 439403 | 6.02× | 1715.75 | 12.64 |

Insert and overwrite use the simulated backend without a sync in the timed
loop. Overwrite cycles over 2,048 indexed keys. File256 uses the real file
backend on Btrfs with parity enabled, no background flusher and an explicit
lane flush and sync every 256 puts. Every final live value was verified,
including a full reopen check for each file trial. Timing excludes verification
and reopening. Fewer than 1% of file operations perform the sync, so their
p99 cannot describe durable acknowledgement latency. The eight-writer
file runs ranged from 303,190 to 706,682 writes/s.

The table measures the combined changes. Snapshot membership now tracks
distinct keys, so overwrites skip the redundant toggle. A subsequent
replay-only prefix count fix was checked separately with file256 and the
test suite. No concurrent compaction or same-key contention in this table.

Build with `cargo build --release --example ordered_scaling`. Run
`python3 tools/ordered_scaling.py > samples.csv` or pass the path to
the previous build of the same example as the first argument for A/B.
The older lock-scope runner now compares lock placements within each shard.

### Sustained file-backed mixed workloads with concurrent compaction

Eight lanes on Btrfs, parity and compression enabled, dedup off, explicit
lane sync every 256 writes and a final barrier per epoch. Throughput includes
the full compaction pauses. Each row is a single paired trial with deterministic
per-worker operations on disjoint keys and compressible synthetic values.

| Resident keys | Value | Read/write | Previous ops/s | Optimized ops/s | Ratio | 32-key batch p50 before → after |
|---:|---:|---:|---:|---:|---:|---:|
| 2,000,000 | 64 B | 90/10 | 339,615 | 774,555 | 2.28× | 14.46 → 7.02 µs |
| 131,072 | 512 B | 80/20 | 375,056 | 796,253 | 2.12× | 10.13 → 7.89 µs |
| 32,768 | 4 KiB | 70/30 | 101,796 | 215,699 | 2.12× | 19.28 → 16.84 µs |

At 512 B the 256-key batch median regressed from 53.17 to 64.66 µs,
even with the original grouped path retained above 64 requests. Peak process
RSS in the two-million-key short trial rose from 3.01 to 3.45 GiB.
The separate 24-epoch soak sustained 755,279 ops/s for 66.640 s
(45,296,752 reads and 5,034,896 writes). Read p99 was 9.546 µs,
buffered put p99 16.909 µs, and explicit lane sync p99 23.671 ms.
The slowest read and put each waited 2.264 s. Compaction still holds
all ordered locks. The earlier soak with concurrent build activity recorded
a 6.11 s worst read and 552,870 ops/s. Both recovered all two million keys.

[Reproduction, limitations and raw results](docs/sustained/README.md)

---

## Hyperbolic Search via Polar Haversine + Adaptive Cones (`MobiusConeIndex`)

**Command:** `cargo bench --bench mobius_cones -- <shape> <dimension> <count> <radii>`
**Protocol:** Single core, `k = 10`, 200 held-out queries, recall against exact `f64` Polar Haversine ground truth, median latency (`p50 µs`). Controls all 5 factors independently: distance formula/precision (naive `f32` Lorentz vs pure `f32` Haversine), exact cone pruning without quantization (`HyperbolicConeIndex`), global 2-bit quantization, unboosted oracle cones, and `MobiusConeIndex` (Polar Haversine adaptive local residuals `w_x = (u_x - c_hat) * max(sinh(r_c), 1)`, 2-bit FastScan + 64 `f16` local reranks).

| Workload | Points | Exact `f32` Haversine brute | Exact `f32` Cone B&B (`HyperbolicConeIndex`) | Global 2-bit (`rerank=0`) | `MobiusConeIndex` (2-bit + `f16`, `r=64`) | vs `f32` Cone / vs brute |
|---|---:|---:|---:|---:|---:|---:|
| Separate clouds (`r = 2`) | 8,000 × 128 | 100.0% / 228.9 µs | 100.0% / 20.6 µs | 12.2% / 47.6 µs | **100.0% / 6.9 µs** | 3.0× / 33.4× |
| Separate clouds (`r = 12`) | 8,000 × 128 | 99.5% / 261.8 µs | 99.7% / 20.9 µs | 15.3% / 43.2 µs | **100.0% / 6.9 µs** | 3.0× / 37.8× |
| Separate clouds (`r = 22`) | 8,000 × 128 | 3.6% / 254.4 µs | 4.5% / 19.3 µs | 15.4% / 45.1 µs | **100.0% / 6.1 µs** | *(f32 blind)* / 41.4× |
| Sala/Sarkar tree (`r ∈ [0, 9.4]`) | 8,000 × 128 | 100.0% / 274.8 µs | 100.0% / 163.7 µs | 10.7% / 39.0 µs | **99.5% / 25.9 µs** *(100.0% @ r=128)* | 6.3× / 10.6× |
| No clouds (`flat`, `r ∈ [0, 12]`) | 8,000 × 128 | 100.0% / 269.3 µs | – | 78.2% / 42.7 µs | **93.8% / 65.4 µs** *(99.3% @ r=128)* | – / 4.1× |
| Separate clouds (`r = 12`) | 100,000 × 128 | 99.8% / 3,781 µs | 99.7% / 89.7 µs | 11.7% / 471.8 µs | **100.0% / 19.4 µs** | **4.6× / 195×** |
| Separate clouds (`r = 22`) | 100,000 × 128 | 4.0% / 3,637 µs | 5.1% / 84.9 µs | 11.6% / 495.8 µs | **100.0% / 18.7 µs** | *(f32 blind)* / **584× vs f64** |
| Overlapping clouds (`r = 12.4–13.4`) | 100,000 × 128 | 99.3% / 3,905 µs | 99.1% / 555.5 µs | 6.3% / 454.9 µs | **100.0% / 33.8 µs** | **16.4× / 116×** |
| No clouds (`flat`, `r ∈ [0, 12]`) | 100,000 × 128 | 100.0% / 3,585 µs | – | 69.8% / 460.0 µs | **83.5% / 728 µs** *(92.4% @ r=128)* | – / 4.9× |

What each controlled factor actually buys:

- **Distance formula (Polar Haversine vs naive Minkowski `q_0 x_0 - <q, x>`):** Naive `f32` Minkowski collapses to `0.6–0.7%` recall at `r = 12` due to `O(exp(2r))` subtraction, and naive `f64` Minkowski collapses past `r = 16`. Evaluating the non-negative Hyperbolic Haversine `sinh^2(d/2) = sinh^2((r_q - r_x)/2) + (sinh(r_q) sinh(r_x) / 4) * ||u_q - u_x||^2` cuts conditioning to `O(exp(r))`, keeping pure `f32` exact (`99.5–99.8%`) at `r = 12` and extending `f64` past `r = 30`.
- **Cone pruning alone (no quantization):** `HyperbolicConeIndex` with `f32` Haversine + `O(1)` radial pruning delivers **12.5–42.2×** speedup over `f32` brute force at `99.7%` recall (`r = 12`), without any local frames.
- **Adaptive local residual frames (`w_x = (u_x - c_hat) * max(sinh(r_c), 1)`):** Strictly required for 2–4 bit quantization at deep radii — global 2-bit fails even with Polar Haversine (`11.7–19.5%` recall at `r = 12`) because a unit hyperbolic step spans `Delta theta ~ 2 exp(-r)`. Local adaptive residuals restore `80%` (2-bit alone), `93.8%` (4-bit alone), and `100.0%` (2-bit + `f16` rerank), adding **3.0–16.4×** more speed on top of exact `f32` cone pruning (`19.4 µs` vs `89.7 µs` at 100K) and keeping `100.0%` recall at `r = 22` where both `f32` Haversine (`4.0%`) and `f64` Lorentz boosts (`2.8%`) fail.
- **Memory:** `329 B/vec` for `128`-dim (`2-bit + local f16`), `93 B/vec` with `with_store_exact(false)` (`2-bit + 1-bit QJL`, `88.7%` recall), `126 B/vec` for `4-bit` (`93.8%` recall), vs `516 B/vec` (`f32`) and `1,032 B/vec` (`f64`).
- **Known limits:** On very large multi-depth trees (100K nodes spanning `r ∈ [0, 12.5]`) with default auto cone cap (`32` top-level cones), each cone holds ~3K nodes and `rerank=64` drops to `51.6%` (`73.0%` @ `rerank=128`); pass an explicit `with_num_cones(...)` or higher `rerank_candidates` for huge trees. On unclusterable `flat` data, no cones are pruned (`1` cone, `4.1–4.9×` faster than `f32` brute force).

### Through the database

**Command:** `cargo bench --bench hyperbolic_db -- <shape> <dimension> <count> <radii>`
**Protocol:** `put_memory_cognitive_hyperbolic` and `search_cognitive_hyperbolic` of a `KibanOmega` on tmpfs, one P-core, k = 10, 200 new points as queries, recall against an `f64` ground truth, median time per search. "Before" is the same benchmark on the commit before, where the database used `HyperbolicIndex`. All data is synthetic.

| Data | Radius | Before: recall / us | Now: recall / us | Faster | Now, after a reopen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clouds of 500, 20,000 x 128 | 4 | 19.8% / 115 | 100% / 6.7 | 17x | 100% / 5.9 |
| Clouds of 500, 100,000 x 128 | 4 | 20.0% / 807 | 100% / 17 | 47x | 100% / 9.7 |
| Clouds of 500, 100,000 x 128 | 10 | 1.8% / 795 | 100% / 16 | 51x | 100% / 9.2 |
| The same, one cloud after the other | 10 | 2.1% / 623 | 100% / 9.2 | 68x | 100% / 9.2 |
| Clouds of 500, 50,000 x 768 | 4 | 24.1% / 1,382 | 100% / 42 | 33x | 100% / 28 |
| Clouds of 500, 50,000 x 768 | 10 | 2.0% / 1,257 | 100% / 40 | 32x | 100% / 31 |
| No clouds at all, 100,000 x 128 | 0–12 | 96.3% / 818 | 98.3% / 227 | 3.6x | 98.1% / 228 |

Before, a reopened store found nothing: the radii were not on disk. From Python, 20,000 x 128 at radius 10 went from 2.1% in 130 us to 100% in 15 us.

What it costs:

- **A write now and then takes long.** Whenever the index has doubled, one write sorts all of it anew: 0.75 s at 65,536 x 128, 1 s at 32,768 x 768. Searches and other writes go on meanwhile. The median write is no slower.
- **A reopen takes longer,** because it now builds the index: 1.4 s instead of 0.7 s for 100,000 x 128, and 3.1 s instead of 1.1 s for 50,000 x 768.
- **A band with 1% of the radii is up to 1.8x slower at radius 4** (57 us instead of 40 for 100,000 x 128, 89 instead of 63 for 50,000 x 768), as it is now compared in `f64`. At radius 10 it used to find nothing. Half of the radii: 20 us instead of 1,122, and 100% instead of 20%.
- **Bands of about 5% have a long tail:** 17 us in the median, but 517 us for one search in a hundred, whose own cloud has nothing in the band.
- **Memory:** the peak of the whole benchmark went from 1,063 to 1,154 MB for 100,000 x 128, and from 2,077 to 2,343 MB for 50,000 x 768.

---

## One store shared by eight workers, against SQLite

**Setup:** The benchmark of the `t3code` branch `bench/kiban-omega-vs-sqlite`. Node 26 calls kiban-omega through Koffi. SQLite 3.54 runs in WAL mode with `synchronous=NORMAL`, FTS5 and a brute-force dot product in C. 100,000 memories with 384-dimensional embeddings. Two workers write, together 120 times a second, and six search as fast as they can. Every search uses the embedding and one word of a stored memory and counts as a miss unless that memory comes first. "Before" is `ba42bfd`. Laptop as above, btrfs on dm-crypt, medians of 3 alternating rounds with the range of the p50.

| | SQLite | before | now, `Full` | now, `Normal` | now, `Normal` and `low_memory` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Search p50 | 77.99 ms (76.7 to 86.2) | 2.70 ms (2.66 to 3.04) | 0.549 ms (0.544 to 0.573) | 0.547 ms (0.546 to 0.557) | 0.613 ms (0.601 to 0.613) |
| Search p99 | 98.7 ms | 6.04 ms | 1.37 ms | 1.35 ms | 1.44 ms |
| Write p50 | 0.288 ms (0.284 to 0.309) | 2.62 ms (2.57 to 2.81) | 1.25 ms (1.15 to 1.33) | 0.116 ms (0.114 to 0.117) | 0.130 ms (0.130 to 0.136) |
| Write p99 | 1.59 ms | 4.40 ms | 2.76 ms | 0.27 ms | 0.66 ms |
| Reads and writes per second | 189 | 2,142 | 10,281 | 10,256 | 9,181 |
| Peak RSS of the Node process | 289.7 MiB | 738.7 MiB | 543.7 MiB | 543.8 MiB | 285.4 MiB |
| Files on disk | 235 MiB | 199 MiB | 199 MiB | 199 MiB | 199 MiB, and 250 MiB while open |
| Misses | 0 of 668 | 20 of 17,434 | 0 of 90,093 | 0 of 91,119 | 0 of 82,307 |
| Confirmed writes found after `SIGKILL` | all 1,077 | all 1,077 | all 1,077 | all 1,077 | all 1,077 |

About 200 MiB of the peak is Node itself and the benchmark. The store alone is measured by `cargo run --release --example shared_store -- 100000 5 normal low`, on the same data without Node:

| | before | now | now, `low_memory` |
| --- | ---: | ---: | ---: |
| Peak RSS | 562 MiB | 341 MiB | 88 MiB |
| Peak RSS while opening the store again | 1,278 MiB | 727 MiB | 489 MiB |
| Time to open it again | 1.35 s | 1.29 s | 2.41 s |

What to know about these numbers:

- **All 100,000 are found.** The rounds above are too short to ask for every memory. Longer runs of the example asked for each at least once, with and without `low_memory`, and all came first. Before, about 1 in 1,000 did not. Many memories share the word and tie, the oldest of them came first, and its rank there outweighed the embedding.
- **SQLite compares every embedding.** That is what limits it here, and an index for vectors would make it faster.
- **CPU time limits the searches.** One thread alone needs 0.5 ms for one, so the eight workers do not hold each other up.
- **`Full` waits for the disk.** A sync takes most of its 1.25 ms. `Normal` has the guarantee that SQLite has here.
- **The page cache holds the file of `low_memory`.** RSS does not include it, and neither does it include SQLite's file. The kernel can take that memory back, but searches then have to read from the disk.

# Kiban-Ω (`kiban-omega`) Benchmarks & Hardware Log

## Host Hardware & Toolchain Profile

- **CPU:** Intel(R) Core(TM) Ultra 9 185H (Meteor Lake, 16 physical cores / 22 logical threads, 1 socket)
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

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench phase0_simd`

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

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench a2_a3_crystals`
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

**Command:** `cargo test --release && cargo clippy --all-targets -- -D warnings && cargo bench --bench a4_minted_ids`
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

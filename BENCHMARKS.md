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

### A3: `DecayTopK<10>` vs Naive Rescore + Min-Heap (`score(t) = s0 · exp(-λ(t - t0))`)
All runs verified 100% exact top-10 locator match against naive rescore at future `now = 45 days`.

| N (memories/agent) | Baseline p50 / p99 / p999 | Crystal p50 / p99 / p999 | Speedup (p50) | Write insert p50 / p99 / p999 | Memory / crystal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 4,759 / 6,683 / 21,733 ns | **1 / 2 / 4 ns** | **4,759×** | 31 / 63 / 3,821 ns | 256 B |
| 10,000 | 43,184 / 95,984 / 102,705 ns | **1 / 2 / 5 ns** | **43,184×** | 34 / 42 / 93 ns | 256 B |
| 100,000 | 432,831 / 498,488 / 498,488 ns | **1 / 2 / 4 ns** | **432,831×** | 28 / 34 / 57 ns | 256 B |

### A2: `CrystalRegistry` (6 views: `TopK` recency, `TopK` decay, `MaxBy`, `Count`, `LatestPerField`, `SeenSet`) vs Scratch Recompute (`N = 10,000`)
All 6 views verified 100% identical to scratch rebuild from base data.

| Metric | Baseline (Scratch Recompute) | New (`CrystalRegistry`) | Speedup |
| --- | ---: | ---: | ---: |
| Read all 6 views (p50 / p99 / p999) | 2,044,614 / 2,237,575 / 2,237,575 ns | **16 / 17 / 18 ns** | **127,788×** |
| Write maintenance (all 6 views, p50 / p99 / p999) | — | **561 / 1,030 / 3,006 ns** | — |
| Memory per prefix bundle (all 6 crystals + `OVF=8`) | — | **3,523 B** | — |

### Verification & Notes
- `cargo test --release`: **12/12 passed** (including 10-year `t0` monthly-rebase `f64` precision test, explicit `λ` re-rank test, semilattice axioms, and 350-step random write/overwrite/delete stress test proving the `evicted_watermark` + `OVF=8` underflow recompute fallback, crash recovery rebuild, and snapshot consistency).
- `cargo clippy --all-targets -- -D warnings`: **0 warnings**.
- **Trade-off / finding:** `TopKSummary<K, OVF>` requires tracking an `evicted_watermark` (the maximum score ever truncated or rejected from the `K + OVF` buffer, joined via `max`) so retractions that expose scores `<= evicted_watermark` trigger a clean base recompute; without it, deleting buffered keys and inserting a lower-ranked key can miss previously evicted higher-ranked keys.
- **Optimization opportunity:** Maintaining all 6 crystals per write currently takes 561 ns p50 because `lift()` + `join_assign()` allocates temporary `Vec<TopKItem>` / `Vec<u8>` keys; fast-pathing in-place `insert_item` when updating a single crystal avoids heap allocations.

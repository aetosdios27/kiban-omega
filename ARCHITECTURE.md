# Kiban-Ω (`kiban-omega`) Architecture

Kiban-Ω is a greenfield, embedded, ordered byte-key/byte-value storage engine in Rust (2024 edition, Linux-first) designed around algebraic structures co-designed with x86-64 SIMD silicon.

## Layered Mathematical Architecture

1. **Layer A — Algebraic Concurrency & State (`src/algebra/`)**
   - `JoinSemilattice`: associative, commutative, idempotent merge `(S, ⊔, ⊥)`.
   - `GaloisConnection<Concrete, Abstract>`: enforces `α(c1 ⊔ c2) == α(c1) ⊔ α(c2)` so abstract summaries (key intervals, prefix bitmasks, Bloom summaries) merge purely in the abstract lattice without touching concrete keys.
   - **Exact Semantics:** Native lattice joins eliminate read-modify-write for algebraic value types (`TopKLattice<K>`, counters, sets). Arbitrary opaque byte values use **Last-Write-Wins (LWW)** ordered by lock-free `HlcStamp` (zero global writer gate).
   - `TopKLattice<const K: usize>`: bounded join-semilattice retaining the `K` newest `(HlcStamp, ValueLocator)` entries per prefix in `O(K)` with zero allocation.
   - `HlcStamp(u64)`: lock-free `(hlc_ns << 12) | (core_id & 0x3FF)` strict total order with zero shared atomic sequence counter.
   - `SealedHorizon`: per-core cache-line-padded `AtomicU64` watermarks `W_c` with lock-free global horizon `H = min_c W_c` enabling linearizable snapshots at `t <= H` with zero locks and zero memtable copies.

2. **Layer B — 1D Optimal Transport Index + 64B Transport Pockets (`src/transport/`)** *(Phase 1)*
   - Prefix-chopped 64-bit dyadic embedding `φ(k)` + monotone piecewise linear/spline transport map `F̂(φ(k))` with bounded residual.
   - `#[repr(C, align(64))]` 8-slot Transport Pockets with SIMD fingerprint probe and branchless MVCC visibility.

3. **Layer C — Fast Ribbon Filter / Index Rebuild + Value Manifold (`src/ribbon/`, `src/manifold/`)** *(Phase 2)*
   - Banded `F_2` Ribbon static function rebuilt in parallel (or merged directly into Transport Pockets) during compaction — **no invalid `VPXORD` merge over overlapping band spaces**.
   - Append-only epoch-binned **Value Manifold** so values are written once and never move during index compaction; background live-set relocation uses atomic CAS on 64-bit locators.

4. **Layer D — Multi-Lane `io_uring` Causal-Cut WAL + `GF(2^8)` Torn-Sector Self-Healing (`src/wal/`)** *(Phase 3)*
   - Per-core WAL lanes eliminate leader-handoff contention (durable `sync()` still pays parallel per-lane `fdatasync` latency).
   - `O(lanes)` causal-cut crash recovery folding valid frames via `⊔`.
   - `GF(2^8)` parity stripes scoped strictly to **torn-sector self-healing during crash recovery** (GFNI / AVX2 / scalar differential kernels). Multi-device tail-latency dodging is out of scope for single-NVMe FTL setups.

5. **Layer E — Algebraic Integrity, Diffing, Compression & Governor (`src/integrity/`, `src/bwt/`, `src/governor/`)**
   - `LtHash` over `(Z / 2^16 Z)^1024` (2 KB 64-byte-aligned digest) computed and verified at **flush, compaction, and checkpoint boundaries** (`H(in_1) + H(in_2) - H(overwritten) == H(out)`), kept off the hot foreground `put()` path *(Phase 0 + Phase 2)*.
   - `GF(2^64)` Berlekamp-Massey power-sum syndrome snapshot diffing, optional BWT + Wavelet Matrix cold tier, and Entropic Mirror Descent governor *(Phase 4)*.

6. **Layer F — Coroutine Prefetch Pipelining (`src/exec/`)** *(Phase 1)*
   - 16-way zero-allocation stackless 3-stage prefetch state machine.

7. **Pocket L0 Tier (`src/db/hot.rs`, `src/db/tiered.rs`, `crates/kiban-pocket/`)** *(optional)*
   - A lock-free hash table with its own epoch journal takes byte-key writes and deletes, and drains into the ordered index and the WAL within a memory budget. See [docs/pocket-l0.md](docs/pocket-l0.md).

## SIMD Differential Equivalence Policy

Every SIMD kernel in `src/simd/` has:
- A 100% bit-identical portable scalar reference implementation.
- Runtime CPU feature dispatch (`is_x86_feature_detected!`) selecting the highest-tier kernel supported by the host (`AVX-512` → `AVX2+GFNI` → `AVX2` → `Scalar`).
- Property tests verifying exact bit-for-bit equivalence across all compiled tiers on random, boundary, and adversarial inputs.

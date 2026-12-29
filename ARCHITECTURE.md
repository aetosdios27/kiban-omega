# Kiban-Ω (`kiban-omega`) Architecture

Kiban-Ω is an embedded Rust (2024 edition, Unix-first) key-value storage engine and local long-term memory engine for AI agents, with zero external runtime dependencies beyond `blake3`, `libc`, and Linux `io-uring`.

## Wired Storage & Memory Architecture

1. **Hot Key-Value Tier (`crates/kiban-pocket/`, `src/db/hot.rs`, `src/db/tiered.rs`)** *(x86-64 Linux + AVX2 + CMPXCHG16B, opt-in via `pocket_l0`)*
   - Lock-free 64-byte cacheline pockets (4 × 16-byte slots), single 128-bit CAS writes, bijective 8-byte key hashing (`mix`/`unmix`), and per-thread epoch journals synced on a 5 ms target via `io_uring` (with `pwrite`/`fdatasync` fallback).
   - Drains cold keys into the ordered tier or `cold_on_disk` sorted runs (`src/db/disk.rs`). See [docs/pocket-l0.md](docs/pocket-l0.md).

2. **Durable Multi-Lane WAL, Parity & Verified Checkpoints (`src/wal/`)**
   - 4 KiB framed WAL lanes with BLAKE3 chaining, CRC32C, and `GF(2^8)` parity stripes for torn-sector self-healing during recovery (GFNI / AVX2 / scalar differential kernels in `src/simd/gf256.rs`).
   - Leader-follower group commit (`wait_durable` / `output_gate` / `CausalTokenVec`) and `Durability::Normal` vs `Durability::Full`.
   - Two-round parallel `purge_deleted()` rewriting dirty cold segments and wiping freed space so deleted plaintext is absent from store files.
   - Atomic verified checkpoints (`src/wal/checkpoint.rs`) with BLAKE3 section digests and WAL lane anchor checks.

3. **CoW Cognitive Branching & Algebraic Sync (`src/branch.rs`, `src/algebra/cow_branch.rs`, `src/sync.rs`)**
   - Persistent 32-way path-copying B-tree (`Arc::make_mut`), flat page-indexed branch slab with monotonic non-reusable `BranchId` sequences, and `O(1)` `fork_memory_branch` / `fork_memory_branches`.
   - LWW `BranchEntry` join-semilattice, incremental homomorphic `LtHash` (`src/integrity/`), and Rateless IBLT exact symmetric-difference recovery for branch diffs and peer sync (`KBN1` archives).
   - Crash-atomic merge markers (`btx:m`, `btx:d`, `btx:ok`) logged in the agent's WAL lane so crashes mid-merge or mid-recovery preserve unrelated confirmed writes and leave zero ghost records.

4. **Hybrid Bitemporal Cognitive Index (`src/cognitive.rs`, `src/retrieval/`, `src/vector/`, `src/crystal/`)**
   - Combines 2-bit block-splitting `TurboQuantIndex` vector search (`src/vector/`), exact BM25 (`src/retrieval/seismic.rs`), HippoRAG-2 entity-graph Personalized PageRank (`src/retrieval/hipporag_ppr.rs`), heterogeneous decay (`src/crystal/`), bitemporal `as_of_valid` / `as_of_tx` filtering, and calibrated abstention.
   - Indexes live in RAM and are rebuilt on open (with `low_memory: true` spilling text and full embeddings to a scratch file).

5. **Security Primitives (`src/security/`, `src/simd/secret_scan.rs`)**
   - `#![forbid(unsafe_code)]` across `src/security/`; all AVX2 `unsafe` code is isolated in `src/simd/`.
   - Single-pass AVX2 candidate prefilter (`src/simd/secret_scan.rs`) + exact multi-encoding secret scrubber (`src/security/secret_scrub.rs`) covering cognitive text and metadata (`scope`, `fact_key`, `entities`, `provenance.source`) before WAL writes. Not encryption at rest. Redaction markers are keyed per store (`marker.key`, mode `0600`).
   - Storage-enforced taint quarantine (`put_memory_quarantined`, `promote_tainted_branch_with_gate`), symmetric keyed-BLAKE3 `KPR1` provenance chains (`src/security/provenance.rs`, where `COMMITTED_FIELDS` and `UNVERIFIED_FIELDS` say what they cover), and terminal escape/bidi sanitization (`src/security/untrusted.rs`).
   - Optional standalone building blocks (`LeaseStore`, `TrustedPolicies`) are exported in `src/security/` for callers and not enforced automatically by `KibanOmega`.

6. **FFI, Python, MCP & Local UI (`crates/kiban-omega-ffi/`, `bindings/python/`)**
   - C ABI (`59 ko_*` exports), Python `ctypes` bindings, shared-host stdio MCP server (`kiban-omega-mcp`), CLI (`kiban-cli`), and loopback-only local inspector (`kiban-cli ui`).
   - The shared host (`shared.py`) screens every text with the store's guard before it asks the embedding model, signs with `signing.key`, writes `activity.log`, and answers read-only requests on `inspect.sock` (`inspection.py`).

## Experimental Research Modules (`--features experimental`)

Unused research-paper prototypes (`src/index/`, `src/compaction/`, `src/retrieval/{deflation,hopfield,muvera,sheaf}.rs`) are gated behind the opt-in `experimental` Cargo feature so default builds compile only wired engine code.

## SIMD Differential Equivalence Policy

Every SIMD kernel in `src/simd/` has a portable scalar reference, runtime CPU feature detection (`is_x86_feature_detected!` on x86-64, scalar fallback on ARM/macOS), and differential tests verifying exact equivalence across compiled tiers.

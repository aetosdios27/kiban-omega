# Flash Codec: `LangCodec` Order-1 rANS Optimization

Scope: `src/compress/lang_codec.rs` only. Preserves exact on-disk bytes, public API, compression policy (`AdaptiveBlockCodec` and `enc.len() < raw.len()`), and corruption handling (including truncated streams and low-state headers). No workload-specific shortcuts.

## Changes

1. **Packed encode table + compile-time reciprocal division (`src/compress/lang_codec.rs`)**
   - Replaced separate `freq: Box<[[u16; 256]; 256]>` and `cdf: Box<[[u16; 256]; 256]>` arrays with a single `Arc<[[u32; 256]]>` (256 KiB) packed as `(freq << 16) | cdf`.
   - Replaced per-byte 32-bit `state / f` and `state % f` with a compile-time `RCP_TABLE: [u64; 4097]` (`ceil(2^44 / f)`, 32 KiB in `.rodata`) and the exact identity:
     - `q = ((state as u64).wrapping_mul(RCP_TABLE[f]) >> 44) as u32`
     - `state = q.wrapping_mul(PROB_SCALE - f).wrapping_add(state.wrapping_add(start))`
     - Exactness & no-overflow proof for `1 <= f <= 4096` and `0 <= state < f << 20`: writing `rcp * f = 2^44 + e` with `0 <= e < f`, `state * e < f^2 * 2^20 <= 2^44` and `max_state * rcp <= (f * 2^20 - 1) * (2^44 + f - 1) / f < 2^64`.
   - Replaced the `while state >= x_max` loop with `if state >= x_max` (since `state < 2^32` and `x_max = f << 20 >= 2^20`, shifting by 16 yields `state < 2^16 < x_max`).
   - Carried `sym` from the previous iteration's `ctx` to load one byte per step and remove the `i == 0` branch from the loop.

2. **Single-allocation backwards stack buffer for `n <= 1024`**
   - For payloads up to `ENCODE_STACK_WORDS = 1024` (covering all 64–512 B payloads and up to 1 KiB records), renormalization emits at most one `u16` word per input byte backwards into `[MaybeUninit<u16>; 1024]` (2 KiB stack).
   - Output is then allocated once at exact size `8 + byte_len` and copied directly with a single `memcpy` on little-endian targets (portable loop fallback on big-endian), eliminating both the temporary `Vec<u16>` heap allocation and the word-reversal pass.
   - Larger payloads (`n > 1024`) use `encode_large` with the same reciprocal multiply and bulk reverse write.

3. **Single-load `decode_lut` and two-phase branchy decode**
   - Replaced the dependent 3-load chain (`slot_to_sym[ctx][slot]` -> `freq[ctx][sym]` / `cdf[ctx][sym]`) with a single `Arc<[[u32; 4096]]>` (4 MiB) packed as `(freq << 20) | (sym << 12) | (slot - cdf)`.
     - Placing `freq` in bits `20..32` keeps `f = entry >> 20` shift-only (no mask) on the serial `state` critical path, while `rem = entry & 0xFFF` is mask-only (no shift) and overlaps with the 3-cycle multiply.
   - When `initial_state >= RANS_L`, after each update `state >= 16`, so reading at most one `u16` restores `state >= 16 << 16 >= RANS_L`; this makes a single `if state < RANS_L` exact for all streams with `initial_state >= RANS_L`, including truncated or body-corrupted inputs.
   - Split decode into a hot loop (`i < orig_len && cursor + 2 <= end`) and a renormalization-free tail (`i < orig_len`), writing directly into `out`'s buffer before `set_len(orig_len)`.
   - Corrupted headers with `initial_state < RANS_L` dispatch to a `#[cold]` `decode_low_state` fallback executing the original `while state < RANS_L && cursor + 2 <= encoded.len()` loop.
   - Immutable tables are shared via `Arc`, making `LangCodec::clone()` O(1) instead of copying 1.25 MiB (now 4.25 MiB total per distinct trained model, +3.0 MiB vs baseline).

## Microbenchmark Results

Measured on Intel Core Ultra 9 185H (`rustc 1.100.0`, `--edition 2024 -O -C codegen-units=1`, median of 9 runs, default `x86_64` target without `-C target-cpu=native`), comparing the original reference implementation (`Ref`) against the final `LangCodec` (`Opt`):

| Workload | Ref Enc (MB/s) | Opt Enc (MB/s) | Speedup | Ref Dec (MB/s) | Opt Dec (MB/s) | Speedup | Ref RT (MB/s) | Opt RT (MB/s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| repeated 64B (20k) | 209.7 | 480.9 | **2.29x** | 217.9 | 328.9 | **1.51x** | 103.2 | 184.8 | **1.79x** |
| repeated 128B (15k) | 207.3 | 459.9 | **2.22x** | 215.2 | 315.4 | **1.47x** | 107.8 | 181.6 | **1.69x** |
| repeated 256B (10k) | 217.3 | 487.7 | **2.24x** | 220.0 | 322.8 | **1.47x** | 110.4 | 181.1 | **1.64x** |
| repeated 512B (5k) | 215.3 | 469.2 | **2.18x** | 204.4 | 315.5 | **1.54x** | 105.1 | 172.7 | **1.64x** |
| varied-text 256B (10k) | 197.9 | 407.5 | **2.06x** | 190.5 | 229.0 | **1.20x** | 90.9 | 133.2 | **1.47x** |
| random-binary 256B (10k) | 197.0 | 423.9 | **2.15x** | 81.7 | 52.8 | 0.65x | 211.1 | 446.1 | **2.11x** |

`RT` is the full roundtrip verification loop matching `src/wal/engine.rs` (`enc = encode(p); if enc.len() < p.len() { decode(&enc) == Some(p) }`).

### Design Notes & Trade-offs

- **Branchy vs branchless renormalization**: On this CPU, branchless `cmov` / variable-shift renormalization was slower than branchy `if` on both encode and decode (e.g., 375 vs 582 MB/s encode and 275 vs 360 MB/s decode on repeated 256B in exploratory runs) because the branch predictor handles renormalization accurately while variable shift adds critical-path latency.
- **Negative result / memory trade-off**: Growing the decode table from `1.25 MiB` (`slot_to_sym` + `freq` + `cdf`) to `4.25 MiB` (`decode_lut` + `freq_cdf`) adds `+3.0 MiB` per distinct trained `LangCodec` instance and reduces decode throughput on uniformly random binary payloads (`0.65x`) because random access across all 256 contexts exceeds the per-core L2 cache. Under Kiban-Omega's compression policy (`enc.len() < raw.len()` / `AdaptiveBlockCodec`), incompressible random payloads are never decoded on read, and `RT` is still `2.11x` faster on random binary due to faster `encode`.
- **Zero-alloc verification**: A separate zero-alloc `verify_roundtrip` helper was benchmarked at only ~2–3% over `decode() == Some(raw)`, so the public API was kept unchanged.

## Verification

Added differential and edge-case tests in `src/compress/lang_codec.rs`:
- `rcp_table_exact_and_no_overflow`: checks exact quotient, state formula, and non-overflowing `u64` multiply across all `f in 1..=4096`.
- `differential_encode_decode_boundaries_and_models`: compares exact byte-for-byte `encode` and `decode` output against a verbatim reference `RefLangCodec` across prose, skewed single-byte (`f = 3841` and `f = 1`), empty, and uniform-binary models, and lengths `0..=4096` spanning the `ENCODE_STACK_WORDS = 1024` boundary and `clone()` sharing.
- `differential_corrupted_and_truncated_streams`: checks `< 8 B` inputs, every truncation prefix, trailing bytes, low/high header states (exercising `decode_low_state`), and byte flips across the entire valid stream against `RefLangCodec`.
- `adaptive_codec_preserves_selection_policy`: verifies `AdaptiveBlockCodec` roundtrip and exact `LangRans` bytes.
- `proptest_differential_lang_rans`: 512 randomized differential cases across `0..=1500 B`.

Ran:
- `cargo test --lib compress` (debug: 17 passed, 0 failed)
- `cargo test --release --lib compress` (release: 17 passed, 0 failed)
- `cargo test --lib -- cold_compact` (1 passed, 0 failed)
- `cargo test --lib sim::tests::` (9 passed, 0 failed, including `atomic_compact_cold_records_survives_crash_and_reopen`)

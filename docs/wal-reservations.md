# Standalone WAL Reservation Prototype (`wal_reservations`)

Prototype: [`examples/wal_reservations.rs`](../examples/wal_reservations.rs)  
Status: **In-memory research prototype only** — NOT durable, NOT wired into `WalEngine`, NOT safe for crash recovery.

## Purpose

This standalone (`std`-only) prototype tests the reservation and publication mechanics of a grouped prefix-scan WAL front-end against an independent per-write reservation baseline:

1. **Grouped prefix-scan reservations (`ReserveMode::GroupedPrefixScan`)**  
   Arriving writers enqueue a reusable `GroupWaiter` (`Arc<GroupReq>`) into a wave collector. One active leader drains the queued wave, runs an **exclusive prefix scan** over requested frame lengths, performs **one** global `(reserved_seq, reserved_offset)` advance for the longest prefix that fits in byte and slot capacity (`LogFull` partial-prefix acceptance), and releases writers to copy/CRC their disjoint slices in parallel outside the leader.
2. **Independent reservations (`ReserveMode::Independent`)**  
   Baseline using the exact same byte arena, frame format, IEEE CRC32, cache-line-aligned `SlotMeta`, and contiguous publication frontier, except each writer acquires the allocation head mutex once per record.
3. **Separate contiguous publication frontier**  
   `reserved` (high-water mark handed out; may contain holes) is strictly separated from `published` (highest `(seq, offset)` where every slot `0..published.seq` is resolved as `Published` or `Abandoned`). Both snapshots use an even/odd `SeqlockFrontier` with `Release`/`Acquire` fences so readers observe tear-free `(seq, offset)` pairs.

## Slot State Machine and Safety Model

```text
Empty ──(reserve)──► Reserved ──(writer CAS: commit_staged)──► Published
                        │
                        ├──(owner drop / abort / panic unwind)──► Abandoned (+ PAD header)
                        └──(watchdog CAS: force_abandon)────────► Abandoned (no buffer touch)
```

- **Delayed writers**: Out-of-order publications behind a still-`Reserved` hole are recorded in `SlotMeta` and remain invisible to `scan_contiguous()`. Once the delayed writer resolves, the single-advancer loop (`advancing: AtomicBool` with a post-release re-check to prevent lost wakeups) sweeps across all contiguous resolved slots at once.
- **Abandoned writers (ownership path)**: `Reservation` consumes itself on `publish()` or `abort()` (preventing compile-time double-publish). Dropping a handle without publishing (early return or panic unwind) automatically transitions `Reserved -> Abandoned` and stamps a `KIND_PAD` header while still holding exclusive slice ownership, so the frontier never stalls permanently and partial bytes are never exposed.
- **Forced watchdog abandonment (zombie writer path)**: `force_abandon(seq)` uses `CAS(Reserved -> Abandoned)` so it cannot overwrite an already-`Published` record (`Err(AlreadyPublished)`). Crucially, it **never writes into `LogBuffer`**, because a live zombie writer may still be copying into its exclusive slice. Readers never read payload bytes of `Abandoned` slots (skipping strictly by immutable `SlotMeta.frame_len`), avoiding data races with zombies. When the zombie wakes up and calls `commit_staged()`, its CAS fails with `Err(PublishError::Abandoned)`.
- **Lease-gated reclamation**: `is_slot_reclaimable(seq)` requires both `seq < published.seq` **and** `handle_alive == false`, preventing reuse of a forcibly-abandoned slot while a zombie handle still exists.
- **Disjoint buffer access**: `LogBuffer` is zero-initialized once at fixed capacity and never reallocated. Writers copy only into their granted `[offset, offset + frame_len)` slice; readers copy only after observing `STATE_PUBLISHED` with `Acquire`. No `&[u8]` / `&mut [u8]` covering the whole arena is ever formed concurrently.
- **ABA-free queue**: Waiter handoff uses `Arc<GroupReq>` inside `Mutex<Collector>` with reusable per-thread scratch vectors (`scratch_offsets`, `scratch_batch`), avoiding raw-pointer Treiber-stack ABA hazards and steady-state heap allocations on the leader path.

## Correctness Checks vs Serial Reference

Implemented in `run_all_checks()` and mirrored as 7 `#[test]` functions:

- `prefix_scan_matches_serial_reference`: Variable lengths `[0, 1, 7, 16, 63, 257, 1024]`, single global advance for the full batch, exact offset/seq/CRC/payload match vs serial model.
- `delayed_writer_holds_contiguous_frontier`: Publishes `0, 2, 4, 3` while `1` lags; verifies `published` stays at `1` until `1` completes and then jumps to `5`.
- `abandoned_drop_abort_panic_unblock_frontier`: Combines partial write + silent `Drop`, explicit `abort()`, and `catch_unwind` panic drop; verifies incremental frontier progress (`2 -> 3 -> 5`), exact skipped counts/bytes, and zero leaked handles.
- `forced_abandon_rejects_zombie_writer`: Tests `OutOfRange`, `AlreadyPublished`, `AlreadyAbandoned`, `is_slot_reclaimable()` while zombie handle is live, late zombie `commit_staged() -> Err(PublishError::Abandoned)`, and post-drop reclaimability.
- `partial_prefix_handles_log_full`: Verifies longest-prefix acceptance for both byte-capacity and slot-count exhaustion without corrupting `reserved` or leaving leaked metadata.
- `concurrent_fuzz_exact_accounting`: 4 writers × 1,000 variable-length ops with 10% voluntary aborts; checks exact `abandoned_records` and byte-exact stream vs sorted serial reference for both modes.
- `concurrent_fuzz_with_watchdog`: 8 writers × 1,500 variable-length ops (up to 384 B) + concurrent reader checking frontier monotonicity and live CRC/frame invariants + watchdog calling `force_abandon()` on lagging heads. Verifies byte-exact match vs serial reference, zero leaked handles, and coalescing (`global_advances < granted_ops`) in grouped mode.

Observed fuzz output (release build, `rustc 1.100.0`, Intel Core Ultra 9 185H):

```text
PASS fuzz (GroupedPrefixScan): ops=12000, committed=10851, abandoned=1149 (forced=2, zombie_rejected=2), global_advances=5874, max_batch=7, max_lag=214
PASS fuzz (Independent): ops=12000, committed=10852, abandoned=1148 (forced=1, zombie_rejected=1), global_advances=12000, max_batch=1, max_lag=270
```

## How to Run

Because this prototype depends only on `std`, it can be compiled and run directly with `rustc` even if other library files in a dirty checkout have WIP changes (at the time of this run, `src/db.rs` had an unrelated `E0507` move error preventing `cargo test --example`):

```sh
# Unit tests (debug)
rustc --edition 2024 --test examples/wal_reservations.rs -o /tmp/wal_reservations_test && /tmp/wal_reservations_test

# All correctness checks + smoke benchmark (optimized)
rustc --edition 2024 -O examples/wal_reservations.rs -o /tmp/wal_reservations_bench && /tmp/wal_reservations_bench

# Optional flags on the binary
/tmp/wal_reservations_bench --verify-only
/tmp/wal_reservations_bench --bench-only
```

When the crate library compiles cleanly, the standard Cargo commands also apply:

```sh
cargo test --example wal_reservations
cargo run --release --example wal_reservations
```

## Smoke Benchmark: Grouped Prefix-Scan vs Independent

Environment: Linux, Intel Core Ultra 9 185H (22 logical CPUs), `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `-O`.  
Parameters: **in-memory only (no disk I/O, no `fdatasync`)**, `total_ops = 32,768`, 1 warmup round, 5 measured rounds with alternating mode order, median `ops/s` and corresponding run's `p50`/`p99` ns/op (covering `reserve` + header/CRC + copy + `publish` + `try_advance_frontier`).

| Workload | Threads | Mode | Median ops/s | p50 (ns) | p99 (ns) | Global advances | Avg batch | Max batch |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| fixed-64B | 1 | independent | 3,041,783 | 288 | 399 | 32,768 | 1.00 | 1 |
| fixed-64B | 1 | grouped | 2,804,794 | 316 | 742 | 32,768 | 1.00 | 1 |
| fixed-64B | 2 | independent | 2,855,571 | 654 | 1,001 | 32,768 | 1.00 | 1 |
| fixed-64B | 2 | grouped | 1,964,832 | 989 | 1,518 | 32,768 | 1.00 | 1 |
| fixed-64B | 4 | independent | 2,337,906 | 926 | 9,600 | 32,768 | 1.00 | 1 |
| fixed-64B | 4 | grouped | 1,615,206 | 2,012 | 8,194 | 23,998 | 1.37 | 3 |
| fixed-64B | 8 | independent | 2,022,114 | 1,748 | 19,638 | 32,768 | 1.00 | 1 |
| fixed-64B | 8 | grouped | 1,336,407 | 5,202 | 16,738 | 13,845 | 2.37 | 7 |
| var-64-512B | 1 | independent | 1,121,981 | 859 | 1,450 | 32,768 | 1.00 | 1 |
| var-64-512B | 1 | grouped | 1,141,528 | 842 | 1,474 | 32,768 | 1.00 | 1 |
| var-64-512B | 2 | independent | 1,901,728 | 989 | 1,800 | 32,768 | 1.00 | 1 |
| var-64-512B | 2 | grouped | 1,592,359 | 1,171 | 2,283 | 32,768 | 1.00 | 1 |
| var-64-512B | 4 | independent | 2,398,993 | 1,431 | 5,827 | 32,768 | 1.00 | 1 |
| var-64-512B | 4 | grouped | 1,680,406 | 2,014 | 7,010 | 27,625 | 1.19 | 3 |
| var-64-512B | 8 | independent | 2,028,887 | 2,048 | 17,128 | 32,768 | 1.00 | 1 |
| var-64-512B | 8 | grouped | 1,444,688 | 4,737 | 16,195 | 15,122 | 2.17 | 7 |

### Interpretation (Caveats)

- Grouping **did** coalesce reservations under contention, cutting global advances by **57.7%** on `fixed-64B` at 8 threads (`32,768 -> 13,845`, `avg_batch = 2.37`) and **53.9%** on `var-64-512B` at 8 threads (`32,768 -> 15,122`, `avg_batch = 2.17`).
- In **pure RAM**, grouped mode was **slower on throughput and p50** at 2–8 threads (`0.66×` on `fixed-64B, 8t` and `0.71×` on `var-64-512B, 8t`). The `Mutex<Collector>` enqueue, leader exit re-check, `Arc` atomic refcount bumps, and waiter spin handoff cost more than an unbatched ~10 ns integer-add critical section when there is no expensive per-batch operation (such as `pwritev`, `fdatasync`, `io_uring` submission, or cross-lane coordination) to amortize.
- On 3 of 4 contended cases (`fixed-64B` 4t/8t and `var-64-512B` 8t), `grouped` recorded slightly lower `p99` than `independent`, but this is a single-host smoke run with 5 rounds — not a statistical latency claim.
- These numbers **cannot** predict durable NVMe/Btrfs/ext4 WAL throughput or `output_gate` fsync latency.

## Gap to a Real Durable WAL

Compared to Kiban-Omega's production WAL ([`src/wal/engine.rs`](../src/wal/engine.rs), [`src/wal/frame.rs`](../src/wal/frame.rs), [`docs/crash-testing.md`](crash-testing.md)), this prototype is missing every layer required for durability and crash recovery:

1. **No durability boundary (`reserved >= published >= durable`)**: `published` only reflects RAM visibility. There is no `write`/`pwrite`, `fdatasync`, `io_uring`, or `output_gate` / `wait_durable` barrier.
2. **No crash recovery, torn-write protection, or hash chaining**: Kiban-Omega uses fixed 4 KiB frames (`FRAME_SIZE = 4096`), running `chain_hash`, and alternating `base`/`base + 1` slots for `OpenFrame` so a torn rewrite cannot corrupt the last durable copy. This prototype writes unaligned variable-length records with a standalone CRC32 only.
3. **No `GF(2^8)` parity stripes**: No equivalent to `PARITY_STRIPE_K = 4` parity encoding or torn-sector reconstruction.
4. **No durable representation of abandoned holes across reboot**: In memory, `SlotMeta.state == STATE_ABANDONED` lets readers skip ranges safely without touching payload bytes. On disk, recovery has no `SlotMeta` table and must deterministically distinguish an abandoned/zeroed/unwritten hole from a torn write or log truncation boundary (for example, durable skip/pad frames written before advancing past the hole, or out-of-order commit bitmaps).
5. **No ring wrap, segment rotation, or checkpoint-gated reclamation**: Capacity is a single fixed arena and fixed slot table. A real WAL must rotate segments, apply backpressure or block when full, and reclaim space only after `durable_frontier`, consumer/checkpoint cursors, **and** `active_handles == 0` have all passed the range.
6. **No multi-lane causal ordering**: Models a single logical stream with no `num_lanes`, `DurabilityToken`, `HlcStamp`, or `CausalTokenVec` join-semilattice gates.
7. **No `O_DIRECT` / block alignment**: Variable-length byte slices are not 4 KiB / sector-aligned and bypass none of the page cache.
8. **No OS blocking/backpressure policy**: Waiters spin and call `thread::yield_now()` after 64 spins; under oversubscription, stall storms, or real I/O latency, bounded spinning with futex/condvar parking and priority-inversion handling is required.
9. **No crash/fault-injection/formal verification**: None of Kiban-Omega's fault campaigns (`Margit` syscall fault injection, `Godrick` bounded histories, `Morgott` `dm-log-writes` replay, `dm-flakey`, `Malenia` kill/power-loss witness) were run against this prototype. Neither **Loom** exhaustive concurrency checking nor **Miri** UB checking was run on this prototype (only native `rustc` unit tests and fuzzing).
10. **No engine integration**: Not connected to `ValueManifold`, `CrystalRegistry`, `LtHash`, compaction locking, or Kiban-Omega's `LangCodec` compression/large-record multi-frame chunking (`FLAG_LARGE_START` / `FLAG_LARGE_CONT`).

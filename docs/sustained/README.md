# Sustained ordered-key workloads

Run from the repository root on Linux with a file-backed target directory.
The Python wrapper creates a fresh temporary directory per trial and removes
it on completion. It stops if available RAM falls below 3 GiB. Keep at least
10 GiB of free disk space.

```sh
cargo build --release --example sustained
python3 tools/sustained.py target/release/examples/sustained small large million soak
```

## Workload

Eight workers use separate WAL lanes and disjoint key ranges. Each generates
uniform random choices in its range and checks every returned byte against
a per-key version counter. Each payload has an ID, version and repeated text.
The compression model trains on that same text. This intentionally forces
the rewrite path and favors compression. Deduplication is off. Parity is on.

After one quarter of each epoch, workers rendezvous and continue while the
main thread runs one compaction. Every report must show records compressed
and pass both integrity checks. The engine still blocks ordered writes and
reads while holding all shard locks. A closed-loop worker issues no new
requests while blocked, so percentiles understate the impact on queued
clients. Inspect maxima and per-epoch rates too.

Each lane requests a flush and sync every 256 writes. A final sync covers
the remainder of each epoch. Throughput includes checks, syncs, coordination
and compaction. Individual put latency measures buffered submission.
The sync256 row times separate explicit lane flushes. No background flusher
runs. Loading, batch probes, reopen and final full-state verification are
outside the throughput clock. VmHWM is peak process RSS including the oracle,
timing vectors and recovery. Reopening uses the same host and OS page cache.

| Profile | Keys | Bytes | Read/write target | Epochs | Operations per epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| small | 131,072 | 512 | 80/20 | 3 | 524,288 |
| large | 32,768 | 4,096 | 70/30 | 3 | 262,144 |
| million | 2,000,000 | 64 | 90/10 | 2 | 2,097,152 |
| soak | 2,000,000 | 64 | 90/10 | 24 | 2,097,152 |

## Run history

- [Baseline](baseline.txt) uses sharded ordered writes before tiled compaction.
- [Initial tiles](initial-tiles.txt) applies the cross-shard prefetch path at
  every batch size. The [initial soak](initial-soak.txt) overlapped other
  work including a Rust build. Its slowest read took 6.11 seconds.
- [Final run](final.txt) uses stack routing up to 64 requests and the
  original grouped pipeline above that. All timings come from this laptop
  with ordinary desktop activity. One run per variant and profile, no CPU
  pinning. The comparison measures combined changes and has no confidence
  interval. The hardware is an Intel Core Ultra 9 185H with Btrfs storage.

## What changed

The engine uses CPU analogues of GPU execution patterns. A shard bit mask
selects locks in deterministic order. Small batches issue up to 16 index
prefetches before consuming the results. Ordered rebuilds use independent
groups of shards with reusable local buffers. Each produces an additive
digest and two CRCs. Combining the CRCs in byte-stream order preserves
their semantics. WAL compression and logical hashing use independent
lane workers on large inputs. Shared dedup updates and WAL swaps retain
lane order. There is no GPU runtime requirement.

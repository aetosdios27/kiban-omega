# kiban-pocket

Kiban's hot L0 engine: a concurrent hash table of one-cacheline pockets with group
commit. A write is one 128-bit CAS plus, for the first write to a key in an epoch, one
append to a thread-private journal. All durability work happens on other threads.

x86-64 Linux with AVX2 and CMPXCHG16B only.

```rust
let eng = Engine::open(Config { path: Some(dir.into()), ..Config::default() })?;
let mut s = eng.session();            // one per thread
s.put(b"user/42", b"any bytes")?;     // any &[u8] up to 256 MiB, key and value together
s.put_u64(7, 9)?;                     // the same as 8 little-endian bytes on both sides
s.batch(&mut ops)?;                   // 8-byte keys, fixed-size values, 16 in lockstep
s.sync()?;                            // wait until this session's writes are on disk
```

A write is visible at once and durable with its epoch (at most `interval`, 5 ms by
default, plus the sync). After a crash the store is in the exact state of the end of one
epoch, and that epoch is no older than any that `sync` or `wait_durable` confirmed.

## Layout

| | where it lives |
|---|---|
| key of 0 to 8 bytes | in the slot, reversibly hashed; a match is exact |
| key over 8 bytes | 64-bit hash in the slot, bytes in the arena; always compared in full |
| value of 0 to 8 bytes | in the slot |
| value over 8 bytes, or any value of a long key | arena block behind a tagged 64-bit handle |

A pocket is four 16-byte slots, so an 8 B + 8 B pair costs one cache line and no
allocation. The source starts with the invariants: `src/lib.rs`, then `src/maint.rs` for
table replacement, scans and checkpoints.

**Table.** Growing, shrinking and dropping tombstones are one operation: entries move to a
fresh table in the background while reads and writes go on. It starts at 3/4 occupancy.
**Arena.** Replaced blocks are reused two epochs later (three while a table is moving).
A session with more than `retire_cap` bytes waiting is slowed down until they are free.
**Log.** One record per epoch with the final value of each key written in it, encoded by
several threads, each part under BLAKE3, records chained by digest. `io_uring` starts
writing the next epochs while the previous sync is still running; without it, or with
`io_uring: false`, a `pwrite` + `fdatasync` loop does the same job.
**Checkpoints.** Taken from a scan while writers run, automatically once the log outgrows
`checkpoint_log_bytes` and the last checkpoint. Reopening loads the checkpoint and
replays the segments after it.

## Reading everything: the hook for a colder tier

* `Session::iter_live()`: every live pair, each key that exists throughout exactly once.
  Pairs are from different moments.
* `Session::export(sink)`: one exact epoch, as pairs plus corrections.
* `Session::drain_cold_epoch(min_idle, sink)`: hands over pairs not written for `min_idle`
  epochs, and removes those nobody changed once the sink says they are durable there.

* `Session::drain(cursor, min_idle, want, more, sink)`: the same in portions, and with
  buried keys.

Rules for the colder tier: ask this engine first and the colder one second, and delete
with `Session::bury` rather than `delete`. The latter forgets the key, so an older value
in the colder tier would show again. A buried key stays until `drain` has handed it over;
`find_into` and `find_batch` tell it from one this engine does not know. For keys of up to
8 bytes it takes no memory outside the table.

## Limits and costs

* A table replacement needs both tables at once: for a moment 1x (same size) to 2x (growth)
  the new table on top of the old. The smallest table is 32768 pockets, 2 MB.
* At `max_pocket_bits` only 5/8 of the slots are guaranteed. Beyond that `put` may return
  `Error::Full`, because tombstones can no longer be cleared.
* Arena blocks are reused within their size class only and never given back to the system
  before closing. The footprint is the sum of each class's peak.
* "Cold" means not *written*. Reads leave no trace, by design. How far back it can tell is
  `Engine::idle_horizon()`, which shrinks for small tables (3 epochs at 32768 pockets).
* Keys that collide on purpose fill a probe run of 512 slots and then get `Error::Full`.
  The hash seed is random for every open.
* An `export` with a slow sink slows writers down once `queue_bytes` have piled up.
* On btrfs, log files are created without copy-on-write, so btrfs neither checksums nor
  snapshots them safely. The log has its own checksums; `nocow: false` turns this off.
* A failed write or sync stops the log for good (`Error::Log`). A panic on a background
  thread aborts the process.

## Measured

16 threads, 5M keys, medians of 3 interleaved runs in M ops/s; b16 = batches of 16. z5 is
Zipfian with 5% writes, u50 uniform with 50%. "Before" is the kiban-iblt prototype's
journal mode. FASTER has no batch call here and takes a checkpoint every second when
durable, which is a different promise from a group commit every 5 ms.

| memory only | before | now | before b16 | now b16 | FASTER |
|---|---|---|---|---|---|
| z0, 8 B | 330 | 338 | 580 | 580 | 107 |
| z0, 64 B | 87 | 87 | 350 | 352 | 90 |
| z5, 8 B | 247 | 252 | 346 | 342 | 103 |
| z5, 64 B | 77 | 75 | 257 | 251 | 85 |
| z50, 8 B | 118 | 133 | 101 | 99 | 80 |
| z50, 64 B | 73 | 68 | 108 | 108 | 63 |
| u50, 8 B | 142 | 151 | 284 | 285 | 59 |
| u50, 64 B | 52 | 51 | 163 | 150 | 46 |

| durable | before | now | before b16 | now b16 | FASTER |
|---|---|---|---|---|---|
| z5, 8 B | 233 | 245 | 304 | 343 | 59 |
| z5, 64 B | 68 | 70 | 237 | 230 | 48 |
| z50, 8 B | 85 | 116 | 84 | 83 | 35 |
| z50, 64 B | 58 | 57 | 49 | 84 | 33 |
| u50, 8 B | 21 | 72 | 20 | 42 | 18 |
| u50, 64 B | 17 (10-20) | 25 (17-36) | 12 (10-13) | 31 (14-39) | 16 |

Durable u50 with 64-byte values writes about 1 GB/s, and there the drive decides: hence
the ranges. The gain over the prototype comes from encoding epochs on several threads.
With one encoder it is 19 instead of 29. `io_uring` against the plain writer made no
difference beyond the noise (29 and 29 for 64 B; 60 and 84 for 8 B, ranges overlapping).

Reopening 5M keys: 0.12 s with 8 B values, 0.34 s with 64 B (files in the page cache).
To repeat: `examples/pocket_bench.rs`, built with `RUSTFLAGS="-C target-cpu=native"`.

## Tests

`cargo test -p kiban-pocket --release` (about 30 s on 16 threads; it also passes, slower,
without `--release`). `tests/engine.rs` compares every epoch on disk with an oracle built
from what 16 threads saw their writes return. `tests/durability.rs` cuts and corrupts
files. `tests/snapshots.rs` covers export, iteration and draining under load.
`tests/crash.rs` kills a loaded process with SIGKILL, including at each step of publishing
a checkpoint. SIGKILL does not lose the page cache: power loss is only covered by the
tests that cut and corrupt the log, not by a real one.

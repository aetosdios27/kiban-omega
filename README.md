<p align="center">
  <img src="assets/logo.svg" width="112" alt="">
</p>

<h1 align="center">kiban-omega</h1>

<p align="center">
  An embedded key-value store in Rust that runs at memory speed and syncs to disk every 5 ms.
  <br><br>
  <a href="#getting-started">Getting started</a>
  ·
  <a href="#design">Design</a>
  ·
  <a href="#durability">Durability</a>
  ·
  <a href="#performance">Performance</a>
  ·
  <a href="#limits">Limits</a>
</p>

<br>

Storage engines usually make you pick. Log every write, and the log becomes the bottleneck. Take a checkpoint now and then, and a crash costs you everything since the last one.

kiban-omega logs the *final value* of each key once per 5 ms window, however many times and from however many cores it was written. Writing the same key 500 times in one window costs one log entry.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-light.svg">
    <img src="assets/bench-light.svg" width="760" alt="Operations per second. kiban-omega syncing every 5 ms: 109 million. FASTER in memory only: 85 million. FASTER with a checkpoint every second: 36 million.">
  </picture>
</p>

<p align="center">
  <i>Operations per second against <a href="https://github.com/microsoft/FASTER">Microsoft FASTER</a>. Half reads, half writes, 8-byte values, 16 threads. <a href="#performance">Details</a>.</i>
</p>

## Getting started

```toml
[dependencies]
kiban-omega = { git = "https://github.com/aetosdios27/kiban-omega" }
```

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};

fn main() -> std::io::Result<()> {
    let db = KibanOmega::open("./data".as_ref(), KibanOmegaOptions {
        pocket_l0: Some(PocketL0Config::default()), // the hot tier, off by default
        ..Default::default()
    })?;

    let token = db.put(b"user:42", b"hello")?; // visible to every thread now
    db.wait_durable(token)?;                   // returns once it is on disk

    assert_eq!(db.get(b"user:42").unwrap(), b"hello");
    Ok(())
}
```

Developed and tested on Linux. The hot tier needs x86-64 with AVX2.

## Design

There are two tiers. Reads, writes and deletes go to a lock-free hash table with its own journal ([`kiban-pocket`](crates/kiban-pocket)). When it fills up, the keys that have gone longest without a write drain into an ordered index backed by a write-ahead log.

**Usually one cache line per lookup.** The table is an array of 64-byte pockets, four slots each. A slot holds a whole small key and value in 16 bytes:

```text
 8 bytes                          8 bytes
┌────────────────────────────────┬───────────┬──────┬─────┬─────┬────────────────┐
│ value, or a handle to it       │ remainder │ disp │ key │ val │ epoch tag      │
└────────────────────────────────┴───────────┴──────┴─────┴─────┴────────────────┘
```

The key isn't stored as such. For keys of up to 8 bytes the hash is a bijection, so the slot's address plus the remainder give back the whole key. A match is one SIMD compare, with nothing left to verify. Longer keys and values live in an arena.

**One CAS per write.** A write swaps the slot with a single 128-bit compare-and-swap and stamps it with the current epoch. The old stamp tells the thread whether it was the first to touch that key in this epoch. If it was, it adds the slot to its private journal. If not, it's done.

**One log entry per key per epoch.** Every 5 ms a background thread closes the epoch, waits for threads still inside it, and writes the last value of each journalled slot. The next epochs fill up while that one is syncing. The order of epochs matches the order of writes to each slot, so every epoch on disk is a consistent cut across all threads.

The invariants that make this safe are written down at the top of [`kiban-pocket/src/lib.rs`](crates/kiban-pocket/src/lib.rs). Moving data between the tiers is covered in [docs/pocket-l0.md](docs/pocket-l0.md), and everything below that in [ARCHITECTURE.md](ARCHITECTURE.md).

## Durability

* A write is durable after its 5 ms epoch plus the time the disk takes to sync.
* `wait_durable(token)` returns when that write is on disk. `sync_all()` does the same for everything.
* After a crash, the hot tier comes back as it was at the end of one epoch, never older than one you were told was durable.
* If an effect survived, so did its cause. A thread can't have seen a write that is gone after recovery.
* Log records are chained and checksummed with BLAKE3. A torn tail is cut off.

The tests kill a loaded process with `SIGKILL` over and over, including during recovery, between the steps of publishing a checkpoint, and while keys move between tiers. After each kill they check the entire store. Others cut and corrupt the log, and simulate power loss and failing syncs. It has not been tested by cutting power to a real machine.

To try it yourself:

```console
$ cargo run --release --example kill_me
kill -9 #1     4675000 writes confirmed   back in  72.0 ms   0 lost
kill -9 #2     5990000 writes confirmed   back in 200.0 ms   0 lost
kill -9 #3     1275000 writes confirmed   back in 204.1 ms   0 lost
```

## Performance

Millions of operations per second. 5 million keys, 16 threads, one operation at a time, median of 3 runs. kiban-omega syncs every 5 ms throughout. FASTER runs once with a checkpoint every second and once without saving anything.

| Value | Workload | kiban-omega | FASTER, 1 s checkpoints | FASTER, memory only |
| --- | --- | ---: | ---: | ---: |
| 8 B | reads only | **235.5** | | 106.2 |
| 8 B | 5% writes | **208.3** | 63.1 | 100.5 |
| 8 B | 50% writes | **108.7** | 36.0 | 85.0 |
| 8 B | 50% writes, uniform | **83.4** | 16.0 | 59.7 |
| 64 B | reads only | **121.7** | | 93.5 |
| 64 B | 5% writes | **98.1** | 52.7 | 89.6 |
| 64 B | 50% writes | **65.5** | 36.3 | 63.5 |
| 64 B | 50% writes, uniform | 29.2 | 21.6 | **47.6** |

Keys are Zipf-distributed unless marked uniform. The two durable results in the last row vary a lot between runs.

Latency under full load, with 64-byte values and 50% writes:

| | p50 | p99 | p99.9 |
| --- | ---: | ---: | ---: |
| kiban-omega read | 272 ns | 688 ns | 1.0 µs |
| kiban-omega write | 256 ns | 624 ns | 2.7 µs |
| FASTER read, 1 s checkpoints | 444 ns | 1.8 µs | 3.3 µs |
| FASTER write, 1 s checkpoints | 472 ns | 2.4 µs | 4.5 µs |

Reopening 5 million 64-byte values after an unclean exit, with a cold page cache, takes 0.57 s right after loading and 1.34 s after another 5 s of writes.

Measured on a laptop: Intel Core Ultra 9 185H, WD SN740 NVMe, btrfs on dm-crypt. The slower ordered tier and the other components have their own results in [BENCHMARKS.md](BENCHMARKS.md).

## Limits

* **Data has to fit in RAM.** The hot tier stays within its budget, but the ordered tier also keeps its keys and values in memory.
* **Uniform writes of larger values stall.** With 64-byte values, some writes wait around 100 ms. The worst took 0.3 s.
* **Waiting often is slow.** Calling `wait_durable` every 256 writes holds a 50% write load to 6–9M operations per second.
* **Scans are not free.** The hot tier has no order, so each `scan` reads its whole table.

## Agent memory

The ordered tier can also store memories for AI agents, ranked by importance and recency. `output_gate` holds back a reply until the memories behind it are durable.

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

fn main() -> std::io::Result<()> {
    let db = KibanOmega::open("./agent".as_ref(), KibanOmegaOptions::default())?;

    // agent, importance, timestamp, content
    let (id, token) = db.put_new(42, 10.0, 1_700_000_000.0, b"prefers window seats")?;

    let mut causes = CausalTokenVec::default();
    causes.record_token(token);
    db.output_gate(&causes, || println!("Noted."));

    assert_eq!(db.get_id(id).unwrap().unwrap(), b"prefers window seats");
    let important = db.top_important(42, 10); // the 10 that matter most
    let recent = db.recent_for_agent(42, 10); // the 10 latest
    println!("{} important, {} recent", important.len(), recent.len());
    Ok(())
}
```

There are Python bindings and an MCP server in [`bindings/python`](bindings/python), built on the C library in [`crates/kiban-omega-ffi`](crates/kiban-omega-ffi):

```console
$ cargo build --release -p kiban-omega-ffi
$ PYTHONPATH=bindings/python KIBAN_OMEGA_DIR=./agent python3 -m kiban_omega_mcp
```

## Repository

* `crates/kiban-pocket/`: the hot tier, usable on its own.
* `src/db/`: the store itself, and how the two tiers become one.
* `src/wal/`: the write-ahead log.
* `src/index/`, `src/transport/`, `src/compaction/`: the ordered tier.
* `src/sim/`: the simulated disk that loses power on command.
* `src/simd/`: vector kernels, each tested bit for bit against a scalar version.
* `docs/`: design notes and test reports.

Run the tests with `cargo test --workspace --release`.

## License

[MIT](LICENSE)

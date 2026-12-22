<img src="assets/hero.svg" width="100%" alt="kiban-omega. Go ahead. Kill it. 5,000,000 keys back in 0.57 seconds.">

<br>

**kiban-omega is a key-value store you embed in a Rust program.** It writes at the speed of memory and syncs to disk every 5 milliseconds. Kill your app mid-write and you lose the last few milliseconds.

[Benchmarks](BENCHMARKS.md) &nbsp;·&nbsp; [How it works](docs/pocket-l0.md) &nbsp;·&nbsp; [The engine inside](crates/kiban-pocket/README.md) &nbsp;·&nbsp; [Architecture](ARCHITECTURE.md)

```toml
kiban-omega = { git = "https://github.com/aetosdios27/kiban-omega" }
```

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};

fn main() -> std::io::Result<()> {
    let db = KibanOmega::open("./data".as_ref(), KibanOmegaOptions {
        pocket_l0: Some(PocketL0Config::default()), // the fast part
        ..Default::default()
    })?;

    let saved = db.put(b"user:42", b"ships on fridays")?; // back in nanoseconds
    db.wait_durable(saved)?;                              // on disk, milliseconds later

    assert_eq!(db.get(b"user:42").unwrap(), b"ships on fridays");
    Ok(())
}
```

<br>

<img src="assets/race.svg" width="100%" alt="Faster than FASTER. Millions of operations per second, both saving to disk. Mostly reads: kiban-omega 208, FASTER 63. Half writes: 109 against 36. Half writes on random keys: 83 against 16.">

<sub>One laptop, 16 threads, 5 million keys, median of 3 runs. kiban-omega syncs every 5 ms, FASTER takes a checkpoint every second. <a href="#all-the-numbers">All the numbers</a>, including the ones we lose.</sub>

<br>

<img src="assets/saves.svg" width="100%" alt="A crash costs you whatever isn't saved. Drawn to scale: FASTER saves every second, kiban-omega every 5 milliseconds.">

<sub>Add the time your disk takes to finish the sync. Can't lose a single write? Call <code>wait_durable</code> and it comes back when the write is on disk.</sub>

<br>

<img src="assets/once.svg" width="100%" alt="Write it 500 times. Log it once.">

Most databases log every write. But if a counter goes up 500 times in 5 milliseconds, only the last value matters after a crash.

So the first core to touch a key in each 5 ms window puts it on a list. Everyone after that just updates memory and leaves. When the window closes, the final value goes to disk, once.

Small keys and values sit together in a single cache line, so finding one is usually one trip to memory.

<br>

## Seriously, kill it

```bash
git clone https://github.com/aetosdios27/kiban-omega && cd kiban-omega
cargo run --release --example kill_me
```

This starts a writer, hits it with `kill -9` at a random moment, reopens the store and looks for every write it had confirmed. Then it does it again.

```text
kill -9 #1     4675000 writes confirmed   back in  72.0 ms   0 lost
kill -9 #2     5990000 writes confirmed   back in 200.0 ms   0 lost
kill -9 #3     1275000 writes confirmed   back in 204.1 ms   0 lost
kill -9 #4     8895000 writes confirmed   back in 331.2 ms   0 lost
...
still here.
```

If you ever see a number other than 0 in that last column, [open an issue](https://github.com/aetosdios27/kiban-omega/issues). We want it badly.

<br>

## Where it still gets beaten

- **Bigger values, random keys, half writes.** At 64 bytes, FASTER with saving turned off does 48M and we do 29M. Some writes also freeze for a tenth of a second, and the worst one took 0.3 s. That one is next.
- **More data than RAM.** Everything has to fit in memory today.
- **Waiting for the disk all the time.** Wait after every 256 writes and half-write loads drop to 6–9M a second.
- **Anything but x86-64 Linux with AVX2.** The fast part needs it, and you have to switch it on, as above.
- **An actual power cut.** We've killed the process, cut up the log files and simulated power loss. Nobody has yanked the cord on a real machine yet.

<br>

## All the numbers

<details>
<summary><b>Throughput against FASTER</b></summary>

<br>

Millions of operations per second, one operation at a time.

| 8-byte values | kiban-omega | FASTER, saving | FASTER, memory only |
| --- | ---: | ---: | ---: |
| Only reads | **235.5** | – | 106.2 |
| 5% writes | **208.3** | 63.1 | 100.5 |
| 50% writes | **108.7** | 36.0 | 85.0 |
| 50% writes, random keys | **83.4** | 16.0 | 59.7 |

| 64-byte values | kiban-omega | FASTER, saving | FASTER, memory only |
| --- | ---: | ---: | ---: |
| Only reads | **121.7** | – | 93.5 |
| 5% writes | **98.1** | 52.7 | 89.6 |
| 50% writes | **65.5** | 36.3 | 63.5 |
| 50% writes, random keys | 29.2 | 21.6 | **47.6** |

"kiban-omega" is always saving, every 5 ms. "FASTER, saving" takes a checkpoint every second. Except in the "random keys" rows, some keys are much hotter than others (Zipf). The last row jumps around a lot between runs, for both.

Intel Core Ultra 9 185H, WD SN740 NVMe, dm-crypt, btrfs.

</details>

<details>
<summary><b>Latency and reopening</b></summary>

<br>

64-byte values, 50% writes, 16 threads, all of them going flat out.

| | median | p99 | p99.9 |
| --- | ---: | ---: | ---: |
| Read, kiban-omega | **272 ns** | **688 ns** | **1.0 µs** |
| Read, FASTER | 444 ns | 1.8 µs | 3.3 µs |
| Write, kiban-omega | **256 ns** | **624 ns** | **2.7 µs** |
| Write, FASTER | 472 ns | 2.4 µs | 4.5 µs |

Reopening 5 million keys after an unclean exit, with nothing cached: **0.57 s** right after loading them, **1.34 s** after another 5 seconds of writes. The more it has written since its last checkpoint, the longer it takes.

</details>

<br>

## Also in the box

<details>
<summary><b>Memory for AI agents</b></summary>

<br>

Store what an agent learns, get back what matters most or what happened last, and hold a reply until the memory behind it is on disk.

```rust
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

fn main() -> std::io::Result<()> {
    let db = KibanOmega::open("./agent".as_ref(), KibanOmegaOptions::default())?;

    // agent 42, importance 10, timestamp, memory
    let (id, saved) = db.put_new(42, 10.0, 1_700_000_000.0, b"prefers window seats")?;

    // Don't say "I'll remember that" until it's true.
    let mut waits_for = CausalTokenVec::default();
    waits_for.record_token(saved);
    db.output_gate(&waits_for, || println!("I'll remember that."));

    assert_eq!(db.get_id(id).unwrap().unwrap(), b"prefers window seats");
    let important = db.top_important(42, 10);
    let recent = db.recent_for_agent(42, 10);
    println!("{} important, {} recent", important.len(), recent.len());
    Ok(())
}
```

</details>

<details>
<summary><b>Python, and an MCP server</b></summary>

<br>

```bash
cargo build --release -p kiban-omega-ffi
export PYTHONPATH=bindings/python
```

```python
from kiban_omega import KibanOmega

with KibanOmega("./agent") as db:
    mem_id, saved = db.put_new(42, b"prefers window seats", importance=10.0)
    db.sync_all()
    assert db.get_id(mem_id) == b"prefers window seats"
```

```bash
KIBAN_OMEGA_DIR=./agent python3 -m kiban_omega_mcp
```

</details>

<br>

<sub>基盤, <i>kiban</i>: the foundation, the thing everything else stands on. &nbsp;·&nbsp; <a href="LICENSE">MIT</a></sub>

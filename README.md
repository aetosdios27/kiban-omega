<p align="center">
  <img src="assets/logo.svg" width="112" alt="">
</p>

<h1 align="center">kiban-omega</h1>

<p align="center">
  <b>259 million operations a second, synced to disk every 5 ms.</b>
  <br>
  An embedded database in Rust: a key-value store, and a long-term memory for AI agents.
  <br><br>
  <a href="#getting-started">Getting started</a>
  ·
  <a href="#agent-memory">Agent memory</a>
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

**For key-value workloads**, the optional `kiban-pocket` hot tier (x86-64 Linux with AVX2) reached **259 million operations per second** in the original 16-thread benchmark with 95% reads and 5% writes, targeting a 5 ms epoch sync (the default WAL background flusher without `pocket_l0` targets 2 ms). Use [durability tokens](#durability) to confirm a write has reached disk.

kiban-omega logs the *final value* of each key once per 5 ms window, however many times and from however many cores it was written. This saves the most log space when writes concentrate on a small set of keys.

**For agent memory**, search combines vectors, BM25, an entity graph and time. On 24 held-out [HERB products](#how-it-compares), the top 20 results contained **52.2% of the requested answer items**. See [recent measurements](#recent-measurements) for retrieval latency and crash recovery.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-light.svg">
    <img src="assets/bench-light.svg" width="760" alt="Operations per second with 5% writes. kiban-omega syncing every 5 ms: 259 million. FASTER in memory only: 128 million. FASTER with a checkpoint every second: 75 million. Tsavorite in memory only: 57 million. Tsavorite with a checkpoint every second: 54 million.">
  </picture>
</p>

<p align="center">
  <i>Operations per second against Microsoft's <a href="https://github.com/microsoft/FASTER">FASTER</a> and its successor <a href="https://github.com/microsoft/garnet/tree/main/libs/storage/Tsavorite">Tsavorite</a>. 95% reads, 5% writes, 8-byte values, 16 threads on a laptop. With half writes it is 139 million, against 111 for FASTER in memory only and 36 with checkpoints. <a href="#in-memory">Details</a>.</i>
</p>

Data can also be larger than memory. In the original disk benchmark, with 4.3 GB of it and 1 GB of RAM, kiban-omega loads 1.5 times as fast as a tuned RocksDB and does 1.4 to 1.5 times as many mixed reads and writes. RocksDB is 7% ahead at plain reads from 16 threads, and uses less memory. [All results](#larger-than-memory).

## Getting started

Memory for Claude Code or another agent is [one command](#from-python-or-any-mcp-client). For the database in Rust:

```console
$ cargo add kiban-omega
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

What runs where:

| | Linux, x86-64 | Linux, ARM | macOS | Windows |
| --- | --- | --- | --- | --- |
| Agent memory, MCP server, Python | yes | yes | yes | in WSL |
| Key-value store | yes | yes | yes | in WSL |
| Hot tier (`pocket_l0`), with the speeds on this page | yes, with AVX2 | no | no | in WSL |

Without the hot tier, leave out `pocket_l0`: everything else stays the same, but the store is much slower. It is developed on Linux.

## Agent memory

An agent that runs for months has to find the right memory among thousands, notice when a fact has changed, and not lose what it was just told. That usually takes a vector database, a search index, a graph and some glue. Here it is one library in the agent's own process, with no server and no network.

```rust
// agent, text, vector, entities, decay per second, importance, time, what the fact is about
db.put_memory_cognitive(42, "Ana lives in Lisbon", &v1, &["Ana", "Lisbon"], 1e-9, 1.0, january, Some("home city"))?;
let (_, token) = db.put_memory_cognitive(42, "Ana moved to Oslo", &v2, &["Ana", "Oslo"], 1e-9, 1.0, june, Some("home city"))?;

// "Ana moved to Oslo" comes first, and Lisbon is marked as superseded.
let hits = db.search_cognitive(42, "where does Ana live?", &q, now, 5, HybridWeights::default());

// What was true in March? Lisbon.
let march = TimeTravel { as_of_valid: Some(march), ..Default::default() };
let hits = db.search_cognitive_time_travel(42, "where does Ana live?", &q, now, 5, HybridWeights::default(), march);

// What changed? Lisbon before, Oslo after, in June.
let moves = db.search_cognitive_changes(42, "when did Ana move?", &q, now, 5, HybridWeights::default(), None);

// Say nothing before the memories behind it are on disk.
let mut causes = CausalTokenVec::default();
causes.record_token(token);
db.output_gate(&causes, || println!("Got it, Oslo."));
```

The whole program is in [`examples/agent_memory.rs`](examples/agent_memory.rs).

* **One search, four signals.** Meaning (vectors via centered 2-bit block-splitting `TurboQuantIndex` — 16× smaller codes than `f32`, 97.0% recall@10, no k-means rebuild pauses), words (exact BM25), connections (a graph of the people and things mentioned, walked with PageRank) and age are ranked together. The weights are yours to change.
* **Several projects, one memory.** Name the project a memory belongs to with `put_memory_scoped`, or `scope=` in Python. A search still covers everything, but if it has a vector, it prefers the projects the question is about and ranks near copies lower. With 24 products in one store, 5.8 points more of the answer's items were in the first 8,000 characters ([how it was measured](docs/cognitive-validation.md#6-several-projects-in-one-agent)).
* **Facts can change.** A new version of a fact replaces the old one in the ranking without erasing it. Every memory records when it was true and when it was learned, so you can ask what held in March, or what the agent believed back then. Bitemporal time-travel filtering runs inside both text and vector search so newer facts do not crowd out historical ones.
* **Forgetting is real.** `delete_memory` takes a memory out of search and out of every list, and if it was the latest version of a fact, the one before it counts again. `purge_deleted` then removes the text from the store's files. The tests delete memories and search every byte of every file for them.
* **It can say it doesn't know.** Set a threshold, and a search with too little evidence returns nothing instead of the least bad guess.
* **Replies wait for the disk, but you won't notice.** A write returns at once, and `output_gate` holds the reply until the memories behind it are durable. With a small local model, they already were in 20 of 20 turns: thinking takes longer than a sync.
* **The 10 most recent and most important memories are always ready.** Listing them takes less than 0.1 µs.
* **CoW memory branches & crash-atomic merges.** Fork an agent's memory in `O(1)` (`fork_memory_branch` / `fork_memory_branches`, 262,144 live forks in 2.0 ms / `7.6 ns` each, 14 MB RAM), isolate speculative subagent writes, discard losers in nanoseconds (`0.145 µs` p50), and merge winners durably to disk (`522 µs` p50, or `17.5–34 µs/branch` in a batch) with exact `btx:m`/`btx:d`/`btx:ok` crash recovery. Unmerged branches live in RAM and vanish on crash.
* **Pre-WAL secret guard & taint quarantine.** A single-pass AVX2 scanner (`44 ps/byte` on 4 KB prose, `190–293 ps/byte` on `snake_case` code with up to 500 registered secrets; scalar fallback on ARM/macOS) screens cognitive text and metadata before WAL writes in `Redact` or fail-closed `Reject` mode. Untrusted inputs (`put_memory_quarantined`) land in a tainted branch that cannot merge into `main` without explicit promotion (`PromotionGate`). Note: this is a pre-write DLP scrubber, not encryption at rest, and `KPR1` provenance uses a symmetric keyed-BLAKE3 MAC rather than asymmetric signatures.
* **Portable `.kbn` archives, `O(Δ)` IBLT sync & local UI.** Export/import keyed-BLAKE3 `KBN1` snapshots, reconcile peers via Rateless IBLT + incremental `LtHash` (`sync_agents_iblt`), and inspect a local store in the browser with `kiban-cli ui` (loopback-only, hash-CSP, CSRF token).
* **500-question LongMemEval-S & chaos bench board.** See [`tools/bench_board/`](tools/bench_board/README.md) for full unmodified 500q text (`97.6%` R@5, `99.0%` R@10, `0.321 ms` p99 vs SQLite FTS5 `1.336 ms`) and 120q dense (`88.3%` R@1, `96.7%` R@5, `0.919` MRR, `0.312 ms` p99 vs `sqlite-vec` `1.777 ms`) results, plus [`tools/kiban_chaos/`](tools/kiban_chaos/README.md).
* **It can run in little RAM.** With `low_memory: true` the texts and the exact embeddings stay in a file, and searches return the same results. 100,000 memories with 384-dimensional embeddings then take 88 MiB of RAM instead of 341. The store needs more than twice the disk while it is open.

### How it compares

The original Python comparison predates the SIMD and buffer changes. It used 2,640 memories, each with text and a 768-dimensional vector, stored one at a time and searched by vector from Python. Median of 3 runs:

| | stored per second | search | true top 5 found |
| --- | ---: | ---: | ---: |
| kiban-omega | **7,801** | 0.76 ms | **100%** |
| kiban-omega, waiting for the disk after each | 1,063 | 0.77 ms | **100%** |
| Qdrant (local mode) | 379 | 3.49 ms | **100%** |
| Chroma | 95 | **0.58 ms** | 93% |

How well does the combined search work on real questions? [HERB](https://arxiv.org/abs/2506.23139) from Salesforce asks about 30 products, with the answers scattered over 38,600 Slack messages, pull requests, meetings and documents. On the 24 products held out from tuning, this share of the answers' items (people, links, companies) was in the results:

| | in the top 20 | in the top 50 |
| --- | ---: | ---: |
| vectors | 40.5% | 54.2% |
| vectors and BM25 | 49.3% | 67.7% |
| kiban-omega | **52.2%** | **69.6%** |

All three got the same text and vectors. After an earlier run, the way the signals are combined was changed to a standard formula (reciprocal rank fusion), with nothing fitted to these questions. Later, words began to match in any form (`benchmarks` finds `benchmark`). That was done for short notes; here it found more in the top 10 (37.1% to 39.5%) and a little less in the top 50 (71.4% to 69.6%).

On 60 questions from LongMemEval, a benchmark of long chats, kiban-omega had the right session in its top 5 for 95.0%, against 93.3% for vectors and 91.7% for vectors and BM25, but 60 questions are too few to call that a win. These numbers are about finding the right memories. How much better a model answers with them is not measured yet.

### From Python, or any MCP client

Give Claude Code a memory, in one line:

```console
$ claude mcp add memory --scope user -- uvx kiban-omega
```

That needs [uv](https://docs.astral.sh/uv/), and nothing else: `v0.2.0` ships prebuilt wheels on PyPI with the compiled library included, so there is no Rust to install. Any other MCP client can run `uvx kiban-omega` too, and `pip install kiban-omega` gives you the Python bindings. Linux and macOS, Intel/AMD and ARM.

The agent gets tools to remember, search, list and forget, and is told to look there before it starts on something. Any number of sessions can share a store, and Ollama embedding calls do not hold the store lock across sessions (`recent` stays at ~0.86 ms while another session embeds, down from 2,271 ms). It is kept in `~/.kiban-memory`, or wherever `KIBAN_OMEGA_DIR` says.

To search by meaning as well, add a model:

```console
$ ollama pull nomic-embed-text
$ claude mcp add memory --scope user -e KIBAN_OMEGA_EMBED_MODEL=nomic-embed-text -- uvx kiban-omega
```

`KIBAN_OMEGA_EMBED_MODEL` is a model in [Ollama](https://ollama.com) (`ollama pull nomic-embed-text`), which runs on your machine. With it, "how should I talk to this user" finds "wants answers in plain English". Without it, or while Ollama is not running, search goes by words and by the people and things the agent names. Memories stored in the meantime get their vectors later. Setting another model replaces the vectors in the store.

Ollama unloads a model after 5 idle minutes, and the next search has to wait until it is loaded again. So the server asks it to keep the model for an hour after each request, bringing idle search latency from 546 ms down to 34 ms. `KIBAN_OMEGA_OLLAMA_KEEP_ALIVE` sets another time, like `30m`, or `-1` for as long as Ollama runs. With `0` the server does not ask, and Ollama's own setting counts.

The Python method [`put_memories_cognitive_batch`](bindings/python/kiban_omega/__init__.py) accepts a contiguous NumPy `float32` matrix with one row per memory. Keep the buffer unchanged until the call returns. Batch writes are **non-atomic**. If one item fails, earlier items may already be stored.

### Not there yet

* You bring the embedding model, and you or your model decide what is worth remembering.
* The search indexes live in memory and are rebuilt when the store is opened.
* Purging deleted text rewrites the checkpoint, so its cost grows with the store. Delete in batches.
* Memories do not go through the hot tier, so the speeds in the chart above are not theirs.

## Design

There are two tiers. Reads, writes and deletes go to a lock-free hash table with its own journal ([`kiban-pocket`](crates/kiban-pocket)). When it fills up, the keys that have gone longest without a write drain into an ordered index backed by a write-ahead log, or, with `cold_on_disk`, into sorted files on disk.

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

* A write is durable after its 5 ms epoch plus the time the disk takes to sync. When the disk cannot keep up, epochs last up to 80 ms, unless a thread is waiting for one.
* `wait_durable(token)` returns when that write is on disk. `sync_all()` does the same for everything.
* `commit(token, Durability::Normal)` returns as soon as the write is in the log file, without waiting for a sync. The write then survives `SIGKILL`. A power cut can take the last few milliseconds of writes, but none that an earlier sync covered. This is the guarantee of SQLite's `synchronous=NORMAL` in WAL mode. Agent memories and the ordered tier support it. Writes to the hot tier always wait for the sync.
* After a crash, the hot tier comes back as it was at the end of one epoch, never older than one you were told was durable.
* If an effect survived, so did its cause. A thread can't have seen a write that is gone after recovery.
* Log records are chained and checksummed with BLAKE3. A torn tail is cut off.

The tests kill a loaded process with `SIGKILL` over and over, including during recovery, between the steps of publishing a checkpoint, and while keys move between tiers. After each kill they check the entire store. Others cut and corrupt the log, and simulate power loss and failing syncs.

[`tools/powercut`](tools/powercut) goes further. It runs the store in a virtual machine on ext4 or btrfs, cuts the power at random moments, and lets the simulated drive lose, keep or tear every write it had not yet flushed. More than 11,000 cuts so far lost no confirmed write. A drive that lies about flushing, and a build that skips one kind of sync, both fail the test, as they should. Nobody has pulled the plug on a real machine yet.

To try it yourself:

```console
$ cargo run --release --example kill_me
kill -9 #1     3090000 writes confirmed   back in  76.2 ms   0 lost
kill -9 #2     3660000 writes confirmed   back in 101.4 ms   0 lost
kill -9 #3     5630000 writes confirmed   back in 154.1 ms   0 lost
```

## Performance

### Recent measurements

The numbers below reflect `v0.2.0` (see [`docs/releases/v0.2.0.md`](docs/releases/v0.2.0.md) for the full release notes and breaking changes from `0.1.0`). Each row compares `v0.2.0` against its pre-release baseline on the same workload.

**Cognitive search & recall (41,315 memories, 768 dims):**

| Workload | Before | v0.2.0 | Change |
| --- | ---: | ---: | ---: |
| Hybrid search (vectors + BM25 + graph + decay) | 12.2 ms | **0.81 ms** | 15× faster |
| `TurboQuantIndex` vector recall@10 (2-bit, 16× smaller codes) | 77.8% | **97.0%** | +19.2 pp |
| `TurboQuantIndex` worst single-insert stall | 1,201 ms | **4.9 ms** | no k-means rebuilds (5.1× faster ingest) |
| Bitemporal time-travel top-10 accuracy (2% visibility) | 45.5% | **92.7%** | 10.8× faster |
| Session & abstention caches right after writes | 189–217 ms | **1.2–3.6 ms** | 52×–185× faster, −93 MB RAM |

**Storage engine, crash recovery, compaction, scans & MCP:**

| Workload | Before | v0.2.0 | Change |
| --- | ---: | ---: | ---: |
| Crash/checkpoint reopen (10K tied-timestamp memories) | 37.3 s | **22 ms** | linear reopen, 19× faster cognitive writes |
| Idle `compact()` (`enable_dedup` default `false`) | — | — | 22× faster, 414× lower write stall, unconditional sync |
| `put` → `scan(10)` (incremental delta scan order) | — | — | 115× faster; chunked multi-shard scans up to 32× faster |
| `set_embeddings` erases / buffered top-10 delete / hyperbolic band | — | — | 17× / 61× median / up to 23× faster |
| MCP `recent` while another session embeds via Ollama | 2,271 ms | **0.86 ms** | non-blocking per-session embed calls |
| MCP idle search (`KIBAN_OMEGA_OLLAMA_KEEP_ALIVE=1h` default) | 546 ms | **34 ms** | keeps embedding model warm |

Small vector collections scan stored half-precision vectors directly; larger collections use the centered 2-bit block-splitting `TurboQuantIndex` (blocks of 32 vectors that split online, with no k-means training or rebuild pauses). In `v0.2.0`, `enable_dedup` defaults to `false` (dedup byte counters in `stats()` report `0` unless explicitly enabled) and obsolete manual sealing / approximate BM25 APIs were removed because exact BM25 now outperforms them.

Run the two retrieval benchmarks separately on an idle machine:

```sh
cargo bench --bench cognitive_vector_perf
cargo bench --bench hybrid_cognitive_perf
```

The [HERB evaluation](tools/herb/run_herb.py) uses real questions and searches one product at a time. In a separate stress test, we searched all 32,984 chunks from the held-out products together. Across 648 questions, top-10 citation recall went from 5.27% to 5.32% and answer coverage from 31.52% to 31.91%. This harder workload has a different search space, so compare it only with its own baseline.

### In memory

The remaining performance tables and the chart above report the original comparison runs, before the changes measured above.

Millions of operations per second. 5 million keys, 16 threads, one operation at a time, median of 5 runs. [FASTER](https://github.com/microsoft/FASTER) is the C++ version. [Tsavorite](https://github.com/microsoft/garnet/tree/main/libs/storage/Tsavorite) is its successor in C#, the store inside Microsoft Garnet.

While saving, kiban-omega syncs every 5 ms and the other two take a checkpoint every second:

| Value | Workload | kiban-omega | FASTER | Tsavorite |
| --- | --- | ---: | ---: | ---: |
| 8 B | 5% writes | **259.1** | 75.3 | 53.7 |
| 8 B | 50% writes | **139.0** | 36.3 | 33.1 |
| 8 B | 50% writes, uniform | **107.8** | 19.7 | 20.0 |
| 64 B | 5% writes | **115.1** | 62.2 | 46.5 |
| 64 B | 50% writes | **76.3** | 31.5 | 34.8 |
| 64 B | 50% writes, uniform | **52.7** | 17.8 | 18.7 |

With nothing saved by anyone, where kiban-omega is its hot tier [`kiban-pocket`](crates/kiban-pocket) on its own:

| Value | Workload | kiban-omega | FASTER | Tsavorite |
| --- | --- | ---: | ---: | ---: |
| 8 B | reads only | **280.9** | 131.9 | 61.5 |
| 8 B | 5% writes | **316.9** | 128.3 | 56.7 |
| 8 B | 50% writes | **160.8** | 110.8 | 49.7 |
| 8 B | 50% writes, uniform | **161.8** | 69.5 | 38.4 |
| 64 B | reads only | **158.3** | 107.6 | 54.7 |
| 64 B | 5% writes | **136.6** | 101.8 | 53.8 |
| 64 B | 50% writes | **107.7** | 80.0 | 46.2 |
| 64 B | 50% writes, uniform | **81.6** | 55.9 | 33.3 |

Keys are Zipf-distributed unless marked uniform. The engines took turns within each round.

Latency under full load while saving, with 64-byte values and 50% writes:

| | p50 | p99 | p99.9 |
| --- | ---: | ---: | ---: |
| kiban-omega read | 216 ns | 608 ns | 0.9 µs |
| kiban-omega write | 210 ns | 592 ns | 1.8 µs |
| FASTER read | 497 ns | 2.1 µs | 4.7 µs |
| FASTER write | 475 ns | 2.9 µs | 5.8 µs |
| Tsavorite read | 396 ns | 1.8 µs | 5.6 µs |
| Tsavorite write | 392 ns | 3.6 µs | 7.6 µs |

If the writes are uniform, the disk cannot keep up and writers are slowed down: the p99.9 of writes is then 9.2 µs, against 8.3 µs for FASTER.

### Larger than memory

With `cold_on_disk`, against RocksDB (crate 0.25.0) tuned once for reads and once for writes. 40 million entries of 108 bytes (4.3 GB), in a container limited to 1 GB of memory, page cache included. Both sync every 5 ms. Thousands of operations per second, median of 3 runs:

| | kiban-omega | RocksDB, for reads | RocksDB, for writes |
| --- | ---: | ---: | ---: |
| load, 8 threads | **1,452** | 859 | 937 |
| read, 1 thread | **12.4** | 11.1 | 11.0 |
| read, 16 threads | 141 | **151** | **151** |
| read keys that don't exist, 1 thread | **481** | 326 | 179 |
| read keys that don't exist, 16 threads | **5,390** | 4,990 | 2,912 |
| scan of 100 keys, 1 thread | **5.0** | 3.4 | 1.8 |
| 50% writes, uniform, 16 threads | **292** | 143 | 214 |
| 50% writes, Zipf, 16 threads | **789** | 482 | 524 |
| longest stall of a write while loading | 181 ms | 56 ms | **15 ms** |
| reopen | **143 ms** | 468 ms | 323 ms |
| peak memory of the process | 450 MB | 409 MB | **390 MB** |

RocksDB is faster at reading with 16 threads, stalls for less time and uses less memory. In a smaller test, 5 million entries with 256 MB of memory, kiban-omega clearly won only at loading and at single-threaded reads. RocksDB used less memory again (78 to 89 MB against 142), and the rest was too close to call.

Both races are in the repository: [`tools/hotrace`](tools/hotrace) and [`tools/diskrace`](tools/diskrace).

### Reopening

Reopening 5 million 64-byte values after an unclean exit, with a cold page cache, takes 0.57 s right after loading and 1.34 s after another 5 s of writes. Reopening cognitive stores is linear even on tied timestamps or small agents (22 ms on 10K tied memories, down from 37.3 s).

Opening replays the log written since the last checkpoint. For a small store that log is kept short: with 100,000 keys, killed after 6 s of writing flat out, it was back in 0.1 to 0.3 s. A larger one may gather up to 4 GB of log, which can take 6 s to replay. Set `journal_checkpoint_bytes` lower to open faster, at the cost of some write speed. A long log is also replaced right after opening, so crashing again and again does not add up.

Measured on a laptop: Intel Core Ultra 9 185H, WD SN740 NVMe, btrfs on dm-crypt. The slower ordered tier and the other components have their own results in [BENCHMARKS.md](BENCHMARKS.md).

## Limits

* **Disk format upgrades are one-way.** The disk tier reads existing `KIBANRN2` runs and writes `KIBANRN3` runs. Once new runs are written, older readers cannot open the store. Back up the closed store before upgrading. Experimental v3 files written before `857de12` use an incompatible checksum.

* **Earlier versions, 0.2.0 included, may refuse a store that this one has written.** This happens once a write arrives with `Durability::Normal` while an older one is being synced, as the log then has a layout they do not know. They also cannot read its checkpoints, and replay the log instead.
* **`low_memory` relies on the page cache.** Searches read the exact embeddings from a file. They get much slower if the kernel has no RAM left to cache it. Opening a store replays the log every time. With 100,000 memories that takes 2.4 s instead of 1.3 s, and up to 490 MiB of RAM until it is done.
* **No encryption at rest or multi-tenant auth yet.** Store files are plaintext on disk (the secret guard is a pre-WAL scrubber, not encryption), and `agent_id` in local MCP/Python usage is a caller-supplied namespace integer rather than an authenticated principal.
* **It is young.** All results come from one laptop, and there are no known production users. If you run [`tools/hotrace`](tools/hotrace) or [`tools/diskrace`](tools/diskrace) on other hardware, please [open an issue](https://github.com/aetosdios27/kiban-omega/issues) with what you get, whoever wins.
* **Data larger than RAM is opt-in.** By default the ordered tier keeps its keys and values in memory. `cold_on_disk: true` keeps them on disk instead, at about 2.4 bytes of memory per key. There is no way back, merging needs up to twice the space, and a read panics if the disk fails or a file is damaged.
* **Nothing outruns the disk.** When data arrives faster than the disk takes it, writers are slowed down. Most waits are short, but while loading the 1 GB test above the longest was between 0.13 and 0.35 s, depending on the run.
* **Waiting for every sync costs one sync.** Calling `wait_durable` after every 256 writes holds a 50% write load to about 7M operations per second. Waiting for the token from four batches earlier gives about 35M, with up to 1,280 writes per thread unconfirmed.
* **The first `scan` sorts the hot tier's keys**, 0.3 s for 5 million. From then on, a scan of 100 keys takes 12 µs, or about 1 ms while 8 threads write at full speed.

## Repository

* `crates/kiban-pocket/`: the hot tier (x86-64 Linux + AVX2), usable on its own.
* `crates/kiban-omega-ffi/` & `bindings/python/`: C ABI (`57 ko_*` exports), Python bindings, stdio MCP server, CLI, and local `kiban ui`.
* `src/db.rs`, `src/db/`: the unified store, ordered tier, and `cold_on_disk` sorted runs.
* `src/wal/`: multi-lane BLAKE3-chained WAL, GF(2⁸) parity, 2-round parallel `purge_deleted()`, and verified checkpoints.
* `src/branch.rs`, `src/algebra/cow_branch.rs`, `src/sync.rs`: CoW memory branching, persistent 32-way B-tree, `KBN1` archives, and Rateless IBLT sync.
* `src/cognitive.rs`, `src/retrieval/`, `src/vector/`, `src/crystal/`: hybrid bitemporal search, 2-bit `TurboQuantIndex`, exact BM25, HippoRAG-2 PPR, and decay crystals.
* `src/security/`, `src/simd/`: pre-WAL AVX2 secret scanner, taint quarantine, keyed-BLAKE3 provenance, and bit-identical SIMD/scalar kernels.
* `src/sim/`, `tools/powercut/`, `tools/kiban_chaos/`, `tools/bench_board/`: deterministic crash simulator, VM power-cut harness, torture suite, and 500q LongMemEval-S bench board.
* Experimental research prototypes (`src/index/`, `src/compaction/`, `src/retrieval/{deflation,hopfield,muvera,sheaf}.rs`) are gated behind `--features experimental`.
* `docs/`: design notes and test reports.

Run the tests with `cargo test --workspace --release`.

## License

[MIT](LICENSE)

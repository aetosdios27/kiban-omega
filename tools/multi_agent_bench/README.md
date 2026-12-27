# Multi-agent memory benchmarks

All six readers made progress during catch-up on each backend. Omega
completed 7,404 reads entirely within simulated model delays. All four
stores recovered every acknowledged write after five process kills each.
The latency ranges overlap for Omega and SQLite. The runs do not establish
a winner.

A fresh client retrieved the exact current note for 14 of 20 tasks in the
first five results. Those five results used more tokens than the short
transcript alone on average.

## Decision rule

Can six readers finish useful work while the seventh client writes and the
eighth waits for embeddings? Require valid results from each reader, observed
batch completions, verified writes and no lost acknowledgments. Report any
failure. Treat differences below 10% or within the full five-run spread as
noise. Rotate the order each round. Different search algorithms and durability
contracts make an engine ranking inconclusive even outside that band.

Can a fresh session find the current trap? Count an exact memory ID and text
match. On a reversal require the new record and reject any stale version in
the top ten. Report every miss. Repeats measure timing and stability on the
same tasks. They supply no evidence about other tasks or model behavior.

## Eight sessions sharing one local store

The first two tables show the median and [minimum, maximum] across five
rounds. The counts below them sum the five rounds. The one-minute load
ranged from 13.92 to 23.80. [hammer.jsonl](hammer.jsonl) contains every
round, including per-operation percentiles.

| Backend | Reader p50 ms | Reader p95 ms | Reader p99 ms | Ops/s |
| --- | --- | --- | --- | --- |
| omega | 6.92 [5.27, 13.99] | 10.60 [7.61, 31.76] | 22.37 [16.21, 49.70] | 973.26 [433.02, 1329.50] |
| sqlite | 7.89 [7.58, 12.56] | 11.84 [11.46, 30.24] | 13.65 [13.28, 54.88] | 1178.47 [579.68, 1209.48] |
| chroma | 20.70 [18.08, 40.56] | 56.79 [33.66, 81.72] | 99.63 [54.66, 129.03] | 330.21 [186.27, 414.94] |
| qdrant | 14.05 [12.38, 27.66] | 63.01 [20.98, 189.19] | 190.39 [100.75, 223.31] | 279.18 [179.15, 467.11] |

| Backend | Peak RSS MiB | Cold start ms | Host cores | Driver cores |
| --- | --- | --- | --- | --- |
| omega | 121.73 [121.32, 122.00] | 217.02 [142.45, 313.12] | 1.03 [0.83, 1.05] | 0.29 [0.23, 0.30] |
| sqlite | 81.25 [80.73, 81.63] | 95.49 [79.91, 247.72] | 4.36 [2.42, 4.39] | 0.32 [0.29, 0.33] |
| chroma | 134.25 [130.46, 135.76] | 532.86 [507.24, 1045.15] | 1.04 [0.93, 1.08] | 0.11 [0.10, 0.12] |
| qdrant | 528.34 [527.54, 558.01] | 775.64 [749.22, 2021.84] | 1.49 [1.25, 2.41] | 0.11 [0.08, 0.13] |

| Backend | Attempts | Errors | Lock errors | Lost/acknowledged | Target in top 5 |
| --- | --- | --- | --- | --- | --- |
| omega | 8816 | 0 (0.00%) | 0 (0.00%) | 0/1293 | 6104/6148 |
| sqlite | 9332 | 0 (0.00%) | 0 (0.00%) | 0/2566 | 5540/5540 |
| chroma | 2941 | 0 (0.00%) | 0 (0.00%) | 0/765 | 1320/1866 |
| qdrant | 3102 | 0 (0.00%) | 0 (0.00%) | 0/593 | 2133/2134 |

| Backend | Reads within a delay | Writes acknowledged in a delay | Recovered/embedded rows |
| --- | --- | --- | --- |
| omega | 7404/7683 | 1116/1133 | 1056/1056 |
| sqlite | 6399/6926 | 2321/2406 | 1120/1120 |
| chroma | 2017/2336 | 568/605 | 1056/1056 |
| qdrant | 2380/2669 | 394/433 | 736/736 |

## Provider handoff

Each row covers 20 fresh clients. Token columns sum the 20 contexts.
The three alternatives averaged 528.65 tokens for the five returned bodies,
466 for the notes alone and 8,175 for all six documents plus notes.
Across the 100 turns the pooled p50 was 54.339 ms and p99 was 124.590 ms.
[handoff.jsonl](handoff.jsonl) records the rank, tokens and time for each task.

| Round | Recall@5 | Recall@10 | Reversals | Top 5 tokens | Notes only | Docs + notes | p50 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 14/20 | 16/20 | 5/6 | 10573 | 9320 | 163500 | 69.982 | 228.419 |
| 2 | 14/20 | 16/20 | 5/6 | 10573 | 9320 | 163500 | 52.104 | 63.974 |
| 3 | 14/20 | 16/20 | 5/6 | 10573 | 9320 | 163500 | 53.441 | 67.713 |
| 4 | 14/20 | 16/20 | 5/6 | 10573 | 9320 | 163500 | 53.987 | 66.002 |
| 5 | 14/20 | 16/20 | 5/6 | 10573 | 9320 | 163500 | 52.857 | 65.181 |

The exact notes for the CI test profile, timing guards, Python library path
and uncertain MCP writes missed the top ten. The Pocket platform requirement
and MCP agent isolation ranked seventh. No reversed note appeared for its
own task. The test profile missed because the current record was absent.

## Reproduce

Use a fresh Linux checkout. The runs used commit
`8226f5c2dd78c7a35ceb04bfe739e3b51f7f5d19` plus this directory. Run these
commands at the repository root. Pick six physical cores on your machine.
The CPU list below selects one thread on each performance core here.

```bash
set -e
export CARGO_TARGET_DIR="$(mktemp -d)"
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
export TIKTOKEN_CACHE_DIR="$CARGO_TARGET_DIR/tokens"
cp -n tools/multi_agent_bench/benchmark.lock Cargo.lock
nice -n 19 cargo build --locked --release -p kiban-omega-ffi
export KIBAN_OMEGA_LIB="$CARGO_TARGET_DIR/release/libkiban_omega_ffi.so"
export PYTHONPATH="$PWD/bindings/python"
export OPENBLAS_NUM_THREADS=1 ANONYMIZED_TELEMETRY=False
nice -n 19 uv venv "$CARGO_TARGET_DIR/venv" --python 3.13.18
source "$CARGO_TARGET_DIR/venv/bin/activate"
suite="$PWD/tools/multi_agent_bench"
nice -n 19 uv pip install --python "$VIRTUAL_ENV/bin/python" -r "$suite/requirements.txt"
cd "$CARGO_TARGET_DIR"
nice -n 19 taskset -c 0,2,4,6,8,10 python "$suite/handoff_eval.py" > handoff.jsonl
nice -n 19 taskset -c 0,2,4,6,8,10 python "$suite/concurrent_hammer.py" > hammer.jsonl
nice -n 19 python "$suite/report.py"
```

The JSONL files stay in the temporary target directory. Keep them before
removing it. Run `python report.py` in this directory to check the committed
files. For a smoke test use `--rounds 1` on either benchmark. The report
expects five rounds and all four backends. The first tokenizer run downloads
the public cl100k_base vocabulary. Neither script needs an API key or an
Ollama installation. Both use disposable directories under the home directory.
Use `--disk PATH` on the hammer to choose another filesystem.

The machine had an Intel Core Ultra 9 185H, 22 logical CPUs, 30.7 GiB of RAM,
a WD PC SN740 NVMe drive and Btrfs on a mapped root volume. Linux was
7.3.10-4-omarchy with the powersave governor. Other agents ran on the same
machine. The JSONL records the one-minute load before each trial. Scheduling,
disk contention, page cache state and HNSW construction vary across runs.

The build used rustc 1.100.0, thin LTO, CPython 3.13.18, uv 0.13.12,
SQLite 3.54.1, NumPy 2.5.5, Chroma 1.5.9, qdrant-client 1.21.0 and
tiktoken 0.14.0. [requirements.txt](requirements.txt) pins the Python
environment. [benchmark.lock](benchmark.lock) records the Cargo resolution
for this run. Use it in a fresh worktree without a root Cargo.lock.

## Concurrent clients

The eight sessions model Claude, Codex, Gemini and their subagents. They
share agent ID zero. Provider names do not affect routing. Clients use the
host's Unix socket directly. Omega runs the checkout's unmodified
`python -m kiban_omega_mcp --host`. Each comparison runs in a separate
process with the same client protocol and Ollama HTTP client. No provider
or T3 UI runs in these tests.

Each round starts with a fresh disk copy of 10,000 synthetic project notes.
The same signed feature hash maps text to 384 unit-normalized dimensions.
The first 640 notes need embeddings. A local HTTP endpoint sleeps 300 ms
for each batch of 32. Single queries and writes pay for encoding and HTTP
without an artificial delay. The first search starts Omega's real two-second
catch-up loop. The adapters run the same batch size and time budget.
The other clients start on the first batch request. All six readers alternate
four searches per recent lookup. The writer appends unique notes. Each
client waits for a reply before sending its next request.

We admit work for 1.9 seconds, drain outstanding calls and divide successful
reader and writer calls by elapsed wall time including drain. The background
search, startup check, recovery and burst stay outside this rate. The reader
clock covers JSON, socket traffic, model HTTP, storage and reply parsing.
We check five distinct fixture texts per reply and track the requested issue
in the top five separately. This tests a lookup with an explicit issue ID.
The JSONL splits search and recent latency and lists exact failures.
Lock errors match locked, busy or lock timeout messages. Each percentile
uses nearest rank. An overlap read starts and ends in one model sleep.
An overlap write receives its acknowledgment in one sleep.

* Omega uses cognitive search, the normal output gate and a shared host lock.
* SQLite uses a connection per thread, WAL, FULL sync, a 5,000 ms busy
  timeout and a 32 MiB page cache limit per connection. A trigger updates
  FTS5. Reciprocal rank fusion combines the best 20 BM25 and 20 exact
  NumPy cosine results. An append-only RAM cache holds the committed vectors.
* Chroma uses PersistentClient with HNSW cosine and ef_search 200. Zero
  vectors stand in for missing embeddings until the batch updates them.
* Qdrant local uses a disk path and dot product on the normalized vectors.
  An early cosine pilot produced a NumPy overflow warning. The installed
  cosine routine normalizes shared data in place. Dot product avoids that
  mutation. Readers share access while updates and inserts exclude readers
  because the local client resizes its arrays.

Chroma and Qdrant use dense retrieval alone. The adapters use the single
writer's sequential IDs for recent reads. Omega returns extra metadata.
Different ranking, durability and write costs affect the mix of completed
calls. Treat these as configurations for this workload.

Cold start covers process launch through the first checked recent lookup
on a populated copy. The OS file cache can be warm. Peak RSS is the host's
Linux VmHWM through catch-up, excluding the driver and the burst. CPU cores
are approximate process CPU seconds divided by wall seconds. Driver CPU
includes the model stub.

After the timed work, each client driver queues 64 writes on one connection.
It reads 32 acknowledgments, sends SIGKILL to its own child, checks exit
status, reopens and compares every acknowledged ID and body, including
the timed writes. The other 32 have unknown outcomes. A separate reopen
counts recovered batch embeddings. This tests process death with a live OS.
It cannot establish power loss safety or the exact instruction at the kill.

### Where clients waited

To sample a separate diagnostic run, use the environment above and run

```bash
BENCH_STACKS="$PWD/stacks" nice -n 19 taskset -c 0,2,4,6,8,10 python "$suite/concurrent_hammer.py" --rounds 1
```

Read the larger stack file for each pair of host processes. The second
process only verifies recovery. In the diagnostic run a thread sampled Python worker stacks every
5 ms with `sys._current_frames()`. Repeated samples count waiting threads
as well as execution. Omega spent 938 samples entering the host lock and
714 reacquiring it after model calls, with 178 inside cognitive search.
SQLite had 558 samples in the FTS query and 122 in the matrix multiply.
Chroma had 114 in its Rust query binding and 37 in add. Qdrant had 1,261
at the reader gate, 373 in dot product and 214 on the persistence call.
These observations identify waiting points. They do not isolate the time
spent in native code or predict a speedup.

## First turn after handoff

Provider A stores 68 paragraphs of at least 80 characters and 26 scripted
notes. The source files and every prompt are in [handoff_eval.py](handoff_eval.py).
The projects are Omega, its MCP server, kiban-pocket and the standalone
LongMemEval tool in this repository. Six pairs reflect historical changes
in the test profile, Apple runner, docs checks, model lock scope, context
indexing and release cancellation. The fixture gives each pair a shared
fact_key and checks both version flags immediately after the update.

For each task provider B starts a new stdio MCP process against the running
host. The timer includes startup, initialization, one text-only search for
ten hits, process exit, parsing and joining the first five bodies with newlines.
It excludes tokenization. We count those exact strings with cl100k_base,
without protocol JSON or prompt wrappers. The short baseline joins all 26
notes with newlines. The long baseline prepends the six complete documents
with blank lines between files. The notes are a simulated transcript.
These counts depend on the tokenizer and the chosen files.

This tests current fact selection through MCP. It does not test historical
as-of queries or whether a model would act on the result. Other paragraphs
can contain equivalent advice and still miss the exact-ID test. Each round
repeats the same 20 prompts, so its p99 is the slowest observation.

# Kiban bench board

`run_bench.py` measures session retrieval on LongMemEval-S, reads the `kiban-chaos` report, times forks at three store sizes, and writes everything to `bench_results.json`. `index.html` draws it. Open the file directly or serve the directory.

## Run it

Linux, Python 3.12 or newer, Rust, [Ollama](https://ollama.com) and [Kani](https://model-checking.github.io/kani/). From the repository root:

```sh
cargo build --profile ci-release -p kiban-omega-ffi
(cd tools/kiban_chaos && CARGO_TARGET_DIR=target cargo build --release)
ollama pull nomic-embed-text
python3 -m pip install --target /tmp/kiban_bench_cache/py sqlite-vec==0.1.6
PYTHONPATH=/tmp/kiban_bench_cache/py python3 -B tools/bench_board/run_bench.py --dense-questions 120 --passes 3 --cpu 0
```

The first run downloads the 277 MB dataset and checks its SHA-256. It runs `kiban-chaos` if `/tmp/kiban_chaos_after.json` is missing, and writes the hash of the program next to the report. Add `--kani-log PATH` to reuse the output of an earlier `cargo kani --lib --harness security::kani_proofs`.

These commands measure the engine you have checked out. The tables below are for commit `190facb`. To repeat them exactly, build the library and `kiban-chaos` in a worktree of that commit, then add:

```sh
--commit 190facb --lib PATH/libkiban_omega_ffi.so --chaos-bin PATH/kiban-chaos
```

The runner stops if it cannot tell that the results belong together:

- The library or `kiban-chaos` is not in a git worktree, or in one whose engine source differs from that of `--commit`.
- That worktree has uncommitted changes to the engine, or a source file that is newer than the binary.
- The chaos report is from another build of `kiban-chaos`, or nothing says which one wrote it.

`--allow-stale` publishes anyway and lists the reasons in `origin_doubts` in `bench_results.json`.

With the dataset and vectors cached, the recorded run took 3.5 minutes. Embedding all the sessions for 120 questions takes about five more on a CPU.

## View it

```sh
python3 -m http.server 8000 -d tools/bench_board
```

- <http://localhost:8000/?chart=latency-recall>
- <http://localhost:8000/?chart=category-breakdown>
- <http://localhost:8000/?chart=chaos-matrix>
- <http://localhost:8000/?chart=fork-scale>

Suite, category and scale are part of the URL, for example `?chart=latency-recall&suite=dense&category=multi-session&scale=linear`.

## Text only, all 500 questions

Times are in milliseconds.

| Engine | R@1 | R@5 | R@10 | MRR | Query p50 | p95 | p99 | Ingest p50 | p99 | Missed at 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kiban-hybrid` | 86.6% | 97.6% | 99.0% | 0.912 | 0.204 | 0.286 | 0.321 | 16.99 | 20.60 | 5 |
| `kiban-lowmem` | 86.6% | 97.6% | 99.0% | 0.912 | 0.205 | 0.277 | 0.356 | 17.87 | 20.93 | 5 |
| `sqlite-fts5` | 87.2% | 97.2% | 99.0% | 0.916 | 0.429 | 0.986 | 1.336 | 7.93 | 10.11 | 5 |
| `bm25-naive` | 86.4% | 97.0% | 98.2% | 0.909 | 0.171 | 0.278 | 0.340 | 20.76 | 25.18 | 9 |

Recall@5 by category, with the number of questions:

| Engine | single-session-user (70) | single-session-assistant (56) | single-session-preference (30) | multi-session (133) | temporal-reasoning (133) | knowledge-update (78) |
|---|---:|---:|---:|---:|---:|---:|
| `kiban-hybrid` | 98.6% | 100.0% | 86.7% | 98.5% | 96.2% | 100.0% |
| `kiban-lowmem` | 98.6% | 100.0% | 86.7% | 98.5% | 96.2% | 100.0% |
| `sqlite-fts5` | 98.6% | 100.0% | 86.7% | 96.2% | 97.0% | 100.0% |
| `bm25-naive` | 98.6% | 100.0% | 86.7% | 96.2% | 96.2% | 100.0% |

Questions missed at rank 10:

- `kiban-hybrid`: `75832dbd`, `d6233ab6`, `8e91e7d9`, `gpt4_4929293b`, `gpt4_8279ba03`
- `kiban-lowmem`: `75832dbd`, `d6233ab6`, `8e91e7d9`, `gpt4_4929293b`, `gpt4_8279ba03`
- `sqlite-fts5`: `gpt4_f2262a51`, `06f04340`, `c18a7dc8`, `8e91e7d9`, `gpt4_8279ba03`
- `bm25-naive`: `gpt4_f2262a51`, `75832dbd`, `06f04340`, `09d032c9`, `d6233ab6`, `8e91e7d9`, `gpt4_4929293b`, `eac54add`, `gpt4_8279ba03`

## With vectors, 120 questions, 20 per category

`kiban-dense`, `kiban-lowmem-dense` and `sqlite-fts5-vec` get the same `nomic-embed-text:latest` vectors. The other four run on text alone.

| Engine | R@1 | R@5 | R@10 | MRR | Query p50 | p95 | p99 | Ingest p50 | p99 | Missed at 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kiban-dense` | 88.3% | 96.7% | 97.5% | 0.919 | 0.206 | 0.275 | 0.312 | 19.74 | 22.75 | 3 |
| `kiban-lowmem-dense` | 88.3% | 96.7% | 97.5% | 0.919 | 0.207 | 0.269 | 0.301 | 20.86 | 23.71 | 3 |
| `kiban-hybrid` | 80.0% | 95.0% | 97.5% | 0.870 | 0.208 | 0.288 | 0.325 | 17.13 | 19.99 | 3 |
| `kiban-lowmem` | 80.0% | 95.0% | 97.5% | 0.870 | 0.203 | 0.270 | 1.217 | 18.13 | 22.02 | 3 |
| `sqlite-fts5-vec` | 86.7% | 95.0% | 100.0% | 0.907 | 0.536 | 1.173 | 1.777 | 8.43 | 9.85 | 0 |
| `sqlite-fts5` | 80.0% | 95.8% | 99.2% | 0.869 | 0.449 | 1.010 | 1.316 | 7.95 | 9.72 | 1 |
| `bm25-naive` | 78.3% | 95.8% | 95.8% | 0.849 | 0.180 | 0.283 | 0.313 | 20.88 | 23.87 | 5 |

Recall@5 by category:

| Engine | single-session-user (20) | single-session-assistant (20) | single-session-preference (20) | multi-session (20) | temporal-reasoning (20) | knowledge-update (20) |
|---|---:|---:|---:|---:|---:|---:|
| `kiban-dense` | 95.0% | 100.0% | 90.0% | 100.0% | 95.0% | 100.0% |
| `kiban-lowmem-dense` | 95.0% | 100.0% | 90.0% | 100.0% | 95.0% | 100.0% |
| `kiban-hybrid` | 95.0% | 100.0% | 80.0% | 100.0% | 95.0% | 100.0% |
| `kiban-lowmem` | 95.0% | 100.0% | 80.0% | 100.0% | 95.0% | 100.0% |
| `sqlite-fts5-vec` | 85.0% | 100.0% | 90.0% | 100.0% | 95.0% | 100.0% |
| `sqlite-fts5` | 100.0% | 100.0% | 80.0% | 100.0% | 95.0% | 100.0% |
| `bm25-naive` | 100.0% | 100.0% | 80.0% | 100.0% | 95.0% | 100.0% |

## kiban-chaos, 10,000 base memories

| Check | Result |
|---|---:|
| Secrets found on disk with redact | 0/500 |
| Secrets found on disk with reject | 0/500 |
| Secrets found on disk without a guard | 500/500 |
| Reject, mean per write | 1.305 µs |
| Redact, mean per write | 6.214 µs |
| Injections that reached main memory | 0/100 |
| Fork, 64 threads, p50 / p99 | 0.332 µs / 11.727 µs |
| Discard a branch, p50 / p99 | 0.145 µs / 1.179 µs |
| Merge, p50 / slowest of 4 | 521.850 µs / 4.19 ms |
| Purged records found on disk | 0/200 (4.97 ms) |
| Kani proofs verified | 7/7 |

Reject is faster since `c24639c`: 0.125 µs per write, the median of 21 runs of the same suite, against 0.763 µs for the code before it in alternating runs. The 1.305 µs above was a single run.

Fork cost against store size, 64 threads, median of 5 runs:

| Memories | Fork p50 | Discard p50 | Merge p50 | Slowest merge of 4 |
|---|---:|---:|---:|---:|
| 1,000 | 0.280 µs | 0.163 µs | 14.208 µs | 487.751 µs |
| 10,000 | 0.253 µs | 0.158 µs | 17.394 µs | 4.07 ms |
| 100,000 | 0.271 µs | 0.606 µs | 17.376 µs | 84.54 ms |

## Method

- **Task.** Each question has its own haystack of about 48 chat sessions. Every engine indexes the full text of each session as one document. A hit is any session labeled as evidence. Recall@k is the share of questions with a hit in the top k.
- **Isolation.** Every query runs in a new process on a new index, pinned to CPU 0. Engines take turns in rotating order. Each question runs 3 times, and the rank of the first hit was the same every time.
- **Query time** covers the search and building the ranked list in Python. Kiban writes to files on tmpfs. SQLite uses `:memory:`.
- **Kiban** also receives session dates and the question date.
- **SQLite with vectors** computes the exact cosine for every session with sqlite-vec 0.1.6 and combines it with the FTS5 ranking by reciprocal rank fusion, k=60.
- **Vectors** cover the first 320 characters of the user turns in each session.
- **Dense sample.** Seed 7, the same number from each category.
- **Abstention.** The 500 questions include 30 whose IDs end in `_abs`. Without them:

| Suite | Engine | Questions | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| all | `kiban-hybrid` | 470 | 87.0% | 97.4% | 98.9% | 0.915 |
| all | `kiban-lowmem` | 470 | 87.0% | 97.4% | 98.9% | 0.915 |
| all | `sqlite-fts5` | 470 | 88.1% | 97.2% | 98.9% | 0.921 |
| all | `bm25-naive` | 470 | 86.6% | 97.0% | 98.1% | 0.909 |
| dense | `kiban-dense` | 115 | 89.6% | 97.4% | 98.3% | 0.927 |
| dense | `kiban-lowmem-dense` | 115 | 89.6% | 97.4% | 98.3% | 0.927 |
| dense | `kiban-hybrid` | 115 | 80.0% | 94.8% | 97.4% | 0.870 |
| dense | `kiban-lowmem` | 115 | 80.0% | 94.8% | 97.4% | 0.870 |
| dense | `sqlite-fts5-vec` | 115 | 87.0% | 95.7% | 100.0% | 0.911 |
| dense | `sqlite-fts5` | 115 | 80.9% | 95.7% | 99.1% | 0.874 |
| dense | `bm25-naive` | 115 | 78.3% | 95.7% | 95.7% | 0.849 |

## Recorded run

| | |
|---|---|
| Measured | 2026-12-29 03:42:35 UTC |
| Git SHA | `190facb38d8764f5452d1b06097f5f4d2699fc74` |
| Engine source last changed | `190facb38d8764f5452d1b06097f5f4d2699fc74` |
| FFI library SHA-256 | `bb7cfda39f17518b703173da498fb40fc7a85124535b2133e4a7c04dd7b21581` (ci-release profile) |
| Dataset SHA-256 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| Embedder | `nomic-embed-text:latest` `0a109f422b47` |
| CPU | Intel(R) Core(TM) Ultra 9 185H |
| Python, SQLite | 3.14.10, 3.54.1 |

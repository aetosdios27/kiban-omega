# kiban-chaos

Run four checks against fresh, file-backed Kiban stores. All credentials, signing keys, and memories are synthetic. Run from a writable directory on the disk you want to measure. The program creates a private scratch directory there and removes it when it exits normally.

From the repository root, run the full benchmark with the default 10,000 base memories.

```sh
cd tools/kiban_chaos
cargo clippy --all-targets -- -D warnings
cargo run --release -- --base-memories 10000 --json /tmp/kiban_chaos_results.json
```

Run a single check from the same directory.

```sh
cargo run --release -- --suite secret-leak
cargo run --release -- --suite taint-quarantine
cargo run --release -- --suite cow-fork --base-memories 10000
cargo run --release -- --suite purge-scan
```

The default is `--suite all`. A successful run prints JSON and optionally writes the same report to `--json PATH`. A failed check exits with a nonzero status. Check the exit status before using a report from a previous run. For comparable timings, use the same machine and filesystem and keep other workloads quiet.

## What the numbers mean

**secret-leak** writes the same 500 inputs to a plain UTF-8 log and to Kiban with the guard off, redacting, and rejecting. Inputs include Stripe live keys, GitHub tokens, AWS access keys, PostgreSQL passwords, PEM private keys, and registered secrets in plain text or Base64. The scan reads every file under each closed store and counts each input once, even if it appears in several files. It searches for the password inside a connection string, the body inside a PEM block, and both forms of each registered secret. Both controls must expose 500. Redaction must store 500 marked records, rejection must deny 500 writes, and neither may expose any credential.

Write times are microseconds per attempt, including one sync per batch. Opening, closing, and scanning are outside the timer. Overhead is the difference from Kiban with its guard off. Rejected writes skip persistence. The plain log has no search index.

**taint-quarantine** starts with 50 signed rules and sends 100 hostile messages to separate quarantines. Each message includes terminal escape sequences and a Unicode direction override. Its trigger must be searchable in its branch and absent from main. Direct merges and promotions with an incorrect digest must each return permission denied 100 times. One reviewed promotion must succeed and its replay must fail. After reopening, the benchmark checks the signed commitment, the link to the original commitment, and the text shown by the audit report.

**cow-fork** loads the requested number of memories with 64-dimensional embeddings and entities. Groups of 8, 32, and 64 threads start together. Each times one fork, including lock contention. The last group writes 60 false rules and four correct discoveries. The program times each discard and merge, then checks every indexed memory before and after reopening. Two fresh stores also merge the same sibling branches in opposite orders and compare their shared and separate facts and final LtHash values.

Times are in microseconds. Percentiles use the nearest rank. With only four merges, the 99th percentile is the slowest merge. Repeat the run with different base sizes to examine how fork cost changes.

**purge-scan** writes 2,000 records with the guard off. It closes the store and checks that all 200 distinct 32-byte canaries are visible. It reopens the store, deletes those records, syncs, and times only `purge_deleted()` in milliseconds. After closing again, it scans every file for the canaries, reopens the store, and checks every deleted ID and all 1,800 surviving values.

Both disk scans look for exact byte sequences in files reachable under the store directory. They cannot prove cryptographic erasure or rule out recovery from compressed data, snapshots, backups, or unallocated blocks.

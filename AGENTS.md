# Agent Compute & Build Guidelines

This repository is frequently developed with multiple concurrent AI agents and git worktrees.
Follow these rules to avoid saturating CPU, RAM, disk, and CI minutes:

## 1. Use `--profile ci-release` for test iterations (not `--release`)

`[profile.release]` uses `lto = "thin"` and `codegen-units = 1` for final binaries and benchmarks.
Compiling 15+ test targets with `--release` serializes codegen and takes 3–5× longer than needed.

- For local tests and verification, prefer `cargo test --profile ci-release` (once available) or `cargo test --lib` on targeted modules before running the full suite.
- Reserve `--release` for final benchmarks and release wheels (`tools/build-wheel.sh`).

## 2. Keep `sccache` effective (`CARGO_INCREMENTAL=0`)

`sccache` cannot cache incremental Rust compilations. If `RUSTC_WRAPPER=sccache` is configured:

- Always export `CARGO_INCREMENTAL=0` for clean/CI/worktree builds so `sccache` hits across worktrees instead of logging `Non-cacheable reasons: incremental`.
- Use `tools/agent-cargo.sh` to apply this automatically.

## 3. Share `CARGO_TARGET_DIR` across worktrees (avoid 20+ GB duplication)

Each git worktree creates its own `target/` directory (~400 MB to 5+ GB each).
When running read/test/review worktrees, point `CARGO_TARGET_DIR` at a shared cache directory (or use `tools/agent-cargo.sh`, which defaults to `${KIBAN_SHARED_TARGET_DIR:-$HOME/.cache/kiban-omega-target}` inside linked worktrees).
Run `tools/agent-cargo.sh --audit-worktrees` periodically to inspect disk used by stale worktree `target/` directories.

## 4. Isolate background builds from benchmarks

Never run unthrottled `cargo build` / `cargo test` concurrently with latency benchmarks:

- Use `tools/agent-cargo.sh --bg <cargo args...>` for background subagents (runs under `nice -n 19` with capped parallelism, and on hybrid CPUs can be pinned to E-cores via `KIBAN_BG_CPUS=12-19`).
- Pin latency benchmarks to a quiet P-core (`taskset -c 2`) and alternate variants.

## 5. Mistakes that keep coming back

Each of these has happened here, most of them more than once. `tools/release-check.sh --guards` checks those marked **[guard]** in about a second, and CI runs it too.

**Where you work**

- **[guard] Never build, switch branches or edit in the checkout the memory server runs from.** The user's agents have its `target/release` library loaded. Make your own `git worktree` from `origin/master`. `tools/agent-cargo.sh` and `release-check.sh` refuse to run in a checkout that is in use.
- **One agent, one worktree.** A file that somebody else had just added to a shared one has already failed a Clippy run that had nothing to do with it.

**Tests**

- **[guard] Assert the order of events, not how long they took.** Shared CI machines, the Intel Macs above all, stall for longer than any tight limit. Hold the other side at a known point with a channel or a paused backend, then check what has happened by then. A deadline may only stop a hang, so make it 10 seconds or more, for one step and not for the whole loop. If a short one really is safe, say why in a `// timing-ok: <reason>` comment on the same line or the one before. A marker without a reason, or inside a string, does not count.
- **Don't expect a background thread to have run, or not to have run.** "One more drain moves something" and "there were at least N checkpoints by now" both failed in CI. Loop until it happened, or check a result that holds either way.
- **Don't assume Linux on ext4 or btrfs.** Hole punching, block counts, sockets and `io_uring` differ on macOS. CI runs the library and the Python tests there.
- **A flaky test is a bug until you know better.** Find the cause before you loosen or rerun it: `checkpoints_under_load` looked like a slow machine and was a log writer that never synced.

**Hardware**

`src/hardware.rs` is the only place that looks at the machine. `cargo run --example kiban_doctor` shows what it found and which version of each kernel runs. With `--strict` it fails if one runs as scalar code.

- **[guard] No `align(64)` or `align(4096)` outside `src/hardware.rs`.** Lines have 128 bytes on Apple Silicon and pages 16 KiB. Use `CachePadded` to keep threads apart, and `PageSize`, `FsBlock` or `DirectIoAlign` for I/O. If a type needs the number itself, add it to `tools/silicon_overrides.json` with a reason and a test or assertion that proves it. An entry is for one version of the type: change the type and the guard asks again.
- **[guard] Ask `has_fast_bmi2()` before `_pdep_u64` or `_pext_u64`**, not only for `bmi2`. AMD before Zen 3 has them in microcode.
- **[guard] End a share of the CPUs with `.max(1)`**, or use `WorkerCount`. `available_parallelism() / 2` is 0 on a machine with one CPU, and a test that starts 0 threads passes.
- **A size in a file is a `FormatBlock`.** It does not follow the page size of the machine.
- **A new kernel dispatches on a `*_backend()` function, and `src/simd/manifest.rs` lists it.** Then the report cannot name one version while another runs.
- **Measure before you make a table smaller to fit a cache.** Capping the filter for registered secrets at the L1d made it 1.2 to 1.3 times slower with 5000 of them.

**Benchmarks**

- **`tools/bench_board/run_bench.py` refuses binaries and chaos reports that may be from another build.** Build again. `--allow-stale` publishes the doubts with the results.

**CI**

- **[guard] `guards.yml` has no path filter.** It runs for every change, and for a pull request also with the guards from `master`.

- **[guard] `ci.yml` and `release.yml` change together.** Runners, `CARGO_INCREMENTAL`, caching and concurrency. Name the macOS version: jobs on `macos-latest` sat in the queue until they were cancelled.
- **Run Clippy from the newest stable Rust.** CI installs it afresh each time, so new lints fail code nobody touched. Fix them in a commit of their own. `release-check.sh --clippy` warns if yours is older.
- **Don't push onto a red `master`, and don't count "cancelled" as green.** Look at `gh run list --branch master` first. The next push cancels the run before it, so after several quick merges only the last one has been tested.

**Search and caches**

- **Measure recall on well-mixed data before changing a vector search constant** (`LOOK_INTO`, `REACH`, `RECENTER_MOVED`). If the data arrives sorted by topic, the center goes stale, more blocks get read, and a bad setting looks fine: `LOOK_INTO = 64` reached 97.3% on the sorted corpus and 95.1% on a mixed one. Report recall@10 for both orders next to the speed. The unit tests pass with 64, so they don't check this for you.
- **A write must not throw away a cache of the whole corpus.** Results stay right, so ordinary tests pass, and the next search pays for the rebuild. Update the cache in place, and only mark it dirty for what can't be. `writes_in_order_keep_the_session_and_anchor_caches` covers the two there are; give a new cache a test like it. Measure the search right after a write, not only repeated searches.

### Before you open a pull request

- [ ] In a worktree of your own, up to date with `origin/master`, whose last finished CI run is green
- [ ] `bash tools/release-check.sh --guards --clippy`, without the warning about an older Rust
- [ ] `bash tools/release-check.sh --test`, and `--bindings` if you touched the FFI, Python or MCP
- [ ] Touched a workflow? Compared it with the other one
- [ ] Touched search? Recall for both insertion orders, and the time of the first search after a write
- [ ] The description says what you did not run

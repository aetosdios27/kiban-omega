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

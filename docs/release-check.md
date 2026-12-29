# Release Check & CI

This document describes the Linux CI workflow in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), the local verification script in [`tools/release-check.sh`](../tools/release-check.sh), observed validation results, and outstanding release requirements.

## Running Checks

```bash
# Run all stages on a clean checkout
bash tools/release-check.sh

# Local dirty worktree, offline mode
bash tools/release-check.sh --allow-dirty --offline

# Run individual stages (flags are combinable)
bash tools/release-check.sh --guards
bash tools/release-check.sh --clippy
bash tools/release-check.sh --test
bash tools/release-check.sh --bindings
bash tools/release-check.sh --packaging

# Turn known release blockers (LICENSE, C header drift, FFI crate packaging,
# skipped offline Python wheel build) into hard failures
bash tools/release-check.sh --strict
```

## CI Workflow Coverage

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on `push` to `master`/`main`, `pull_request`, and `workflow_dispatch`, using `ubuntu-latest`, least-privilege `permissions: contents: read`, and `cancel-in-progress` concurrency:

| Job | Command | What it verifies |
| --- | --- | --- |
| `clippy` | `bash tools/release-check.sh --guards --clippy` | `tools/agent-guards.py` (short time limits in tests, unexplained hardware assumptions, `ci.yml` and `release.yml` out of step; see [`AGENTS.md`](../AGENTS.md)) and `tools/bench_board/test_run_bench.py`, then `cargo clippy --workspace --all-targets -- -D warnings` and standalone `tools/longmemeval` clippy. |
| `release-test` | `bash tools/release-check.sh --test` | Workspace tests with `--profile ci-release` (using `cargo-nextest` when installed to serialize crash-kill suites via `.config/nextest.toml`, plus `KIBAN_TEST_COLD_ON_DISK=1` for `pocket_l0`, and doc-tests). Run separately from debug builds to avoid scheduler timing contention noted in [`docs/crash-testing.md`](crash-testing.md). |
| `bindings-smoke` | `bash tools/release-check.sh --bindings` | Release build of `libkiban_omega_ffi.so`, `ko_*` symbol parity (`lib.rs` vs `.so` vs Python vs `kiban_omega.h`), Python byte-compile and `unittest` suite, stdio MCP `initialize`/`tools/list` smoke check, C11/C++17 header syntax checks, and C ABI compile/link/run smoke binary (`ko_open`/`ko_stats`/`ko_close`). |
| `packaging` | `bash tools/release-check.sh --packaging` | Root `LICENSE` check, local `cargo package` verification of `kiban-pocket` and `kiban-omega` together into a temp target dir (no publish), `kiban-omega-ffi` packageability probe, `bindings/python/pyproject.toml` parse check, and local Python sdist/wheel build (with `python3 -m build` in CI). |

[`.github/workflows/guards.yml`](../.github/workflows/guards.yml) runs the guards for every push to `master`/`main` and every pull request, also for those that `ci.yml` skips. For a pull request it also runs the copy of `tools/agent-guards.py` from `master`.

No job publishes artifacts or requires privileged access.

## Local Validation Summary (2026-12-29, Linux x86-64)

Environment: `rustc 1.100+`, `Python 3.14.10`, `cc`/`c++`.

| Check | Result | Notes |
| --- | --- | --- |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass | 0 warnings across `kiban-omega`, `kiban-pocket`, `kiban-omega-ffi`, tests, examples, and default benches. |
| `cargo test --profile ci-release --lib` | Pass | 372 lib tests passed (1 ignored manual latency check), plus integration suites including `purge`, `branch_batches`, `cognitive_branching`, `security_core`, `security_leases_and_promotion`, `sync_and_kbn`, `memory_delete`, `checkpoint`, and `crash_torture`. |
| `bash tools/release-check.sh --bindings` | Pass | `lib.rs`, `libkiban_omega_ffi.so`, Python bindings, and `kiban_omega.h` match on all 57 `ko_*` symbols. Python unittest suite: 60 tests passed (1 skipped when NumPy is absent, including 23 `kiban ui` tests). Stdio MCP `initialize` + `tools/list` passed (18 listed tools). C11 & C++17 `-Wall -Wextra -Werror` header checks and C ABI link smoke binary passed. |
| `tools/kiban_chaos` (`--base-memories 10000`) | Pass | 4/4 suites passed: 0/500 secret leaks, 0/100 taint contamination, 0.332 µs 64-way fork p50, 521.85 µs durable merge p50, 0/200 purged canaries recoverable on disk. |

## Follow-up validation

The MIT license is present, `kiban_omega.h` declares all 57 exports, and workspace packaging verifies `kiban-pocket` and `kiban-omega` together before publication. Publish `kiban-pocket` first if releasing to crates.io.

The wheels from `tools/build-wheel.sh` bring the native library. The Linux x86-64 wheel was installed in an empty `python:3.12-slim` container, with no Rust or C compiler, and `tools/check-wheel.py` passed: one session remembered something and the next one found it. The macOS and ARM wheels are only built here. The *Release* workflow runs them on their own platforms.

## Publishing a version

Nothing here publishes by itself. Versions on crates.io and PyPI can never be replaced, so do these in order and look at each result.

1. Set the version in the three `Cargo.toml` files, their dependencies on each other, and `bindings/python/pyproject.toml`. Write `docs/releases/vX.Y.Z.md`.
2. Run the *Release* workflow by hand. It builds the four wheels and uses each one on its own platform.
3. `cargo publish -p kiban-pocket`, then `cargo publish -p kiban-omega`, which depends on it.
4. Push the tag `vX.Y.Z`. The workflow makes a draft release with the wheels and their checksums.
5. Download the wheels from the draft and `uv publish` them. There is no source package on PyPI, as it could not bring the Rust part.
6. Check `uvx kiban-omega` and `cargo add kiban-omega` on a clean machine, then publish the draft.

`tools/build-wheel.sh` builds all four wheels on Linux, for trying them out.

## Outstanding Release Requirements

### Code, Formatting, & Documentation Drift
- Run `cargo fmt --all` and add `cargo fmt --all -- --check` as a CI gate once clean.
- Review and resolve any dirty/untracked worktree changes before tagging a release so clean-checkout `cargo package` (without `--allow-dirty`) matches the intended commit.

### Testing, Platforms, & External Harnesses
- **Scheduler timing note:** [`docs/crash-testing.md`](crash-testing.md) records one release run alongside debug tests missing the 6 ms scheduler limit at 18.54 ms (cause unresolved; passed on isolated reruns).
- **Standalone benchmark crate:** `tools/showdown/Cargo.toml` depends on sibling checkout `kiban = { path = "../../../kiban" }` and is excluded from standalone CI.
- **Privileged kernel probes:** `tools/dm-flakey.sh` and `tools/morgott.sh` (via `bash tools/bosses.sh --kernel`) require `sudo`, loop devices, ext4 tools, `dm-flakey`/`dm-log-writes`, and `/var/tmp` space; run on a dedicated test host outside standard CI.
- **Physical power-loss testing:** The `tools/malenia.py` witness procedure on expendable hardware with an independent observer has not been run.
- **External LLM/benchmark suites:** `tools/longmemeval` runtime evaluation requires Ollama (`nomic-embed-text`, `qwen2.5:3b`) and cached embeddings; `tools/block_showdown` requires its dedicated `.venv` and external packages.
- **Windows** has no build: the storage backend, file locks and sockets are Unix only.

### Supply Chain & Publishing
- Pin GitHub Actions (`actions/checkout`, `dtolnay/rust-toolchain`, `Swatinem/rust-cache`, `actions/setup-python`) to full commit SHAs.
- Add dependency/security/UB checks (`cargo-deny` or `cargo-audit`, `miri` or sanitizers for `unsafe` SIMD/FFI paths, `cargo-fuzz` targets) before public release.
- Configure crates.io / PyPI trusted publishing (or release credentials), versioning/tagging conventions, changelog generation, checksums/signing, and artifact upload workflows. Note that `Cargo.lock` is currently gitignored.

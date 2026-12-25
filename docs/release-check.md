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
| `clippy` | `bash tools/release-check.sh --guards --clippy` | `tools/agent-guards.py` (short time limits in tests, `ci.yml` and `release.yml` out of step; see [`AGENTS.md`](../AGENTS.md)), then `cargo clippy --workspace --all-targets -- -D warnings` and standalone `tools/longmemeval` clippy. |
| `release-test` | `bash tools/release-check.sh --test` | Sequential `cargo test --release --workspace` (unit tests, `tests/bosses.rs`, doc-tests). Run separately from debug builds to avoid scheduler timing contention noted in [`docs/crash-testing.md`](crash-testing.md). |
| `bindings-smoke` | `bash tools/release-check.sh --bindings` | Release build of `libkiban_omega_ffi.so`, `ko_*` symbol parity (`lib.rs` vs `.so` vs Python vs `kiban_omega.h`), Python byte-compile and `unittest` suite, stdio MCP `initialize`/`tools/list` smoke check, C11/C++17 header syntax checks, and C ABI compile/link/run smoke binary (`ko_open`/`ko_stats`/`ko_close`). |
| `packaging` | `bash tools/release-check.sh --packaging` | Root `LICENSE` check, local `cargo package` verification of `kiban-pocket` and `kiban-omega` together into a temp target dir (no publish), `kiban-omega-ffi` packageability probe, `bindings/python/pyproject.toml` parse check, and local Python sdist/wheel build (with `python3 -m build` in CI). |

No job publishes artifacts or requires privileged access.

## Local Validation Summary (2026-12-21, Linux x86-64)

Environment: `rustc 1.100.0`, `cargo 1.100.0`, `Python 3.14.10`, `uv`, `cc`/`c++`. Dirty worktree edits were preserved; no commits or publishing were performed.

| Check | Result | Notes |
| --- | --- | --- |
| `cargo clippy --workspace --all-targets -- -D warnings` | Initial pass; later failed | Passed in 0.68s before a concurrent untracked file `examples/batch_strategy.rs` appeared in the shared worktree. Re-running via `tools/release-check.sh --clippy` failed on 7 clippy errors in `examples/batch_strategy.rs` (lines 232, 334, 353, 458, 690, 703, 944). |
| `cargo clippy --manifest-path tools/longmemeval/Cargo.toml --all-targets -- -D warnings` | Pass | Finished cleanly in 1.28s. |
| `cargo test --release --workspace` | Pass | `kiban-omega` lib: 177 passed (0.81s); `tests/bosses.rs`: 7 passed (1.21s); `kiban-omega-ffi`: 0 tests; doc-tests: 0 tests. Total wall time including release build: 41s. |
| `tools/release-check.sh --bindings --packaging --allow-dirty --offline` | Pass (5 warnings) | Rebuilt `target/release/libkiban_omega_ffi.so` (1.7M). `lib.rs`, `.so`, and Python bindings all match on 29 `ko_*` symbols. Python tests: 6/6 passed (0.014s). Stdio MCP `initialize` + `tools/list` passed (6 listed tools). C11 & C++17 header checks passed; C ABI smoke binary passed. `kiban-omega` packaged and verified cleanly offline (167 entries, 1.8M compressed). Known blockers reported as warnings below. |

## Follow-up validation

The original five findings above were addressed locally. The header declares all 29 exports and KoHyperbolicHit, the MIT license is present, and the FFI dependency has an explicit version. Workspace packaging verifies both crates together before publication. Publish the core first if releasing to crates.io.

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
- Resolve the 7 clippy errors in the newly added `examples/batch_strategy.rs` so `cargo clippy --workspace --all-targets -- -D warnings` passes cleanly again.
- Run `cargo fmt --all` (currently `cargo fmt --all -- --check` reports pre-existing formatting diffs) and add it as a CI gate once clean.
- Reconcile `bindings/python/kiban_omega_mcp/server.py`: `_dispatch_tool` handles `remember_cognitive` and `search_cognitive`, but `TOOLS` returned by `tools/list` omits both.
- Update `README.md` drift:
  - Test count still states 97 tests (workspace now has 177 lib + 7 `bosses` integration tests).
  - MCP command shows `python3 -m kiban_omega_mcp --dir ./agent_mem`, whereas there is no `__main__.py` and `server.py` reads `KIBAN_OMEGA_DIR`.
  - Python quickstart shows `db.put_new(42, 10.0, 1_700_000_000.0, b"...")` and `db.output_gate([tok])`, which do not match `put_new(agent_id, value, importance=1.0, ts_secs=None)` and `output_gate(causal: CausalTokenVec)`.
- Review and resolve all dirty/untracked worktree changes before tagging a release so clean-checkout `cargo package` (without `--allow-dirty`) matches the intended commit.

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

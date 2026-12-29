#!/usr/bin/env bash
# Local and CI release verification for kiban-omega (Linux, unprivileged, no publish).
# See docs/release-check.md for scope, known blockers, and outstanding requirements.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_GUARDS=0
RUN_CLIPPY=0
RUN_TEST=0
RUN_BINDINGS=0
RUN_PACKAGING=0
SELECTED=0
ALLOW_DIRTY=0
OFFLINE=0
STRICT=0

usage() {
    cat <<'EOF'
Usage: tools/release-check.sh [options]

Stages (default: run all stages):
  --all           Run guards, clippy, test, bindings, and packaging stages
  --guards        Check for mistakes agents have made here before (seconds, builds nothing)
  --clippy        Run clippy on the workspace and standalone tools/longmemeval
  --test          Run sequential cargo test --release --workspace
  --bindings      Build libkiban_omega_ffi.so and run C, Python, and MCP smoke checks
  --packaging     Validate local Cargo crate and Python package builds (no publish)

Options:
  --allow-dirty   Pass --allow-dirty to cargo package (for local dirty worktrees)
  --offline       Pass --offline to cargo and uv commands
  --strict        Fail on known release blockers (header drift, LICENSE, FFI crate, Python build)
  -h, --help      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            RUN_GUARDS=1
            RUN_CLIPPY=1
            RUN_TEST=1
            RUN_BINDINGS=1
            RUN_PACKAGING=1
            SELECTED=1
            ;;
        --guards) RUN_GUARDS=1; SELECTED=1 ;;
        --clippy) RUN_CLIPPY=1; SELECTED=1 ;;
        --test) RUN_TEST=1; SELECTED=1 ;;
        --bindings) RUN_BINDINGS=1; SELECTED=1 ;;
        --packaging) RUN_PACKAGING=1; SELECTED=1 ;;
        --allow-dirty) ALLOW_DIRTY=1 ;;
        --offline) OFFLINE=1 ;;
        --strict) STRICT=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

if [[ $SELECTED -eq 0 ]]; then
    RUN_GUARDS=1
    RUN_CLIPPY=1
    RUN_TEST=1
    RUN_BINDINGS=1
    RUN_PACKAGING=1
fi

CARGO_NET_ARGS=()
UV_NET_ARGS=()
if [[ $OFFLINE -eq 1 ]]; then
    CARGO_NET_ARGS+=(--offline)
    UV_NET_ARGS+=(--offline)
fi

CARGO_PKG_ARGS=("${CARGO_NET_ARGS[@]}")
if [[ $ALLOW_DIRTY -eq 1 ]]; then
    CARGO_PKG_ARGS+=(--allow-dirty)
fi

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

WARNINGS=0
warn() {
    WARNINGS=$((WARNINGS + 1))
    echo "WARN: $*" >&2
}

blocker() {
    if [[ $STRICT -eq 1 ]]; then
        echo "ERROR (--strict): $*" >&2
        exit 1
    fi
    warn "$*"
}

section() {
    echo
    echo "=== $* ==="
}

run_guards() {
    section "Agent guards"
    python3 tools/agent-guards.py --self-test
    python3 tools/agent-guards.py
    python3 tools/bench_board/test_run_bench.py
}

run_clippy() {
    # CI installs the newest stable Rust, whose Clippy may know lints that yours does not.
    if [[ $OFFLINE -eq 0 ]] && command -v rustup >/dev/null 2>&1 \
        && timeout 20 rustup check 2>/dev/null | grep -i '^stable.*update available'; then
        warn "CI runs Clippy from a newer stable Rust than yours. Run 'rustup update stable' before you trust a pass."
    fi

    section "Clippy (workspace)"
    cargo clippy "${CARGO_NET_ARGS[@]}" --workspace --all-targets -- -D warnings

    section "Clippy (tools/longmemeval standalone crate)"
    cargo clippy "${CARGO_NET_ARGS[@]}" --manifest-path tools/longmemeval/Cargo.toml --all-targets -- -D warnings

    echo "NOTE: tools/showdown skipped (depends on sibling checkout ../../../kiban)."
    echo "NOTE: cargo fmt --all -- --check is not enforced yet; see docs/release-check.md."
}

run_tests() {
    section "Release tests (workspace, ci-release profile)"
    # Use --profile ci-release (opt-level=3, lto=off, codegen-units=16) to avoid
    # serializing 15+ test binaries through thin-LTO + CGU=1, and run with
    # cargo-nextest when installed (serializing crash-kill suites via .config/nextest.toml).
    if command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run "${CARGO_NET_ARGS[@]}" --cargo-profile ci-release --workspace
        section "The pocket L0 tier again, with the cold tier on disk"
        KIBAN_TEST_COLD_ON_DISK=1 cargo nextest run "${CARGO_NET_ARGS[@]}" --cargo-profile ci-release -p kiban-omega --test pocket_l0
    else
        cargo test "${CARGO_NET_ARGS[@]}" --profile ci-release --workspace
        section "The pocket L0 tier again, with the cold tier on disk"
        # Reuse the already-compiled pocket_l0 test binary from the workspace build above
        # instead of re-invoking cargo without --workspace (which triggers a full recompile).
        local pocket_bin=""
        if command -v python3 >/dev/null 2>&1; then
            pocket_bin="$(cargo test "${CARGO_NET_ARGS[@]}" --profile ci-release --workspace --no-run --message-format=json \
                | python3 -c 'import json,sys
found = ""
for line in sys.stdin:
    if found:
        continue
    try:
        m = json.loads(line)
    except Exception:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "pocket_l0" and m.get("executable"):
        found = m["executable"]
if found:
    print(found)')"
        fi
        if [[ -n "$pocket_bin" && -x "$pocket_bin" ]]; then
            KIBAN_TEST_COLD_ON_DISK=1 "$pocket_bin"
        else
            KIBAN_TEST_COLD_ON_DISK=1 cargo test "${CARGO_NET_ARGS[@]}" --profile ci-release --test pocket_l0
        fi
    fi
    echo "NOTE: Privileged kernel probes (dm-flakey, dm-log-writes) and physical power-loss tests are not run here."
}

run_bindings() {
    section "Build FFI shared library"
    cargo build "${CARGO_NET_ARGS[@]}" --profile ci-release -p kiban-omega-ffi

    local lib_dir="$ROOT/target/ci-release"
    local lib_path="$lib_dir/libkiban_omega_ffi.so"
    if [[ ! -f "$lib_path" ]]; then
        echo "error: expected shared library not found: $lib_path" >&2
        exit 1
    fi
    ls -lh "$lib_path"

    section "FFI export parity"
    local rs_syms="$TMPD/rs_syms.txt"
    local py_syms="$TMPD/py_syms.txt"
    local hdr_syms="$TMPD/hdr_syms.txt"
    local so_syms="$TMPD/so_syms.txt"

    grep -oE 'pub (unsafe )?extern "C" fn ko_[a-z0-9_]+' crates/kiban-omega-ffi/src/lib.rs \
        | awk '{print $NF}' | sort -u > "$rs_syms"
    grep -oE 'lib\.ko_[a-z0-9_]+\.' bindings/python/kiban_omega/__init__.py \
        | sed 's/lib\.//;s/\.$//' | sort -u > "$py_syms"
    grep -oE '\bko_[a-z0-9_]+\(' crates/kiban-omega-ffi/kiban_omega.h \
        | tr -d '(' | sort -u > "$hdr_syms"

    if command -v nm >/dev/null 2>&1; then
        nm -D --defined-only "$lib_path" | awk '$3 ~ /^ko_/ {print $3}' | sort -u > "$so_syms"
        if ! diff -u "$rs_syms" "$so_syms"; then
            echo "error: libkiban_omega_ffi.so exports do not match crates/kiban-omega-ffi/src/lib.rs" >&2
            exit 1
        fi
        echo "OK: libkiban_omega_ffi.so matches lib.rs ($(wc -l < "$rs_syms") ko_* symbols)."
    else
        warn "nm not found; skipping shared-library symbol table comparison."
    fi

    if ! diff -u "$rs_syms" "$py_syms"; then
        echo "error: Python bindings do not match crates/kiban-omega-ffi/src/lib.rs exports" >&2
        exit 1
    fi
    echo "OK: Python ctypes bindings match lib.rs ($(wc -l < "$py_syms") ko_* symbols)."

    if ! diff -u "$rs_syms" "$hdr_syms" > "$TMPD/hdr_diff.txt"; then
        cat "$TMPD/hdr_diff.txt" >&2
        blocker "crates/kiban-omega-ffi/kiban_omega.h is missing exported ko_* symbols from src/lib.rs."
    else
        echo "OK: kiban_omega.h matches lib.rs ($(wc -l < "$hdr_syms") ko_* symbols)."
    fi

    section "Python byte-compile and unittest suite"
    python3 -m py_compile \
        bindings/python/kiban_omega/__init__.py \
        bindings/python/kiban_omega_mcp/__init__.py \
        bindings/python/kiban_omega_mcp/embed.py \
        bindings/python/kiban_omega_mcp/server.py \
        bindings/python/kiban_omega_mcp/shared.py
    KIBAN_OMEGA_LIB="$lib_path" PYTHONPATH="$ROOT/bindings/python" \
        python3 -m unittest discover -s bindings/python/tests -v

    section "Python stdio MCP smoke check"
    mkdir -p "$TMPD/mcp_db"
    KIBAN_OMEGA_LIB="$lib_path" KIBAN_OMEGA_DIR="$TMPD/mcp_db" PYTHONPATH="$ROOT/bindings/python" \
        python3 - <<'PY'
import json
import subprocess
import sys

reqs = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
]
proc = subprocess.run(
    [sys.executable, "-m", "kiban_omega_mcp"],
    input="\n".join(json.dumps(r) for r in reqs) + "\n",
    text=True,
    capture_output=True,
    check=True,
    timeout=30,
)
lines = [line for line in proc.stdout.splitlines() if line.strip()]
assert len(lines) == 2, f"expected 2 JSON-RPC responses, got {len(lines)}: {proc.stdout!r}"
init_resp = json.loads(lines[0])
tools_resp = json.loads(lines[1])
assert init_resp["result"]["serverInfo"]["name"] == "kiban-omega-mcp", init_resp
tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
assert "remember" in tool_names and "recall_by_id" in tool_names, tool_names
print(f"OK: stdio MCP server responded to initialize and tools/list ({len(tool_names)} listed tools).")
PY
    if [[ ! -f bindings/python/kiban_omega_mcp/__main__.py ]]; then
        warn "bindings/python/kiban_omega_mcp/__main__.py is missing; python3 -m kiban_omega_mcp will fail."
    fi

    section "C/C++ header syntax and link smoke test"
    if command -v cc >/dev/null 2>&1; then
        cc -std=c11 -x c -fsyntax-only -Wall -Wextra -Werror crates/kiban-omega-ffi/kiban_omega.h
        echo "OK: kiban_omega.h passes C11 -Wall -Wextra -Werror."

        cat > "$TMPD/smoke.c" <<'EOF'
#include "kiban_omega.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <db_dir>\n", argv[0]);
        return 2;
    }
    KoDb *db = NULL;
    KoStatus st = ko_open(argv[1], 2, 1, &db);
    if (st != KO_OK || db == NULL) {
        fprintf(stderr, "ko_open failed: %d\n", (int)st);
        return 1;
    }
    KoStats stats;
    st = ko_stats(db, &stats);
    if (st != KO_OK) {
        fprintf(stderr, "ko_stats failed: %d\n", (int)st);
        ko_close(db);
        return 1;
    }
    if (stats.logical_writes != 0) {
        fprintf(stderr, "expected 0 logical_writes, got %llu\n",
                (unsigned long long)stats.logical_writes);
        ko_close(db);
        return 1;
    }
    ko_close(db);
    return 0;
}
EOF
        cc -std=c11 -Wall -Wextra -Werror \
            -I"$ROOT/crates/kiban-omega-ffi" \
            "$TMPD/smoke.c" \
            -L"$lib_dir" \
            -lkiban_omega_ffi \
            -Wl,-rpath,"$lib_dir" \
            -o "$TMPD/smoke"
        mkdir -p "$TMPD/c_db"
        "$TMPD/smoke" "$TMPD/c_db"
        echo "OK: C ABI smoke binary compiled, linked, and passed ko_open/ko_stats/ko_close."
    else
        warn "cc not found; skipping C header syntax and link smoke test."
    fi

    if command -v c++ >/dev/null 2>&1; then
        c++ -std=c++17 -x c++ -fsyntax-only -Wall -Wextra -Werror crates/kiban-omega-ffi/kiban_omega.h
        echo "OK: kiban_omega.h passes C++17 -Wall -Wextra -Werror."
    else
        warn "c++ not found; skipping C++ header syntax check."
    fi
}

run_packaging() {
    local pkg_target="$TMPD/cargo-target"
    local py_dist="$TMPD/py-dist"
    mkdir -p "$pkg_target" "$py_dist"

    section "Repository license check"
    if [[ ! -f LICENSE && ! -f LICENSE-MIT && ! -f LICENSE.md ]]; then
        blocker "No LICENSE file found at repository root (manifests declare license = \"MIT\")."
    else
        echo "OK: license file present."
    fi

    section "Cargo package validation: workspace (kiban-pocket, kiban-omega, kiban-omega-ffi)"
    # Package all workspace crates in a single pass so kiban-pocket and kiban-omega are not
    # archived and verified twice from a cold target directory.
    cargo package "${CARGO_PKG_ARGS[@]}" --workspace --target-dir "$pkg_target"
    local crate_file
    crate_file="$(find "$pkg_target/package" -maxdepth 1 -name 'kiban-omega-*.crate' | head -n 1)"
    if [[ -z "$crate_file" ]]; then
        echo "error: expected kiban-omega-*.crate not found under $pkg_target/package" >&2
        exit 1
    fi
    ls -lh "$crate_file"
    local file_count
    file_count="$(tar -tzf "$crate_file" | wc -l)"
    echo "OK: verified workspace crate archives (kiban-omega: $file_count entries)."

    section "Python pyproject.toml validation"
    python3 - <<'PY'
import pathlib
import tomllib

path = pathlib.Path("bindings/python/pyproject.toml")
data = tomllib.loads(path.read_text(encoding="utf-8"))
assert "build-system" in data, "missing [build-system]"
assert "project" in data, "missing [project]"
project = data["project"]
for field in ("name", "version", "description", "requires-python"):
    assert project.get(field), f"missing project.{field}"
print(f"OK: parsed {path} ({project['name']} {project['version']}, requires-python {project['requires-python']}).")
PY

    section "Python sdist/wheel build (local, no publish)"
    local built=0
    if python3 -c "import build" >/dev/null 2>&1; then
        python3 -m build --outdir "$py_dist" bindings/python
        built=1
    elif command -v uv >/dev/null 2>&1; then
        if uv build "${UV_NET_ARGS[@]}" bindings/python --out-dir "$py_dist" > "$TMPD/uv_build.log" 2>&1; then
            cat "$TMPD/uv_build.log"
            built=1
        else
            cat "$TMPD/uv_build.log" >&2
            if [[ $OFFLINE -eq 1 ]]; then
                blocker "Python wheel/sdist build skipped offline (uv build requirements not cached locally)."
            else
                echo "error: uv build failed for bindings/python" >&2
                exit 1
            fi
        fi
    else
        blocker "Neither python3 -m build nor uv is installed; cannot build Python sdist/wheel."
    fi

    if [[ $built -eq 1 ]]; then
        ls -lh "$py_dist"
        local whl
        whl="$(find "$py_dist" -maxdepth 1 -name '*.whl' | head -n 1)"
        if [[ -z "$whl" ]]; then
            echo "error: expected .whl artifact in $py_dist" >&2
            exit 1
        fi
        python3 -m zipfile -l "$whl" | tee "$TMPD/whl_contents.txt"
        grep -q '^kiban_omega/__init__\.py' "$TMPD/whl_contents.txt" || {
            echo "error: wheel is missing kiban_omega/__init__.py" >&2
            exit 1
        }
        grep -q '^kiban_omega_mcp/server\.py' "$TMPD/whl_contents.txt" || {
            echo "error: wheel is missing kiban_omega_mcp/server.py" >&2
            exit 1
        }
        if ! grep -q 'libkiban_omega_ffi\.so' "$TMPD/whl_contents.txt"; then
            echo "NOTE: built without the native library. tools/build-wheel.sh builds the wheels for release, which bring it."
        fi
        echo "OK: Python wheel contains kiban_omega and kiban_omega_mcp packages."
    fi
}

[[ $RUN_GUARDS -eq 1 ]] && run_guards
if [[ $((RUN_CLIPPY + RUN_TEST + RUN_BINDINGS + RUN_PACKAGING)) -gt 0 ]] && command -v python3 >/dev/null 2>&1; then
    python3 tools/agent-guards.py --not-live
fi
[[ $RUN_CLIPPY -eq 1 ]] && run_clippy
[[ $RUN_TEST -eq 1 ]] && run_tests
[[ $RUN_BINDINGS -eq 1 ]] && run_bindings
[[ $RUN_PACKAGING -eq 1 ]] && run_packaging

echo
if [[ $WARNINGS -gt 0 ]]; then
    echo "Release check finished with $WARNINGS warning(s). See docs/release-check.md."
else
    echo "Release check finished cleanly."
fi

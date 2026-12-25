#!/usr/bin/env bash
# Compute-conscious Cargo wrapper for multi-agent and multi-worktree workflows.
#
# Usage:
#   tools/agent-cargo.sh [--bg] [--isolated-target] <cargo-args...>
#   tools/agent-cargo.sh --audit-worktrees
#
# Behavior:
# - Sets CARGO_INCREMENTAL=0 when sccache is active so rustc invocations are cacheable.
# - Inside a linked git worktree, defaults CARGO_TARGET_DIR to a shared cache
#   (${KIBAN_SHARED_TARGET_DIR:-$HOME/.cache/kiban-omega-target}) unless already set
#   or --isolated-target is passed.
# - Refuses to run in a checkout whose built library is in use by a running program.
# - With --bg, runs under nice -n 19 (and taskset -c "$KIBAN_BG_CPUS" if set) with
#   capped Cargo jobs (${KIBAN_BG_JOBS:-4}) so foreground work and benchmarks stay quiet.
set -euo pipefail

BG=0
ISOLATED=0
AUDIT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bg) BG=1; shift ;;
        --isolated-target) ISOLATED=1; shift ;;
        --audit-worktrees) AUDIT=1; shift ;;
        -h|--help)
            sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --) shift; break ;;
        *) break ;;
    esac
done

if [[ $AUDIT -eq 1 ]]; then
    echo "=== Git worktree target/ disk usage ==="
    while IFS= read -r wt; do
        if [[ -d "$wt/target" ]]; then
            du -sh "$wt/target"
        else
            printf "0\t%s/target (absent)\n" "$wt"
        fi
    done < <(git worktree list --porcelain | awk '/^worktree / {print substr($0, 10)}')
    exit 0
fi

if [[ $# -eq 0 ]]; then
    echo "usage: tools/agent-cargo.sh [--bg] [--isolated-target] <cargo-args...>" >&2
    exit 2
fi

# Never build under a running memory server.
if command -v python3 >/dev/null 2>&1; then
    python3 "$(dirname "${BASH_SOURCE[0]}")/agent-guards.py" --not-live
fi

# Disable incremental compilation when sccache is configured so builds hit the cache.
if [[ -z "${CARGO_INCREMENTAL:-}" ]]; then
    if [[ "${RUSTC_WRAPPER:-}" == *sccache* ]] || grep -qs 'rustc-wrapper.*sccache' "${CARGO_HOME:-$HOME/.cargo}/config.toml" 2>/dev/null; then
        export CARGO_INCREMENTAL=0
    fi
fi

# In linked worktrees (where .git is a file), share CARGO_TARGET_DIR by default.
if [[ $ISOLATED -eq 0 && -z "${CARGO_TARGET_DIR:-}" && -f .git ]]; then
    export CARGO_TARGET_DIR="${KIBAN_SHARED_TARGET_DIR:-$HOME/.cache/kiban-omega-target}"
fi

CMD=(cargo)
if [[ $BG -eq 1 ]]; then
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-${KIBAN_BG_JOBS:-4}}"
    if [[ -n "${KIBAN_BG_CPUS:-}" ]] && command -v taskset >/dev/null 2>&1; then
        CMD=(nice -n 19 taskset -c "$KIBAN_BG_CPUS" "${CMD[@]}")
    elif command -v nice >/dev/null 2>&1; then
        CMD=(nice -n 19 "${CMD[@]}")
    fi
fi

exec "${CMD[@]}" "$@"

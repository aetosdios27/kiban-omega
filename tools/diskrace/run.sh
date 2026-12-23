#!/usr/bin/env bash
# Run diskrace inside a memory-capped debian:stable-slim container.
# Usage:
#   ./run.sh <kiban|rocksdb> <data_dir> [--memory 1g] [extra diskrace args...]
#
# --memory accepts Docker units (e.g. 256m, 1g); it sets both --memory and
# --memory-swap so page cache counts toward the cap, and forwards --memory <MiB>
# to diskrace automatically.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${DISKRACE_BIN:-$SCRIPT_DIR/target/release/diskrace}"
IMAGE="${DISKRACE_IMAGE:-debian:stable-slim}"
TIMEOUT="${DISKRACE_TIMEOUT:-290}"

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <kiban|rocksdb> <data_dir> [--memory 1g] [diskrace args...]" >&2
    exit 2
fi

ENGINE="$1"
DATA_DIR="$2"
shift 2

MEM="1g"
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --memory)
            MEM="$2"
            shift 2
            ;;
        --memory=*)
            MEM="${1#--memory=}"
            shift
            ;;
        *)
            EXTRA+=("$1")
            shift
            ;;
    esac
done

# Convert Docker memory string (e.g. 256m, 1g, 1024M) to MiB for diskrace.
to_mib() {
    local s="${1,,}"
    if [[ "$s" =~ ^([0-9]+)g$ ]]; then
        echo $(( ${BASH_REMATCH[1]} * 1024 ))
    elif [[ "$s" =~ ^([0-9]+)m$ ]]; then
        echo "${BASH_REMATCH[1]}"
    elif [[ "$s" =~ ^([0-9]+)$ ]]; then
        echo "$s"
    else
        echo "unsupported --memory value: $1 (use e.g. 256m or 1g)" >&2
        exit 2
    fi
}

MEM_MIB="$(to_mib "$MEM")"

if [[ ! -x "$BIN" ]]; then
    echo "binary not found: $BIN (build with: cargo build --release -j 8)" >&2
    exit 1
fi

mkdir -p "$DATA_DIR"
ABS_DATA="$(cd "$DATA_DIR" && pwd)"
if [[ -n "$(ls -A "$ABS_DATA")" ]]; then
    echo "error: data directory $ABS_DATA is not empty" >&2
    exit 1
fi

ABS_BIN_DIR="$(cd "$(dirname "$BIN")" && pwd)"
BIN_NAME="$(basename "$BIN")"
RUNNER="${DISKRACE_RUNNER:-docker}"

if [[ "$RUNNER" == "systemd" ]]; then
    # Same cgroup v2 memory.max + memory.swap.max=0 cap without overlayfs.
    exec timeout "$TIMEOUT" systemd-run --user --scope --quiet \
        -p "MemoryMax=${MEM_MIB}M" \
        -p "MemorySwapMax=0" \
        env "MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}" \
        "$ABS_BIN_DIR/$BIN_NAME" "$ENGINE" "$ABS_DATA" --memory "$MEM_MIB" "${EXTRA[@]}"
fi

exec timeout "$TIMEOUT" docker run --rm --init \
    --network none \
    --user "$(id -u):$(id -g)" \
    --memory "$MEM" \
    --memory-swap "$MEM" \
    --security-opt seccomp=unconfined \
    -e "MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}" \
    -v "$ABS_BIN_DIR:/bin_ro:ro" \
    -v "$ABS_DATA:/data" \
    -w /data \
    "$IMAGE" \
    "/bin_ro/$BIN_NAME" "$ENGINE" /data --memory "$MEM_MIB" "${EXTRA[@]}"

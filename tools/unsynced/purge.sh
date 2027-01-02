#!/usr/bin/env bash
# Runs the purge crash-state check under the strict POSIX persistence model.
# usage: tools/unsynced/purge.sh [posix|ext4]
# UNSYNCED may point at an unsynced binary; BIN may point at a built purge_probe.
set -euo pipefail
cd "$(dirname "$0")/../.."

profile=${1:-posix}
if [[ -z ${UNSYNCED:-} ]]; then
    unsynced=$(command -v unsynced || true)
    if [[ -z $unsynced ]]; then
        unsynced=$HOME/.cache/kiban-tools/t-tools/release/unsynced
    fi
else
    unsynced=$UNSYNCED
fi

if [[ -z ${BIN:-} ]]; then
    cargo build --release --example purge_probe
    BIN=${CARGO_TARGET_DIR:-target}/release/examples/purge_probe
fi
bin=$(realpath "$BIN")
unsynced=$(realpath "$unsynced")

if command -v podman >/dev/null && podman image exists kibantools >/dev/null 2>&1; then
    exec timeout "${TIMEOUT:-180}" podman run --rm --network none --cpus 4 --memory 3g \
        --tmpfs /work:size=1500m -e TMPDIR=/work \
        -v "$bin":/p:ro -v "$unsynced":/u:ro kibantools \
        /u run --profile "$profile" \
        --check "timeout 20 /p check {dir} {marks}" -- /p write {dir}
fi

if command -v strace >/dev/null; then
    exec timeout "${TIMEOUT:-180}" "$unsynced" run --profile "$profile" \
        --check "$bin check {dir} {marks}" -- "$bin" write {dir}
fi

echo "needs podman with the kibantools image or strace on PATH" >&2
exit 2

#!/usr/bin/env bash
# Power cuts on a simulated drive, see powercut.py. Needs Docker and /dev/kvm, but no root.
# usage: tools/powercut/run.sh [--fs ext4|btrfs] [--load keys|memories|mcp|paced|reference] [--cold ram|disk|move] [--rounds N] [--cuts N] [--seed N] [--old N] [--lie]
# --load mcp runs the MCP server with the Python of this machine and the library in LIB.
# --load paced is the same server with four clients that save about once a second each.
# --load reference gives that load to the reference memory server of the MCP project, version
# REFERENCE from npm, and is expected to fail. It needs npm, and uses the Node.js of this machine.
# With --old N, OLD is a power_cut of an earlier version, which writes the first N rounds.
set -euo pipefail
cd "$(dirname "$0")/../.."
kernel=${KERNEL:-/usr/lib/modules/$(uname -r)/vmlinuz} # with ext4, btrfs and virtio built in
if [[ -z ${BIN:-} ]]; then
    cargo build -q --release --example power_cut
    BIN=${CARGO_TARGET_DIR:-target}/release/examples/power_cut
fi
docker build -q -t kiban-powercut - >/dev/null <<'D'
FROM alpine:latest
RUN apk add --no-cache qemu-system-x86_64 python3 busybox-static e2fsprogs btrfs-progs cpio
D
in=$(mktemp -d)
trap 'rm -r "$in"' EXIT
mkdir -p "$in/root"/{bin,proc,sys,dev}
cp tools/powercut/powercut.py "$in"
cp "$kernel" "$in/vmlinuz"
install -m755 tools/powercut/init "$in/root"
install -m755 "$BIN" "$in/root/power_cut"
[[ -z ${OLD:-} ]] || install -m755 "$OLD" "$in/root/power_cut_old"
for lib in $(ldd "$BIN" | grep -oE '/[^ ]+'); do install -Dm755 "$lib" "$in/root$lib"; done
if [[ " $* " =~ " --load "(mcp|paced|reference)" " ]]; then
    if [[ -z ${LIB:-} ]]; then
        cargo build -q --release -p kiban-omega-ffi
        LIB=${CARGO_TARGET_DIR:-target}/release/libkiban_omega_ffi.so
    fi
    python=$(python3 -c 'import os, sys; print(os.path.realpath(sys.executable))')
    std=$(python3 -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
    mkdir -p "$in/root/python" "$in/root/usr/bin" "$in/root$std"
    tar -C "$std" -c --exclude=site-packages --exclude=test --exclude=idlelib --exclude=ensurepip --exclude='config-*' . | tar -C "$in/root$std" -x
    cp -r "${MCP:-bindings/python}"/kiban_omega{,_mcp} tools/powercut/{mcp,reference}_cut.py "$in/root/python"
    install -m755 "$python" "$in/root/usr/bin/python3"
    install -m755 "$LIB" "$in/root/python/libkiban_omega_ffi.so"
    for lib in $(ldd "$python" "$LIB" "$std"/lib-dynload/*.so | grep -oE '/[^ ]+ \(' | tr -d ' (' | sort -u); do
        [[ $lib == "$std"/* || $lib == "$LIB" ]] || install -Dm755 "$lib" "$in/root$lib"
    done
    if [[ " $* " == *" --load reference "* ]]; then
        node=$(readlink -f "$(which node)")
        mkdir "$in/root/node"
        npm install --silent --ignore-scripts --no-audit --no-fund --prefix "$in/root/node" \
            "@modelcontextprotocol/server-memory@${REFERENCE:-2.2.4}"
        install -m755 "$node" "$in/root/node/node"
        for lib in $(ldd "$node" | grep -oE '/[^ ]+ \(' | tr -d ' ('); do install -Dm755 "$lib" "$in/root$lib"; done
    fi
    set -- --memory 1536 "$@"
fi
docker run --rm --init --network none --device /dev/kvm --cpus "${CPUS:-4}" --cpu-shares 128 \
    --memory "${MEM:-4g}" --memory-swap "${MEM:-4g}" --blkio-weight 10 \
    --tmpfs /w:size=2g --tmpfs /r:exec -v "$in:/src:ro" kiban-powercut sh -c '
        mkdir /in && cp /src/vmlinuz /in && cp -a /src/root/. /r && cp /bin/busybox.static /r/bin/busybox &&
        (cd /r && find . | cpio -o -H newc --quiet) > /in/initrd && exec python3 /src/powercut.py "$@"' sh "$@"

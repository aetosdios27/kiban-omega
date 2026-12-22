#!/usr/bin/env bash
# Power cuts on a simulated drive, see powercut.py. Needs Docker and /dev/kvm, but no root.
# usage: tools/powercut/run.sh [--fs ext4|btrfs] [--cold ram|disk|move] [--rounds N] [--cuts N] [--seed N] [--lie]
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
install -m755 tools/powercut/init "$BIN" "$in/root"
for lib in $(ldd "$BIN" | grep -oE '/[^ ]+'); do install -Dm755 "$lib" "$in/root$lib"; done
docker run --rm --init --network none --device /dev/kvm --cpus "${CPUS:-4}" --cpu-shares 128 \
    --memory "${MEM:-4g}" --memory-swap "${MEM:-4g}" --blkio-weight 10 \
    --tmpfs /w:size=2g --tmpfs /r:exec -v "$in:/src:ro" kiban-powercut sh -c '
        mkdir /in && cp /src/vmlinuz /in && cp -a /src/root/. /r && cp /bin/busybox.static /r/bin/busybox &&
        (cd /r && find . | cpio -o -H newc --quiet) > /in/initrd && exec python3 /src/powercut.py "$@"' sh "$@"

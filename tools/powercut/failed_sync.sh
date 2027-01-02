#!/usr/bin/env bash
# A drive refuses writes for a moment, the process restarts, and the next one saves. That save has
# to be there once the page cache is gone. Runs 14 times on ext4 in a virtual machine.
# Needs Docker, /dev/kvm, and the device mapper module of the running kernel, but no root.
# usage: tools/powercut/failed_sync.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
trials=14
modules=/usr/lib/modules/$(uname -r)
cargo build -q --release --example failed_sync
probe=${CARGO_TARGET_DIR:-target}/release/examples/failed_sync
docker build -q -t kiban-powercut - >/dev/null <<'D'
FROM alpine:latest
RUN apk add --no-cache qemu-system-x86_64 python3 busybox-static e2fsprogs btrfs-progs cpio
D
in=$(mktemp -d)
trap 'rm -r "$in"' EXIT
root=$in/root
mkdir -p "$root"/{bin,usr/bin,proc,sys,dev,m,tmp,run}
cp "${KERNEL:-$modules/vmlinuz}" "$in/vmlinuz"
zstd -qdc "$modules/kernel/drivers/md/dm-mod.ko.zst" > "$root/dm-mod.ko"
for bin in "$probe" "$(command -v dmsetup)" "$(command -v mke2fs)"; do
    install -m755 "$bin" "$root/usr/bin/"
    for lib in $(ldd "$bin" | grep -oE '/[^ ]+'); do install -Dm755 "$lib" "$root$lib"; done
done
cat > "$root/init" <<'I'
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev
export PATH=/bin:/usr/bin RUST_BACKTRACE=0
insmod /dm-mod.ko
size=$(blockdev --getsz /dev/vda)
# The metadata of ext4 comes first and is spared. Otherwise ext4 stops all writes for good.
data=58000
whole="0 $size linear /dev/vda 0"
swap() { dmsetup --noudevsync suspend --nolockfs disk; dmsetup load disk; dmsetup --noudevsync resume disk; }
for trial in $(seq $trials); do
    rm -f /tmp/*
    mke2fs -q -F -t ext4 -E packed_meta_blocks=1 /dev/vda 2>/dev/null
    echo "$whole" | dmsetup --noudevsync create disk
    mount -t ext4 /dev/dm-0 /m
    failed_sync first /m/db & first=$!
    while [ ! -s /tmp/first ]; do sleep 0.05; done
    sync
    printf '0 %s linear /dev/vda 0\n%s %s error\n' $data $data $((size - data)) | swap
    touch /tmp/go
    wait $first
    echo "$whole" | swap
    # Linux may report the error to the first one that opens the file. Whoever that is tries again.
    for i in 1 2 3; do [ -s /tmp/later ] || failed_sync later /m/db; done
    umount /m
    mount -t ext4 /dev/dm-0 /m
    failed_sync check /m/db
    umount /m
    dmsetup --noudevsync remove disk
done
poweroff -f
I
chmod +x "$root/init"
timeout 100 docker run --rm --init --network none --device /dev/kvm --cpus 4 --memory 3g --memory-swap 3g \
    --tmpfs /w:size=1g --tmpfs /r:exec -v "$in:/src:ro" kiban-powercut sh -c '
        cp -a /src/root/. /r && cp /bin/busybox.static /r/bin/busybox &&
        (cd /r && find . | cpio -o -H newc --quiet) > /w/initrd && truncate -s 300M /w/disk &&
        exec qemu-system-x86_64 -enable-kvm -cpu host -smp 2 -m 1024 -nographic -no-reboot \
            -kernel /src/vmlinuz -initrd /w/initrd -drive file=/w/disk,format=raw,if=virtio,cache=unsafe \
            -append "console=ttyS0 quiet panic=-1 rdinit=/init trials='$trials'"' > "$in/log" || true
count() { grep -c "$1" "$in/log" || true; }
echo "of $trials: sync refused $(count 'sync: REFUSED'), later save confirmed $(count 'later: CONFIRMED')," \
    "first save there $(count 'first: THERE'), later save there $(count 'later: THERE')"
for line in 'sync: REFUSED' 'later: CONFIRMED' 'first: THERE' 'later: THERE'; do
    [[ $(count "$line") == "$trials" ]] || { tail -40 "$in/log"; exit 1; }
done

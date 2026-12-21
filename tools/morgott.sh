#!/usr/bin/env bash
# Run from the repo root via sudo. Never accepts an external device.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
: "${SUDO_USER:?run via sudo}"
bin=$(realpath target/debug/examples/flakey)
tmp=$(mktemp -d /var/tmp/omega.XXXXXXXX)
name=${tmp##*/}
mnt=$tmp/mnt
data= log= mapped=0
cleanup() {
    set +e
    if mountpoint -q "$mnt"; then umount "$mnt" || return 1; fi
    if ((mapped)); then dmsetup remove --retry "$name" || return 1; fi
    for dev in "$log" "$data"; do
        if [[ -n $dev ]]; then losetup -d "$dev" || return 1; fi
    done
    rm -f "$tmp"/{data,base,log,clone}
    rmdir "$mnt" "$tmp"
}
trap cleanup EXIT
mkdir "$mnt"
chmod 711 "$tmp"
truncate -s 128M "$tmp/data" "$tmp/log"
data=$(losetup --find --show "$tmp/data")
log=$(losetup --find --show "$tmp/log")
mkfs.ext4 -q -E lazy_itable_init=0,lazy_journal_init=0 "$data"
opts=nodev,nosuid,noexec,nodiscard
mount -o "$opts" "$data" "$mnt"
mkdir "$mnt/db"
chown "$SUDO_USER" "$mnt/db"
probe() { runuser -u "$SUDO_USER" -- timeout 30 "$bin" "$1" "$mnt/db"; }
probe seed
umount "$mnt"
blockdev --flushbufs "$data"
cp "$tmp/data" "$tmp/base"
dmsetup create "$name" --table "0 $(blockdev --getsz "$data") log-writes $data $log"
mapped=1
mount -o "$opts" "/dev/mapper/$name" "$mnt"
probe update
sync -f "$mnt"
dmsetup message "$name" 0 mark committed
probe compact
sync -f "$mnt"
dmsetup message "$name" 0 mark compacted
umount "$mnt"
dmsetup remove --retry "$name"
mapped=0
blockdev --flushbufs "$log"
coproc REPLAY { python3 -I tools/log-prefix.py "$tmp/base" "$tmp/log" "$tmp/clone"; }
pid=$REPLAY_PID
exec 3<&"${REPLAY[0]}" 4>&"${REPLAY[1]}"
n=0
while read -r cut mode <&3; do
    echo "replaying prefix $cut ($mode)"
    mount -t ext4 -o "loop,$opts" "$tmp/clone" "$mnt"
    probe "$mode"
    umount "$mnt"
    n=$((n+1))
    echo next >&4
done
wait "$pid"
((n >= 4))
echo "verified $n ext4 prefixes"

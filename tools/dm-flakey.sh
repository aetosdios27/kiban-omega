#!/usr/bin/env bash
# cargo build --example flakey && sudo bash tools/dm-flakey.sh
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
: "${SUDO_USER:?run via sudo from the repository root}"
bin=$(realpath target/debug/examples/flakey)
test -x "$bin"
tmp=$(mktemp -d /var/tmp/kiban.XXXXXXXX)
name=${tmp##*/}
mnt=$tmp/mnt
loop=
mapped=0
cleanup() {
    set +e
    if mountpoint -q "$mnt"; then umount "$mnt" || return 1; fi
    if ((mapped)); then dmsetup remove --retry "$name" || return 1; fi
    if [[ -n $loop ]]; then losetup -d "$loop" || return 1; fi
    rm -f "$tmp/disk"
    rmdir "$mnt" "$tmp"
}
trap cleanup EXIT
mkdir "$mnt"
chmod 711 "$tmp"
truncate -s 128M "$tmp/disk"
loop=$(losetup --find --show "$tmp/disk")
sectors=$(blockdev --getsz "$loop")
linear="0 $sectors linear $loop 0"
dmsetup create "$name" --table "$linear"
mapped=1
dev=/dev/mapper/$name
mkfs.ext4 -q -E lazy_itable_init=0,lazy_journal_init=0 "$dev"
mount -o nodev,nosuid,noexec "$dev" "$mnt"
mkdir "$mnt/db"
chown "$SUDO_USER" "$mnt/db"
probe() { runuser -u "$SUDO_USER" -- timeout 20 "$bin" "$1" "$mnt/db"; }
probe seed
sync -f "$mnt"
dmsetup reload "$name" --table "0 $sectors flakey $loop 0 0 120 1 error_writes"
dmsetup resume "$name"
dmsetup table "$name"
probe fault
# A failed ext4 journal can prevent a live table swap from freezing the fs.
umount "$mnt"
dmsetup remove --retry "$name"
mapped=0
mount -t ext4 -o nodev,nosuid,noexec "$loop" "$mnt"
probe verify

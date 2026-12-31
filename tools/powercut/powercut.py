"""Cuts the power of a virtual machine while kiban-omega writes, and checks what is left.

The machine's disk is a drive simulated here, over NBD. It logs each write, each flush, and
when it answered them. A real drive promises only one thing: what it had confirmed before a
flush began is safe once that flush is confirmed. So for a power cut at any moment, writes
not covered by that may be there, or not, or in part, in any combination. From one run this
builds many such disks. A second machine mounts each and checks the database on it.
"""
import argparse
import asyncio
import bisect
import collections
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import time

MB = 1 << 20
BLOCK = 4096  # what a drive writes in one piece
SLOTS = 8
DISK = 256 * MB
# What the disks had on them at the cut, to see that the interesting moments are covered.
SEEN = {"a hot checkpoint": "checkpoint-", "a half-made segment": "segment.tmp", "a cold checkpoint": "kiban_omega.ckpt",
        "a half-made file": "tmp", "cold runs": "/cold/"}


LOADS = {"keys": ("explicit", "budget"), "memories": ("memory", "memory-small"), "mcp": ("mcp", "mcp"),
         # Four clients that save about once a second each: the server of this repository, and the
         # reference memory server of the MCP project.
         "paced": ("paced", "paced"), "reference": ("reference", "reference")}
PACED = "paced", "reference"


class Log(list):
    """The events of a drive, and when each happened."""

    def __init__(self):
        super().__init__()
        self.at = []

    def append(self, event):
        super().append(event)
        self.at.append(time.time())


class Drive:
    def __init__(self, image, rng):
        self.image, self.rng, self.log, self.t0 = image, rng, Log(), None

    async def serve(self, r, w, acks):
        try:
            await self.talk(r, w, acks)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            w.close()

    async def talk(self, r, w, acks):
        size = MB if acks else len(self.image)
        w.write(b"NBDMAGICIHAVEOPT" + struct.pack(">H", 3))
        await r.readexactly(4)
        while True:
            _, opt, n = struct.unpack(">QII", await r.readexactly(16))
            data = await r.readexactly(n)
            reply = lambda kind, d=b"": w.write(struct.pack(">QIII", 0x3E889045565A9, opt, kind, len(d)) + d)
            if opt in (6, 7):  # INFO, GO
                reply(3, struct.pack(">HQH", 0, size, 1 | 4 | 8))  # can flush, can write through
                reply(1)
                if opt == 7:
                    break
            else:
                reply(0x80000001)
                del data
        loop, log = asyncio.get_running_loop(), self.log
        ack_disk = bytearray(size) if acks else None
        while True:
            _, flags, kind, handle, at, n = struct.unpack(">IHHQQI", await r.readexactly(28))

            def done(event=None, handle=handle):
                if w.is_closing():
                    return
                if event:
                    log.append(event)
                w.write(struct.pack(">IIQ", 0x67446698, 0, handle))

            if kind == 0:
                src = ack_disk if acks else self.image
                w.write(struct.pack(">IIQ", 0x67446698, 0, handle) + src[at : at + n])
            elif kind == 1:
                data = await r.readexactly(n)
                if acks:
                    log.append(("ack", at // 512, struct.unpack("<Q", data[:8])[0]))
                    self.t0 = self.t0 or time.time()
                    done()
                    continue
                self.image[at : at + n] = data
                me = len(log)
                log.append(("write", at, data))
                loop.call_later(self.rng.uniform(0, 0.0004), done, ("written", me, bool(flags & 1)))
            elif kind == 3:
                me = len(log)
                log.append(("flush",))
                loop.call_later(self.rng.uniform(0.0002, 0.003), done, ("flushed", me))
            elif kind == 2:
                raise ConnectionError
            else:
                raise RuntimeError(f"NBD request {kind}")


def qemu(kernel_args, drives, cpus, memory):
    cmd = ["qemu-system-x86_64", "-M", "q35,accel=kvm", "-cpu", "host", "-smp", str(cpus), "-m", str(memory)]
    cmd += ["-display", "none", "-serial", "stdio", "-monitor", "none", "-no-reboot", "-nic", "none"]
    cmd += ["-kernel", "/in/vmlinuz", "-initrd", "/in/initrd"]
    cmd += ["-append", "console=ttyS0 loglevel=3 panic=-1 " + " ".join("pc." + a for a in kernel_args)]
    for d in drives:
        cmd += ["-drive", d + ",if=virtio,format=raw"]
    return cmd


async def run_and_cut(image, a, rng, load, early, cold, old):
    """Let the machine write, kill it at a random moment, and return the drive's log."""
    drive = Drive(image, rng)
    servers = []
    for name, acks in (("disk", False), ("acks", True)):
        path = f"/w/{name}.sock"
        if os.path.exists(path):
            os.unlink(path)
        servers.append(await asyncio.start_unix_server(lambda r, w, k=acks: drive.serve(r, w, k), path, limit=64 * MB))
    drives = [f"file=nbd+unix:///?socket=/w/{n}.sock,cache={c}" for n, c in (("disk", "none"), ("acks", "none"))]
    vm = await asyncio.create_subprocess_exec(
        *qemu(["mode=write", f"fs={a.fs}", f"load={load}", f"cold={cold}", f"old={old:d}"], drives, a.cpus, a.memory), stdout=open("/w/serial", "wb")
    )
    start, serial = time.time(), lambda: open("/w/serial", errors="replace").read()
    wait_for = "opening" if early else None
    while (wait_for not in serial()) if early else drive.t0 is None:
        await asyncio.sleep(0.005)
        if vm.returncode is not None or "WRITER-DIED" in serial() or time.time() - start > 60:
            sys.exit("the writer died by itself:\n" + serial()[-3000:])
    await asyncio.sleep(rng.uniform(0, 0.15) if early else rng.uniform(65, 85) if load in PACED else rng.uniform(0.3, a.seconds))
    if "WRITER-DIED" in serial():
        sys.exit("the writer died by itself:\n" + serial()[-3000:])
    vm.kill()
    await vm.wait()
    for s in servers:
        s.close()
    await asyncio.sleep(0.05)
    return drive.log


def cuts(log, n, rng, load):
    """Moments to cut the power: half of them at the most delicate ones."""
    if load in PACED:  # Any moment after the first confirmed save is as likely as any other.
        first = next(i for i, e in enumerate(log) if e[0] == "ack")
        return sorted(bisect.bisect(log.at, rng.uniform(log.at[first], log.at[-1])) for _ in range(n))
    acks = [i + 1 for i, e in enumerate(log) if e[0] == "ack"]
    flushes = [i for i, e in enumerate(log) if e[0] == "flushed"]
    out = []
    for i in range(n):
        pool = (acks, flushes, None, None)[i % 4]
        out.append(rng.choice(pool) if pool else rng.randrange(len(log) + 1))
    return sorted(out)


def crash_images(base, log, points, acked, rng, lie):
    """Yield (acks, disk, description) for a power cut after each `points` events."""
    settled = bytearray(base)
    writes, first = [], 0  # [at, data, position in the log], and how many are in `settled`
    confirmed, through, covered, seen = {}, set(), 0, 0
    acked = list(acked)
    for k in points:
        for i in range(seen, k):
            e = log[i]
            if e[0] == "write":
                writes.append((e[1], e[2], i))
            elif e[0] == "written":
                confirmed[e[1]] = i
                if e[2]:
                    through.add(e[1])
            elif e[0] == "flushed" and not lie:
                covered = max(covered, e[1])
            elif e[0] == "ack":
                acked[e[1]] = max(acked[e[1]], e[2])
        seen = k
        safe = lambda i: i in through or confirmed.get(i, 1 << 60) < covered
        while first < len(writes) and safe(writes[first][2]):
            at, data, _ = writes[first]
            settled[at : at + len(data)] = data
            first += 1
        rest = writes[first:]
        loose = sum(not safe(i) for _, _, i in rest)
        how = rng.choice(["none", "all", "some", "some", "torn", "torn", "all but one"])
        unlucky = rng.randrange(max(loose, 1))
        disk, lost = bytearray(settled), 0
        nth = 0
        for at, data, i in rest:
            if safe(i):
                disk[at : at + len(data)] = data
                continue
            if how == "torn":
                for o in range(0, len(data), BLOCK):
                    if rng.random() < 0.5:
                        disk[at + o : at + o + len(data[o : o + BLOCK])] = data[o : o + BLOCK]
                    else:
                        lost += 1
            elif how == "all" or how == "some" and rng.random() < 0.5 or how == "all but one" and nth != unlucky:
                disk[at : at + len(data)] = data
            else:
                lost += 1
            nth += 1
        yield list(acked), disk, k, f"after event {k}/{len(log)}, {loose} writes unflushed, kept {how}, lost {lost}"


def save(path, disk):
    """Sparsely."""
    zero = bytes(MB)
    with open(path, "wb") as f:
        f.truncate(len(disk))
        for o in range(0, len(disk), MB):
            part = disk[o : o + MB]
            if part != zero:
                f.seek(o)
                f.write(part)


def check(batch, a, load, cold):
    """Boot a machine that mounts and verifies these disks. Returns a result for each."""
    acks = bytearray(MB)
    for i, (acked, *_) in enumerate(batch):
        struct.pack_into(f"<{len(acked)}Q", acks, i * 512, *acked)
    save("/w/acked", acks)
    drives = ["file=/w/acked,cache=unsafe"] + [f"file=/w/c{i},cache=unsafe" for i in range(len(batch))]
    p = subprocess.run(
        qemu(["mode=verify", f"fs={a.fs}", f"load={load}", f"n={len(batch)}", f"cold={cold}"], drives, a.cpus, a.memory),
        capture_output=True, text=True, errors="replace", timeout=600,
    )
    found = {int(m[1]): m[2].strip() for m in re.finditer(r"RESULT (\d+) (.*)", p.stdout)}
    return [found.get(i, "NO RESULT " + p.stdout[-500:]) for i in range(len(batch))]


def losses(log, k, result):
    """The ages in seconds of the confirmed saves that a power cut after `k` events has lost."""
    if not (m := re.search(r"NEWEST (\d+) (\d+) (\d+) (\d+)", result)):
        sys.exit(f"no newest saves after a cut: {result[:700]}")
    newest, confirmed = list(map(int, m.groups())), {}
    for e, at in zip(log[:k], log.at):
        if e[0] == "ack":
            confirmed.setdefault((e[1], e[2] // 2), at)
    return [log.at[k - 1] - at for (t, step), at in confirmed.items() if step > newest[t]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fs", choices=["ext4", "btrfs"], default="ext4")
    p.add_argument("--cold", choices=["ram", "disk", "move"], default="ram", help="where the cold tier is")
    p.add_argument("--load", choices=LOADS, default="keys", help="what to write")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cuts", type=int, default=39, help="simulated power cuts per round, besides the real kill")
    p.add_argument("--seconds", type=float, default=2.0, help="longest time to write before the kill")
    p.add_argument("--cpus", type=int, default=3)
    p.add_argument("--memory", type=int, default=640, help="of a machine, in MB")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--old", type=int, default=0, help="rounds that the version in $OLD writes, before this one takes over")
    p.add_argument("--failures", type=int, default=12, help="how many to show")
    p.add_argument("--lie", action="store_true", help="a drive that ignores flushes: this must fail")
    a = p.parse_args()
    rng = random.Random(a.seed)

    with open("/w/fresh", "wb") as f:
        f.truncate(DISK)
    subprocess.run([f"mkfs.{a.fs}", "-q", "/w/fresh"], check=True)
    image, acked = bytearray(open("/w/fresh", "rb").read()), [0] * 4
    tally, failures, kinds, seen, t0 = collections.Counter(), [], collections.Counter(), collections.Counter(), time.time()
    damaged = 0  # cuts after which the reference server had to skip lines of its file
    lost = []  # with a paced load, for each cut the ages of the confirmed saves that are gone
    for round in range(a.rounds):
        base, load, early = bytes(image), LOADS[a.load][round % 2], round % 4 == 3 and a.load not in PACED
        # `move` starts in RAM, and cuts the power for the first time while it moves to disk.
        cold = a.cold if a.cold != "move" else "ram" if round < 3 else "disk"
        old = round < a.old
        log = asyncio.run(run_and_cut(image, a, rng, load, early, cold, old))
        kinds.update(e[0] for e in log)
        now = list(acked)
        for e in log:
            if e[0] == "ack":
                now[e[1]] = max(now[e[1]], e[2])
        checked = half = 0
        todo = crash_images(base, log, cuts(log, a.cuts, rng, load), acked, rng, a.lie)
        acked, batch, more, steps = now, [(now, len(log), "machine killed, drive kept its power")], True, []
        save("/w/c0", image)
        while more:
            while len(batch) < SLOTS and (more := (c := next(todo, None)) is not None):
                save(f"/w/c{len(batch)}", c[1])
                batch.append((c[0], *c[2:]))
                del c
            for (_, k, how), result in zip(batch, check(batch, a, load, cold) if batch else []):
                ok = result.startswith("0 ")
                if load in PACED:
                    lost.append(losses(log, k, result))
                    damaged += "malformed line" in result
                result, _, files = result.partition(" FILES ")
                for what, name in SEEN.items():
                    seen[what] += name in files
                tally["ok" if ok else "failed"] += 1
                if ok and (m := re.search(r"steps (\d+)", result)):
                    steps.append(int(m[1]))
                if ok and (m := re.search(r"confirmed (\d+)", result)):
                    checked += int(m[1])
                if ok and (m := re.search(r"half (\d+)", result)):
                    half += int(m[1])
                if not ok:
                    failures.append(f"round {round} ({load}, {cold}{', early' if early else ''}), {how}: {result}")
            batch = []
        print(f"{a.fs} round {round}: {load}, cold tier in {cold}{', killed while opening' if early else ''}{', old version' if old else ''}, {len(log)} events, "
              f"recovered up to step {max(steps, default=0)}, {f'{checked} confirmed memories checked, {half} unconfirmed ones half there, ' if a.load != 'keys' else ''}{tally['ok']} ok, {tally['failed']} failed, "
              f"{time.time() - t0:.0f} s", flush=True)
    print(f"{a.fs}: {sum(tally.values())} power cuts, {tally['failed']} failed; "
          f"{kinds['write']} writes, {kinds['flushed']} flushes, {kinds['ack']} acks")
    if lost:
        saves = sorted(map(len, lost))
        print(f"{a.fs}: {sum(map(bool, lost))} of {len(lost)} cuts lost confirmed saves; per cut {saves[0]} to {saves[-1]}, "
              f"median {statistics.median(saves)}; the oldest was confirmed {max(map(max, filter(None, lost)), default=0):.1f} s before the cut")
        if damaged:
            print(f"{a.fs}: after {damaged} of the cuts, the server skipped damaged lines in its file")
    print("on the disks: " + ", ".join(f"{seen[w]} with {w}" for w in SEEN))
    if min(acked) == 0:
        failures.append("a thread never had a write confirmed, so this has tested nothing")
    for f in failures[: a.failures]:
        print("FAIL", f[:700])
    sys.exit(bool(failures))


main()

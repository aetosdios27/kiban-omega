"""Replay dm-log-writes v1 records onto disposable copies of a clean image."""

import os
import shutil
import struct
import sys

base, log, dst = sys.argv[1:]
with open(log, "rb") as f:
    magic, version, count, size = struct.unpack("<QQQI", f.read(28))
    if (magic, version) != (0x6A736677736872, 1) or size not in (512, 4096):
        raise ValueError("unknown log header")
    f.seek(size)
    writes = []
    marks = {}
    for i in range(count):
        header = f.read(size)
        sector, n, flags, length = struct.unpack_from("<QQQQ", header)
        if flags & 8:
            marks[header[32 : 32 + length].rstrip(b"\0")] = len(writes)
        elif flags & 4:
            raise ValueError("discard unsupported, mount with nodiscard")
        elif n:
            if (sector + n) * size > os.stat(base).st_size:
                raise ValueError("outside disposable image")
            writes.append((sector * size, f.tell(), n * size))
            f.seek(n * size, 1)
    ack = marks[b"committed"]
    end = marks[b"compacted"]
    if not 0 < ack < end <= len(writes):
        raise ValueError(marks)
    print("logged writes", len(writes), "marks", marks, file=sys.stderr)
    for cut in range(len(writes) + 1):
        shutil.copyfile(base, dst)
        with open(dst, "r+b") as out:
            for offset, pos, length in writes[:cut]:
                f.seek(pos)
                buf = f.read(length)
                if len(buf) != length:
                    raise EOFError()
                out.seek(offset)
                out.write(buf)
        print(cut, "both" if cut >= ack else "verify", flush=True)
        if input() != "next":
            raise RuntimeError("verification failed")

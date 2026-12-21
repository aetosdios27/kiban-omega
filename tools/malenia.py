"""Local SIGKILL trials, or an append-only witness on an independent host."""

import os
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path


def witness(stream, path, limit=None):
    with open(path, "xb") as log:
        count = 0
        for row in stream:
            if not row.endswith(b"\n"):
                break
            i, a, b = map(int, row.split())
            if i != count + 1 or min(a, b) <= 0:
                raise ValueError(row)
            log.write(row)
            log.flush()
            os.fsync(log.fileno())
            count = i
            if limit == i:
                return i
        if not count:
            raise ValueError("no complete gates")
        return count


if len(sys.argv) > 1:
    witness(sys.stdin.buffer, sys.argv[1])
else:
    binary = "target/debug/examples/malenia"
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for n in [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65]:
            path = Path(tmp) / str(n)
            log = path.with_suffix(".acks")
            with sp.Popen([binary, "write", path], stdout=sp.PIPE) as writer:
                try:
                    if witness(writer.stdout, log, n) != n:
                        raise RuntimeError("writer stopped before target gate")
                    time.sleep(n % 4 * 0.0001)
                    if writer.poll() is not None:
                        raise RuntimeError("writer exited before kill")
                finally:
                    writer.kill()
                    writer.wait(timeout=10)
                if writer.returncode != -9:
                    raise RuntimeError(writer.returncode)
            for _ in range(2):
                with log.open("rb") as acks:
                    sp.run([binary, "verify", path], stdin=acks, check=True, timeout=20)
            total += n
    print("16 SIGKILL trials,", total, "witnessed gates")

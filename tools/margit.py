"""Enumerate syscall faults on fresh copies. Run from repository root."""

import errno
import os
import shutil
import subprocess as sp
import tempfile
from pathlib import Path

binary = "target/debug/examples/flakey"
with tempfile.TemporaryDirectory() as root:
    so = str(Path(root) / "inject.so")
    sp.run(
        ["cc", "-shared", "-fPIC", "-Wall", "-Werror", "tools/margit.c", "-o", so],
        check=True,
    )
    base = Path(root) / "base"
    db = Path(root) / "db"

    def run(mode, path):
        sp.run([binary, mode, path], check=True, timeout=10, stderr=sp.DEVNULL)

    run("seed", base)
    total = 0
    for phase in ["update", "compact"]:
        if phase == "compact":
            run("update", base)

        def attempt(i, err, sticky, trace="", phase=phase):
            shutil.copytree(base, db)
            env = dict(
                os.environ,
                LD_PRELOAD=so,
                FAIL_AT=str(i),
                ERR=str(err),
                STICKY=str(sticky),
            )
            r = sp.run(
                [binary, phase, db],
                check=False,
                env=env,
                capture_output=True,
                timeout=10,
            )
            if not i or not err:
                if r.returncode:
                    print(i, err, sticky, r.stderr[:500])
                r.check_returncode()
            if i and r.stderr[:i] != trace[:i].encode():
                raise AssertionError("fault site missed")
            if r.returncode == 101 and f"code: {err},".encode() not in r.stderr:
                raise AssertionError(r.stderr)
            if r.returncode not in (0, 101):
                raise AssertionError(r)
            mode = "both" if phase == "compact" or r.returncode == 0 else "verify"
            run(mode, db)
            run(mode, db)
            shutil.rmtree(db)
            return r.stderr.decode()

        trace = attempt(0, 0, 0)
        print(phase, trace, flush=True)
        assert set(trace) <= set("dspwr") and "d" in trace
        assert ("r" in trace and "w" in trace) if phase == "compact" else "p" in trace
        for i, op in enumerate(trace, 1):
            for err in [errno.EIO, errno.ENOSPC] + ([0] if op in "wp" else []):
                for sticky in (0, 1):
                    attempt(i, err, sticky, trace)
                    total += 1
    print(total, "injections, two reopens each")

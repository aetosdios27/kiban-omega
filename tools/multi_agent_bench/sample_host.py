"""Optional diagnostic launcher. Keep profiled runs out of latency tables."""

import collections
import os
import runpy
import sys
import threading
import time
from pathlib import Path


def sample():
    counts = collections.Counter()
    output = Path(os.environ["BENCH_STACKS"]) / f"stack-{os.getpid()}.txt"
    while True:
        time.sleep(0.005)
        for tid, top in sys._current_frames().items():
            if tid == threading.get_ident():
                continue
            frame = top
            while frame and frame.f_code.co_name not in ("serve", "handle"):
                frame = frame.f_back
            if frame and Path(frame.f_code.co_filename).name in (
                "shared.py",
                "baselines.py",
            ):
                counts[
                    (
                        Path(top.f_code.co_filename).name,
                        top.f_code.co_name,
                        top.f_lineno,
                    )
                ] += 1
        # Save periodically because the host will be killed without cleanup.
        if counts.total() and counts.total() % 25 < 8:
            tmp = output.with_suffix(".tmp")
            tmp.write_text(str(counts.most_common(15)))
            tmp.replace(output)


if __name__ == "__main__":
    threading.Thread(target=sample, daemon=True).start()
    sys.argv.pop(0)
    if sys.argv[0] == "-m":
        sys.argv.pop(0)
        runpy.run_module(sys.argv[0], run_name="__main__")
    else:
        runpy.run_path(sys.argv[0], run_name="__main__")

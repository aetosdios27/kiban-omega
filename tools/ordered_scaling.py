"""Run from repo root after building the ordered_scaling release example.
Optionally supply an older build of the same example as the first argument.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

bins = [("sharded", "target/release/examples/ordered_scaling")]
if len(sys.argv) > 1:
    bins.insert(0, ("baseline", sys.argv[1]))
print("round,engine,work,threads,ops_s,p50_ns,p99_ns", flush=True)
for r in range(7):
    for work in ("insert", "overwrite", "file256"):
        for n in [1, 8] if work == "file256" else [1, 2, 4, 8]:
            for label, exe in bins if r % 2 == 0 else reversed(bins):
                with tempfile.TemporaryDirectory(dir="target") as tmp:
                    result = subprocess.check_output(
                        [exe, work, str(n), Path(tmp) / "db"], text=True, timeout=60
                    )
                    print(f"{r},{label},{result.strip()}", flush=True)

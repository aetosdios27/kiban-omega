"""Linux stress matrix, run after cargo build --release --example sustained."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

binary = sys.argv[1] if len(sys.argv) > 1 else "target/release/examples/sustained"
profiles = {
    "small": [131072, 512, 524288, 20, 3],
    "large": [32768, 4096, 262144, 30, 3],
    "million": [2000000, 64, 2097152, 10, 2],
    "soak": [2000000, 64, 2097152, 10, 24],
}
for name in sys.argv[2:] or ("small", "large", "million"):
    args = profiles[name]
    print(name, args, flush=True)
    if shutil.disk_usage("target").free < 10 << 30:
        raise RuntimeError("low disk space")
    with (
        tempfile.TemporaryDirectory(dir="target") as tmp,
        subprocess.Popen([binary, Path(tmp) / "db", *map(str, args)]) as p,
    ):
        for _ in range(900):
            try:
                if p.wait(timeout=1):
                    raise RuntimeError(p.returncode)
                break
            except subprocess.TimeoutExpired:
                info = Path("/proc/meminfo").read_text()
                if int(info.split("MemAvailable:")[1].split()[0]) < 3 * 1024 * 1024:
                    p.kill()
                    raise RuntimeError("low available RAM")
        else:
            p.kill()
            raise TimeoutError(name)

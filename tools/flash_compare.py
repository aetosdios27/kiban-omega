"""Run prebuilt controls and candidates sequentially on the same disk and trace."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(binary, profile):
    if profile == "arrival":
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            cmd = [binary, "--dir", Path(tmp) / "db", "--lanes", "4", "--keys",
                   "4096", "--value-size", "256", "--rate", "5000", "--ops", "4000",
                   "--write-pct", "20", "--seed", "42", "--compactions", "2",
                   "--sync-mode", "batch", "--sync-every", "64"]
            raw = subprocess.check_output(cmd, text=True, cwd=ROOT, timeout=120)
        assert "verified_keys=4096" in raw
        metrics = {"arrival_p99_us": r"latency.all_arrival .*? p99_us=([\d.]+)",
                   "arrival_max_us": r"latency.all_arrival .*? max_us=([\d.]+)"}
    else:
        raw = subprocess.check_output([sys.executable, "tools/sustained.py", binary, profile],
                                      text=True, cwd=ROOT)
        keys = {"small": 131072, "large": 32768, "million": 2000000, "soak": 2000000}
        assert f"verified={keys[profile]} " in raw
        metrics = {"ops_s": r"mixed ops/s=(\d+)", "read_p99_ns": r"read n=.*? p99=(\d+)",
                   "put_p99_ns": r"put n=.*? p99=(\d+)", "read_max_ns": r"read n=.*? max=(\d+)",
                   "put_max_ns": r"put n=.*? max=(\d+)", "peak_kib": r"VmHWM:\s+(\d+)",
                   "reopen_s": r"reopen=([\d.]+)s"}
    return raw, {k: float(re.search(pattern, raw)[1]) for k, pattern in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--before", type=Path, default=ROOT / "target/flash-before")
    parser.add_argument("--after", type=Path, default=ROOT / "target/release/examples")
    parser.add_argument("--profile", choices=["arrival", "small", "large", "million", "soak"],
                        default="arrival")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    name = "open_loop" if args.profile == "arrival" else "sustained"
    results = {"before": [], "after": []}
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
        bins = {}
        for tag in results:
            path = Path(tmp) / tag
            path.write_bytes((getattr(args, tag) / name).read_bytes())
            path.chmod(0o700)
            bins[tag] = path
            (args.out / f"{tag}.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n")
        for i in range(args.rounds):
            for tag in (list(results) if i % 2 == 0 else list(reversed(results))):
                raw, metrics = run(bins[tag], args.profile)
                (args.out / f"{tag}-{i}.txt").write_text(raw)
                results[tag].append(metrics)
                print(i, tag, metrics, flush=True)
    medians = {tag: {k: statistics.median(r[k] for r in rows) for k in rows[0]}
               for tag, rows in results.items()}
    (args.out / "summary.json").write_text(json.dumps(
        dict(profile=args.profile, runs=results, medians=medians), indent=2)+"\n")


if __name__ == "__main__":
    main()

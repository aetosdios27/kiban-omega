"""Linux stress matrix, run after cargo build --release --example sustained."""

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

PROFILES = {
    "small": [131072, 512, 524288, 20, 3],
    "large": [32768, 4096, 262144, 30, 3],
    "million": [2000000, 64, 2097152, 10, 2],
    "soak": [2000000, 64, 2097152, 10, 24],
}

METRIC_PATTERNS = [
    ("mixed_ops_s", re.compile(r"^mixed ops/s=(\d+(?:\.\d+)?)"), "ops/s"),
    ("steady_state_ops_s", re.compile(r"^steady_state ops/s=(\d+(?:\.\d+)?)"), "ops/s"),
    ("close_s", re.compile(r"^close=(\d+(?:\.\d+)?)s$"), "s"),
    ("reopen_s", re.compile(r"^reopen=(\d+(?:\.\d+)?)s$"), "s"),
]

LATENCY_RE = re.compile(
    r"^latency (get|put|sync) n=\d+ "
    r"p50=(\d+) p99=(\d+) p99\.9=(\d+) p99\.99=(\d+) max=(\d+) ns$"
)


def parse_metrics(lines: list[str]) -> dict[str, tuple[float, str]]:
    metrics: dict[str, tuple[float, str]] = {}
    for line in lines:
        s = line.strip()
        for key, pat, unit in METRIC_PATTERNS:
            m = pat.match(s)
            if m:
                metrics[key] = (float(m.group(1)), unit)
        lm = LATENCY_RE.match(s)
        if lm:
            op = lm.group(1)
            for idx, pct in enumerate(("p50", "p99", "p99.9", "p99.99", "max"), start=2):
                metrics[f"{op}_{pct}_ns"] = (float(lm.group(idx)), "ns")
    return metrics


def format_val(val: float, unit: str) -> str:
    if unit == "s":
        return f"{val:.3f}s"
    return f"{val:.0f}{(' ' + unit) if unit else ''}"


def run_once(binary: str, name: str, args: list[int]) -> list[str]:
    if shutil.disk_usage("target").free < 10 << 30:
        raise RuntimeError("low disk space")
    captured: list[str] = []
    with (
        tempfile.TemporaryDirectory(dir="target") as tmp,
        subprocess.Popen(
            [binary, Path(tmp) / "db", *map(str, args)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as p,
    ):
        assert p.stdout is not None

        def pump() -> None:
            assert p.stdout is not None
            for line in p.stdout:
                captured.append(line)
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        for _ in range(900):
            try:
                rc = p.wait(timeout=1)
                reader.join(timeout=5)
                if rc:
                    raise RuntimeError(rc)
                break
            except subprocess.TimeoutExpired:
                info = Path("/proc/meminfo").read_text()
                if int(info.split("MemAvailable:")[1].split()[0]) < 3 * 1024 * 1024:
                    p.kill()
                    reader.join(timeout=5)
                    raise RuntimeError("low available RAM")
        else:
            p.kill()
            reader.join(timeout=5)
            raise TimeoutError(name)
    return captured


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sustained latency/throughput profiles with optional repeats."
    )
    parser.add_argument(
        "-r",
        "--repeat",
        type=int,
        default=None,
        help="Repeat each profile N times and report median and min..max range.",
    )
    parser.add_argument(
        "binary",
        nargs="?",
        default="target/release/examples/sustained",
        help="Path to the compiled sustained example binary.",
    )
    parser.add_argument(
        "profiles",
        nargs="*",
        help="Profile names (default: small large million).",
    )
    ns = parser.parse_args()

    repeat = ns.repeat
    if repeat is None:
        env_rep = os.environ.get("SUSTAINED_REPEAT")
        repeat = int(env_rep) if env_rep else 1
    if repeat < 1:
        raise ValueError(f"--repeat must be >= 1, got {repeat}")

    profile_names = ns.profiles or ["small", "large", "million"]
    for name in profile_names:
        args = PROFILES[name]
        run_metrics: list[dict[str, tuple[float, str]]] = []
        for idx in range(repeat):
            if repeat > 1:
                print(f"{name} {args} [run {idx + 1}/{repeat}]", flush=True)
            else:
                print(name, args, flush=True)
            lines = run_once(ns.binary, name, args)
            run_metrics.append(parse_metrics(lines))

        if repeat > 1:
            print(f"summary {name} repeats={repeat}:", flush=True)
            ordered_keys = list(run_metrics[0].keys())
            for k in ordered_keys:
                vals = [m[k][0] for m in run_metrics if k in m]
                if not vals:
                    continue
                unit = run_metrics[0][k][1]
                med = statistics.median(vals)
                lo = min(vals)
                hi = max(vals)
                print(
                    f"  {k}: median={format_val(med, unit)} "
                    f"range=[{format_val(lo, unit)}..{format_val(hi, unit)}]",
                    flush=True,
                )


if __name__ == "__main__":
    main()

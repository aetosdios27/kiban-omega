"""Use the checkout's host protocol directly, without the stdio relay."""

import contextlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINDINGS = ROOT / "bindings/python"
sys.path.insert(0, str(BINDINGS))
from kiban_omega_mcp.shared import Connection


def percentiles(samples):
    values = sorted(samples)
    return (
        {
            f"p{p}": round(values[math.ceil(len(values) * p / 100) - 1], 3)
            for p in (50, 95, 99)
        }
        if values
        else {}
    )


def request(name, **args):
    return (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }
        ).encode()
        + b"\n"
    )


def receive(conn):
    line = conn.replies.readline()
    if not line:
        raise ConnectionError("host disconnected")
    reply = json.loads(line)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    result = reply["result"]
    body = result["content"][0]["text"]
    if result.get("isError"):
        raise RuntimeError(body)
    return json.loads(body)


def call(conn, name, **args):
    conn.sock.sendall(request(name, **args))
    return receive(conn)


@contextlib.contextmanager
def connect(path):
    conn = Connection.open(str(path))
    if not conn:
        raise ConnectionError("could not open session")
    try:
        conn.sock.settimeout(60)
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def host(path, backend="omega", url=""):
    path.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(BINDINGS),
        KIBAN_OMEGA_DIR=str(path),
        KIBAN_OMEGA_EMBED_MODEL="fixture" if url else "",
        KIBAN_OMEGA_EMBED_URL=url,
        KIBAN_OMEGA_MCP_IDLE_SECS="120",
        ANONYMIZED_TELEMETRY="False",
    )
    args = (
        ["-m", "kiban_omega_mcp", "--host", path]
        if backend == "omega"
        else [Path(__file__).with_name("baselines.py"), backend, path]
    )
    if env.get("BENCH_STACKS"):
        Path(env["BENCH_STACKS"]).mkdir(parents=True, exist_ok=True)
        args.insert(0, Path(__file__).with_name("sample_host.py"))
    start = time.perf_counter()
    proc = subprocess.Popen([sys.executable, *args], env=env, stdin=subprocess.DEVNULL)
    try:
        while not (probe := Connection.open(str(path))):
            if proc.poll() is not None or time.perf_counter() - start > 90:
                raise RuntimeError(f"{backend} startup failed, exit={proc.poll()}")
            time.sleep(0.002)
        probe.close()
        yield proc, round((time.perf_counter() - start) * 1000, 3)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise

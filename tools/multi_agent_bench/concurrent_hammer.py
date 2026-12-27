"""Eight persistent local sessions. Linux, one fresh disk copy per trial."""

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter as now
from time import process_time, sleep

from common import BINDINGS, call, connect, host, percentiles, receive, request
from fixture import PROJECTS, TOPICS, N, document, encode

BACKENDS = ["omega", "sqlite", "chroma", "qdrant"]
WINDOW = 1.9
ADAPTER = Path(__file__).with_name("baselines.py")


class Ollama(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        # The burst intentionally cuts off a live keep-alive connection.
        with contextlib.suppress(ConnectionResetError):
            super().handle()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        raw = self.rfile.read(length)
        if len(raw) != length:  # SIGKILL can interrupt the next request.
            self.close_connection = True
            return
        texts = json.loads(raw)["input"]
        server = self.server
        if len(texts) > 1:
            start = now()
            if not server.batches:
                server.base = cpu(server.pid), process_time()
                server.start = start
                server.ready.set()
            sleep(0.3)
            server.batches.append((start, now(), len(texts)))
        else:
            server.singles.append(texts[0])
        data = json.dumps({"embeddings": [encode(t) for t in texts]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.end_headers()
            self.wfile.write(data)


def read(conn, task):
    i = 640 + (task * 7919) % (N - 640)
    op = "recent" if task % 5 == 0 else "search"
    args = (
        {}
        if op == "recent"
        else {
            "query": f"{PROJECTS[i % 8]} {TOPICS[(i // 8) % 12]} issue{i} module{i % 53}"
        }
    )
    start = now()
    result = call(conn, op, k=5, **args)
    stop = now()
    if "matched by words only" in result.get("note", ""):
        raise RuntimeError(result["note"])
    rows = result["hits" if args else "entries"]
    texts = {r["content"] for r in rows}
    if len(texts) != 5 or any(document(int(t.split()[2][5:])) != t for t in texts):
        raise ValueError(f"bad {op} reply: {rows}")
    return op, start, stop, document(i) in texts


def cpu(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().split()
    return (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")


def hammer(path, proc, server):
    errors = Counter()
    acks = {}
    samples = []
    counts = Counter()
    writes = []
    barrier = threading.Barrier(8, timeout=60)

    def worker(index):
        with connect(path) as conn:
            barrier.wait()
            if index == 7:
                return read(conn, 1)
            if not server.ready.wait(60):
                raise TimeoutError("host did not request catch-up")
            seq = 0
            failures = Counter()
            calls = []
            while now() < server.start + WINDOW:
                try:
                    if index == 6:
                        content = document(N + seq)
                        result = call(conn, "remember", content=content)
                        writes.append(now())
                        acks[result["memory_id"]] = content
                    else:
                        calls.append(read(conn, index + 6 * seq))
                except Exception as exc:  # noqa: BLE001 - count backend failures verbatim
                    failures[repr(exc)] += 1
                    if isinstance(exc, OSError):
                        break
                seq += 1
            return calls, failures

    server.pid = proc.pid
    with ThreadPoolExecutor(8) as pool:
        workers = [pool.submit(worker, i) for i in range(8)]
        for index, future in enumerate(workers[:7]):
            calls, failures = future.result()
            counts[index] = len(calls)
            samples.extend(calls)
            errors.update(failures)
        elapsed = now() - server.start
        base, driver = server.base
        cores = (cpu(proc.pid) - base) / elapsed
        driver_cores = (process_time() - driver) / elapsed
        _, _, end, _ = workers[-1].result()
    rss = next(
        int(line.split()[1])
        for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    if end < server.start + WINDOW or not min(counts[i] for i in range(6)) or not acks:
        raise RuntimeError(f"incomplete overlap {counts} {errors}")

    def latency(kind=None):
        return percentiles(
            [(b - a) * 1000 for op, a, b, _ in samples if not kind or op == kind]
        )

    searches = [hit for op, _, _, hit in samples if op == "search"]
    if len(writes) != len(acks):
        raise RuntimeError("duplicate memory ID")
    done = len(samples) + len(acks)
    failed = sum(errors.values())
    locks = sum(
        n
        for msg, n in errors.items()
        if any(x in msg.lower() for x in ("locked", "busy", "lock timeout"))
    )
    return {
        "reader_ms": latency(),
        "search_ms": latency("search"),
        "recent_ms": latency("recent"),
        "readers": [counts[i] for i in range(6)],
        "searches": len(searches),
        "target_hits": sum(searches),
        "writes": len(acks),
        "writes_during_sleep": sum(
            any(x <= a <= y for x, y, _ in server.batches) for a in writes
        ),
        "seconds": round(elapsed, 5),
        "ops_s": round(done / elapsed, 2),
        "attempts": done + failed,
        "errors": errors,
        "lock_errors": locks,
        "peak_mib": round(rss / 1024, 2),
        "host_cores": round(cores, 3),
        "driver_cores": round(driver_cores, 3),
        "single_embeddings": len(server.singles),
        "batch_rows": sum(n for _, _, n in server.batches),
        "reads_during_sleep": sum(
            any(x <= a <= b <= y for x, y, _ in server.batches)
            for _, a, b, _ in samples
        ),
    }, acks


def trial(path, backend):
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Ollama) as server,
        contextlib.ExitStack() as stack,
    ):
        server.ready = threading.Event()
        server.batches, server.singles = [], []
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.025}, daemon=True
        ).start()
        stack.callback(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        launched = now()
        with host(path, backend, url) as (proc, greeting):
            with connect(path) as conn:
                if call(conn, "recent", k=5)["entries"][0]["content"] != document(
                    N - 1
                ):
                    raise ValueError("wrong seed")
            cold = round((now() - launched) * 1000, 3)
            stats, acks = hammer(path, proc, server)
            # Pipeline a second burst. Count only acknowledgments parsed before SIGKILL.
            with connect(path) as conn:
                burst = [f"crash marker {i}" for i in range(64)]
                conn.sock.sendall(
                    b"".join(request("remember", content=t) for t in burst)
                )
                for text in burst[:32]:
                    acks[receive(conn)["memory_id"]] = text
                proc.kill()
                if proc.wait(timeout=30) != -9:
                    raise RuntimeError("host escaped SIGKILL")
        if len(acks) != stats["writes"] + 32:
            raise RuntimeError("duplicate write ID")
        with host(path, backend, url), connect(path) as conn:
            lost = [
                text
                for mid, text in acks.items()
                if call(conn, "recall_by_id", memory_id=mid)["content"] != text
            ]
        checked = subprocess.check_output(
            [sys.executable, ADAPTER, backend, path, "check"], text=True
        )
        return dict(
            backend=backend,
            cold_ms=cold,
            greeting_ms=greeting,
            acknowledged=len(acks),
            lost=lost,
            recovered_batch_rows=int(checked),
            **stats,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--disk", type=Path, default=Path.home())
    args = parser.parse_args()
    os.environ.update(
        PYTHONPATH=str(BINDINGS), ANONYMIZED_TELEMETRY="False", OPENBLAS_NUM_THREADS="1"
    )
    with tempfile.TemporaryDirectory(dir=args.disk) as tmp:
        root = Path(tmp)
        for b in args.backends:
            subprocess.run([sys.executable, ADAPTER, b, root / b, "seed"], check=True)
        for r in range(args.rounds):
            order = args.backends
            offset = r % len(order)
            for b in order[offset:] + order[:offset]:
                with tempfile.TemporaryDirectory(dir=root) as dest:
                    path = shutil.copytree(root / b, Path(dest) / "store")
                    load = os.getloadavg()[0]
                    result = trial(path, b)
                    print(
                        json.dumps(dict(round=r + 1, load=round(load, 2), **result)),
                        flush=True,
                    )


if __name__ == "__main__":
    main()

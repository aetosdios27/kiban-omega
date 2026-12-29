#!/usr/bin/env python3
"""Measure session retrieval and refresh the static benchmark board. Linux, Python 3.12+."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path("/tmp/kiban_bench_cache")
LIB = ROOT / "target/ci-release/libkiban_omega_ffi.so"
URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update")
OLLAMA = "http://127.0.0.1:11434/api/"
MODEL = "nomic-embed-text:latest"
BATCH = 32
CHARS = 320
SEED = 7
CHAOS = ROOT / "tools/kiban_chaos/target/release/kiban-chaos"
ENGINES = ("kiban-hybrid", "kiban-lowmem", "sqlite-fts5", "bm25-naive")
DENSE = ("kiban-dense", "kiban-lowmem-dense", "sqlite-fts5-vec")
RRF_K = 60
FORK_BASES = (1000, 10000, 100000)
FORK_RUNS = 5
# What the engine is built from.
ENGINE = ("src", "crates", "Cargo.toml", "Cargo.lock")
TOKEN = re.compile(r"[^\W_]+")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "bindings/python"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dataset():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / URL.split("/")[-1]
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            try:
                with urllib.request.urlopen(URL, timeout=120) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close()
                if sha(Path(tmp.name)) != SHA:
                    raise ValueError(f"SHA-256 mismatch, expected {SHA}")
                os.replace(tmp.name, path)
            except Exception as exc:
                Path(tmp.name).unlink(missing_ok=True)
                raise RuntimeError(f"{URL}: {exc}") from exc
    digest = sha(path)
    if digest != SHA:
        raise ValueError(f"{URL}: {path} SHA-256 {digest}, expected {SHA}")
    with path.open() as f:
        data = json.load(f)
    if (len(data) != 500 or len({q["question_id"] for q in data}) != 500
            or {q["question_type"] for q in data} != set(TYPES)):
        raise ValueError(f"{URL}: expected 500 unique questions across {TYPES}")
    return data


def stratified(data):
    rng = random.Random(SEED)
    groups = []
    for kind in TYPES:
        group = sorted((q for q in data if q["question_type"] == kind),
                       key=lambda q: q["question_id"])
        rng.shuffle(group)
        groups.append(group)
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


def inputs(q):
    docs = ["search_document: " + "\n".join(t["content"] for t in s if t["role"] == "user")[:CHARS]
            for s in q["haystack_sessions"]]
    return docs + ["search_query: " + q["question"]]


def embed(batch):
    body = json.dumps({"model": MODEL, "input": batch, "truncate": False}).encode()
    req = urllib.request.Request(OLLAMA + "embed", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        result = json.load(r)
    vectors = [array("f", v).tobytes() for v in result["embeddings"]]
    if len(batch) != len(vectors) or any(len(v) != 768 * 4 for v in vectors):
        raise ValueError("Unexpected embedding count or dimension")
    return vectors


def prepare_dense(data, n, budget):
    ordered = stratified(data)
    with urllib.request.urlopen(OLLAMA + "tags", timeout=10) as r:
        digest = next(m["digest"] for m in json.load(r)["models"] if m["name"] == MODEL)
    db = sqlite3.connect(CACHE / "emb_cache.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS embeddings (key BLOB PRIMARY KEY, vec BLOB NOT NULL)")

    def key(s):
        return hashlib.sha256((digest + s).encode()).digest()

    def save(batch):
        vectors = embed(batch)
        with db:
            db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?,?)",
                           [(key(s), v) for s, v in zip(batch, vectors, strict=True)])

    start = perf_counter()
    save(inputs(ordered[0])[:BATCH])
    probe = perf_counter() - start
    print(f"Probe {BATCH} sessions in {probe:.3f}s", flush=True)
    cached = {row[0] for row in db.execute("SELECT key FROM embeddings")}
    missing = {}
    selected = []
    for q in ordered[:n]:
        keys = {key(s): s for s in inputs(q)}
        extra = {k: s for k, s in keys.items() if k not in cached and k not in missing}
        batches = math.ceil((len(missing) + len(extra)) / BATCH)
        if n is None and (1 + batches) * probe > budget and len(selected) >= len(TYPES):
            break
        selected.append(q)
        missing.update(extra)
    if n is None and len(selected) < len(data):
        selected = selected[:len(selected) // len(TYPES) * len(TYPES)]
    needed = {key(s) for q in selected for s in inputs(q)}
    texts = [s for k, s in missing.items() if k in needed]
    print(f"Dense: {len(selected)} questions, {len(texts)} uncached inputs", flush=True)
    for i in range(0, len(texts), BATCH):
        save(texts[i:i+BATCH])
        if i % (BATCH * 10) == 0:
            print(f"  embedded {min(i+BATCH,len(texts))}/{len(texts)} in {perf_counter()-start:.1f}s", flush=True)
    vectors = {q["question_id"]: [db.execute("SELECT vec FROM embeddings WHERE key=?",
                                             (key(s),)).fetchone()[0] for s in inputs(q)]
               for q in selected}
    db.close()
    return selected, vectors, dict(model_digest=digest, probe_sessions=BATCH, probe_seconds=probe,
                                   user_prefix_chars=CHARS, seed=SEED, uncached_after_probe=len(texts),
                                   seconds=perf_counter()-start, budget_seconds=budget)


def timestamp(date):
    return datetime.strptime(date, "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc).timestamp()


def kiban(engine, lib, docs, dates, query, now, vectors, qv):
    from kiban_omega import KibanOmega
    with tempfile.TemporaryDirectory(dir=CACHE) as store:
        start = perf_counter()
        db = KibanOmega(store, low_memory="lowmem" in engine, lib_path=str(lib))
        try:
            positions = {}
            for i, (text, ts) in enumerate(zip(docs, dates, strict=True)):
                mid, _ = db.put_memory_cognitive(
                    1, text, embedding=vectors[i] if vectors else None,
                    ts_secs=ts, valid_from=ts, tx_time=ts, decay_lambda=math.log(2) / (90 * 86400))
                positions[mid] = i
            ready = perf_counter()
            hits = db.search_cognitive(1, query, query_embedding=qv, now_t=now, k=len(docs))
            order = [positions[h["memory_id"]] for h in hits]
            return order, ready - start, perf_counter() - ready
        finally:
            db.close()


def sqlite(engine, docs, query, vectors, qv):
    dense = engine == "sqlite-fts5-vec"
    if dense:
        import sqlite_vec
    start = perf_counter()
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE sessions USING fts5(body)")
        db.executemany("INSERT INTO sessions(body) VALUES (?)", [(d,) for d in docs])
        if dense:
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.execute("CREATE TABLE vectors(id INTEGER PRIMARY KEY, v BLOB)")
            db.executemany("INSERT INTO vectors VALUES (?,?)", enumerate(vectors, 1))
        db.commit()
        ready = perf_counter()
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(TOKEN.findall(query.lower())))
        lexical = [row[0] - 1 for row in db.execute(
            "SELECT rowid FROM sessions WHERE sessions MATCH ? ORDER BY rank, rowid", (match,))]
        if not dense:
            return lexical, ready - start, perf_counter() - ready
        # Exact cosine over every session, then reciprocal rank fusion with the FTS5 ranking.
        semantic = [row[0] - 1 for row in db.execute(
            "SELECT id FROM vectors ORDER BY vec_distance_cosine(v, ?), id", (qv,))]
        scores = defaultdict(float)
        for ranking in (lexical, semantic):
            for rank, i in enumerate(ranking, 1):
                scores[i] += 1 / (RRF_K + rank)
        order = sorted(scores, key=scores.__getitem__, reverse=True)
        return order, ready - start, perf_counter() - ready
    finally:
        db.close()


def bm25(docs, query):
    start = perf_counter()
    counts = [Counter(TOKEN.findall(d.lower())) for d in docs]
    lengths = [c.total() for c in counts]
    avg = statistics.mean(lengths)
    df = Counter(w for c in counts for w in c)
    idf = {w: math.log1p((len(docs) - f + 0.5) / (f + 0.5)) for w, f in df.items()}
    ready = perf_counter()
    words = dict.fromkeys(TOKEN.findall(query.lower()))

    def score(i):
        norm = 1.2 * (0.25 + 0.75 * lengths[i] / avg)
        return sum(idf[w] * f * 2.2 / (f + norm) for w in words if (f := counts[i].get(w)))

    scores = [score(i) for i in range(len(docs))]
    order = sorted((i for i, s in enumerate(scores) if s), key=scores.__getitem__, reverse=True)
    return order, ready - start, perf_counter() - ready


def filesystem(path):
    return subprocess.check_output(["stat", "-f", "-c", "%T", path], text=True).strip()


def cpu_times():
    fields = list(map(int, Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]))
    return sum(fields) - fields[3] - fields[4], sum(fields)


def peak_rss():
    status = Path("/proc/self/status").read_text()
    return int(re.search(r"VmHWM:\s+(\d+) kB", status)[1])


def isolated(engine, lib, job):
    """Run one question in a forked child, so no arm carries threads, files or heap into the next one."""
    docs, _, query, _, vectors, qv = job
    source, sink = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(source)
            if engine.startswith("kiban"):
                result = kiban(engine, lib, *job)
            elif engine.startswith("sqlite"):
                result = sqlite(engine, docs, query, vectors, qv)
            else:
                result = bm25(docs, query)
            reply = json.dumps([*result, peak_rss()])
        except BaseException:
            reply = json.dumps(traceback.format_exc())
        with os.fdopen(sink, "w") as f:
            f.write(reply)
        os._exit(0)
    os.close(sink)
    with os.fdopen(source) as f:
        reply = f.read()
    _, status = os.waitpid(pid, 0)
    return json.loads(reply) if reply else f"child ended with status {status}"


def worker(engine, lib, pipe, cpu):
    # Imports and library loading happen once, before any timer. One request runs at a time.
    try:
        os.sched_setaffinity(0, {cpu})
        if engine.startswith("kiban"):
            import kiban_omega  # noqa: F401
            ctypes.CDLL(str(lib))
        elif engine == "sqlite-fts5-vec":
            import sqlite_vec  # noqa: F401
        while (job := pipe.recv()) is not None:
            pipe.send(isolated(engine, lib, job))
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def summary(rows):
    def latency(field):
        values = sorted(v for r in rows for v in r[field])
        return {f"p{p}": values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)}

    return dict(questions=len(rows), sessions=sum(r["sessions"] for r in rows),
                **{f"recall_at_{k}": statistics.mean(int(0 < r["rank"] <= k) for r in rows)
                   for k in (1, 5, 10)},
                mrr=statistics.mean(1/r["rank"] if r["rank"] else 0 for r in rows),
                query_ms=latency("query_ms"), ingest_ms=latency("ingest_ms"),
                latency_samples=sum(len(r["query_ms"]) for r in rows),
                peak_rss_kib=max(r["rss"] for r in rows),
                missed_question_ids=[r["id"] for r in rows if not 0 < r["rank"] <= 10])


def measure(data, embeddings, lib, cpu, passes):
    engines = ENGINES + (DENSE if embeddings else ())
    rows = {e: {} for e in engines}
    rank_changes = 0
    context = mp.get_context("spawn")
    workers = {}
    busy, total = cpu_times()
    start = perf_counter()
    try:
        for e in engines:
            pipe, child = context.Pipe()
            p = context.Process(target=worker, args=(e, lib, child, cpu))
            p.start()
            child.close()
            workers[e] = pipe, p
        for j, q in enumerate(data * passes):
            qid = q["question_id"]
            ids = q["haystack_session_ids"]
            gold = set(q["answer_session_ids"])
            if not gold or not gold.issubset(ids):
                raise ValueError(f"Missing labeled sessions for {qid}")
            dates = list(map(timestamp, q["haystack_dates"]))
            docs = [f"[session {date}]\n" + "\n".join(f"{t['role']}: {t['content']}" for t in s)
                    for date, s in zip(q["haystack_dates"], q["haystack_sessions"], strict=True)]
            now = max(timestamp(q["question_date"]), max(dates))
            vec = embeddings.get(qid, [])
            shift = j % len(engines)
            for e in engines[shift:] + engines[:shift]:
                pipe, _ = workers[e]
                use_vec = e in DENSE
                pipe.send((docs, dates, q["question"], now, vec[:-1] if use_vec else [],
                           vec[-1] if use_vec else None))
                result = pipe.recv()
                if isinstance(result, str):
                    raise RuntimeError(f"{e} on {qid}: {result}")
                order, ingest, elapsed, rss = result
                ranked = dict.fromkeys(ids[i] for i in order)
                rank = next((i for i, sid in enumerate(ranked, 1) if sid in gold), 0)
                row = rows[e].setdefault(qid, dict(id=qid, category=q["question_type"], sessions=len(ids),
                                                   rank=rank, ingest_ms=[], query_ms=[]))
                rank_changes += row["rank"] != rank
                row["ingest_ms"].append(round(ingest * 1000, 6))
                row["query_ms"].append(round(elapsed * 1000, 6))
                row["rss"] = max(row.get("rss", 0), rss)
            if j == 0 or (j+1) % 100 == 0:
                print(f"{j+1}/{len(data) * passes} questions in {perf_counter()-start:.1f}s", flush=True)
    finally:
        for pipe, p in workers.values():
            if p.is_alive():
                try:
                    pipe.send(None)
                except BrokenPipeError:
                    pass
            pipe.close()
            p.join()
    results = {}
    for e, by_id in rows.items():
        samples = list(by_id.values())
        stats = summary(samples)
        stats["categories"] = {kind: summary([r for r in samples if r["category"] == kind])
                               for kind in TYPES}
        stats["answerable_only"] = summary([r for r in samples if not r["id"].endswith("_abs")])
        stats["first_hit_rank"] = {r["id"]: r["rank"] or None for r in samples}
        results[e] = stats
    busy_end, total_end = cpu_times()
    return dict(machine_busy_percent=100 * (busy_end - busy) / (total_end - total),
                questions=len(data), abstentions=sum(q["question_id"].endswith("_abs") for q in data),
                passes=passes, rank_changes_between_passes=rank_changes,
                engines=results, seconds=perf_counter()-start)


def proofs(log):
    if log is None:
        log = CACHE / "kani.log"
        env = dict(os.environ, CARGO_INCREMENTAL="0", CARGO_BUILD_JOBS="3",
                   CARGO_TARGET_DIR=str(CACHE / "kani-target"))
        with log.open("w") as out:
            subprocess.run(["cargo", "kani", "--lib", "--harness", "security::kani_proofs"],
                           cwd=ROOT, env=env, stdout=out, check=True)
    report = log.read_text()
    result = re.search(r"Complete - (\d+) successfully verified harnesses, (\d+) failures, (\d+) total", report)
    names = re.findall(r"Checking harness security::kani_proofs::(\w+)", report)
    if not result or len(names) != int(result[3]) or not names:
        raise ValueError(f"Incomplete Kani security report: {log}")
    return dict(verified=int(result[1]), failures=int(result[2]), total=int(result[3]),
                harnesses=names, log_sha256=sha(log))


def fork_scale(binary):
    runs = {}
    for base in FORK_BASES:
        runs[str(base)] = []
        for _ in range(FORK_RUNS):
            out = subprocess.check_output([binary, "--suite", "cow-fork", "--base-memories", str(base)],
                                          cwd=CACHE, text=True)
            runs[str(base)].append(json.loads(out)["cow-fork"])

    def median(base, *path):
        values = []
        for run in runs[base]:
            for key in path:
                run = run[key]
            values.append(run)
        return statistics.median(values)

    return dict(runs_per_size=FORK_RUNS, binary_sha256=sha(binary), runs=runs,
                median_us={base: {"fork_64_p50": median(base, "fork_us", "64", "p50"),
                                  "fork_64_p99": median(base, "fork_us", "64", "p99"),
                                  "discard_p50": median(base, "discard_us", "p50"),
                                  "discard_p99": median(base, "discard_us", "p99"),
                                  "merge_p50": median(base, "merge_us", "p50"),
                                  "merge_p99": median(base, "merge_us", "p99")} for base in runs})


def publish(results):
    output = HERE / "bench_results.json"
    html = HERE / "index.html"
    data = json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2)
    snapshot = json.dumps(results, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = html.read_text()
    before, marker, rest = template.partition('<script type="application/json" id="snapshot">')
    _, end, after = rest.partition("</script>")
    if not marker or not end:
        raise ValueError("Missing board snapshot element")
    html.write_text(before + marker + snapshot.replace("<", r"\u003c") + end + after)
    output.write_text(data + "\n")
    print(f"Wrote {output} and refreshed {html}")


def git(where, *args):
    return subprocess.run(["git", *args], cwd=where, text=True, capture_output=True, check=True).stdout.strip()


def engine_commit(where, commit):
    """The last commit up to `commit` that changed the engine."""
    return git(where, "log", "-1", "--format=%H", commit, "--", *ENGINE)


def built_from(binary, commit, crate=None):
    """Why `binary` may not be the engine of `commit`, or None.

    A binary does not say what it was built from. So it has to be in a worktree of that commit with
    no changes to the engine, and be newer than all of its sources. `crate` is the folder of a
    crate around the engine that the binary is built from."""
    if not binary.is_file():
        return f"{binary} does not exist"
    try:
        tree = Path(git(binary.parent, "rev-parse", "--show-toplevel"))
    except subprocess.CalledProcessError:
        return f"{binary} is not in a git worktree, so there is no telling what it was built from"
    wanted, there = engine_commit(ROOT, commit), engine_commit(tree, "HEAD")
    if wanted != there:
        return f"{binary} is in a worktree with the engine of {there[:12]}, and --commit has that of {wanted[:12]}"
    paths = [*ENGINE, *([crate] if crate else [])]
    if changes := git(tree, "status", "--porcelain", "--", *paths):
        return f"{tree} has uncommitted changes to the engine:\n{changes}"
    built = binary.stat().st_mtime
    for name in git(tree, "ls-files", "--", *paths).splitlines():
        source = tree / name
        if (source.suffix in (".rs", ".toml", ".lock") and not {"tests", "benches", "examples"} & set(Path(name).parts)
                and source.stat().st_mtime > built):
            return f"{binary} is older than {source}, build it again"
    return None


def chaos_origin(chaos):
    """Where the hash of the program that wrote a chaos report is kept."""
    return chaos.with_name(chaos.name + ".binary-sha256")


def stale_chaos(chaos, binary):
    """Why the report `chaos` may not be from `binary`, or None."""
    origin = chaos_origin(chaos)
    if not origin.exists():
        return f"nothing says which program wrote {chaos}"
    if origin.read_text().split() != [sha(binary), sha(chaos)]:
        return f"{chaos} was changed, or is from another build than {binary}"
    return None


def run_chaos(chaos, binary):
    subprocess.run([binary, "--base-memories", "10000", "--json", chaos.resolve()], cwd=CACHE, check=True)
    chaos_origin(chaos).write_text(f"{sha(binary)} {sha(chaos)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-questions", type=int, help="Fixed stratified count (default: probe)")
    parser.add_argument("--budget-seconds", type=int, default=215)
    parser.add_argument("--passes", type=int, default=3, help="Fresh-index repetitions per question")
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--lib", type=lambda p: Path(p).resolve(), default=LIB, help="FFI library to measure")
    parser.add_argument("--commit", default="HEAD", help="Commit the library was built from")
    parser.add_argument("--chaos-bin", type=lambda p: Path(p).resolve(), default=CHAOS)
    parser.add_argument("--chaos", type=Path, default=Path("/tmp/kiban_chaos_after.json"))
    parser.add_argument("--allow-stale", action="store_true",
                        help="Publish with a chaos report or binaries that may be from another build. The results say so")
    parser.add_argument("--kani-log", type=Path, help="Use an existing Kani security run")
    args = parser.parse_args()
    if args.dense_questions is not None and not len(TYPES) <= args.dense_questions <= 500:
        parser.error("--dense-questions must be between 6 and 500")
    if args.passes < 1:
        parser.error("--passes must be at least 1")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error(f"CPU {args.cpu} unavailable, select another with --cpu")
    import sqlite_vec
    if not (HERE / "index.html").exists():
        parser.error("index.html is missing, the runner refreshes its snapshot")
    start = perf_counter()
    git_sha = git(ROOT, "rev-parse", "--verify", args.commit + "^{commit}")
    doubts = [built_from(args.lib, git_sha), built_from(args.chaos_bin, git_sha, "tools/kiban_chaos")]
    if args.chaos.exists() and args.chaos_bin.is_file():
        if doubt := stale_chaos(args.chaos, args.chaos_bin):
            doubts.append(f"{doubt}. Delete it to measure again")
    doubts = [d for d in doubts if d]
    if doubts and not args.allow_stale:
        parser.error("\n".join([*doubts, "Pass --allow-stale to publish anyway."]))
    lib_sha = sha(args.lib)
    data = dataset()
    if not args.chaos.exists():
        run_chaos(args.chaos, args.chaos_bin)
    chaos = json.loads(args.chaos.read_text())
    kani = proofs(args.kani_log)
    selected, embeddings, info = prepare_dense(data, args.dense_questions, args.budget_seconds)
    print("Lexical cohort", flush=True)
    full = measure(data, {}, args.lib, args.cpu, args.passes)
    print("Dense cohort", flush=True)
    dense = measure(selected, embeddings, args.lib, args.cpu, args.passes)
    print("Fork scale", flush=True)
    forks = fork_scale(args.chaos_bin)
    if lib_sha != sha(args.lib):
        raise RuntimeError("The FFI library changed during the benchmark")
    command = ["python3", "-B", "tools/bench_board/run_bench.py", "--dense-questions", str(len(selected)),
               "--passes", str(args.passes), "--cpu", str(args.cpu)]
    results = dict(schema_version=1, measured_utc=datetime.now(timezone.utc).isoformat(),
                   reproduce_cmd=f"PYTHONPATH={CACHE}/py " + shlex.join(command), git_sha=git_sha,
                   engine_commit=engine_commit(ROOT, git_sha), origin_doubts=doubts, ffi_sha256=lib_sha,
                   ffi_profile="ci-release", store_filesystem=filesystem(CACHE),
                   cpu_model=re.search(r"model name\s+: (.+)", Path("/proc/cpuinfo").read_text())[1],
                   cpu=args.cpu, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                   sqlite_vec=sqlite_vec.__version__, rrf_k=RRF_K,
                   dataset_url=URL, dataset_sha256=SHA, embedder_model=MODEL, embedding=info,
                   categories=TYPES, question_categories={q["question_id"]: q["question_type"] for q in data},
                   recall_cutoffs=[1, 5, 10], query_percentiles=[50, 95, 99],
                   cohorts={"all": full, "dense": dense}, chaos=chaos, chaos_sha256=sha(args.chaos),
                   chaos_binary_sha256=sha(args.chaos_bin),
                   chaos_measured_utc=datetime.fromtimestamp(args.chaos.stat().st_mtime, timezone.utc).isoformat(),
                   fork_scale=forks,
                   kani=kani, runtime_seconds=perf_counter()-start)
    publish(results)
    for cohort, result in results["cohorts"].items():
        for name, s in result["engines"].items():
            print(cohort, name, *(s[k] for k in ("recall_at_1", "recall_at_5", "recall_at_10",
                                                  "mrr", "query_ms", "ingest_ms", "peak_rss_kib")))


if __name__ == "__main__":
    main()

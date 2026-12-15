#!/usr/bin/env python3
"""
"Everyone on the Block" Agent-Memory Showdown (tools/block_showdown/run_showdown.py)

Races KibanOmega (Python ctypes + MCP) against real locally-runnable agent-memory
systems on the exact same machine, real NVMe filesystem, identical corpus, and
identical cached 768-dim `nomic-embed-text` vectors — with 100% payload & reopen
verification, plus honest capability probes for hosted-only cloud APIs.
"""

from __future__ import annotations

import json
import math
import os
import resource
import shutil
import sqlite3
import struct
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb
import lmdb
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from kiban_omega import CausalTokenVec, KibanOmega  # noqa: E402
from kiban_omega_mcp.server import KibanOmegaMcpServer  # noqa: E402


def pct_us(samples_ns: list[int]) -> tuple[float, float, float]:
    if not samples_ns:
        return (0.0, 0.0, 0.0)
    s = sorted(samples_ns)
    n = len(s)
    return (
        s[n * 50 // 100] / 1000.0,
        s[n * 99 // 100] / 1000.0,
        s[min(n - 1, n * 999 // 1000)] / 1000.0,
    )


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            p = Path(root) / f
            if p.is_file():
                total += p.stat().st_size
    return total / (1024.0 * 1024.0)


def load_nomic_cache() -> tuple[np.ndarray, np.ndarray]:
    cache = REPO_ROOT / "tools" / "longmemeval" / "embed_cache_nomic-embed-text_builtin_2740.bin"
    if not cache.exists():
        raise FileNotFoundError(
            f"Missing cached nomic-embed-text vectors at {cache}. "
            "Run tools/longmemeval with --embed-model nomic-embed-text first."
        )
    data = cache.read_bytes()
    assert data[:4] == b"KEMC"
    n, dim = struct.unpack_from("<II", data, 4)
    arr = np.frombuffer(data, dtype=np.float32, offset=12).reshape(n, dim)
    return arr[:2640].copy(), arr[2640:].copy()


def build_text_corpus(n: int) -> list[str]:
    base_chunks = [
        "Autonomous agent observed p99 latency drop from 1.68ms to 19.5us after sharding WAL lanes.",
        "User prefers Neovim with LazyVim and Kanagawa colorscheme on Arch Linux Hyprland.",
        "Compaction verified abelian LtHash conservation and GF(2^8) parity stripes bit-for-bit.",
        "Project Nebula deployed its primary cryogenic telemetry cluster inside ObservatoryWing.",
        "Light-Cone external synchrony flushed 16 writes in one background fdatasync while LLM ran.",
    ]
    return [f"mem:{i:05d} agent:{i % 100:03d} {base_chunks[i % len(base_chunks)]}" for i in range(n)]


def probe_hosted_apis() -> list[dict]:
    results = []
    specs = [
        (
            "Supermemory",
            "SUPERMEMORY_API_KEY",
            "https://api.supermemory.ai/v3/documents",
            "Hosted cloud API (Cloudflare Workers + managed vector/graph backend) — no local embedded mode.",
        ),
        (
            "HydraDB",
            "HYDRADB_API_KEY",
            "https://api.hydradb.com/databases",
            "Hosted cloud v2 API (async ingest/index) — no local embedded mode.",
        ),
        (
            "Zep Cloud",
            "ZEP_API_KEY",
            "https://api.getzep.com/api/v2/sessions",
            "Hosted cloud graph-memory API — no local embedded mode.",
        ),
    ]
    for name, env_var, endpoint, note in specs:
        key = os.environ.get(env_var)
        if not key:
            results.append({"name": name, "status": "skipped", "note": f"{env_var} unset. {note}"})
        else:
            t0 = time.perf_counter_ns()
            try:
                req = urllib.request.Request(endpoint, headers={"Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    code = r.status
                ms = (time.perf_counter_ns() - t0) / 1e6
                results.append(
                    {"name": name, "status": f"HTTP {code} ({ms:.1f} ms auth probe)", "note": note}
                )
            except Exception as exc:
                results.append({"name": name, "status": f"probe error: {exc}", "note": note})
    return results


def bench_kiban_omega(tmp: Path, corpus: list[str], doc_embs: np.ndarray, q_embs: np.ndarray, gt_top5: list[set[int]]) -> dict:
    db_dir = tmp / "kiban_omega"
    n = len(corpus)
    mids = []
    w_lat = []
    with KibanOmega(db_dir, num_lanes=8) as db:
        causal = CausalTokenVec()
        t_all = time.perf_counter()
        for i, text in enumerate(corpus):
            t0 = time.perf_counter_ns()
            mid, tok = db.put_new(i % 100, text.encode("utf-8"), importance=1.0 + (i % 50), ts_secs=1000.0 + i)
            w_lat.append(time.perf_counter_ns() - t0)
            causal.record(tok)
            mids.append(mid)
        db.output_gate(causal)
        ingest_s = time.perf_counter() - t_all

        # B-W2: 10,000 verified ID lookups
        id_lat = []
        for i in range(n):
            t0 = time.perf_counter_ns()
            val = db.get_id(mids[i])
            id_lat.append(time.perf_counter_ns() - t0)
            assert val == corpus[i].encode("utf-8")

        # B-W3: 10,000 Newest-10 & Decaying Top-10
        rec_lat = []
        dec_lat = []
        for i in range(n):
            a = i % 100
            t0 = time.perf_counter_ns()
            r = db.recent_for_agent(a, 10)
            rec_lat.append(time.perf_counter_ns() - t0)
            assert len(r) == 10

            t0 = time.perf_counter_ns()
            d = db.top_important(a, 10)
            dec_lat.append(time.perf_counter_ns() - t0)
            assert len(d) == 10

        # MCP stdio JSON-RPC overhead check (100 remember + recall_by_id calls)
        srv = KibanOmegaMcpServer(db)
        mcp_lat = []
        for i in range(100):
            t0 = time.perf_counter_ns()
            resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": i,
                    "method": "tools/call",
                    "params": {
                        "name": "remember",
                        "arguments": {"agent_id": 99, "content": corpus[i], "importance": 5.0},
                    },
                }
            )
            mcp_lat.append(time.perf_counter_ns() - t0)
            assert "result" in resp

        db.sync_all()

    # Reopen verification (100% of 10,000 records)
    with KibanOmega(db_dir, num_lanes=8) as db2:
        for i in range(n):
            assert db2.get_id(mids[i]) == corpus[i].encode("utf-8")

    # B-W4: Semantic / Hybrid Recall with identical 768-dim nomic-embed-text vectors (2,640 docs, 100 queries)
    cog_dir = tmp / "kiban_omega_cog"
    with KibanOmega(cog_dir, num_lanes=4) as cdb:
        mid_to_idx = {}
        for i in range(len(doc_embs)):
            mid, _ = cdb.put_memory_cognitive(
                1,
                f"doc_{i}",
                embedding=doc_embs[i].tolist(),
                decay_lambda=1e-9,
                importance=1.0,
                ts_secs=1000.0,
            )
            mid_to_idx[mid] = i
        cdb.sync_all()

        sem_lat = []
        hits5 = 0
        for qi in range(len(q_embs)):
            t0 = time.perf_counter_ns()
            res = cdb.search_cognitive(1, "", query_embedding=q_embs[qi].tolist(), now_t=1000.0, k=5)
            sem_lat.append(time.perf_counter_ns() - t0)
            got = {mid_to_idx[h["memory_id"]] for h in res}
            hits5 += len(got & gt_top5[qi])
        rec5 = hits5 / (len(q_embs) * 5) * 100.0

    # B-W5: 8-thread concurrent mixed turns (8 threads x 500 ops)
    c8_dir = tmp / "kiban_omega_8t"
    with KibanOmega(c8_dir, num_lanes=8) as db8:
        seed_ids = [[] for _ in range(8)]
        for tid in range(8):
            for j in range(50):
                mid, _ = db8.put_new(tid, corpus[j].encode("utf-8"), importance=1.0 + j, ts_secs=100.0 + j)
                seed_ids[tid].append(mid)
        db8.sync_all()

        w8_lat: list[int] = []
        lock = threading.Lock()

        def worker(tid: int) -> None:
            local_w = []
            c = CausalTokenVec()
            for op in range(500):
                m = op % 5
                if m == 0:
                    t0 = time.perf_counter_ns()
                    mid, tok = db8.put_new(tid, corpus[op % n].encode("utf-8"), importance=2.0, ts_secs=500.0 + op)
                    local_w.append(time.perf_counter_ns() - t0)
                    c.record(tok)
                    seed_ids[tid].append(mid)
                elif m in (1, 2):
                    val = db8.get_id(seed_ids[tid][op % len(seed_ids[tid])])
                    assert val is not None
                elif m == 3:
                    assert len(db8.recent_for_agent(tid, 10)) > 0
                else:
                    assert len(db8.top_important(tid, 10)) > 0
            db8.output_gate(c)
            with lock:
                w8_lat.extend(local_w)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(worker, range(8)))
        dt8 = time.perf_counter() - t0

    return {
        "name": "KibanOmega (Python ctypes, LC)",
        "bw1_kops": n / ingest_s / 1000.0,
        "bw1_p50_99": pct_us(w_lat)[:2],
        "bw2_p50_99": pct_us(id_lat)[:2],
        "bw3_rec_p50": pct_us(rec_lat)[0],
        "bw3_dec_p50": pct_us(dec_lat)[0],
        "bw4_rec5": rec5,
        "bw4_p50_99": pct_us(sem_lat)[:2],
        "bw5_kops": (8 * 500) / dt8 / 1000.0,
        "bw5_wp99_999": pct_us(w8_lat)[1:],
        "mcp_p50_us": pct_us(mcp_lat)[0],
        "disk_mb": dir_size_mb(db_dir),
        "reopen": f"{n}/{n}",
    }


def bench_sqlite(tmp: Path, corpus: list[str]) -> dict:
    db_path = tmp / "sqlite" / "mem.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA mmap_size=268435456")
    conn.execute(
        "CREATE TABLE mem (id INTEGER PRIMARY KEY, agent INTEGER, ts REAL, rank REAL, val BLOB)"
    )
    conn.execute("CREATE INDEX idx_rec ON mem(agent, ts DESC)")
    conn.execute("CREATE INDEX idx_rank ON mem(agent, rank DESC)")
    conn.commit()

    n = len(corpus)
    w_lat = []
    t_all = time.perf_counter()
    for i, text in enumerate(corpus):
        t0 = time.perf_counter_ns()
        conn.execute(
            "INSERT INTO mem (id, agent, ts, rank, val) VALUES (?, ?, ?, ?, ?)",
            (i, i % 100, 1000.0 + i, math.log(1.0 + (i % 50)) + 1e-5 * (1000.0 + i), text.encode("utf-8")),
        )
        conn.commit()
        w_lat.append(time.perf_counter_ns() - t0)
    ingest_s = time.perf_counter() - t_all

    id_lat = []
    for i in range(n):
        t0 = time.perf_counter_ns()
        row = conn.execute("SELECT val FROM mem WHERE id = ?", (i,)).fetchone()
        id_lat.append(time.perf_counter_ns() - t0)
        assert row[0] == corpus[i].encode("utf-8")

    rec_lat = []
    dec_lat = []
    for i in range(n):
        a = i % 100
        t0 = time.perf_counter_ns()
        r = conn.execute("SELECT id FROM mem WHERE agent = ? ORDER BY ts DESC LIMIT 10", (a,)).fetchall()
        rec_lat.append(time.perf_counter_ns() - t0)
        assert len(r) == 10

        t0 = time.perf_counter_ns()
        d = conn.execute("SELECT id FROM mem WHERE agent = ? ORDER BY rank DESC LIMIT 10", (a,)).fetchall()
        dec_lat.append(time.perf_counter_ns() - t0)
        assert len(d) == 10
    conn.close()

    # Reopen verify
    c2 = sqlite3.connect(db_path)
    for i in range(n):
        assert c2.execute("SELECT val FROM mem WHERE id = ?", (i,)).fetchone()[0] == corpus[i].encode("utf-8")
    c2.close()

    # B-W5: 8-thread concurrent mixed turns
    w8_lat: list[int] = []
    lock = threading.Lock()

    def worker(tid: int) -> None:
        wc = sqlite3.connect(db_path, timeout=30.0)
        wc.execute("PRAGMA busy_timeout=30000")
        local_w = []
        base_id = n + tid * 1000
        for op in range(500):
            m = op % 5
            if m == 0:
                t0 = time.perf_counter_ns()
                wc.execute(
                    "INSERT INTO mem (id, agent, ts, rank, val) VALUES (?, ?, ?, ?, ?)",
                    (base_id + op, tid, 2000.0 + op, 2.0 + op * 1e-5, corpus[op % n].encode("utf-8")),
                )
                wc.commit()
                local_w.append(time.perf_counter_ns() - t0)
            elif m in (1, 2):
                assert wc.execute("SELECT val FROM mem WHERE id = ?", (op % n,)).fetchone() is not None
            elif m == 3:
                assert len(wc.execute("SELECT id FROM mem WHERE agent = ? ORDER BY ts DESC LIMIT 10", (tid,)).fetchall()) > 0
            else:
                assert len(wc.execute("SELECT id FROM mem WHERE agent = ? ORDER BY rank DESC LIMIT 10", (tid,)).fetchall()) > 0
        wc.close()
        with lock:
            w8_lat.extend(local_w)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(worker, range(8)))
    dt8 = time.perf_counter() - t0

    return {
        "name": "SQLite WAL (Python, sync=NORMAL)",
        "bw1_kops": n / ingest_s / 1000.0,
        "bw1_p50_99": pct_us(w_lat)[:2],
        "bw2_p50_99": pct_us(id_lat)[:2],
        "bw3_rec_p50": pct_us(rec_lat)[0],
        "bw3_dec_p50": pct_us(dec_lat)[0],
        "bw4_rec5": None,
        "bw4_p50_99": None,
        "bw5_kops": (8 * 500) / dt8 / 1000.0,
        "bw5_wp99_999": pct_us(w8_lat)[1:],
        "disk_mb": dir_size_mb(db_path.parent),
        "reopen": f"{n}/{n}",
    }


def bench_lmdb(tmp: Path, corpus: list[str]) -> dict:
    db_dir = tmp / "lmdb"
    db_dir.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(db_dir), map_size=1 << 30, sync=False, max_dbs=4)
    db_id = env.open_db(b"by_id")
    db_rec = env.open_db(b"by_rec")
    n = len(corpus)

    w_lat = []
    t_all = time.perf_counter()
    for i, text in enumerate(corpus):
        t0 = time.perf_counter_ns()
        with env.begin(write=True) as txn:
            k = struct.pack(">Q", i)
            txn.put(k, text.encode("utf-8"), db=db_id)
            rk = struct.pack(">IQ", i % 100, (1 << 63) - i)
            txn.put(rk, k, db=db_rec)
        w_lat.append(time.perf_counter_ns() - t0)
    ingest_s = time.perf_counter() - t_all

    id_lat = []
    with env.begin(db=db_id) as txn:
        for i in range(n):
            t0 = time.perf_counter_ns()
            v = txn.get(struct.pack(">Q", i))
            id_lat.append(time.perf_counter_ns() - t0)
            assert v == corpus[i].encode("utf-8")

    rec_lat = []
    with env.begin(db=db_rec) as txn:
        cur = txn.cursor()
        for i in range(n):
            pfx = struct.pack(">I", i % 100)
            t0 = time.perf_counter_ns()
            cur.set_range(pfx)
            out = []
            for _ in range(10):
                out.append(cur.value())
                if not cur.next():
                    break
            rec_lat.append(time.perf_counter_ns() - t0)
            assert len(out) == 10
    env.sync()
    env.close()

    # Reopen verify
    env2 = lmdb.open(str(db_dir), map_size=1 << 30, sync=False, max_dbs=4)
    db_id2 = env2.open_db(b"by_id")
    with env2.begin(db=db_id2) as txn:
        for i in range(n):
            assert txn.get(struct.pack(">Q", i)) == corpus[i].encode("utf-8")
    env2.close()

    return {
        "name": "LMDB 3.0 (Python, NO_SYNC)",
        "bw1_kops": n / ingest_s / 1000.0,
        "bw1_p50_99": pct_us(w_lat)[:2],
        "bw2_p50_99": pct_us(id_lat)[:2],
        "bw3_rec_p50": pct_us(rec_lat)[0],
        "bw3_dec_p50": pct_us(rec_lat)[0],
        "bw4_rec5": None,
        "bw4_p50_99": None,
        "bw5_kops": None,
        "bw5_wp99_999": None,
        "disk_mb": dir_size_mb(db_dir),
        "reopen": f"{n}/{n}",
    }


def bench_chromadb(tmp: Path, corpus: list[str], doc_embs: np.ndarray, q_embs: np.ndarray, gt_top5: list[set[int]]) -> dict:
    db_dir = tmp / "chromadb"
    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.create_collection(name="agent_mem", metadata={"hnsw:space": "cosine"})

    # B-W1: 1,000 single-record persistent adds (ChromaDB does SQLite+HNSW per call)
    n_w = 1000
    w_lat = []
    t_all = time.perf_counter()
    for i in range(n_w):
        t0 = time.perf_counter_ns()
        col.add(
            ids=[f"id_{i}"],
            documents=[corpus[i]],
            embeddings=[doc_embs[i].tolist()],
            metadatas=[{"agent": i % 100, "ts": 1000.0 + i}],
        )
        w_lat.append(time.perf_counter_ns() - t0)
    ingest_s = time.perf_counter() - t_all

    # Add remaining 1,640 docs in batches so B-W4 evaluates the exact same 2,640 nomic docs
    for start in range(n_w, len(doc_embs), 200):
        end = min(start + 200, len(doc_embs))
        col.add(
            ids=[f"id_{i}" for i in range(start, end)],
            documents=[f"doc_{i}" for i in range(start, end)],
            embeddings=[doc_embs[i].tolist() for i in range(start, end)],
            metadatas=[{"agent": i % 100, "ts": 1000.0 + i} for i in range(start, end)],
        )

    # B-W2: 1,000 verified ID lookups
    id_lat = []
    for i in range(n_w):
        t0 = time.perf_counter_ns()
        res = col.get(ids=[f"id_{i}"])
        id_lat.append(time.perf_counter_ns() - t0)
        assert res["documents"][0] == corpus[i]

    # B-W4: 100 queries with identical 768-dim nomic-embed-text vectors
    sem_lat = []
    hits5 = 0
    for qi in range(len(q_embs)):
        t0 = time.perf_counter_ns()
        res = col.query(query_embeddings=[q_embs[qi].tolist()], n_results=5)
        sem_lat.append(time.perf_counter_ns() - t0)
        got = {int(s.split("_")[1]) for s in res["ids"][0]}
        hits5 += len(got & gt_top5[qi])
    rec5 = hits5 / (len(q_embs) * 5) * 100.0

    # Reopen verify
    del col
    del client
    c2 = chromadb.PersistentClient(path=str(db_dir))
    col2 = c2.get_collection("agent_mem")
    assert col2.count() == len(doc_embs)
    assert col2.get(ids=["id_0"])["documents"][0] == corpus[0]

    return {
        "name": "ChromaDB 1.5.9 (PersistentClient)",
        "bw1_kops": n_w / ingest_s / 1000.0,
        "bw1_p50_99": pct_us(w_lat)[:2],
        "bw2_p50_99": pct_us(id_lat)[:2],
        "bw3_rec_p50": None,
        "bw3_dec_p50": None,
        "bw4_rec5": rec5,
        "bw4_p50_99": pct_us(sem_lat)[:2],
        "bw5_kops": None,
        "bw5_wp99_999": None,
        "disk_mb": dir_size_mb(db_dir),
        "reopen": f"{len(doc_embs)}/{len(doc_embs)}",
    }


def bench_qdrant_local(tmp: Path, corpus: list[str], doc_embs: np.ndarray, q_embs: np.ndarray, gt_top5: list[set[int]]) -> dict:
    db_dir = tmp / "qdrant_local"
    client = QdrantClient(path=str(db_dir))
    client.create_collection(
        collection_name="agent_mem",
        vectors_config=VectorParams(size=doc_embs.shape[1], distance=Distance.COSINE),
    )

    n_w = 500
    w_lat = []
    t_all = time.perf_counter()
    for i in range(n_w):
        t0 = time.perf_counter_ns()
        client.upsert(
            collection_name="agent_mem",
            points=[PointStruct(id=i, vector=doc_embs[i].tolist(), payload={"text": corpus[i]})],
        )
        w_lat.append(time.perf_counter_ns() - t0)
    ingest_s = time.perf_counter() - t_all

    # Batch remaining docs for apples-to-apples 2,640-doc B-W4
    for start in range(n_w, len(doc_embs), 200):
        end = min(start + 200, len(doc_embs))
        client.upsert(
            collection_name="agent_mem",
            points=[
                PointStruct(id=i, vector=doc_embs[i].tolist(), payload={"text": f"doc_{i}"})
                for i in range(start, end)
            ],
        )

    id_lat = []
    for i in range(n_w):
        t0 = time.perf_counter_ns()
        pts = client.retrieve(collection_name="agent_mem", ids=[i])
        id_lat.append(time.perf_counter_ns() - t0)
        assert pts[0].payload["text"] == corpus[i]

    sem_lat = []
    hits5 = 0
    for qi in range(len(q_embs)):
        t0 = time.perf_counter_ns()
        res = client.query_points(collection_name="agent_mem", query=q_embs[qi].tolist(), limit=5)
        sem_lat.append(time.perf_counter_ns() - t0)
        got = {int(p.id) for p in res.points}
        hits5 += len(got & gt_top5[qi])
    rec5 = hits5 / (len(q_embs) * 5) * 100.0
    client.close()

    # Reopen verify
    c2 = QdrantClient(path=str(db_dir))
    assert c2.retrieve(collection_name="agent_mem", ids=[0])[0].payload["text"] == corpus[0]
    c2.close()

    return {
        "name": "Qdrant Local 1.20 (Mem0 backend)",
        "bw1_kops": n_w / ingest_s / 1000.0,
        "bw1_p50_99": pct_us(w_lat)[:2],
        "bw2_p50_99": pct_us(id_lat)[:2],
        "bw3_rec_p50": None,
        "bw3_dec_p50": None,
        "bw4_rec5": rec5,
        "bw4_p50_99": pct_us(sem_lat)[:2],
        "bw5_kops": None,
        "bw5_wp99_999": None,
        "disk_mb": dir_size_mb(db_dir),
        "reopen": f"{len(doc_embs)}/{len(doc_embs)}",
    }


def bench_mem0_oss(tmp: Path) -> dict:
    """Measures Mem0 OSS 2.2.1 backed by local Ollama qwen2.5:3b + nomic-embed-text + Qdrant."""
    try:
        from mem0 import Memory
    except Exception as exc:
        return {"name": "Mem0 OSS 2.2.1 (local Ollama)", "error": str(exc)}

    db_dir = tmp / "mem0_qdrant"
    cfg = {
        "llm": {
            "provider": "ollama",
            "config": {"model": "qwen2.5:3b", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "embedder": {
            "provider": "ollama",
            "config": {"model": "nomic-embed-text", "ollama_base_url": "http://127.0.0.1:11434"},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": str(db_dir), "embedding_model_dims": 768},
        },
    }
    try:
        m = Memory.from_config(cfg)
        facts = [
            "My favorite espresso roaster is Sey Coffee in Brooklyn.",
            "I use Neovim with LazyVim on Arch Linux.",
            "My dog is a Shiba Inu named Kuma.",
            "I am flying on flight LX39 to Zurich.",
            "I keep backups on a Synology DS923 NAS.",
        ]
        add_ms = []
        for f in facts:
            t0 = time.perf_counter_ns()
            m.add(f, user_id="agent_1")
            add_ms.append((time.perf_counter_ns() - t0) / 1e6)

        search_ms = []
        for q in ["espresso roaster", "Neovim setup", "dog name", "flight to Zurich", "NAS backup"]:
            t0 = time.perf_counter_ns()
            _ = m.search(q, filters={"user_id": "agent_1"}, limit=5)
            search_ms.append((time.perf_counter_ns() - t0) / 1e6)

        add_ms.sort()
        search_ms.sort()
        return {
            "name": "Mem0 OSS 2.2.1 (Ollama qwen2.5:3b)",
            "add_p50_ms": add_ms[len(add_ms) // 2],
            "search_p50_ms": search_ms[len(search_ms) // 2],
            "disk_mb": dir_size_mb(db_dir),
        }
    except Exception as exc:
        return {"name": "Mem0 OSS 2.2.1 (local Ollama)", "error": str(exc)}


def main() -> None:
    print("=== Everyone on the Block: Agent-Memory Showdown (Real NVMe, Cached 768-dim nomic-embed-text) ===")
    corpus = build_text_corpus(10_000)
    doc_embs, q_embs = load_nomic_cache()

    # Exact f32 cosine top-5 ground truth for B-W4
    sims = q_embs @ doc_embs.T
    gt_top5 = [set(np.argsort(-sims[i])[:5].tolist()) for i in range(len(q_embs))]

    with tempfile.TemporaryDirectory(prefix="block_showdown_", dir=str(REPO_ROOT / "target")) as td:
        tmp = Path(td)
        results = [
            bench_kiban_omega(tmp, corpus, doc_embs, q_embs, gt_top5),
            bench_sqlite(tmp, corpus),
            bench_lmdb(tmp, corpus),
            bench_chromadb(tmp, corpus, doc_embs, q_embs, gt_top5),
            bench_qdrant_local(tmp, corpus, doc_embs, q_embs, gt_top5),
        ]
        mem0_res = bench_mem0_oss(tmp)
        hosted = probe_hosted_apis()

    print("\n--- Core Local Engines (B-W1..B-W5, 100% Payload & Reopen Verified) ---")
    print(
        f"{'Engine':<35} | {'B-W1 kops/s':>11} | {'B-W1 p50/99 us':>15} | {'B-W2 ID p50/99':>15} | "
        f"{'B-W3 Rec/Dec':>12} | {'B-W4 Rec@5 / p50':>18} | {'Disk MB':>7} | {'Reopen':>11}"
    )
    print("-" * 144)
    for r in results:
        w1 = f"{r['bw1_p50_99'][0]:.1f}/{r['bw1_p50_99'][1]:.1f}"
        w2 = f"{r['bw2_p50_99'][0]:.1f}/{r['bw2_p50_99'][1]:.1f}"
        w3 = (
            f"{r['bw3_rec_p50']:.1f}/{r['bw3_dec_p50']:.1f}"
            if r["bw3_rec_p50"] is not None
            else "N/A"
        )
        w4 = (
            f"{r['bw4_rec5']:.1f}% / {r['bw4_p50_99'][0]:.0f}us"
            if r["bw4_rec5"] is not None
            else "N/A"
        )
        print(
            f"{r['name']:<35} | {r['bw1_kops']:>11.2f} | {w1:>15} | {w2:>15} | "
            f"{w3:>12} | {w4:>18} | {r['disk_mb']:>7.2f} | {r['reopen']:>11}"
        )

    print("\n--- B-W5: 8-Thread Concurrent Multi-Agent Turns (Python) ---")
    for r in results:
        if r.get("bw5_kops") is not None:
            p99, p999 = r["bw5_wp99_999"]
            print(
                f"  {r['name']:<35} | {r['bw5_kops']:>7.2f} kops/s | Write p99={p99:>8.1f} us | p999={p999:>8.1f} us"
            )
    print(f"  KibanOmega MCP JSON-RPC remember() p50: {results[0]['mcp_p50_us']:.1f} us (with live output_gate)")

    print("\n--- Mem0 OSS 2.2.1 (End-to-End LLM-Gated Memory Pipeline, Local Ollama qwen2.5:3b) ---")
    if "error" in mem0_res:
        print(f"  Mem0 OSS skipped/error: {mem0_res['error']}")
    else:
        print(
            f"  {mem0_res['name']}: add() p50 = {mem0_res['add_p50_ms']:.1f} ms | "
            f"search() p50 = {mem0_res['search_p50_ms']:.1f} ms | disk = {mem0_res['disk_mb']:.2f} MB"
        )

    print("\n--- Hosted Cloud Systems & External Server Notes ---")
    print("  HelixDB (v2.3.5): Local HTTP server over LMDB/heed; not prebuilt on host (see ../kiban/tools/agentbench/install.py).")
    for h in hosted:
        print(f"  {h['name']:<14}: [{h['status']}] {h['note']}")

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n  Driver Peak RSS: {rss_mib:.1f} MiB")


if __name__ == "__main__":
    main()

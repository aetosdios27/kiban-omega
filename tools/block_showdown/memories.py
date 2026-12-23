"""Stores the same memories, text and vector, one at a time in kiban-omega, Chroma and Qdrant,
then searches them by vector. 2,640 documents and 100 queries, 768-dim nomic-embed-text.

usage: memories.py [rounds]     needs what run_showdown.py needs
"""
import statistics
import sys
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np
from qdrant_client import QdrantClient, models

import run_showdown as S
from kiban_omega import CausalTokenVec, KibanOmega

docs, queries = S.load_nomic_cache()
texts = S.build_text_corpus(len(docs))
vecs, qs = [d.tolist() for d in docs], [q.tolist() for q in queries]
truth = [set(np.argsort(-row)[:5].tolist()) for row in queries @ docs.T]


def kiban(path, synced):
    db, ids = KibanOmega(path), {}

    def add(i):
        mid, token = db.put_memory_cognitive(1, texts[i], embedding=vecs[i], ts_secs=1000.0, decay_lambda=0.0)
        if synced:
            causes = CausalTokenVec()
            causes.record(token)
            db.output_gate(causes)
        ids[mid] = i

    # By default the search also ranks by words, the graph of entities and age. The others
    # were only given vectors.
    only = {"semantic": 1.0, "lexical": 0.0, "graph": 0.0, "temporal": 0.0}

    def find(q):
        return {ids[h["memory_id"]] for h in db.search_cognitive(1, "", query_embedding=q, now_t=1000.0, k=5, weights=only)}

    return add, find


def chroma(path):
    col = chromadb.PersistentClient(path=str(path)).create_collection("memories", metadata={"hnsw:space": "cosine"})
    return (
        lambda i: col.add(ids=[str(i)], documents=[texts[i]], embeddings=[vecs[i]]),
        lambda q: {int(x) for x in col.query(query_embeddings=[q], n_results=5)["ids"][0]},
    )


def qdrant(path):
    c = QdrantClient(path=str(path))
    c.create_collection("memories", vectors_config=models.VectorParams(size=len(vecs[0]), distance=models.Distance.COSINE))
    return (
        lambda i: c.upsert("memories", [models.PointStruct(id=i, vector=vecs[i], payload={"text": texts[i]})]),
        lambda q: {p.id for p in c.query_points("memories", query=q, limit=5).points},
    )


ENGINES = {
    "kiban": lambda p: kiban(p, False),
    "kiban, each write synced": lambda p: kiban(p, True),
    "chroma": chroma,
    "qdrant": qdrant,
}
runs = {name: [] for name in ENGINES}
for r in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    names = list(ENGINES)
    for name in names[r % len(names):] + names[: r % len(names)]:
        with tempfile.TemporaryDirectory(dir=S.REPO_ROOT / "target") as d:
            add, find = ENGINES[name](Path(d) / "db")
            adds, finds, hits = [], [], 0
            for i in range(len(docs)):
                t = time.perf_counter_ns()
                add(i)
                adds.append(time.perf_counter_ns() - t)
            for q, want in zip(qs, truth):
                t = time.perf_counter_ns()
                got = find(q)
                finds.append(time.perf_counter_ns() - t)
                hits += len(got & want)
            runs[name].append((statistics.median(adds) / 1e3, 1e9 * len(adds) / sum(adds), statistics.median(finds) / 1e3, 100 * hits / 5 / len(qs)))
print(f"{'':26} {'add p50':>10} {'adds/s':>8} {'search p50':>11} {'recall@5':>9}")
for name, rs in runs.items():
    a, s, f, h = (statistics.median(x) for x in zip(*rs))
    print(f"{name:26} {a:7.0f} us {s:8.0f} {f:8.0f} us {h:8.1f}%   searches {[round(x[2]) for x in rs]} adds/s {[round(x[1]) for x in rs]}")

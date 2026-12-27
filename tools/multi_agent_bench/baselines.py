"""Persistent adapters behind the same line protocol and embedding endpoint."""

import contextlib
import json
import socketserver
import sqlite3
import sys
import threading
import time
from pathlib import Path

import numpy as np
from kiban_omega_mcp.embed import Embedder
from kiban_omega_mcp.shared import GREETING, SOCKET

from fixture import DIM, PENDING, N, document, encode


def seed(backend, path):
    path.mkdir()
    if backend == "omega":
        from kiban_omega import KibanOmega
        from kiban_omega_mcp.server import MODEL_KEY

        with KibanOmega(str(path)) as db:
            db.put_key(MODEL_KEY, b"fixture")
            for i in range(N):
                text = document(i)
                db.put_memory_cognitive(
                    0, text, embedding=encode(text) if i >= PENDING else None
                )
            db.sync_all()
    elif backend == "sqlite":
        with database(path) as db:
            db.executescript("""
                CREATE TABLE docs(id INTEGER PRIMARY KEY, body TEXT, vec BLOB);
                CREATE VIRTUAL TABLE ft USING fts5(body, content='docs', content_rowid='id');
                CREATE TRIGGER ins AFTER INSERT ON docs BEGIN
                    INSERT INTO ft(rowid,body) VALUES(new.id,new.body);
                END;
            """)
            db.executemany(
                "INSERT INTO docs VALUES(?,?,?)",
                (
                    (
                        i,
                        document(i),
                        np.asarray(encode(document(i)), "f").tobytes()
                        if i >= PENDING
                        else None,
                    )
                    for i in range(N)
                ),
            )
        db.close()
    elif backend == "qdrant":
        db = Qdrant(path, create=True)
        for start in range(0, N, 500):
            db.client.upsert(
                "memories",
                points=[
                    db.models.PointStruct(
                        id=i,
                        payload={"body": document(i)},
                        vector=encode(document(i)) if i >= PENDING else {},
                    )
                    for i in range(start, start + 500)
                ],
            )
        db.client.close()
    else:
        collection = chroma(path)
        for start in range(0, N, 500):
            ids = range(start, start + 500)
            collection.add(
                ids=list(map(str, ids)),
                documents=[document(i) for i in ids],
                embeddings=[
                    encode(document(i)) if i >= PENDING else [0.0] * DIM for i in ids
                ],
            )


def database(path):
    db = sqlite3.connect(path / "db.sqlite")
    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
        raise RuntimeError("WAL unavailable")
    db.executescript(
        "PRAGMA busy_timeout=5000; PRAGMA synchronous=FULL; PRAGMA cache_size=-32768;"
    )
    return db


class SQLite:
    def __init__(self, path):
        self.path = path
        self.local = threading.local()
        self.publish = threading.Lock()
        # Publish only complete rows. Readers can use an immutable prefix without a lock.
        self.matrix = np.empty((N * 2, DIM), "f")
        self.ids = np.empty(N * 2, dtype=int)
        self.size = 0
        for i, blob in self.db.execute("SELECT id,vec FROM docs WHERE vec IS NOT NULL"):
            self.append(i, np.frombuffer(blob, "f"))

    @property
    def db(self):
        if not hasattr(self.local, "db"):
            self.local.db = database(self.path)
        return self.local.db

    def append(self, i, v):
        with self.publish:
            self.matrix[self.size] = v
            self.ids[self.size] = i
            self.size += 1

    def write(self, i, text, v):
        with self.db:
            self.db.execute(
                "INSERT INTO docs VALUES(?,?,?)",
                (i, text, np.asarray(v, "f").tobytes()),
            )
        self.append(i, v)

    def update(self, ids, vs):
        with self.db:
            self.db.executemany(
                "UPDATE docs SET vec=? WHERE id=?",
                [(np.asarray(v, "f").tobytes(), i) for i, v in zip(ids, vs)],
            )
        for i, v in zip(ids, vs):
            self.append(i, v)

    def get(self, ids):
        marks = ",".join("?" for _ in ids)
        rows = self.db.execute(f"SELECT id,body FROM docs WHERE id IN ({marks})", ids)
        return dict(rows)

    def search(self, q, v):
        n = self.size
        scores = self.matrix[:n] @ np.asarray(v, "f")
        best = np.argpartition(-scores, 20)[:20]
        dense = self.ids[best[np.argsort(-scores[best])]].tolist()
        sparse = [
            r[0]
            for r in self.db.execute(
                "SELECT rowid FROM ft WHERE ft MATCH ? ORDER BY rank LIMIT 20",
                (" OR ".join(q.split()),),
            )
        ]
        ranks = {}
        for group in (dense, sparse):
            for pos, i in enumerate(group, 1):
                ranks[i] = ranks.get(i, 0) + 1 / (60 + pos)
        ids = sorted(ranks, key=ranks.get, reverse=True)[:5]
        docs = self.get(ids)
        return [(i, docs[i]) for i in ids]


def chroma(path):
    import chromadb

    return chromadb.PersistentClient(path=str(path)).get_or_create_collection(
        "memories",
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_search": 200}},
    )


class Chroma:
    def __init__(self, path):
        self.collection = chroma(path)

    def write(self, i, text, v):
        self.collection.add(ids=[str(i)], documents=[text], embeddings=[v])

    def update(self, ids, vs):
        self.collection.update(ids=list(map(str, ids)), embeddings=vs)

    def get(self, ids):
        data = self.collection.get(ids=list(map(str, ids)), include=["documents"])
        return dict(zip(map(int, data["ids"]), data["documents"]))

    def search(self, q, v):
        result = self.collection.query(
            query_embeddings=[v], n_results=5, include=["documents"]
        )
        return list(zip(map(int, result["ids"][0]), result["documents"][0]))


class Qdrant:
    def __init__(self, path, create=False):
        from qdrant_client import QdrantClient, models

        self.client = QdrantClient(path=str(path))
        self.models = models
        if create:
            self.client.create_collection(
                "memories",
                vectors_config=models.VectorParams(
                    size=DIM, distance=models.Distance.DOT
                ),
            )
        # The local client resizes NumPy arrays on insert. Share them among
        # concurrent readers and exclude mutations until those readers finish.
        self.gate = threading.Lock()
        self.done = threading.Condition()
        self.readers = 0

    @contextlib.contextmanager
    def reading(self):
        with self.gate, self.done:
            self.readers += 1
        try:
            yield
        finally:
            with self.done:
                self.readers -= 1
                self.done.notify_all()

    @contextlib.contextmanager
    def writing(self):
        with self.gate, self.done:
            self.done.wait_for(lambda: not self.readers)
            yield

    def write(self, i, text, v):
        with self.writing():
            self.client.upsert(
                "memories",
                points=[
                    self.models.PointStruct(id=i, payload={"body": text}, vector=v)
                ],
            )

    def update(self, ids, vs):
        with self.writing():
            self.client.update_vectors(
                "memories",
                points=[
                    self.models.PointVectors(id=i, vector=v) for i, v in zip(ids, vs)
                ],
            )

    def get(self, ids):
        with self.reading():
            return {
                p.id: p.payload["body"] for p in self.client.retrieve("memories", ids)
            }

    def search(self, q, v):
        with self.reading():
            results = self.client.query_points("memories", query=v, limit=5)
            return [(p.id, p.payload["body"]) for p in results.points]


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(GREETING)
        for line in self.rfile:
            try:
                data = self.tool(**json.loads(line)["params"])
                result = {"content": [{"text": json.dumps(data)}]}
            except Exception as e:  # noqa: BLE001 - return the backend error to the client
                result = {"isError": True, "content": [{"text": repr(e)}]}
            self.wfile.write(
                json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()
                + b"\n"
            )

    def tool(self, name, arguments):
        s = self.server
        if name == "remember":
            text = arguments["content"]
            i = s.next_id  # The workload has exactly one writer.
            s.db.write(i, text, s.model.texts([text])[0])
            s.next_id += 1
            return {"memory_id": str(i)}
        if name == "recall_by_id":
            i = int(arguments["memory_id"])
            return {"content": s.db.get([i]).get(i)}
        if name == "recent":
            end = s.next_id
            ids = list(range(end - 1, end - 6, -1))
            docs = s.db.get(ids)
            pairs = [(i, docs[i]) for i in ids]
        elif name == "search":
            q = arguments["query"]
            v = s.model.query(q)
            if not v:
                raise RuntimeError(s.model.problem)
            # Only the first query loads the backlog, as in the real host.
            if s.first.acquire(False):
                until = time.monotonic() + 2
                for start in range(0, PENDING, 32):
                    if time.monotonic() >= until:
                        break
                    ids = list(range(start, start + 32))
                    docs = s.db.get(ids)
                    vs = s.model.texts([docs[i] for i in ids])
                    if not vs:
                        raise RuntimeError(s.model.problem)
                    s.db.update(ids, vs)
            pairs = s.db.search(q, v)
        else:
            raise ValueError(name)
        return {
            "hits" if name == "search" else "entries": [
                {"memory_id": str(i), "content": text} for i, text in pairs
            ]
        }


def check(backend, path):
    if backend == "omega":
        from kiban_omega import KibanOmega

        with KibanOmega(str(path)) as db:
            return PENDING - sum(dim == 0 for _, _, dim in db.embedding_dims())
    if backend == "sqlite":
        with database(path) as db:
            return db.execute(
                "SELECT count(*) FROM docs WHERE id<? AND vec IS NOT NULL", (PENDING,)
            ).fetchone()[0]
    if backend == "chroma":
        data = chroma(path).get(
            ids=list(map(str, range(PENDING))), include=["embeddings"]
        )
        return sum(bool(np.any(v)) for v in data["embeddings"])
    db = Qdrant(path)
    return sum(
        bool(p.vector)
        for p in db.client.retrieve("memories", list(range(PENDING)), with_vectors=True)
    )


if __name__ == "__main__":
    backend, directory = sys.argv[1:3]
    path = Path(directory)
    if sys.argv[3:] == ["check"]:
        print(check(backend, path))
    elif sys.argv[3:] == ["seed"]:
        seed(backend, path)
    else:
        sock = path / SOCKET
        sock.unlink(missing_ok=True)
        db = {"sqlite": SQLite, "chroma": Chroma, "qdrant": Qdrant}[backend](path)
        with socketserver.ThreadingUnixStreamServer(str(sock), Handler) as server:
            server.db = db
            server.first = threading.Lock()
            server.next_id = N
            server.model = Embedder.from_env()
            server.serve_forever()

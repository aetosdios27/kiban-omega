#!/usr/bin/env python3
"""
HERB retrieval benchmark (Salesforce, arXiv:2506.23139) — Vector RAG vs Hybrid RAG vs Kiban-Ω.

Fairness rules (identical for every arm):
  * same rendered artifact text and the same chunks;
  * same local `nomic-embed-text` embeddings (nomic task prefixes applied to docs and queries);
  * product-scoped retrieval (the official HERB `product_rag` setting): each question searches
    only the artifacts of the product it names;
  * any tuning uses the 6 DEV products only; results are reported on the 24 held-out products.

LLM-free metrics over every answerable question:
  * citation_recall@k — fraction of the question's ground-truth citation artifacts retrieved;
  * answer_coverage@k — for set-valued answers (person / company / pr / url), the fraction of
    ground-truth items that literally appear in the retrieved artifacts' text: an upper bound on
    what any reader LLM could extract from that context.

Usage:
  tools/block_showdown/.venv/bin/python tools/herb/run_herb.py --embed     # one-time, cached
  tools/block_showdown/.venv/bin/python tools/herb/run_herb.py             # evaluate
Data: download Salesforce/HERB (CC-BY-NC-4.0) to target/datasets/herb (not redistributed here).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from kiban_omega import KibanOmega  # noqa: E402

DATA = REPO / "target" / "datasets" / "herb"
CACHE = REPO / "target" / "herb_cache"
OLLAMA = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"
CHUNK_CHARS = 1200
KS = (10, 20, 50)
SET_TYPES = {"person", "company", "pr", "url"}
DEV_PRODUCTS = 6  # first 6 products alphabetically are the only ones any tuning may look at

EID = re.compile(r"eid_[0-9a-f]{8}")
CUST = re.compile(r"CUST-\d{4}")
EMP = re.compile(r"EMP_\d+")
URL = re.compile(r"https?://[^\s'\"<>)\]]+")


def ts(s: str | None) -> float:
    if not s:
        return 0.0
    try:
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return 0.0


# ----------------------------------------------------------------------------- corpus
def render(kind: str, a: dict) -> tuple[str, float]:
    if kind == "slack":
        m = a["Message"]
        txt = f"[slack #{a['Channel']['name']}] {m['User']['userId']} ({m['User']['timestamp']}): {m['User']['text']}"
        for r in a.get("ThreadReplies") or []:
            u = r.get("User") or r.get("Message", {}).get("User", {})
            txt += f"\n  reply {u.get('userId', '')}: {u.get('text', '')}"
        return txt, ts(m["User"]["timestamp"])
    if kind == "documents":
        return (
            f"[document: {a.get('type', '')}] author {a.get('author', '')} ({a.get('date', '')}) "
            f"link {a.get('document_link', '')}\n{a.get('content', '')}",
            ts(a.get("date")),
        )
    if kind == "meeting_transcripts":
        return (
            f"[meeting transcript: {a.get('document_type', '')}] ({a.get('date', '')}) participants "
            f"{', '.join(a.get('participants') or [])}\n{a.get('transcript', '')}",
            ts(a.get("date")),
        )
    if kind == "meeting_chats":
        return f"[meeting chat]\n{a.get('text', '')}", 0.0
    if kind == "urls":
        return f"[url] {a.get('link', '')} — {a.get('description', '')}", 0.0
    if kind == "prs":
        rv = "; ".join(
            f"{r.get('user', {}).get('login', '')} {r.get('state', '')}: {r.get('comment', '')}"
            for r in a.get("reviews") or []
        )
        return (
            f"[pull request #{a.get('number', '')}] {a.get('title', '')} by {a.get('user', {}).get('login', '')} "
            f"({a.get('state', '')}, merged={a.get('merged', '')}) {a.get('link', '')}\n{a.get('summary', '')}\nreviews: {rv}",
            ts(a.get("created_at")),
        )
    raise ValueError(kind)


def chunks_of(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text]
    head = text.split("\n", 1)[0][:200]  # repeat the artifact header so every chunk is attributable
    out, i = [], 0
    while i < len(text):
        piece = text[i : i + CHUNK_CHARS]
        out.append(piece if i == 0 else f"{head}\n…{piece}")
        i += CHUNK_CHARS - 150
    return out


def load():
    employees = json.loads((DATA / "metadata" / "employee.json").read_text())
    customers = json.loads((DATA / "metadata" / "customers_data.json").read_text())
    companies = sorted({c["company"] for c in customers}, key=len, reverse=True)
    global COMPANY_IDS, CUST_COMPANY
    CUST_COMPANY = {c["id"]: c["company"] for c in customers}
    COMPANY_IDS = collections.defaultdict(set)
    for c in customers:
        COMPANY_IDS[norm(c["company"])].add(norm(c["id"]))
    products = {}
    for f in sorted((DATA / "products").glob("*.json")):
        d = json.loads(f.read_text())
        arts, chunks = [], []
        for kind in ("slack", "documents", "meeting_transcripts", "meeting_chats", "urls", "prs"):
            for a in d.get(kind) or []:
                text, t = render(kind, a)
                aid = a["id"]
                arts.append({"id": aid, "kind": kind, "text": text, "t": t})
                for c in chunks_of(text):
                    chunks.append({"aid": aid, "text": c, "t": t})
        products[f.stem] = {
            "artifacts": arts, "chunks": chunks, "questions": d["answerable_questions"],
            "unanswerable": d.get("unanswerable_questions") or [], "customers": d.get("customers") or [],
        }
    return products, employees, companies


def entities_of(text: str, employees: dict, companies: list[str]) -> list[str]:
    ents = set(EID.findall(text)) | set(CUST.findall(text)) | set(EMP.findall(text))
    for e in list(ents):
        if e in employees:
            ents.add(employees[e]["name"])
    low = text.lower()
    for c in companies:
        if c.lower() in low:
            ents.add(c)
    return sorted(ents)[:48]


# ----------------------------------------------------------------------------- embeddings
def embed(texts: list[str], prefix: str) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        body = json.dumps({"model": EMBED_MODEL, "input": [prefix + t for t in texts[i : i + 64]], "truncate": True})
        req = urllib.request.Request(f"{OLLAMA}/api/embed", data=body.encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out.extend(json.loads(r.read())["embeddings"])
        if (i // 64) % 25 == 0:
            print(f"    embedded {min(i + 64, len(texts))}/{len(texts)}", flush=True)
    m = np.asarray(out, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-12)


def embeddings(products: dict, build: bool):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, p in products.items():
        dpath, qpath = CACHE / f"{name}.docs.npy", CACHE / f"{name}.queries.npy"
        if not (dpath.exists() and qpath.exists()):
            if not build:
                raise SystemExit(f"missing embeddings for {name}; run with --embed first")
            print(f"  embedding {name}: {len(p['chunks'])} chunks, {len(p['questions'])} questions", flush=True)
            np.save(dpath, embed([c["text"] for c in p["chunks"]], "search_document: "))
            np.save(qpath, embed([q["question"] for q in p["questions"]], "search_query: "))
        out[name] = (np.load(dpath), np.load(qpath))
        assert len(out[name][0]) == len(p["chunks"]), f"stale cache for {name}"
    return out


# ----------------------------------------------------------------------------- arms
TOKEN = re.compile(r"[a-z0-9_]+(?:-[a-z0-9]+)*")


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [collections.Counter(TOKEN.findall(d.lower())) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=np.float64)
        self.avg = self.len.mean() if len(docs) else 1.0
        df = collections.Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.post = collections.defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t:
                self.post[w].append(i)

    def scores(self, q: str) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for w in set(TOKEN.findall(q.lower())):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.post[w]:
                f = self.tf[i][w]
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


def dedupe(chunk_ids, chunks, k):
    seen, out = set(), []
    for c in chunk_ids:
        aid = chunks[c]["aid"]
        if aid not in seen:
            seen.add(aid)
            out.append(aid)
            if len(out) == k:
                break
    return out


def rank_vector(D, qv, n=400):
    return list(np.argsort(-(D @ qv))[:n])


def rank_hybrid(D, qv, text, bm25, rrf_k=60):
    sv = np.argsort(-(D @ qv))[:400]
    sl = np.argsort(-bm25.scores(text))[:400]
    fused = collections.defaultdict(float)
    for rank, c in enumerate(sv):
        fused[c] += 1.0 / (rrf_k + rank)
    for rank, c in enumerate(sl):
        fused[c] += 1.0 / (rrf_k + rank)
    return sorted(fused, key=lambda c: -fused[c])


def rank_kiban(kdb, mid2chunk, qv, text, n, weights=None):
    hits = kdb.search_cognitive(1, text, query_embedding=qv.tolist(), now_t=2e9, k=n, weights=weights)
    return [mid2chunk[h["memory_id"]] for h in hits]


def build_kiban(p, D, kdir):
    kdb = KibanOmega(Path(kdir), num_lanes=4)
    mid2chunk = {}
    for ci, c in enumerate(p["chunks"]):
        mid, _ = kdb.put_memory_cognitive(
            1, c["text"], embedding=D[ci].tolist(),
            entities=[],  # zero external metadata: 100% identical raw text + embeddings across all 3 arms
            decay_lambda=1e-12, importance=1.0, ts_secs=c["t"] or 1.0,
            valid_from=c["t"] or 1.0, tx_time=c["t"] or 1.0,
        )
        mid2chunk[mid] = ci
    return kdb, mid2chunk


def arm_vector(p, D, qv, q, k):
    return dedupe(rank_vector(D, qv, k * 6), p["chunks"], k)


def arm_hybrid(p, D, qv, q, k, bm25, rrf_k=60):
    return dedupe(rank_hybrid(D, qv, q["question"], bm25, rrf_k), p["chunks"], k)


# ----------------------------------------------------------------------------- metrics
COMPANY_IDS: dict = {}  # normalized company name -> normalized CUST ids (customers_data.json)
CUST_COMPANY: dict = {}  # CUST id -> company name


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().rstrip("/"))


def item_in(g: str, qtype: str, blob: str) -> bool:
    """HERB artifacts refer to customers only by CUST-xxxx id; company names live in metadata.
    A company counts as present if its name or any of its customer ids appears."""
    n = norm(g)
    if n in blob:
        return True
    return qtype == "company" and any(i in blob for i in COMPANY_IDS.get(n, ()))


def score_question(q, retrieved: list[str], art_text: dict) -> dict:
    cites = set(q["citations"])
    m = {"cite_recall": len(cites & set(retrieved)) / max(1, len(cites))}
    gt = q["ground_truth"]
    if q["type"] in SET_TYPES and isinstance(gt, list) and gt:
        blob = norm("\n".join(art_text[a] for a in retrieved))
        m["coverage"] = sum(item_in(g, q["type"], blob) for g in gt) / len(gt)
    return m


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="compute and cache embeddings first")
    ap.add_argument("--arms", default="vector,hybrid,kiban")
    ap.add_argument(
        "--kiban-weights",
        default="",
        help="comma-separated semantic,lexical,graph,temporal weights (empty = engine default)",
    )
    ap.add_argument("--out", default=str(REPO / "target" / "herb_results.json"))
    args = ap.parse_args()
    arms = args.arms.split(",")
    kiban_weights = None
    if args.kiban_weights:
        ws = [float(x) for x in args.kiban_weights.split(",")]
        kiban_weights = {"semantic": ws[0], "lexical": ws[1], "graph": ws[2], "temporal": ws[3]}

    products, employees, companies = load()
    names = sorted(products)
    dev = set(names[:DEV_PRODUCTS])
    print(f"HERB: {len(names)} products, {sum(len(p['artifacts']) for p in products.values())} artifacts, "
          f"{sum(len(p['chunks']) for p in products.values())} chunks, "
          f"{sum(len(p['questions']) for p in products.values())} answerable questions "
          f"(dev={sorted(dev)})", flush=True)
    embs = embeddings(products, build=args.embed)

    rows = []  # (product, split, qtype, arm, k, metrics)
    t_all = time.time()
    for pi, name in enumerate(names):
        p = products[name]
        D, Q = embs[name]
        art_text = {a["id"]: a["text"] for a in p["artifacts"]}
        bm25 = BM25([c["text"] for c in p["chunks"]]) if "hybrid" in arms else None
        kdb, mid2chunk, kdir = None, {}, None
        if "kiban" in arms:
            kdir = tempfile.TemporaryDirectory(prefix=f"herb_{name}_", dir=str(REPO / "target"))
            kdb, mid2chunk = build_kiban(p, D, kdir.name)
        split = "dev" if name in dev else "test"
        for qi, q in enumerate(p["questions"]):
            for k in KS:
                if "vector" in arms:
                    rows.append((name, split, q["type"], "vector", k, score_question(q, arm_vector(p, D, Q[qi], q, k), art_text), qi))
                if "hybrid" in arms:
                    rows.append((name, split, q["type"], "hybrid", k, score_question(q, arm_hybrid(p, D, Q[qi], q, k, bm25), art_text), qi))
                if kdb is not None:
                    ret = dedupe(rank_kiban(kdb, mid2chunk, Q[qi], q["question"], k * 4, kiban_weights), p["chunks"], k)
                    rows.append((name, split, q["type"], "kiban", k, score_question(q, ret, art_text), qi))
        if kdb is not None:
            kdb.close()
            kdir.cleanup()
        print(f"  [{pi + 1}/{len(names)}] {name}: {len(p['questions'])} q  ({time.time() - t_all:.0f}s)", flush=True)

    # ---- report
    def agg(filter_fn, arm, k, metric):
        vals = [r[5][metric] for r in rows if r[3] == arm and r[4] == k and filter_fn(r) and metric in r[5]]
        return (100 * sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)

    report = {}
    for split_name, f in [("test (24 held-out)", lambda r: r[1] == "test"), ("all 30", lambda r: True)]:
        print(f"\n=== HERB {split_name} — product-scoped retrieval, identical nomic embeddings ===")
        print(f"{'arm':<8} " + " ".join(f"{'cite@' + str(k):>9} {'cover@' + str(k):>9}" for k in KS))
        for arm in arms:
            cells = []
            for k in KS:
                c, _ = agg(f, arm, k, "cite_recall")
                v, n = agg(f, arm, k, "coverage")
                cells.append(f"{c:9.1f} {v:9.1f}")
                report.setdefault(split_name, {}).setdefault(arm, {})[k] = {"cite_recall": c, "coverage": v, "n_cov": n}
            print(f"{arm:<8} " + " ".join(cells))
        print("  by type, coverage@20 (set-valued answers):")
        for t in sorted(SET_TYPES):
            line = f"    {t:<8}"
            for arm in arms:
                v, n = agg(lambda r, t=t: f(r) and r[2] == t, arm, 20, "coverage")
                line += f" {arm}={v:5.1f}"
            print(line + f"  (n={n})")
    Path(args.out).write_text(json.dumps(report, indent=2))
    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    with rows_path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps({"product": r[0], "split": r[1], "type": r[2], "arm": r[3], "k": r[4], "qi": r[6], **r[5]}) + "\n")
    print(f"wrote {rows_path} ({len(rows)} per-question rows)")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

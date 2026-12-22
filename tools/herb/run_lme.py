#!/usr/bin/env python3
"""
LongMemEval_S session-retrieval check with the FROZEN HERB configuration (commit 4bc37cb engine).

Nothing is tuned here: the arms, chunker, nomic embeddings, BM25 and Kiban ingest/search
settings are imported unchanged from run_herb.py.

Per question: index that question's haystack (user turns of each session, chunked exactly like HERB),
search with the question, rank sessions by first hit, and score the official LongMemEval retrieval
metrics recall_any@k / recall_all@k against answer_session_ids. Abstention (_abs) questions have no
evidence session and are excluded, as in the LongMemEval retrieval evaluation.

To keep it fast on CPU: a stratified sample (--per-type questions per question_type, fixed seed),
user turns only as keys (LongMemEval's own retrieval experiments index user-side content too).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_herb as H  # noqa: E402

DATA = H.REPO / "target" / "datasets" / "longmemeval_s_cleaned.json"
CACHE = H.REPO / "target" / "lme_cache"
KS = (1, 3, 5, 10)


def lme_ts(s: str) -> float:
    try:
        return datetime.strptime(s.split(" (")[0] + s.split(")")[-1], "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return 0.0


def session_ranking(order, chunks, k):
    seen, out = set(), []
    for c in order:
        sid = chunks[int(c)]["aid"]
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
            if len(out) == k:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(H.REPO / "target" / "lme_results.rows.jsonl"))
    args = ap.parse_args()

    data = json.loads(DATA.read_text())
    by_type: dict[str, list] = {}
    for q in data:
        if q["question_id"].endswith("_abs"):
            continue
        by_type.setdefault(q["question_type"], []).append(q)
    rng = random.Random(args.seed)
    picks = []
    for t in sorted(by_type):
        qs = sorted(by_type[t], key=lambda q: q["question_id"])
        rng.shuffle(qs)
        picks += qs[: args.per_type]
    print(f"LongMemEval_S: {len(picks)} questions ({args.per_type}/type, seed {args.seed}), frozen HERB arms", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for n, q in enumerate(picks):
        chunks = []
        for sid, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            text = "\n".join(f"user: {t['content']}" for t in sess if t["role"] == "user")
            if not text:
                continue
            t = lme_ts(date)
            for c in H.chunks_of(f"[session {date}]\n{text}"):
                chunks.append({"aid": sid, "text": c, "t": t})
        h = hashlib.sha1(json.dumps([c["text"] for c in chunks]).encode()).hexdigest()[:16]
        dp, qp = CACHE / f"{q['question_id']}.{h}.docs.npy", CACHE / f"{q['question_id']}.{h}.q.npy"
        if not dp.exists():
            np.save(dp, H.embed([c["text"] for c in chunks], "search_document: "))
            np.save(qp, H.embed([q["question"]], "search_query: "))
        D, qv = np.load(dp), np.load(qp)[0]
        p = {"chunks": chunks}
        gold = set(q["answer_session_ids"])
        bm25 = H.BM25([c["text"] for c in chunks])
        with tempfile.TemporaryDirectory(prefix="lme_", dir=str(H.REPO / "target")) as kd:
            kdb, mid2chunk = H.build_kiban(p, D, kd)
            orders = {
                "vector": H.rank_vector(D, qv, 400),
                "hybrid": H.rank_hybrid(D, qv, q["question"], bm25),
                "kiban": H.rank_kiban(kdb, mid2chunk, qv, q["question"], 200),
            }
            kdb.close()
        for arm, order in orders.items():
            for k in KS:
                top = set(session_ranking(order, chunks, k))
                rows.append({"product": q["question_id"], "split": "test", "type": q["question_type"], "arm": arm,
                             "k": k, "qi": 0, "recall_any": float(bool(top & gold)),
                             "recall_all": float(gold <= top)})
        print(f"  [{n + 1}/{len(picks)}] {q['question_type']:<26} {len(chunks):4d} chunks  ({time.time() - t0:.0f}s)", flush=True)

    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"\n=== LongMemEval_S session retrieval, frozen config, n={len(picks)} ===")
    print(f"{'arm':<8}" + "".join(f" {'any@' + str(k):>7} {'all@' + str(k):>7}" for k in KS))
    for arm in ("vector", "hybrid", "kiban"):
        line = f"{arm:<8}"
        for k in KS:
            sel = [r for r in rows if r["arm"] == arm and r["k"] == k]
            line += f" {100 * np.mean([r['recall_any'] for r in sel]):7.1f} {100 * np.mean([r['recall_all'] for r in sel]):7.1f}"
        print(line)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

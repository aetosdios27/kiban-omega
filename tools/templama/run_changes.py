#!/usr/bin/env python3
"""
What changed? `search_cognitive_changes` on facts that really changed (TempLAMA, from Wikidata).

One memory per fact and year (2010 to 2020), all with the same `fact_key`. TempLAMA has one phrasing
per relation, so the memories get one of four wordings, picked by a hash: most neighbouring versions
say the same thing in other words. The facts, the years and the changes are real; the wordings and
the questions are templates from this file.

Questions: who joined O, who left O, when did S change, and which of these changed in [a, b].
An answer is a pair of versions, before and after. It counts if the object really changed.

Arms, all with the same memories and nomic-embed-text vectors:
  engine   search_cognitive over all versions; a hit stands for the change it is the new side of
  walk     the same hits, then the caller goes to the versions before and after and drops equal text
  changes  search_cognitive_changes

Subjects are split 25/75 by a hash. Everything was tuned on `dev`.

Usage (numpy, and Ollama for the first run):
  curl -o target/datasets/templama/{train,val,test}.json https://storage.googleapis.com/gresearch/templama/...
  python tools/templama/run_changes.py --split test
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from kiban_omega import KibanOmega  # noqa: E402

# TempLAMA's phrasing around the subject, four wordings, and the questions: joined, left, changed, window.
RELATIONS = {
    "P54": (
        ("", " plays for _X_."),
        ("{s} plays for {o}.", "{s} is on the {o} roster.", "{o} has {s} in its team.", "The team {s} plays in is {o}."),
        ("Who joined {o}?", "Who left {o}?", "When did {s} change teams?", "Which players changed teams?"),
    ),
    "P39": (
        ("", " holds the position of _X_."),
        ("{s} holds the position of {o}.", "{s} serves as {o}.", "{s} is in office as {o}.", "The post {s} holds is {o}."),
        ("Who became {o}?", "Who stopped being {o}?", "When did {s} move to another office?", "Who moved to a different office?"),
    ),
    "P108": (
        ("", " works for _X_."),
        ("{s} works for {o}.", "{s} is employed by {o}.", "{o} is the employer of {s}.", "{s} has a job at {o}."),
        ("Who started working for {o}?", "Who quit their job at {o}?", "When did {s} change jobs?", "Who changed employers?"),
    ),
    "P286": (
        ("_X_ is the head coach of ", "."),
        ("{o} is the head coach of {s}.", "{s} is coached by {o}.", "The head coach at {s} is {o}.", "{o} is in charge of the {s} team as head coach."),
        ("Which team hired {o} as its new head coach?", "Which team parted with head coach {o}?", "When did {s} get a new head coach?", "Which teams got a new head coach?"),
    ),
    "P102": (
        ("", " is a member of the _X_."),
        ("{s} is a member of the {o}.", "{s} belongs to the party {o}.", "The political party of {s} is {o}.", "{s} is a politician of the {o}."),
        ("Who switched to the party {o}?", "Who left the party {o}?", "When did {s} change parties?", "Which politicians switched parties?"),
    ),
    "P488": (
        ("_X_ is the chair of ", "."),
        ("{o} is the chair of {s}.", "{s} is chaired by {o}.", "The chairperson of {s} is {o}.", "{o} chairs {s}."),
        ("Where did {o} take over as chair?", "Where did {o} step down as chair?", "When did {s} get a new chair?", "Which organisations got a new chair?"),
    ),
    "P6": (
        ("_X_ is the head of the government of ", "."),
        ("{o} is the head of the government of {s}.", "The government of {s} is led by {o}.", "{o} leads the government of {s}.", "{s} has {o} as head of government."),
        ("Where did {o} become head of government?", "Where did {o} stop being head of government?", "When did {s} get a new head of government?", "Which places got a new head of government?"),
    ),
    "P127": (
        ("", " is owned by _X_."),
        ("{s} is owned by {o}.", "{o} owns {s}.", "The owner of {s} is {o}.", "{s} belongs to {o}."),
        ("What was bought by {o}?", "What did {o} sell?", "When did {s} get a new owner?", "Which companies got a new owner?"),
    ),
    "P69": (
        ("", " attended _X_."),
        ("{s} attended {o}.", "{s} is a student at {o}.", "{s} studies at {o}.", "The school of {s} is {o}."),
        ("Who started studying at {o}?", "Who stopped studying at {o}?", "When did {s} change schools?", "Who changed schools?"),
    ),
}
KINDS = ("join", "leave", "subject", "window")


def digest(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest(), 16)


def load(data: Path, split: str):
    """Memories, pairs of neighbouring versions (old, new, changed), and questions."""
    answers, about = collections.defaultdict(dict), {}
    for name in ("train", "val", "test"):
        for line in (data / f"{name}.json").open():
            d = json.loads(line)
            chain = d["id"].rsplit("_", 1)[0]
            answers[chain][int(d["date"])] = [a["name"] for a in d["answer"]]
            about[chain] = d["query"], d["relation"]
    dev = split == "dev"
    mems, pairs, count = [], [], collections.Counter()
    for chain in sorted(answers, key=lambda c: digest("order", c)):
        query, rel = about[chain]
        if (digest("split", chain.split("_")[0]) % 4 == 0) != dev or len(answers[chain]) < 4:
            continue
        if count[rel] >= (56 if dev else 170):
            continue
        count[rel] += 1
        (head, tail), wordings, _ = RELATIONS[rel]
        subject = query[len(head) : -len(tail)]
        obj, last, prev = None, set(), None
        for year in sorted(answers[chain]):
            now = answers[chain][year]
            new = [a for a in now if a not in last]
            # Somebody can have two teams in the year they move. The new one counts.
            obj = new[0] if new else obj if obj in now else now[0]
            text = wordings[digest("w", chain, year) % 4].format(s=subject, o=obj)
            mems.append({"chain": chain, "rel": rel, "s": subject, "o": obj, "year": year, "text": text})
            if prev is not None:
                pairs.append((prev, len(mems) - 1, mems[prev]["o"] != obj))
            last, prev = set(now), len(mems) - 1

    joined, left, moved = (collections.defaultdict(list) for _ in range(3))
    for i, (a, b, changed) in enumerate(pairs):
        if changed:
            joined[mems[b]["rel"], mems[b]["o"]].append(i)
            left[mems[a]["rel"], mems[a]["o"]].append(i)
            moved[mems[a]["chain"]].append(i)
    rng, n, questions = random.Random(3), 60 if dev else 250, []

    def ask(kind, text, gold, window=None):
        questions.append({"kind": kind, "text": text, "gold": set(gold), "window": window})

    for i, (kind, by) in enumerate((("join", joined), ("leave", left))):
        for (rel, o), gold in rng.sample(sorted(by.items()), min(n, len(by))):
            ask(kind, RELATIONS[rel][2][i].format(o=o), gold)
    for _, gold in rng.sample(sorted(moved.items()), min(n, len(moved))):
        m = mems[pairs[gold[0]][0]]
        ask("subject", RELATIONS[m["rel"]][2][2].format(s=m["s"]), gold)
    for rel in RELATIONS:
        for a in range(2011, 2020, 2):
            gold = [
                i for i, (_, b, changed) in enumerate(pairs)
                if changed and mems[b]["rel"] == rel and a <= mems[b]["year"] <= a + 1
            ]
            if gold:
                ask("window", RELATIONS[rel][2][3], gold, (a, a + 1))
    return mems, pairs, questions


def embed(texts: list[str], prefix: str) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 128):
        body = json.dumps({"model": "nomic-embed-text", "input": [prefix + t for t in texts[i : i + 128]]})
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/embed", data=body.encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            out += json.loads(r.read())["embeddings"]
    m = np.asarray(out, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def vectors(data: Path, split: str, mems: list, questions: list):
    d, q = data / f"{split}-D.npy", data / f"{split}-Q.npy"
    if not (d.exists() and q.exists()):
        texts = sorted({m["text"] for m in mems})
        where = {t: i for i, t in enumerate(texts)}
        np.save(d, embed(texts, "search_document: ")[[where[m["text"]] for m in mems]])
        np.save(q, embed([x["text"] for x in questions], "search_query: "))
    D, Q = np.load(d), np.load(q)
    assert len(D) == len(mems) and len(Q) == len(questions), "the cached vectors are of something else"
    return D, Q


def secs(year: int) -> float:
    return (year - 1970) * 31_557_600.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--data", type=Path, default=REPO / "target" / "datasets" / "templama")
    ap.add_argument("--noise", type=int, default=0, help="also store so many memories that are not versions of anything")
    args = ap.parse_args()
    mems, pairs, questions = load(args.data, args.split)
    D, Q = vectors(args.data, args.split, mems, questions)
    print(f"{args.split}: {len(mems)} memories, {len(pairs)} pairs, {sum(c for *_, c in pairs)} real changes, {len(questions)} questions")
    as_new, as_old = {b: i for i, (_, b, _) in enumerate(pairs)}, {a: i for i, (a, _, _) in enumerate(pairs)}
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory(prefix="changes_") as tmp, KibanOmega(Path(tmp)) as db:
        ids = {}
        for i in range(args.noise):  # the wording of a real memory, with no fact_key
            m = int(rng.integers(len(mems)))
            db.put_memory_cognitive(1, mems[m]["text"], embedding=D[m], entities=[mems[m]["s"]], decay_lambda=1e-12, ts_secs=secs(2010))
        for i, m in enumerate(mems):
            t = secs(m["year"])
            mid, _ = db.put_memory_cognitive(
                1, m["text"], embedding=D[i], entities=[m["s"]], fact_key=m["chain"],
                decay_lambda=1e-12, ts_secs=t, valid_from=t, tx_time=t,
            )
            ids[mid] = i

        def inside(i, q):
            return q["window"] is None or q["window"][0] <= mems[pairs[i][1]]["year"] <= q["window"][1]

        def engine(q, v):
            hits = db.search_cognitive(1, q["text"], query_embedding=v, now_t=secs(2021), k=200, valid_between=(0.0, secs(2021)))
            return [ids[h["memory_id"]] for h in hits if h["memory_id"] in ids]

        def new_side(q, v):
            return [as_new[h] for h in engine(q, v) if h in as_new and inside(as_new[h], q)]

        def walk(q, v):
            both = (i for h in engine(q, v) for i in (as_new.get(h), as_old.get(h)) if i is not None)
            differ = (i for i in both if mems[pairs[i][0]]["text"] != mems[pairs[i][1]]["text"] and inside(i, q))
            return list(dict.fromkeys(differ))

        def changes(q, v):
            between = q["window"] and (secs(q["window"][0]) - 1, secs(q["window"][1]) + 1)
            return [as_new[ids[c["after"]]] for c in db.search_cognitive_changes(1, q["text"], v, secs(2021), 10, between=between)]

        kinds, rr, recall = np.array([q["kind"] for q in questions]), {}, {}
        for name, arm in (("engine", new_side), ("walk", walk), ("changes", changes)):
            arm(questions[0], Q[0])
            found, took = [], []
            for q, v in zip(questions, Q):
                t = time.perf_counter()
                found.append(arm(q, v))
                took.append(1e3 * (time.perf_counter() - t))
            # All arms count the first 10 only.
            rr[name] = np.array([next((1 / (r + 1) for r, i in enumerate(f[:10]) if i in q["gold"]), 0.0) for f, q in zip(found, questions)])
            recall[name] = np.array([len(q["gold"] & set(f[:10])) / min(10, len(q["gold"])) for f, q in zip(found, questions)])
            print(f"{name:<8}" + "  ".join(f"{k} MRR@10 {rr[name][kinds == k].mean():.3f} recall@10 {recall[name][kinds == k].mean():.3f}" for k in KINDS)
                  + f"  | ms p50 {np.median(took):.2f} p99 {np.percentile(took, 99):.2f}")
        for other in ("engine", "walk"):
            line = []
            for k in KINDS:
                d = (rr["changes"] - rr[other])[kinds == k]
                means = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
                line.append(f"{k} {d.mean():+.3f} [{np.quantile(means, 0.025):+.3f}, {np.quantile(means, 0.975):+.3f}]")
            print(f"changes minus {other}, MRR@10: " + "  ".join(line))


if __name__ == "__main__":
    main()

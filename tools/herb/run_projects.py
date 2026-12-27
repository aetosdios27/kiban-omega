#!/usr/bin/env python3
"""
HERB with several products in one agent: does the `scope` of a memory help to find the right ones?

`run_herb.py` gives every product a store of its own. Here all 24 held-out products (or the 6 dev
ones) share one, once without scopes and once with the product as the scope of each memory.

  single     the questions as they are, with the name of the product
  masked     the name replaced by "the product". 65% of these texts are the same for several
             products, and only one of them counts, so nothing can get them all right.
  pair       a question about two products            triple   about three
  joined     two different questions in one          all      about every product
  one named  one product compared with the others, which count just as much
  alone      `single`, with a store per product

Points gained in cite@10, cite@20 (share of the cited artifacts among the first 10 and 20) and "8k"
(share of the answer's items in the first 8000 characters), with 95% intervals from resampling
products. Needs the data and embeddings of `run_herb.py --embed`, and Ollama once.

  tools/block_showdown/.venv/bin/python tools/herb/run_projects.py [--split dev] [--shuffle] [--reopen] [--words-only]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import random
import re
import tempfile
from pathlib import Path

import numpy as np

import run_herb as H

METRICS = ("cite@10", "cite@20", "8k")


def questions(P: dict, names: list[str], cap: int, seed: int = 7) -> list[dict]:
    """Every question with the products it is about, each with its own citations and answer."""
    rng, out, shared = random.Random(seed), [], collections.defaultdict(dict)

    def add(kind, text, parts, group):
        out.append({"kind": kind, "text": text, "parts": parts, "group": group})

    for n in names:
        for q in P[n]["questions"]:
            blank = re.sub(rf"\b{n}\b", "<P>", q["question"], flags=re.I)
            shared[blank][n] = q
            add("single", q["question"], [(n, q)], n)
            add("masked", blank.replace("the <P> product", "the product").replace("<P>", "the product"), [(n, q)], n)
    shared = {t: v for t, v in shared.items() if len(v) > 1}

    def some(kind, items):
        rng.shuffle(items)
        for item in items[:cap]:
            add(kind, *item)

    def two(t, a, b):
        if rng.random() < 0.5:
            return t.replace("<P>", f"{a} and {b}")
        return f"Compare {a} with {b}. {t.replace('<P>', a)} And for {b}?"

    def groups(v, n):
        return itertools.combinations(sorted(v), n)

    some("pair", [(two(t, a, b), [(a, v[a]), (b, v[b])], a) for t, v in shared.items() for a, b in groups(v, 2)])
    joined = []
    for _ in range(cap):
        a, b = rng.sample(names, 2)
        qa, qb = rng.choice(P[a]["questions"]), rng.choice(P[b]["questions"])
        joined.append((f"{qa['question']} Also: {qb['question']}", [(a, qa), (b, qb)], a))
    some("joined", joined)
    some("triple", [(t.replace("<P>", f"{a}, {b} and {c}"), [(x, v[x]) for x in (a, b, c)], a)
                    for t, v in shared.items() for a, b, c in groups(v, 3)])
    every = "every one of our products"
    some("all", [(t.replace("the <P> product", every).replace("<P>", every), list(v.items()), t) for t, v in shared.items()])
    some("one named", [(f"How does {a} compare with our other products? {t.replace('<P>', a)}", list(v.items()), a)
                       for t, v in shared.items() for a in v])
    return out


class Store:
    """All memories of some products in one agent, with their product as the scope or without."""

    def __init__(self, P: dict, names: list[str], embs: dict, scoped: bool, args: argparse.Namespace):
        self.chunks = [{**c, "aid": (n, c["aid"])} for n in names for c in P[n]["chunks"]]
        self.text = {(n, a["id"]): H.norm(a["text"]) for n in names for a in P[n]["artifacts"]}
        D = np.concatenate([embs[n][0] for n in names])
        order = np.random.default_rng(5).permutation(len(D)) if args.shuffle else range(len(D))
        self.words_only = args.words_only
        self.dir = tempfile.TemporaryDirectory(prefix="herb_projects_")
        self.db, self.at = H.KibanOmega(Path(self.dir.name), num_lanes=4), {}
        for i in order:
            c = self.chunks[i]
            t = c["t"] or 1.0
            mid, _ = self.db.put_memory_cognitive(1, c["text"], embedding=None if self.words_only else D[i], decay_lambda=1e-12, ts_secs=t,
                                                  scope=c["aid"][0] if scoped else None)
            self.at[mid] = i
        if args.reopen:
            self.db.close()
            self.db = H.KibanOmega(Path(self.dir.name), num_lanes=4)

    def close(self):
        self.db.close()
        self.dir.cleanup()

    def score(self, q: dict, vector: np.ndarray) -> list[float]:
        vector = None if self.words_only else vector
        hits = self.db.search_cognitive(1, q["text"], query_embedding=vector, now_t=2e9, k=80)
        ranked = [self.at[h["memory_id"]] for h in hits]
        top, parts, several = H.dedupe(ranked, self.chunks, 20), q["parts"], len(q["parts"]) > 1
        cites = [[len({(n, c) for c in p["citations"]} & set(top[:k])) / max(1, len(p["citations"])) for k in (10, 20)]
                 for n, p in parts]
        # An item of an answer about several products only counts in an artifact of the right one.
        room, read = 8000, collections.defaultdict(list)
        for i in ranked:
            text = self.chunks[i]["text"][:room]
            read[self.chunks[i]["aid"][0] if several else ""].append(text)
            room -= len(text)
            if room <= 0:
                break
        read = {n: H.norm("\n".join(t)) for n, t in read.items()}
        items = [np.mean([H.item_in(g, p["type"], read.get(n if several else "", "")) for g in p["ground_truth"]])
                 for n, p in parts if p["type"] in H.SET_TYPES and isinstance(p["ground_truth"], list) and p["ground_truth"]]
        return [*np.mean(cites, axis=0), np.mean(items) if items else np.nan]


def interval(gain: np.ndarray, groups: list[str]) -> str:
    there = ~np.isnan(gain)
    names, at = np.unique(np.array(groups)[there], return_inverse=True)
    total, count = np.bincount(at, gain[there]), np.bincount(at)
    pick = np.random.default_rng(0).integers(0, len(names), (4000, len(names)))
    low, high = np.percentile(total[pick].sum(1) / count[pick].sum(1), (2.5, 97.5))
    mark = "*" if low > 0 else "!" if high < 0 else " "
    return f"{100 * gain[there].mean():+5.2f} [{100 * low:+.1f}, {100 * high:+.1f}]{mark}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--shuffle", action="store_true", help="store the memories in random order")
    ap.add_argument("--reopen", action="store_true", help="close the stores and open them again before the searches")
    ap.add_argument("--words-only", action="store_true", help="without embeddings")
    args = ap.parse_args()
    P, _, _ = H.load()
    names = sorted(P)[: H.DEV_PRODUCTS] if args.split == "dev" else sorted(P)[H.DEV_PRODUCTS :]
    embs = H.embeddings(P, build=False)
    qs = questions(P, names, 150 if args.split == "dev" else 300)
    cache = H.CACHE / f"projects-{args.split}.npy"
    if not cache.exists():
        np.save(cache, H.embed([q["text"] for q in qs], "search_query: "))
    vectors = np.load(cache)
    assert len(vectors) == len(qs), f"stale cache: {cache}"

    rows = []  # (kind, group, without scopes, with scopes)
    stores = [Store(P, names, embs, scoped, args) for scoped in (False, True)]
    print(f"{len(names)} products, {len(stores[0].chunks)} chunks, {len(qs)} questions", flush=True)
    rows += [(q["kind"], q["group"], *(s.score(q, v) for s in stores)) for q, v in zip(qs, vectors)]
    for s in stores:
        s.close()
    for n in names:
        stores = [Store(P, [n], embs, scoped, args) for scoped in (False, True)]
        rows += [("alone", n, *(s.score({"text": q["question"], "parts": [(n, q)]}, v) for s in stores))
                 for q, v in zip(P[n]["questions"], embs[n][1])]
        for s in stores:
            s.close()

    print(f"{'':10}{'n':>5}  " + "".join(f"{m + ': without, gain':<34}" for m in METRICS) + "(* better, ! worse)")
    for kind in dict.fromkeys(r[0] for r in rows):
        some = [r for r in rows if r[0] == kind]
        old, new = (np.array([r[i] for r in some]) for i in (2, 3))
        cells = [f"{100 * np.nanmean(old[:, m]):5.2f}  {interval(new[:, m] - old[:, m], [r[1] for r in some])}" for m in range(3)]
        print(f"{kind:<10}{len(some):>5}  " + "".join(f"{c:<34}" for c in cells))


if __name__ == "__main__":
    main()

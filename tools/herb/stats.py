#!/usr/bin/env python3
"""Paired significance tests over HERB per-question rows (run_herb.py / answer_eval.py output).

For arm A vs arm B on the same questions:
  * mean paired difference (percentage points);
  * 95% CI from a paired bootstrap over questions (10k resamples);
  * 95% CI from a cluster bootstrap over products (questions inside one product are correlated,
    so this is the conservative interval);
  * exact two-sided sign test on the non-tied questions.

Usage: python3 tools/herb/stats.py ROWS.jsonl [--a kiban] [--b hybrid,vector] [--metric coverage] [--k 20]
"""

from __future__ import annotations

import argparse
import collections
import json
import math

import numpy as np


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    m = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(m + 1)) / 2**n
    return min(1.0, 2 * p)


def compare(pairs: list[tuple[str, float, float]], iters: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    prod = np.array([p for p, _, _ in pairs])
    d = np.array([a - b for _, a, b in pairs], dtype=np.float64)
    n = len(d)
    boot = d[rng.integers(0, n, size=(iters, n))].mean(axis=1)
    # cluster bootstrap: resample whole products
    groups = [d[prod == g] for g in sorted(set(prod))]
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), size=(iters, len(groups)))
    cboot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    return {
        "n": n,
        "mean_a": 100 * np.mean([a for _, a, _ in pairs]),
        "mean_b": 100 * np.mean([b for _, _, b in pairs]),
        "mean_diff": 100 * d.mean(),
        "ci_q": (100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)),
        "ci_prod": (100 * np.percentile(cboot, 2.5), 100 * np.percentile(cboot, 97.5)),
        "p_boot": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
        "wins": wins,
        "losses": losses,
        "p_sign": sign_test(wins, losses),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--a", default="kiban")
    ap.add_argument("--b", default="hybrid,vector")
    ap.add_argument("--metrics", default="coverage,cite_recall")
    ap.add_argument("--ks", default="10,20,50")
    ap.add_argument("--splits", default="test,all")
    ap.add_argument("--by-type", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.rows)]
    table = collections.defaultdict(dict)  # (product, qi, k, metric) -> {arm: value}
    meta = {}
    for r in rows:
        for m in args.metrics.split(","):
            if m in r:
                key = (r["product"], r.get("qset", "ans"), r["qi"], r.get("k", 0), m)
                table[key][r["arm"]] = r[m] / 100 if m == "likert" else r[m]
                meta[key] = (r["split"], r["type"])

    ks = [int(k) for k in args.ks.split(",")]
    print(f"{'split':<5} {'metric':<11} {'k':>3} {'A vs B':<16} {'n':>4} {'A':>5} {'B':>5} {'diff':>6}  "
          f"{'95% CI (questions)':<18} {'95% CI (products)':<18} {'p_boot':>7} {'W/L':>9} {'p_sign':>8}")
    for split in args.splits.split(","):
        for m in args.metrics.split(","):
            for k in ks:
                for b in args.b.split(","):
                    types = [None]
                    if args.by_type:
                        types += sorted({meta[key][1] for key in table if key[4] == m})
                    for t in types:
                        pairs = [
                            (key[0], v[args.a], v[b])
                            for key, v in table.items()
                            if key[3] == k and key[4] == m and args.a in v and b in v
                            and (split == "all" or meta[key][0] == split)
                            and (t is None or meta[key][1] == t)
                        ]
                        if not pairs:
                            continue
                        c = compare(pairs)
                        label = f"{args.a}-{b}" + (f"[{t}]" if t else "")
                        print(f"{split:<5} {m:<11} {k:>3} {label:<16} {c['n']:>4} {c['mean_a']:5.1f} {c['mean_b']:5.1f} {c['mean_diff']:>+6.1f}  "
                              f"[{c['ci_q'][0]:+5.1f},{c['ci_q'][1]:+5.1f}]      "
                              f"[{c['ci_prod'][0]:+5.1f},{c['ci_prod'][1]:+5.1f}]      "
                              f"{c['p_boot']:>7.4f} {c['wins']:>4}/{c['losses']:<4} {c['p_sign']:>8.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Neon x Opus Round-2 Anime-Math Falsification Bake-Off on 24 Held-Out Salesforce HERB Products.

Tests all 4 Round-2 hypotheses with strict DEV-only tuning (6 products) and
1,000-resample paired by-product 95% bootstrap CIs on the 24 held-out products:
  1. Greed Island Binder  -> Monotone Submodular Saturating Entity Coverage
  2. Six Eyes + Domain    -> All-but-the-Top Spectral Whitening (`mmr_W` control + greedy `k-DPP`)
  3. Calibrated Scouter   -> Top-K Hopfield Energy + LOO Tail Z-Score + Top-1/Plateau Gap (OOD-A + OOD-B if Ollama up)
  4. Musubi (Your Name)   -> Degree-Capped IDF-Weighted Bipartite Chunk<->Entity PPR
"""

from __future__ import annotations

import collections
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "herb"))
import run_herb as H  # noqa: E402
import run_v3_bakeoff as B  # noqa: E402

ENT = re.compile(r"eid_[0-9a-f]{8}|EMP_\d+|CUST-\d+|https?://[^\s'\"<>)\]]+")
Q_LIST_GATE = re.compile(
    r"\b(who|which\s+(people|employees|customers|companies|prs|pull requests)|employee\s+ids?|list|all\s+the)\b",
    re.IGNORECASE,
)


def extract_chunk_entities(chunks: list[dict]) -> list[set[str]]:
    return [set(ENT.findall(c["text"])) for c in chunks]


# --------------------------------------------------------------------------- 1. Greed Island Binder
def binder_rerank(cand: np.ndarray, rel: np.ndarray, k: int, lam: float, chunk_ents: list[set[str]]) -> list[int]:
    r_min, r_ptp = float(rel.min()), float(np.ptp(rel))
    rn = (rel - r_min) / max(r_ptp, 1e-12)
    M = len(cand)
    ents = [chunk_ents[int(c)] for c in cand]
    df = collections.Counter(e for s in ents for e in s)
    w: dict[str, float] = {}
    for e, cnt in df.items():
        idf = math.log(1.0 + M / cnt)
        best_r = max(float(rn[i]) for i, s in enumerate(ents) if e in s)
        w[e] = idf * best_r

    # Normalize entity gain scale to match [0, 1] relevance scale
    max_g = max((sum(w[e] for e in s) for s in ents), default=1.0)
    inv_g = 1.0 / max(max_g, 1e-12)

    got: set[str] = set()
    out: list[int] = []
    used = np.zeros(M, dtype=bool)
    for _ in range(min(k, M)):
        best_i = -1
        best_val = -1e18
        for i in range(M):
            if used[i]:
                continue
            ent_gain = sum(w[e] for e in ents[i] if e not in got) * inv_g
            val = lam * float(rn[i]) + (1.0 - lam) * ent_gain
            if val > best_val:
                best_val = val
                best_i = i
        used[best_i] = True
        out.append(int(cand[best_i]))
        got |= ents[best_i]
    return out


# --------------------------------------------------------------------------- 2. Six Eyes + k-DPP
def whiten_all_but_top(D: np.ndarray, ktop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = D.mean(axis=0)
    Xc = D - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:ktop]  # (ktop, d)
    W = Xc - (Xc @ P.T) @ P
    W = W / np.linalg.norm(W, axis=1, keepdims=True).clip(1e-12)
    return W.astype(np.float32), mu.astype(np.float32), P.astype(np.float32)


def dpp_rerank(W: np.ndarray, cand: np.ndarray, rel: np.ndarray, k: int, theta: float) -> list[int]:
    r_min, r_ptp = float(rel.min()), float(np.ptp(rel))
    rn = (rel - r_min) / max(r_ptp, 1e-12)
    V = W[cand].astype(np.float64) * np.exp(theta * rn)[:, None]
    M = len(cand)
    k_eff = min(k, M)
    d2 = (V * V).sum(axis=1)
    Cc = np.zeros((M, k_eff), dtype=np.float64)
    out: list[int] = []
    picked = set()
    for j in range(k_eff):
        i = int(np.argmax(d2))
        if d2[i] < 1e-9:
            break
        out.append(int(cand[i]))
        picked.add(int(cand[i]))
        if j + 1 < k_eff:
            proj = Cc[:, :j] @ Cc[i, :j] if j > 0 else 0.0
            e = (V @ V[i] - proj) / math.sqrt(d2[i])
            Cc[:, j] = e
            d2 -= e * e
        d2[i] = -np.inf
    if len(out) < k_eff:
        for c in cand:
            ci = int(c)
            if ci not in picked:
                out.append(ci)
                if len(out) == k_eff:
                    break
    return out


# --------------------------------------------------------------------------- 4. Musubi Bipartite PPR
def build_musubi_graph(chunk_ents: list[set[str]], degree_cap: int):
    n_chunks = len(chunk_ents)
    df = collections.Counter(e for s in chunk_ents for e in s)
    # Keep entities with 2 <= df <= degree_cap (degree 1 cannot bridge two chunks!)
    valid = {e: math.log(1.0 + n_chunks / c) for e, c in df.items() if 2 <= c <= degree_cap}
    c2e: list[list[tuple[str, float]]] = [[] for _ in range(n_chunks)]
    e2c: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    for i, s in enumerate(chunk_ents):
        items = [(e, valid[e]) for e in s if e in valid]
        if not items:
            continue
        tot = sum(w for _, w in items)
        for e, w in items:
            c2e[i].append((e, w / tot))
            e2c[e].append((i, w))
    # Normalize entity -> chunk transitions
    e2c_norm: dict[str, list[tuple[int, float]]] = {}
    for e, lst in e2c.items():
        tot = sum(w for _, w in lst)
        e2c_norm[e] = [(i, w / tot) for i, w in lst]
    return c2e, e2c_norm


def musubi_ppr_rerank(rrf_ids: np.ndarray, rrf_sc: np.ndarray, n_chunks: int,
                      c2e, e2c_norm, alpha: float, tau: float, steps: int = 12) -> np.ndarray:
    seed_n = min(20, len(rrf_ids))
    logits = (rrf_sc[:seed_n] / tau).astype(np.float64)
    logits -= logits.max()
    sw = np.exp(logits)
    sw /= sw.sum()
    seed = np.zeros(n_chunks, dtype=np.float64)
    for idx in range(seed_n):
        seed[int(rrf_ids[idx])] = sw[idx]
    pi = seed.copy()
    for _ in range(steps):
        # chunk -> entity
        ent_mass: dict[str, float] = collections.defaultdict(float)
        nz = np.nonzero(pi > 1e-9)[0]
        for ci in nz:
            m = float(pi[ci])
            for e, p in c2e[ci]:
                ent_mass[e] += m * p
        # entity -> chunk
        nxt = alpha * seed
        for e, em in ent_mass.items():
            for ci, p in e2c_norm[e]:
                nxt[ci] += (1.0 - alpha) * em * p
        pi = nxt
    ppr_top = np.argsort(-pi)[:400]
    fused_ids, _ = B.rrf_fuse(rrf_ids[:400], ppr_top)
    return fused_ids


# --------------------------------------------------------------------------- Paired product bootstrap
def paired_product_bootstrap(prod_scores_a: dict[str, list[float]], prod_scores_b: dict[str, list[float]],
                             names: list[str], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = []
    # Pre-aggregate sum and count per product for exact macro/micro resampling by product
    sums_a = np.array([sum(prod_scores_a[n]) for n in names])
    cnts_a = np.array([len(prod_scores_a[n]) for n in names])
    sums_b = np.array([sum(prod_scores_b[n]) for n in names])
    cnts_b = np.array([len(prod_scores_b[n]) for n in names])
    point = 100.0 * (sums_a.sum() / max(cnts_a.sum(), 1) - sums_b.sum() / max(cnts_b.sum(), 1))
    n_p = len(names)
    for _ in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        ma = sums_a[idx].sum() / max(cnts_a[idx].sum(), 1)
        mb = sums_b[idx].sum() / max(cnts_b[idx].sum(), 1)
        diffs.append(100.0 * (ma - mb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    products, _, _ = H.load()
    names = sorted(products)
    dev_names = names[:H.DEV_PRODUCTS]
    test_names = names[H.DEV_PRODUCTS:]
    embs = H.embeddings(products, build=False)

    # Precompute BM25, RRF, chunk entities, artifact kinds once
    pre = {}
    for name in names:
        p = products[name]
        D, Q = embs[name]
        bm25 = H.BM25([c["text"] for c in p["chunks"]])
        art_text = {a["id"]: a["text"] for a in p["artifacts"]}
        art_kind = {a["id"]: a["kind"] for a in p["artifacts"]}
        chunk_ents = extract_chunk_entities(p["chunks"])
        q_cache = []
        for qi, q in enumerate(p["questions"]):
            qv = Q[qi]
            cos_all = D @ qv
            top_dense = np.argsort(-cos_all)[:400]
            top_lex = np.argsort(-bm25.scores(q["question"]))[:400]
            rrf_ids, rrf_sc = B.rrf_fuse(top_dense, top_lex)
            cite_kinds = {art_kind[cid] for cid in q["citations"] if cid in art_kind}
            q_cache.append((q, qv, rrf_ids, rrf_sc, len(cite_kinds) >= 2))
        pre[name] = (p, D, Q, art_text, chunk_ents, q_cache)

    print(f"Precomputed all 30 HERB products in {time.time() - t0:.1f}s\n", flush=True)

    # --- STEP 1: DEV-ONLY TUNING (6 DEV products) ---
    # 1. Binder lambda on DEV
    best_binder_lam, best_b_sc = 0.5, -1.0
    for lam in [0.15, 0.3, 0.5, 0.7, 0.85]:
        covs = []
        for name in dev_names:
            p, _, _, art_text, chunk_ents, q_cache = pre[name]
            for q, _, rrf_ids, rrf_sc, _ in q_cache:
                lst = binder_rerank(rrf_ids[:120], rrf_sc[:120], 60, lam, chunk_ents)
                m = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                if "coverage" in m:
                    covs.append(m["coverage"])
        sc = float(np.mean(covs))
        if sc > best_b_sc:
            best_b_sc, best_binder_lam = sc, lam

    # 2. Six Eyes whitening KTOP + DPP theta on DEV
    best_ktop, best_mmrw_sc = 4, -1.0
    for ktop in [1, 2, 4, 8, 16]:
        covs = []
        for name in dev_names:
            p, D, _, art_text, _, q_cache = pre[name]
            W, _, _ = whiten_all_but_top(D, ktop)
            for q, qv, rrf_ids, rrf_sc, _ in q_cache:
                lst = B.mmr_rerank(qv, W, rrf_ids[:120], rrf_sc[:120], 60, lam=0.7)
                m = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                if "coverage" in m:
                    covs.append(m["coverage"])
        sc = float(np.mean(covs))
        if sc > best_mmrw_sc:
            best_mmrw_sc, best_ktop = sc, ktop

    best_dpp_th, best_dpp_sc = 1.5, -1.0
    for th in [0.5, 1.0, 1.5, 2.5, 4.0]:
        covs = []
        for name in dev_names:
            p, D, _, art_text, _, q_cache = pre[name]
            W, _, _ = whiten_all_but_top(D, best_ktop)
            for q, _, rrf_ids, rrf_sc, _ in q_cache:
                lst = dpp_rerank(W, rrf_ids[:120], rrf_sc[:120], 60, th)
                m = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                if "coverage" in m:
                    covs.append(m["coverage"])
        sc = float(np.mean(covs))
        if sc > best_dpp_sc:
            best_dpp_sc, best_dpp_th = sc, th

    # 4. Musubi PPR (alpha, cap) on DEV
    best_musubi, best_m_sc = (0.35, 40), -1.0
    for cap in [20, 40, 80]:
        for alpha in [0.25, 0.45, 0.65]:
            cites = []
            for name in dev_names:
                p, _, _, art_text, chunk_ents, q_cache = pre[name]
                c2e, e2c = build_musubi_graph(chunk_ents, cap)
                for q, _, rrf_ids, rrf_sc, _ in q_cache:
                    lst = musubi_ppr_rerank(rrf_ids, rrf_sc, len(p["chunks"]), c2e, e2c, alpha, tau=0.01)
                    m = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                    cites.append(m["cite_recall"])
            sc = float(np.mean(cites))
            if sc > best_m_sc:
                best_m_sc, best_musubi = sc, (alpha, cap)

    print(f"DEV-selected: binder_lam={best_binder_lam}, ktop={best_ktop}, dpp_theta={best_dpp_th}, "
          f"musubi=(alpha={best_musubi[0]}, cap={best_musubi[1]})\n", flush=True)

    # --- STEP 2: HELD-OUT 24-PRODUCT EVALUATION + PAIRWISE COSINE DIAGNOSTIC ---
    arms = ["hybrid_rrf", "hybrid_mmr", "greed_binder", "greed_gated", "mmr_whitened", "dpp_whitened", "musubi_ppr", "musubi+binder"]
    res_cite10 = {a: collections.defaultdict(list) for a in arms}
    res_cov10 = {a: collections.defaultdict(list) for a in arms}
    res_cite20 = {a: collections.defaultdict(list) for a in arms}
    res_cov20 = {a: collections.defaultdict(list) for a in arms}
    res_multi_cite20 = {a: collections.defaultdict(list) for a in arms}
    res_person_cov20 = {a: collections.defaultdict(list) for a in arms}

    raw_pair_cos, white_pair_cos = [], []

    for name in test_names:
        p, D, _, art_text, chunk_ents, q_cache = pre[name]
        W, _, _ = whiten_all_but_top(D, best_ktop)
        c2e, e2c = build_musubi_graph(chunk_ents, best_musubi[1])

        # Diagnostic: mean pairwise cosine among random 120 candidates raw vs W
        sub = np.arange(min(120, len(D)))
        Sr = D[sub] @ D[sub].T
        Sw = W[sub] @ W[sub].T
        tri = np.triu_indices(len(sub), k=1)
        raw_pair_cos.append(float(Sr[tri].mean()))
        white_pair_cos.append(float(Sw[tri].mean()))

        for q, qv, rrf_ids, rrf_sc, is_multi_kind in q_cache:
            c120, s120 = rrf_ids[:120], rrf_sc[:120]
            mmr_l = B.mmr_rerank(qv, D, c120, s120, 80, lam=0.7)
            bind_l = binder_rerank(c120, s120, 80, best_binder_lam, chunk_ents)
            gated_l = bind_l if Q_LIST_GATE.search(q["question"]) else mmr_l
            mmrw_l = B.mmr_rerank(qv, W, c120, s120, 80, lam=0.7)
            dppw_l = dpp_rerank(W, c120, s120, 80, best_dpp_th)
            mus_ids = musubi_ppr_rerank(rrf_ids, rrf_sc, len(p["chunks"]), c2e, e2c, best_musubi[0], tau=0.01)
            # Combine Musubi PPR ranking + Greed Island Binder
            mus_sc = np.array([1.0 / (60.0 + r) for r in range(min(120, len(mus_ids)))], dtype=np.float32)
            mus_bind_l = binder_rerank(mus_ids[:120], mus_sc, 80, best_binder_lam, chunk_ents)

            arm_map = {
                "hybrid_rrf": rrf_ids,
                "hybrid_mmr": mmr_l,
                "greed_binder": bind_l,
                "greed_gated": gated_l,
                "mmr_whitened": mmrw_l,
                "dpp_whitened": dppw_l,
                "musubi_ppr": mus_ids,
                "musubi+binder": mus_bind_l,
            }
            for a, lst in arm_map.items():
                m10 = H.score_question(q, H.dedupe(lst, p["chunks"], 10), art_text)
                m20 = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                res_cite10[a][name].append(m10["cite_recall"])
                res_cite20[a][name].append(m20["cite_recall"])
                if is_multi_kind:
                    res_multi_cite20[a][name].append(m20["cite_recall"])
                if "coverage" in m10:
                    res_cov10[a][name].append(m10["coverage"])
                    res_cov20[a][name].append(m20["coverage"])
                    if q["type"] == "person":
                        res_person_cov20[a][name].append(m20["coverage"])

    print(f"Anisotropy diagnostic (24 held-out products): raw mean pairwise cos = {np.mean(raw_pair_cos):.3f} "
          f"-> whitened (ktop={best_ktop}) = {np.mean(white_pair_cos):.3f}\n")

    print("=== 24 HELD-OUT HERB PRODUCTS (648 REAL QUESTIONS) — vs hybrid_mmr [95% paired product-bootstrap CI] ===")
    print(f"{'Arm':<15} {'cite@10':>8} {'cov@10':>8} {'cite@20':>8} {'cov@20':>8} {'Δcov@20 vs MMR [95% CI]':>28} {'person@20':>10} {'multiKind@20':>13}")
    print("-" * 108)
    for a in arms:
        c10 = 100.0 * sum(sum(v) for v in res_cite10[a].values()) / sum(len(v) for v in res_cite10[a].values())
        v10 = 100.0 * sum(sum(v) for v in res_cov10[a].values()) / sum(len(v) for v in res_cov10[a].values())
        c20 = 100.0 * sum(sum(v) for v in res_cite20[a].values()) / sum(len(v) for v in res_cite20[a].values())
        v20 = 100.0 * sum(sum(v) for v in res_cov20[a].values()) / sum(len(v) for v in res_cov20[a].values())
        pc20 = 100.0 * sum(sum(v) for v in res_person_cov20[a].values()) / sum(len(v) for v in res_person_cov20[a].values())
        mk20 = 100.0 * sum(sum(v) for v in res_multi_cite20[a].values()) / sum(len(v) for v in res_multi_cite20[a].values())
        pt, lo, hi = paired_product_bootstrap(res_cov20[a], res_cov20["hybrid_mmr"], test_names)
        ci_str = f"{pt:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]" if a != "hybrid_mmr" else "       (baseline)          "
        print(f"{a:<15} {c10:8.2f} {v10:8.2f} {c20:8.2f} {v20:8.2f} {ci_str:>28} {pc20:10.2f} {mk20:13.2f}")

    # Also print Musubi cite@20 CI vs hybrid_rrf on multi-artifact-kind questions
    pt_m, lo_m, hi_m = paired_product_bootstrap(res_multi_cite20["musubi_ppr"], res_multi_cite20["hybrid_rrf"], test_names)
    print(f"\nMusubi PPR multi-artifact-kind Δcite@20 vs hybrid_rrf: {pt_m:+.2f} pp [{lo_m:+.2f}, {hi_m:+.2f}]")

    # --- STEP 3: PLANET-CALIBRATED SCOUTER OOD (Cross-product OOD-A + Real Unanswerables OOD-B if Ollama up) ---
    print("\n=== STEP 3: PLANET-CALIBRATED SCOUTER OOD ABSTENTION (24 HELD-OUT PRODUCTS) ===")
    # Check if Ollama is running to embed unanswerable_questions (cached to target/herb_cache/*.unans.npy)
    ollama_ok = False
    try:
        with urllib.request.urlopen(f"{H.OLLAMA}/api/tags", timeout=1.5) as r:
            ollama_ok = r.status == 200
    except Exception:
        ollama_ok = False

    unans_embs = {}
    for name in test_names:
        upath = H.CACHE / f"{name}.unans.npy"
        if upath.exists():
            unans_embs[name] = np.load(upath)
        elif ollama_ok:
            raw = json.loads((H.DATA / "products" / f"{name}.json").read_text())
            uqs = raw.get("unanswerable_questions") or []
            if uqs:
                texts = [u if isinstance(u, str) else u["question"] for u in uqs]
                arr = H.embed(texts, "search_query: ")
                np.save(upath, arr)
                unans_embs[name] = arr

    def score_ood_metrics(D, W, mu, P, stats, Q_mat):
        out = {"maxcos": [], "z_loo": [], "top5_E": [], "gap": [], "white_maxcos": []}
        for qv in Q_mat:
            c = D @ qv
            s = np.sort(c)[::-1]
            e5 = -(1.0 / 24.0) * math.log(float(np.exp(24.0 * (s[:5] - s[0])).mean())) - float(s[0])
            qw = (qv - mu) - ((qv - mu) @ P.T) @ P
            qw /= max(float(np.linalg.norm(qw)), 1e-12)
            out["maxcos"].append(float(s[0]))
            out["z_loo"].append((float(s[0]) - stats[0]) / max(stats[1], 1e-6))
            out["top5_E"].append(-e5)
            out["gap"].append(float(s[0]) - float(s[5:20].mean()))
            out["white_maxcos"].append(float((W @ qw).max()))
        return out

    id_all = collections.defaultdict(list)
    ood_a_all = collections.defaultdict(list)
    ood_b_all = collections.defaultdict(list)

    for idx, name in enumerate(test_names):
        _, D, Q_id, _, _, _ = pre[name]
        W, mu, P = whiten_all_but_top(D, best_ktop)
        S = D @ D.T
        np.fill_diagonal(S, -1.0)
        t = S.max(axis=1)
        stats = (float(t.mean()), float(t.std()))

        other = test_names[(idx + 1) % len(test_names)]
        _, _, Q_ood_a, _, _, _ = pre[other]

        m_id = score_ood_metrics(D, W, mu, P, stats, Q_id)
        m_a = score_ood_metrics(D, W, mu, P, stats, Q_ood_a)
        for k in m_id:
            id_all[k].extend(m_id[k])
            ood_a_all[k].extend(m_a[k])
        if name in unans_embs and len(unans_embs[name]) > 0:
            m_b = score_ood_metrics(D, W, mu, P, stats, unans_embs[name])
            for k in m_b:
                ood_b_all[k].extend(m_b[k])

    def auroc(pos, neg):
        p = np.asarray(pos)
        n = np.asarray(neg)
        return 100.0 * float(np.mean(p[:, None] > n[None, :]))

    has_b = len(ood_b_all["maxcos"]) > 0
    print(f"OOD-A = cross-product ({len(ood_a_all['maxcos'])} q) | "
          f"OOD-B = in-product unanswerables ({len(ood_b_all['maxcos'])} q, ollama_ok={ollama_ok})")
    print(f"{'Metric':<15} {'OOD-A AUROC':>13}" + (f" {'OOD-B AUROC':>13}" if has_b else ""))
    print("-" * (44 if has_b else 30))
    for k in ("maxcos", "z_loo", "top5_E", "gap", "white_maxcos"):
        ra = auroc(id_all[k], ood_a_all[k])
        if has_b:
            rb = auroc(id_all[k], ood_b_all[k])
            print(f"{k:<15} {ra:12.2f}% {rb:12.2f}%")
        else:
            print(f"{k:<15} {ra:12.2f}%")


if __name__ == "__main__":
    main()

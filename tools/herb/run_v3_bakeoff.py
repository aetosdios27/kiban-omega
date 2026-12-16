#!/usr/bin/env python3
"""
Real-data V3 Frontier Math Bake-Off on Salesforce HERB (815q, nomic-embed-text).

Strict anti-cheating / zero-leakage protocol:
  * Identical chunks and cached `nomic-embed-text` 768-dim anisotropic embeddings as `run_herb.py`.
  * Hyperparameters (MMR lambda, Deflation alpha, Rocchio gamma, Hopfield beta) are tuned ONLY on
    the 6 DEV products; final numbers are reported strictly on the 24 HELD-OUT TEST products.
  * Head-to-head against classic baselines:
      - Plain Cosine vs MMR (1998) vs Orthogonal Subspace Deflation (`deflation.rs`)
      - Plain Cosine vs Rocchio PRF (1971) vs 1-Step Modern Hopfield (`hopfield.rs`)
      - Hybrid RRF (BM25 + Dense) + each reranker
      - Real Anisotropic OOD Abstention: Max-Cosine vs Normalized Hopfield Energy AUROC
        (using cross-product real `nomic-embed-text` queries, NOT synthetic white noise!)
"""

from __future__ import annotations

import collections
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "herb"))
import run_herb as H  # noqa: E402

KS = (10, 20)


# ----------------------------------------------------------------------------- rerankers
def mmr_rerank(qv: np.ndarray, D: np.ndarray, cand_ids: np.ndarray, base_scores: np.ndarray,
               k_chunks: int, lam: float) -> list[int]:
    """Exact Carbonell & Goldstein (1998) Maximal Marginal Relevance."""
    C = D[cand_ids]  # (M, d) unit-normalized
    # Normalize base_scores to [0, 1] for fair combination with cosine redundancy
    s_min, s_max = float(base_scores.min()), float(base_scores.max())
    rel = (base_scores - s_min) / max(s_max - s_min, 1e-12)
    sim_mat = C @ C.T  # (M, M)
    M = len(cand_ids)
    chosen = []
    used = np.zeros(M, dtype=bool)
    max_sim = np.full(M, -1.0, dtype=np.float32)

    for _ in range(min(k_chunks, M)):
        if not chosen:
            best = int(np.argmax(rel))
        else:
            mmr = lam * rel - (1.0 - lam) * max_sim
            mmr[used] = -1e9
            best = int(np.argmax(mmr))
        chosen.append(int(cand_ids[best]))
        used[best] = True
        max_sim = np.maximum(max_sim, sim_mat[best])
    return chosen


def deflation_rerank(qv: np.ndarray, D: np.ndarray, cand_ids: np.ndarray, base_scores: np.ndarray,
                     k_chunks: int, alpha: float, base_w: float = 0.0) -> list[int]:
    """Exact `src/retrieval/deflation.rs` Incremental Twice-MGS Orthogonal Subspace Deflation."""
    C = D[cand_ids].astype(np.float64)
    M, d = C.shape
    q_hat = qv.astype(np.float64)
    qn = np.linalg.norm(q_hat)
    if qn > 1e-12:
        q_hat = q_hat / qn
    q_res = q_hat.copy()

    # Optional normalized base score
    if base_w > 0.0:
        s_min, s_max = float(base_scores.min()), float(base_scores.max())
        rel = (base_scores - s_min) / max(s_max - s_min, 1e-12)
    else:
        rel = None

    basis: list[np.ndarray] = []
    chosen = []
    used = np.zeros(M, dtype=bool)

    for _ in range(min(k_chunks, M)):
        dots = C @ q_res
        if rel is not None:
            scores = (1.0 - base_w) * dots + base_w * rel
        else:
            scores = dots
        scores[used] = -1e9
        best = int(np.argmax(scores))
        chosen.append(int(cand_ids[best]))
        used[best] = True

        # Twice-applied Modified Gram-Schmidt to extend orthonormal basis
        v = C[best].copy()
        for _pass in range(2):
            for u in basis:
                v -= np.dot(v, u) * u
        vn = np.linalg.norm(v)
        if vn > 1e-6:
            basis.append(v / vn)

        # Drift-free residual recomputed from q_hat: q_res = q_hat - alpha * P_U q_hat
        q_res = q_hat.copy()
        for u in basis:
            q_res -= alpha * np.dot(q_hat, u) * u
        rn = np.linalg.norm(q_res)
        if rn > 1e-6:
            q_res /= rn
    return chosen


def rocchio_prf(qv: np.ndarray, D: np.ndarray, top_m: int, gamma: float) -> np.ndarray:
    """Classic Rocchio (1971) Pseudo-Relevance Feedback: q' = norm(q + gamma * mean(top_m))."""
    s = D @ qv
    top = np.argpartition(-s, min(top_m, len(s) - 1))[:top_m]
    centroid = D[top].mean(axis=0)
    q_new = qv + gamma * centroid
    nrm = np.linalg.norm(q_new)
    return q_new / max(nrm, 1e-12)


def hopfield_pull(qv: np.ndarray, D: np.ndarray, top_m: int, beta: float, blend: float = 1.0) -> np.ndarray:
    """Exact `src/retrieval/hopfield.rs` 1-step Modern Hopfield attractor update."""
    s = D @ qv
    top = np.argpartition(-s, min(top_m, len(s) - 1))[:top_m]
    logits = beta * s[top].astype(np.float64)
    logits -= logits.max()
    w = np.exp(logits)
    w /= w.sum()
    q_star = (w @ D[top].astype(np.float64)).astype(np.float32)
    q_star /= max(float(np.linalg.norm(q_star)), 1e-12)
    if blend < 1.0:
        q_star = (1.0 - blend) * qv + blend * q_star
        q_star /= max(float(np.linalg.norm(q_star)), 1e-12)
    return q_star


def normalized_hopfield_energy(qv: np.ndarray, D: np.ndarray, beta: float) -> float:
    """Exact `src/retrieval/hopfield.rs::normalized_hopfield_energy` (log-mean-exp)."""
    scores = beta * (D @ qv).astype(np.float64)
    m = float(scores.max())
    lse = m + math.log(float(np.exp(scores - m).sum()))
    lme = lse - math.log(len(scores))
    return -(1.0 / beta) * lme + 0.5 * float(np.dot(qv, qv))


def rrf_fuse(sv: np.ndarray, sl: np.ndarray, rrf_k: int = 60) -> tuple[np.ndarray, np.ndarray]:
    fused = collections.defaultdict(float)
    for rank, c in enumerate(sv):
        fused[int(c)] += 1.0 / (rrf_k + rank)
    for rank, c in enumerate(sl):
        fused[int(c)] += 1.0 / (rrf_k + rank)
    items = sorted(fused.items(), key=lambda kv: -kv[1])
    ids = np.array([kv[0] for kv in items], dtype=np.int64)
    sc = np.array([kv[1] for kv in items], dtype=np.float32)
    return ids, sc


def eval_split(products, embs, bm25s, product_names, params):
    """Evaluate all arms on a set of products."""
    rows = collections.defaultdict(lambda: collections.defaultdict(list))

    for name in product_names:
        p = products[name]
        D, Q = embs[name]
        bm25 = bm25s[name]
        art_text = {a["id"]: a["text"] for a in p["artifacts"]}
        chunks = p["chunks"]

        for qi, q in enumerate(p["questions"]):
            qv = Q[qi]
            cos_all = D @ qv
            top_dense = np.argsort(-cos_all)[:400]
            top_lex = np.argsort(-bm25.scores(q["question"]))[:400]

            # 1. Dense Cosine
            cand_d = top_dense[:120]
            sc_d = cos_all[cand_d]
            # 2. Dense MMR
            mmr_d = mmr_rerank(qv, D, cand_d, sc_d, 80, lam=params["mmr_lam"])
            # 3. Dense Deflation
            def_d = deflation_rerank(qv, D, cand_d, sc_d, 80, alpha=params["def_alpha"], base_w=params["def_base_w"])
            # 4. Dense Rocchio PRF
            q_prf = rocchio_prf(qv, D, top_m=params["prf_m"], gamma=params["prf_gamma"])
            prf_d = np.argsort(-(D @ q_prf))[:120]
            # 5. Dense Hopfield Pull
            q_hop = hopfield_pull(qv, D, top_m=params["hop_m"], beta=params["hop_beta"], blend=params["hop_blend"])
            hop_d = np.argsort(-(D @ q_hop))[:120]

            # 6. Hybrid RRF
            rrf_ids, rrf_sc = rrf_fuse(top_dense, top_lex)
            # 7. Hybrid + MMR
            hyb_mmr = mmr_rerank(qv, D, rrf_ids[:120], rrf_sc[:120], 80, lam=params["hyb_mmr_lam"])
            # 8. Hybrid + Deflation
            hyb_def = deflation_rerank(qv, D, rrf_ids[:120], rrf_sc[:120], 80,
                                       alpha=params["hyb_def_alpha"], base_w=params["hyb_def_base_w"])
            # 9. Hybrid + Hopfield Dense
            sv_hop = np.argsort(-(D @ q_hop))[:400]
            hyb_hop_ids, hyb_hop_sc = rrf_fuse(sv_hop, top_lex)
            # 10. Hybrid + Hopfield + Deflation
            hyb_hop_def = deflation_rerank(q_hop, D, hyb_hop_ids[:120], hyb_hop_sc[:120], 80,
                                           alpha=params["hyb_def_alpha"], base_w=params["hyb_def_base_w"])

            arm_lists = {
                "dense_cosine": top_dense,
                "dense_mmr": mmr_d,
                "dense_deflation": def_d,
                "dense_rocchio_prf": prf_d,
                "dense_hopfield": hop_d,
                "hybrid_rrf": rrf_ids,
                "hybrid_mmr": hyb_mmr,
                "hybrid_deflation": hyb_def,
                "hybrid_hopfield": hyb_hop_ids,
                "hybrid_hop+def": hyb_hop_def,
            }

            for arm, lst in arm_lists.items():
                for k in KS:
                    ret = H.dedupe(lst, chunks, k)
                    m = H.score_question(q, ret, art_text)
                    rows[(arm, k)]["cite"].append(m["cite_recall"])
                    if "coverage" in m:
                        rows[(arm, k)]["cov"].append(m["coverage"])

    return rows


def eval_single_dense_arm(products, embs, product_names, arm_fn):
    cites, covs = [], []
    for name in product_names:
        p = products[name]
        D, Q = embs[name]
        art_text = {a["id"]: a["text"] for a in p["artifacts"]}
        chunks = p["chunks"]
        for qi, q in enumerate(p["questions"]):
            qv = Q[qi]
            cos_all = D @ qv
            top_dense = np.argsort(-cos_all)[:120]
            lst = arm_fn(qv, D, top_dense, cos_all)
            ret = H.dedupe(lst, chunks, 10)
            m = H.score_question(q, ret, art_text)
            cites.append(m["cite_recall"])
            if "coverage" in m:
                covs.append(m["coverage"])
    return float(np.mean(cites)) + float(np.mean(covs))


def main() -> None:
    t0 = time.time()
    products, _, _ = H.load()
    names = sorted(products)
    dev_names = names[:H.DEV_PRODUCTS]
    test_names = names[H.DEV_PRODUCTS:]
    embs = H.embeddings(products, build=False)
    bm25s = {n: H.BM25([c["text"] for c in products[n]["chunks"]]) for n in names}

    print(f"Loaded HERB: {len(dev_names)} DEV products, {len(test_names)} HELD-OUT TEST products "
          f"({sum(len(products[n]['questions']) for n in test_names)} held-out questions) in {time.time() - t0:.1f}s\n",
          flush=True)

    # --- STEP 1: Fast single-arm DEV-ONLY tuning (6 DEV products) ---
    print("=== STEP 1: DEV-ONLY HYPERPARAMETER TUNING (6 DEV products) ===", flush=True)
    best_mmr_lam, best_mmr_sc = 0.7, -1.0
    for lam in [0.5, 0.7, 0.85, 0.92]:
        sc = eval_single_dense_arm(
            products, embs, dev_names,
            lambda qv, D, td, ca, lam=lam: mmr_rerank(qv, D, td, ca[td], 60, lam=lam),
        )
        if sc > best_mmr_sc:
            best_mmr_sc, best_mmr_lam = sc, lam

    best_def, best_def_sc = (0.3, 0.5), -1.0
    for alpha in [0.25, 0.5, 0.8, 1.0]:
        for bw in [0.0, 0.5, 0.75]:
            sc = eval_single_dense_arm(
                products, embs, dev_names,
                lambda qv, D, td, ca, a=alpha, b=bw: deflation_rerank(qv, D, td, ca[td], 60, alpha=a, base_w=b),
            )
            if sc > best_def_sc:
                best_def_sc, best_def = sc, (alpha, bw)

    best_prf, best_prf_sc = (8, 0.5), -1.0
    for m in [5, 10, 16]:
        for g in [0.25, 0.5, 1.0]:
            sc = eval_single_dense_arm(
                products, embs, dev_names,
                lambda qv, D, td, ca, m=m, g=g: np.argsort(-(D @ rocchio_prf(qv, D, m, g)))[:80],
            )
            if sc > best_prf_sc:
                best_prf_sc, best_prf = sc, (m, g)

    best_hop, best_hop_sc = (16, 12.0, 0.5), -1.0
    for m in [8, 16, 32]:
        for beta in [8.0, 16.0, 24.0]:
            for blend in [0.35, 0.6, 1.0]:
                sc = eval_single_dense_arm(
                    products, embs, dev_names,
                    lambda qv, D, td, ca, m=m, b=beta, bl=blend: np.argsort(-(D @ hopfield_pull(qv, D, m, b, bl)))[:80],
                )
                if sc > best_hop_sc:
                    best_hop_sc, best_hop = sc, (m, beta, blend)

    params = {
        "mmr_lam": best_mmr_lam,
        "def_alpha": best_def[0],
        "def_base_w": best_def[1],
        "prf_m": best_prf[0],
        "prf_gamma": best_prf[1],
        "hop_m": best_hop[0],
        "hop_beta": best_hop[1],
        "hop_blend": best_hop[2],
        "hyb_mmr_lam": best_mmr_lam,
        "hyb_def_alpha": best_def[0],
        "hyb_def_base_w": 0.75,
    }
    print(f"DEV-selected params: {params}\n", flush=True)

    # --- STEP 2: Evaluate strictly on 24 HELD-OUT TEST products ---
    print("=== STEP 2: 24 HELD-OUT HERB PRODUCTS (ZERO-LEAKAGE REAL nomic-embed-text) ===", flush=True)
    test_rows = eval_split(products, embs, bm25s, test_names, params)
    arms_order = [
        "dense_cosine",
        "dense_mmr",
        "dense_deflation",
        "dense_rocchio_prf",
        "dense_hopfield",
        "hybrid_rrf",
        "hybrid_mmr",
        "hybrid_deflation",
        "hybrid_hopfield",
        "hybrid_hop+def",
    ]
    print(f"{'Arm':<20} {'cite@10':>9} {'cover@10':>9} {'cite@20':>9} {'cover@20':>9}")
    print("-" * 60)
    for arm in arms_order:
        c10 = 100.0 * np.mean(test_rows[(arm, 10)]["cite"])
        v10 = 100.0 * np.mean(test_rows[(arm, 10)]["cov"])
        c20 = 100.0 * np.mean(test_rows[(arm, 20)]["cite"])
        v20 = 100.0 * np.mean(test_rows[(arm, 20)]["cov"])
        print(f"{arm:<20} {c10:9.2f} {v10:9.2f} {c20:9.2f} {v20:9.2f}")

    # --- STEP 3: Real Anisotropic OOD Abstention (Cross-Product nomic-embed-text queries) ---
    print("\n=== STEP 3: REAL ANISOTROPIC OOD ABSTENTION (24 HELD-OUT PRODUCTS, nomic-embed-text) ===", flush=True)
    for beta in [8.0, 16.0, 24.0, 32.0]:
        id_maxcos, ood_maxcos = [], []
        id_energy, ood_energy = [], []
        for idx, name in enumerate(test_names):
            D, Q_id = embs[name]
            other = test_names[(idx + 1) % len(test_names)]
            _, Q_ood = embs[other]
            for qv in Q_id:
                id_maxcos.append(float((D @ qv).max()))
                id_energy.append(normalized_hopfield_energy(qv, D, beta))
            for qv in Q_ood:
                ood_maxcos.append(float((D @ qv).max()))
                ood_energy.append(normalized_hopfield_energy(qv, D, beta))
        id_mc = np.array(id_maxcos)
        oo_mc = np.array(ood_maxcos)
        id_e = np.array(id_energy)
        oo_e = np.array(ood_energy)
        auroc_mc = float(np.mean(id_mc[:, None] > oo_mc[None, :]))
        auroc_he = float(np.mean(oo_e[:, None] > id_e[None, :]))
        print(f"beta={beta:4.1f} | Max-Cosine AUROC={auroc_mc*100:6.2f}% (ID mean={id_mc.mean():.3f}, OOD mean={oo_mc.mean():.3f}) "
              f"| Hopfield NormEnergy AUROC={auroc_he*100:6.2f}% (delta={(auroc_he-auroc_mc)*100:+.2f} pp)")


if __name__ == "__main__":
    main()

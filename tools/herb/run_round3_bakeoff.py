#!/usr/bin/env python3
"""
Neon x Opus Round-3 Strict Falsification Bake-Off on 24 Held-Out Salesforce HERB Products.

Zero-leakage rules:
  * Part A (HxH Gyo): FROZEN verbatim from DEV-only `typed_gyo.py` (zero held-out edits).
    Evaluates tie-aware pooled AUROC on 24 held-out OOD-B (570 real in-product unanswerables)
    and OOD-A (648 cross-product), plus 1,000-resample paired by-product bootstrap 95% CI vs maxcos.
  * Part B (Pareto Musubi + Binder): Tunes (m, lam) for Vow & Limitation and Cleave strictly on
    the 6 DEV products, then evaluates on the 24 held-out products with 95% paired bootstrap CIs:
      - `musubi_ppr` (baseline)
      - `musubi+binder` (Round-2 baseline)
      - `vow_concave` (Prefix-locked Musubi[:m] + concave log(1+c) Binder tail)
      - `sukuna_cleave` (Spectral-entropy k_eff adaptive lambda Binder over Musubi)
      - `fusion_dance` (Team-draft interleave of musubi_ppr and musubi+binder)
"""

from __future__ import annotations

import collections
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "herb"))
import run_herb as H  # noqa: E402
import run_v3_bakeoff as B  # noqa: E402
import run_round2_bakeoff as R2  # noqa: E402

# ---- FROZEN DEV-ONLY GYO PATTERNS (verbatim from typed_gyo.py) ----
PRED = {
    "nofix": [r"(not|n't) (require|need)\w* (a |any )?fix|not a bug|no fix"],
    "reopen": [r"reopen"],
    "revert_dir": [r"revert", r"direction|pivot"],
    "revert_bug": [r"revert", r"bug"],
    "delay_sec": [r"delay|postpone|hold", r"secur"],
    "demo": [r"demo"],
    "competitor": [r"competitor|compet"],
}
QPRED = {
    "nofix": r"(not|n.t) (require|need)\w* (any )?fix",
    "reopen": r"reopen",
    "revert_dir": r"reverted.*direction",
    "revert_bug": r"reverted.*bug",
    "delay_sec": r"delayed.*security",
    "demo": r"\bdemo",
    "competitor": r"competitor",
}
STOP = set(
    "a an the of to for in on by and or what which who are is were was that find can could you "
    "provide links link names name employee ids id team members product please did any with from "
    "about as be been have has it its their there into features feature prs pr related were later".split()
)
EXTRA_ANCHOR_STOP = {
    "suggested", "improve", "reviewed", "changes", "engineers", "engineer", "companies", "company",
    "bugs", "bug", "customers", "reported", "authored", "maximum", "most", "assigned", "dismissed",
    "shared", "urls", "products", "approved", "added", "new",
}


def toks(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def tie_aware_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def score_gyo_product(prod_name: str, raw: dict, employees: dict, roles: list[str], queries: list[str]):
    sess = collections.defaultdict(list)
    spk = collections.defaultdict(list)
    for m in raw.get("slack") or []:
        u = m["Message"]["User"]
        k = u["utterranceID"][:8] + m["Channel"]["name"]
        sess[k].append(u["text"])
        spk[k].append(u["userId"])
    for x in raw.get("prs") or []:
        k = "pr" + x["id"]
        sess[k].append((x.get("title") or "") + " " + (x.get("summary") or ""))
        u = x.get("user")
        spk[k].append(u.get("login") if isinstance(u, dict) else u)
    for x in raw.get("documents") or []:
        k = "doc" + x["id"]
        sess[k].append((x.get("type") or "") + " " + (x.get("content") or ""))
        spk[k].append(x.get("author"))
    for x in raw.get("meeting_transcripts") or []:
        k = "mt" + x["id"]
        sess[k].append(x.get("transcript") or "")
        spk[k].extend(x.get("participants") or [])

    keys = list(sess)
    tl = {k: " ".join(sess[k]).lower() for k in keys}
    ts = {k: toks(tl[k]) for k in keys}
    df = collections.Counter(w for k in keys for w in ts[k])
    n_sess = len(keys)
    idf = lambda w: math.log((n_sess + 1.0) / (df[w] + 0.5))
    docauth = {x.get("type", ""): x.get("author") for x in (raw.get("documents") or [])}

    scores = []
    has_slot = []
    for q in queries:
        ql = q.lower()
        preds = [n for n, r in QPRED.items() if re.search(r, ql)]
        role = next((r for r in roles if re.search(re.escape(r.lower()) + r"s?\b", ql)), None)
        anchor_terms = (
            toks(re.sub("|".join(QPRED.values()), " ", ql))
            - toks(prod_name)
            - (toks(role) if role else set())
            - EXTRA_ANCHOR_STOP
        )
        ranked = sorted(keys, key=lambda k: -sum(idf(w) for w in anchor_terms if w in ts[k]))
        anchors = ranked[:3] if anchor_terms else keys
        ok = []
        if preds:
            ok.append(any(all(re.search(r, tl[k]) for n in preds for r in PRED[n]) for k in anchors))
        if role:
            doc_t = next((t for t in docauth if t and t.lower() in ql), "")
            d_auth = docauth.get(doc_t)
            ok.append(
                any(
                    employees.get(u, {}).get("role") == role
                    and u != d_auth
                    and (not spk[k] or u != spk[k][0])
                    for k in anchors
                    if not k.startswith("mt")
                    for u in spk[k]
                )
            )
        scores.append(1.0 if all(ok) else 0.0)
        has_slot.append(len(ok) > 0)
    return np.asarray(scores, dtype=np.float64), np.asarray(has_slot, dtype=bool)


# ---- PART B: Vow & Limitation, Sukuna's Cleave, Fusion Dance ----
def vow_concave_binder(mus_ids: np.ndarray, mus_sc: np.ndarray, chunk_ents: list[set[str]],
                       k_chunks: int, m_lock: int, lam: float) -> list[int]:
    pool = mus_ids[:80]
    sc = mus_sc[:80]
    r_min, r_ptp = float(sc.min()), float(np.ptp(sc))
    rn = {int(pool[i]): (float(sc[i]) - r_min) / max(r_ptp, 1e-12) for i in range(len(pool))}

    # Entity weights: idf * max_rel over pool
    df = collections.Counter(e for c in pool for e in chunk_ents[int(c)])
    w = {}
    M = len(pool)
    for e, cnt in df.items():
        idf = math.log(1.0 + M / cnt)
        best_r = max(rn[int(c)] for c in pool if e in chunk_ents[int(c)])
        w[e] = idf * best_r
    max_g = max((sum(w[e] * math.log(2.0) for e in chunk_ents[int(c)]) for c in pool), default=1.0)
    inv_g = 1.0 / max(max_g, 1e-12)

    S = [int(c) for c in pool[:m_lock]]
    used = set(S)
    cnt = collections.Counter(e for c in S for e in chunk_ents[c])
    rem = [int(c) for c in pool[m_lock:]]

    while len(S) < min(k_chunks, len(pool)) and rem:
        best_c = rem[0]
        best_val = -1e18
        for c in rem:
            gain = sum(w[e] * (math.log1p(cnt[e] + 1) - math.log1p(cnt[e])) for e in chunk_ents[c]) * inv_g
            val = lam * rn[c] + (1.0 - lam) * gain
            if val > best_val:
                best_val = val
                best_c = c
        S.append(best_c)
        used.add(best_c)
        rem.remove(best_c)
        cnt.update(chunk_ents[best_c])
    return S


def sukuna_cleave_binder(mus_ids: np.ndarray, mus_sc: np.ndarray, chunk_ents: list[set[str]],
                         k_chunks: int, beta: float, lam_min: float, lam_max: float) -> list[int]:
    """Sukuna's Cleave: spectral-entropy k_eff(q) adapts lambda(q) continuously per query."""
    top_s = mus_sc[:32].astype(np.float64)
    logits = beta * (top_s - top_s.max())
    p = np.exp(logits)
    p /= p.sum()
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    k_eff = math.exp(ent)  # in [1, 32]
    # Normalize flatness in [0, 1]: low k_eff (sharp needle) -> lam_max; high k_eff (flat plateau) -> lam_min
    flatness = max(0.0, min(1.0, (k_eff - 4.0) / 20.0))
    lam_q = lam_max - flatness * (lam_max - lam_min)
    return R2.binder_rerank(mus_ids[:120], mus_sc[:120], k_chunks, lam_q, chunk_ents)


def fusion_dance_interleave(list_a: np.ndarray | list[int], list_b: list[int], k_chunks: int) -> list[int]:
    """Team-draft interleave alternating between Musubi PPR and Musubi+Binder."""
    out, seen = [], set()
    ia, ib = 0, 0
    la, lb = len(list_a), len(list_b)
    turn_a = True
    while len(out) < k_chunks and (ia < la or ib < lb):
        if turn_a and ia < la:
            c = int(list_a[ia]); ia += 1
            if c not in seen:
                seen.add(c); out.append(c); turn_a = False
        elif ib < lb:
            c = int(list_b[ib]); ib += 1
            if c not in seen:
                seen.add(c); out.append(c); turn_a = True
        else:
            turn_a = not turn_a
    return out


def main() -> None:
    t0 = time.time()
    products, employees, _ = H.load()
    roles = sorted({v["role"] for v in employees.values()}, key=len, reverse=True)
    names = sorted(products)
    dev_names = names[:H.DEV_PRODUCTS]
    test_names = names[H.DEV_PRODUCTS:]
    embs = H.embeddings(products, build=False)

    # =========================================================================
    # PART A: FROZEN HxH GYO ON 24 HELD-OUT PRODUCTS (OOD-B & OOD-A)
    # =========================================================================
    print("=== PART A: FROZEN HxH GYO ON 24 HELD-OUT PRODUCTS (ZERO HELD-OUT TUNING) ===", flush=True)
    gyo_b_by_prod = {}
    mc_b_by_prod = {}
    gyo_a_by_prod = {}
    mc_a_by_prod = {}
    slot_u_total, slot_u_hit = 0, 0
    a_kept, a_tot, u_flag, u_tot = 0, 0, 0, 0

    raws = {n: json.loads((H.DATA / "products" / f"{n}.json").read_text()) for n in test_names}
    unans_embs = {n: np.load(H.CACHE / f"{n}.unans.npy") for n in test_names}

    for idx, name in enumerate(test_names):
        raw = raws[name]
        D, Q_a = embs[name]
        Q_u = unans_embs[name]
        a_qs = [q["question"] for q in raw["answerable_questions"]]
        u_qs = [u if isinstance(u, str) else u["question"] for u in raw["unanswerable_questions"]]

        g_a, _ = score_gyo_product(name, raw, employees, roles, a_qs)
        g_u, has_u = score_gyo_product(name, raw, employees, roles, u_qs)
        mc_a = (D @ Q_a.T).max(axis=0).astype(np.float64)
        mc_u = (D @ Q_u.T).max(axis=0).astype(np.float64)

        gyo_b_by_prod[name] = (g_a + 0.01 * mc_a, g_u + 0.01 * mc_u)
        mc_b_by_prod[name] = (mc_a, mc_u)

        slot_u_total += len(has_u)
        slot_u_hit += int(has_u.sum())
        a_kept += int((g_a > 0.5).sum()); a_tot += len(g_a)
        u_flag += int((g_u < 0.5).sum()); u_tot += len(g_u)

        # Also check OOD-A (cross-product) doesn't degrade
        other = test_names[(idx + 1) % len(test_names)]
        _, Q_other = embs[other]
        other_qs = [q["question"] for q in raws[other]["answerable_questions"]]
        g_o, _ = score_gyo_product(name, raw, employees, roles, other_qs)
        mc_o = (D @ Q_other.T).max(axis=0).astype(np.float64)
        # Apply Gyo on top of maxcos for OOD-A
        gyo_a_by_prod[name] = (mc_a + 0.5 * g_a, mc_o + 0.5 * g_o)
        mc_a_by_prod[name] = (mc_a, mc_o)

    def pooled(prods, dmap):
        return tie_aware_auroc(
            np.concatenate([dmap[x][0] for x in prods]),
            np.concatenate([dmap[x][1] for x in prods]),
        )

    pt_gyo_b = pooled(test_names, gyo_b_by_prod)
    pt_mc_b = pooled(test_names, mc_b_by_prod)
    pt_gyo_a = pooled(test_names, gyo_a_by_prod)
    pt_mc_a = pooled(test_names, mc_a_by_prod)

    rng = np.random.default_rng(42)
    diffs_b = []
    for _ in range(1000):
        s = rng.choice(test_names, len(test_names), replace=True)
        diffs_b.append(100.0 * (pooled(s, gyo_b_by_prod) - pooled(s, mc_b_by_prod)))
    lo_b, hi_b = np.percentile(diffs_b, [2.5, 97.5])
    per_prod_b = [tie_aware_auroc(*gyo_b_by_prod[n]) for n in test_names]

    print(f"OOD-B Held-Out Pooled AUROC (570 unans vs 648 ans):")
    print(f"  Max-Cosine:           {pt_mc_b*100:6.2f}%")
    print(f"  Frozen HxH Gyo:       {pt_gyo_b*100:6.2f}%  (per-product mean = {np.mean(per_prod_b)*100:5.2f}%)")
    print(f"  ΔAUROC vs Max-Cosine: {(pt_gyo_b-pt_mc_b)*100:+6.2f} pp  95% CI [{lo_b:+6.2f}, {hi_b:+6.2f}]")
    print(f"  Slot extraction rate on held-out U: {slot_u_hit}/{slot_u_total} ({100*slot_u_hit/slot_u_total:.1f}%)")
    print(f"  Answerables kept: {a_kept}/{a_tot} ({100*a_kept/a_tot:.1f}%) | Unanswerables flagged: {u_flag}/{u_tot} ({100*u_flag/u_tot:.1f}%)")
    print(f"  OOD-A (cross-product): Max-Cosine={pt_mc_a*100:.2f}% -> Gyo+MaxCos={pt_gyo_a*100:.2f}% ({(pt_gyo_a-pt_mc_a)*100:+.2f} pp)")
    gyo_pass = (pt_gyo_b >= 0.70) and (lo_b > 15.0) and ((pt_gyo_a - pt_mc_a) >= -0.03)
    print(f"  >>> GYO KILL CRITERION: {'PASSED!!!' if gyo_pass else 'FAILED'}\n", flush=True)

    # =========================================================================
    # PART B: PARETO FRONTIER (VOW & LIMITATION vs SUKUNA'S CLEAVE vs FUSION DANCE)
    # =========================================================================
    print("=== PART B: PARETO FRONTIER ON 24 HELD-OUT HERB PRODUCTS ===", flush=True)
    pre = {}
    for name in names:
        p = products[name]
        D, Q = embs[name]
        bm25 = H.BM25([c["text"] for c in p["chunks"]])
        art_text = {a["id"]: a["text"] for a in p["artifacts"]}
        chunk_ents = R2.extract_chunk_entities(p["chunks"])
        c2e, e2c = R2.build_musubi_graph(chunk_ents, 80)
        q_cache = []
        for qi, q in enumerate(p["questions"]):
            qv = Q[qi]
            top_dense = np.argsort(-(D @ qv))[:400]
            top_lex = np.argsort(-bm25.scores(q["question"]))[:400]
            rrf_ids, rrf_sc = B.rrf_fuse(top_dense, top_lex)
            mus_ids = R2.musubi_ppr_rerank(rrf_ids, rrf_sc, len(p["chunks"]), c2e, e2c, alpha=0.45, tau=0.01)
            mus_sc = np.array([1.0 / (60.0 + r) for r in range(len(mus_ids))], dtype=np.float32)
            q_cache.append((q, mus_ids, mus_sc))
        pre[name] = (p, art_text, chunk_ents, q_cache)

    # Tune Vow & Limitation (m_lock, lam) strictly on 6 DEV products
    best_vow, best_vow_sc = (12, 0.5), -1.0
    for m_lock in [8, 10, 12, 14]:
        for lam in [0.15, 0.3, 0.5, 0.7]:
            cites, covs = [], []
            for name in dev_names:
                p, art_text, chunk_ents, q_cache = pre[name]
                for q, mus_ids, mus_sc in q_cache:
                    lst = vow_concave_binder(mus_ids, mus_sc, chunk_ents, 60, m_lock, lam)
                    m20 = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                    cites.append(m20["cite_recall"])
                    if "coverage" in m20:
                        covs.append(m20["coverage"])
            # Pareto objective: preserve citation recall while maximizing coverage
            sc = 2.0 * float(np.mean(cites)) + float(np.mean(covs))
            if sc > best_vow_sc:
                best_vow_sc, best_vow = sc, (m_lock, lam)

    # Tune Sukuna's Cleave (beta, lam_min, lam_max) strictly on 6 DEV products
    best_cleave, best_cl_sc = (80.0, 0.15, 0.85), -1.0
    for beta in [40.0, 80.0, 150.0]:
        for lmin, lmax in [(0.15, 0.75), (0.15, 0.90), (0.25, 0.85)]:
            cites, covs = [], []
            for name in dev_names:
                p, art_text, chunk_ents, q_cache = pre[name]
                for q, mus_ids, mus_sc in q_cache:
                    lst = sukuna_cleave_binder(mus_ids, mus_sc, chunk_ents, 60, beta, lmin, lmax)
                    m20 = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                    cites.append(m20["cite_recall"])
                    if "coverage" in m20:
                        covs.append(m20["coverage"])
            sc = 2.0 * float(np.mean(cites)) + float(np.mean(covs))
            if sc > best_cl_sc:
                best_cl_sc, best_cleave = sc, (beta, lmin, lmax)

    print(f"DEV-selected: vow=(m_lock={best_vow[0]}, lam={best_vow[1]}), "
          f"cleave=(beta={best_cleave[0]}, lam=[{best_cleave[1]}, {best_cleave[2]}])\n", flush=True)

    arms = ["musubi_ppr", "musubi+binder", "vow_concave", "vow_m10_l15", "sukuna_cleave", "fusion_dance"]
    r_c10 = {a: collections.defaultdict(list) for a in arms}
    r_v10 = {a: collections.defaultdict(list) for a in arms}
    r_c20 = {a: collections.defaultdict(list) for a in arms}
    r_v20 = {a: collections.defaultdict(list) for a in arms}

    for name in test_names:
        p, art_text, chunk_ents, q_cache = pre[name]
        for q, mus_ids, mus_sc in q_cache:
            mb_l = R2.binder_rerank(mus_ids[:120], mus_sc[:120], 80, 0.15, chunk_ents)
            vow_l = vow_concave_binder(mus_ids, mus_sc, chunk_ents, 80, best_vow[0], best_vow[1])
            vow10_l = vow_concave_binder(mus_ids, mus_sc, chunk_ents, 80, 10, 0.15)
            clv_l = sukuna_cleave_binder(mus_ids, mus_sc, chunk_ents, 80, best_cleave[0], best_cleave[1], best_cleave[2])
            fus_l = fusion_dance_interleave(mus_ids, mb_l, 80)

            amap = {
                "musubi_ppr": mus_ids,
                "musubi+binder": mb_l,
                "vow_concave": vow_l,
                "vow_m10_l15": vow10_l,
                "sukuna_cleave": clv_l,
                "fusion_dance": fus_l,
            }
            for a, lst in amap.items():
                m10 = H.score_question(q, H.dedupe(lst, p["chunks"], 10), art_text)
                m20 = H.score_question(q, H.dedupe(lst, p["chunks"], 20), art_text)
                r_c10[a][name].append(m10["cite_recall"])
                r_c20[a][name].append(m20["cite_recall"])
                if "coverage" in m10:
                    r_v10[a][name].append(m10["coverage"])
                    r_v20[a][name].append(m20["coverage"])

    print(f"{'Arm':<15} {'cite@10':>8} {'cov@10':>8} {'cite@20':>8} {'cov@20':>8} {'Δcite@20 vs Musubi [CI]':>26} {'Δcov@20 vs Musubi [CI]':>26}")
    print("-" * 105)
    for a in arms:
        c10 = 100.0 * sum(sum(v) for v in r_c10[a].values()) / sum(len(v) for v in r_c10[a].values())
        v10 = 100.0 * sum(sum(v) for v in r_v10[a].values()) / sum(len(v) for v in r_v10[a].values())
        c20 = 100.0 * sum(sum(v) for v in r_c20[a].values()) / sum(len(v) for v in r_c20[a].values())
        v20 = 100.0 * sum(sum(v) for v in r_v20[a].values()) / sum(len(v) for v in r_v20[a].values())
        pc, lc, hc = R2.paired_product_bootstrap(r_c20[a], r_c20["musubi_ppr"], test_names)
        pv, lv, hv = R2.paired_product_bootstrap(r_v20[a], r_v20["musubi_ppr"], test_names)
        sc_c = f"{pc:+5.2f} [{lc:+5.2f}, {hc:+5.2f}]" if a != "musubi_ppr" else "      (baseline)        "
        sc_v = f"{pv:+5.2f} [{lv:+5.2f}, {hv:+5.2f}]" if a != "musubi_ppr" else "      (baseline)        "
        print(f"{a:<15} {c10:8.2f} {v10:8.2f} {c20:8.2f} {v20:8.2f} {sc_c:>26} {sc_v:>26}")

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

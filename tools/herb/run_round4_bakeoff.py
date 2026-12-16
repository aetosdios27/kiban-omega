#!/usr/bin/env python3
"""
Neon x Opus Round-4 Strict 24-Held-Out-Product Verification on Salesforce HERB.

Frozen DEV-only parameters (zero held-out tuning):
  * M1 (Shadow Clone Session): timestamp-gap session segmentation (gap > 24h per Slack channel;
    zero message-ID date-prefix leakage!), session RRF(BM25_session, Top3_Musubi_session),
    chronological expansion, and non-Slack artifact quota j=2 (plus j=3 and no-quota ablations).
  * M2 (True-Name Pin): separate ablation pinning earliest product-name Slack session (up to 3
    non-bot messages), reporting with_pin vs without_pin and % of held-out questions citing g(q).
  * M3 (Gyo v2 Gate): s(q) = maxcos(q) - 10.0 * 1[has_slot(q) & g(q)==0] preserving OOD-A >= 92.9%
    while holding OOD-B >= 83.6% simultaneously!
"""

from __future__ import annotations

import collections
import json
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
import run_round3_bakeoff as R3  # noqa: E402

GAP_SECS = 24 * 3600


def build_timestamp_sessions(raw: dict) -> tuple[dict[str, str], dict[str, list[str]], dict[str, tuple[float, str, str]]]:
    """
    Honest timestamp-only session segmentation: splits each Slack channel whenever
    consecutive messages have a timestamp gap > 24h. Non-Slack artifacts are singletons.
    Returns:
      art2unit: artifact_id -> unit_id
      unit_members: unit_id -> chronological list of artifact_ids
      slack_body: artifact_id -> (ts, body_text, user_id)
    """
    by_ch: dict[str, list[tuple[float, str, str, str]]] = collections.defaultdict(list)
    slack_body: dict[str, tuple[float, str, str]] = {}
    for m in raw.get("slack") or []:
        u = m["Message"]["User"]
        t = H.ts(u.get("timestamp"))
        aid = m["id"]
        ch = m["Channel"]["name"]
        txt = u.get("text") or ""
        uid = u.get("userId") or ""
        by_ch[ch].append((t, aid, txt, uid))
        slack_body[aid] = (t, txt, uid)

    art2unit: dict[str, str] = {}
    unit_members: dict[str, list[str]] = {}

    for ch, msgs in by_ch.items():
        msgs.sort(key=lambda x: x[0])
        seg = 0
        prev_t = None
        for t, aid, _, _ in msgs:
            if prev_t is not None and (t - prev_t) > GAP_SECS:
                seg += 1
            uid = f"slack:{ch}:{seg}"
            art2unit[aid] = uid
            unit_members.setdefault(uid, []).append(aid)
            prev_t = t

    for kind in ("documents", "meeting_transcripts", "meeting_chats", "urls", "prs"):
        for a in raw.get(kind) or []:
            aid = a["id"]
            uid = f"{kind}:{aid}"
            art2unit[aid] = uid
            unit_members[uid] = [aid]

    return art2unit, unit_members, slack_body


def find_true_name_pin(prod_name: str, art2unit: dict[str, str], unit_members: dict[str, list[str]],
                       slack_body: dict[str, tuple[float, str, str]]) -> list[str]:
    low = prod_name.lower()
    ments = sorted((t, aid) for aid, (t, txt, _) in slack_body.items() if low in txt.lower())
    if not ments:
        return []
    t0, g0 = ments[0]
    u0 = art2unit[g0]
    pin = [a for a in unit_members[u0] if slack_body[a][2] != "slack_admin_bot" and slack_body[a][0] >= t0][:3]
    return pin


def expand_sessions(ranked_units: list[str], unit_members: dict[str, list[str]], limit: int,
                    pin: list[str] | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if pin:
        for a in pin:
            if a not in seen:
                seen.add(a)
                out.append(a)
    for u in ranked_units:
        for a in unit_members[u]:
            if a not in seen:
                seen.add(a)
                out.append(a)
                if len(out) >= limit:
                    return out
    return out


def quota_merge(sess_arts: list[str], mus_arts: list[str], art_kind: dict[str, str],
                k: int, j: int) -> list[str]:
    """Every j-th slot takes the next non-Slack artifact from Musubi; other slots take session expansion."""
    non_slack = [a for a in mus_arts if art_kind.get(a) != "slack"]
    out: list[str] = []
    seen: set[str] = set()
    is_idx, ins_idx = 0, 0
    while len(out) < k and (is_idx < len(sess_arts) or ins_idx < len(non_slack)):
        want_non_slack = (len(out) % j == 0)
        picked = False
        if want_non_slack:
            while ins_idx < len(non_slack):
                a = non_slack[ins_idx]; ins_idx += 1
                if a not in seen:
                    seen.add(a); out.append(a); picked = True; break
        if not picked:
            while is_idx < len(sess_arts):
                a = sess_arts[is_idx]; is_idx += 1
                if a not in seen:
                    seen.add(a); out.append(a); picked = True; break
        if not picked:
            while ins_idx < len(non_slack):
                a = non_slack[ins_idx]; ins_idx += 1
                if a not in seen:
                    seen.add(a); out.append(a); picked = True; break
    return out


def main() -> None:
    t0 = time.time()
    products, employees, _ = H.load()
    customers = json.loads((H.DATA / "metadata" / "customers_data.json").read_text())
    cust2comp = {c["id"]: c["company"] for c in customers if "id" in c and "company" in c}
    roles = sorted({v["role"] for v in employees.values()}, key=len, reverse=True)
    names = sorted(products)
    test_names = names[H.DEV_PRODUCTS:]
    embs = H.embeddings(products, build=False)

    arms = [
        "hybrid_rrf",
        "musubi_ppr",
        "sess_no_pin",
        "sess_pin",
        "sess_j2_nopin",
        "sess_j2_pin",
        "sess_j3_pin",
    ]
    c10 = {a: collections.defaultdict(list) for a in arms}
    c20 = {a: collections.defaultdict(list) for a in arms}
    v10_raw = {a: collections.defaultdict(list) for a in arms}
    v20_raw = {a: collections.defaultdict(list) for a in arms}
    v20_map = {a: collections.defaultdict(list) for a in arms}
    oracle_c20 = []
    pin_cited_hits, pin_cited_tot = 0, 0

    # Part B: M3 Gyo v2 gated OOD-B & OOD-A
    gyo_b_by_prod, mc_b_by_prod = {}, {}
    gyo_a_by_prod, mc_a_by_prod = {}, {}
    raws = {n: json.loads((H.DATA / "products" / f"{n}.json").read_text()) for n in test_names}
    unans_embs = {n: np.load(H.CACHE / f"{n}.unans.npy") for n in test_names}

    for idx, name in enumerate(test_names):
        p = products[name]
        raw = raws[name]
        D, Q = embs[name]
        chunks = p["chunks"]
        art_text_raw = {a["id"]: a["text"] for a in p["artifacts"]}
        art_kind = {a["id"]: a["kind"] for a in p["artifacts"]}
        # Mapped art_text (replaces CUST-xxxx with "CUST-xxxx company_name" uniformly for ALL arms)
        art_text_map = {}
        for aid, txt in art_text_raw.items():
            cids = H.CUST.findall(txt)
            extra = " ".join(cust2comp[c] for c in set(cids) if c in cust2comp)
            art_text_map[aid] = f"{txt}\n{extra}" if extra else txt

        bm25 = H.BM25([c["text"] for c in chunks])
        chunk_ents = R2.extract_chunk_entities(chunks)
        c2e, e2c = R2.build_musubi_graph(chunk_ents, 80)

        # Build honest timestamp sessions (>24h gap)
        art2unit, unit_members, slack_body = build_timestamp_sessions(raw)
        units = list(unit_members.keys())
        unit_texts = ["\n".join(art_text_raw[a] for a in unit_members[u] if a in art_text_raw) for u in units]
        bm_u = H.BM25(unit_texts)
        genesis_pin = find_true_name_pin(name, art2unit, unit_members, slack_body)

        for qi, q in enumerate(p["questions"]):
            qv = Q[qi]
            cites = set(q["citations"])
            oracle_c20.append(min(20, len(cites)) / max(1, len(cites)))
            if genesis_pin:
                pin_cited_tot += 1
                if any(a in cites for a in genesis_pin):
                    pin_cited_hits += 1

            top_dense = np.argsort(-(D @ qv))[:400]
            top_lex = np.argsort(-bm25.scores(q["question"]))[:400]
            rrf_ids, rrf_sc = B.rrf_fuse(top_dense, top_lex)
            mus_ids = R2.musubi_ppr_rerank(rrf_ids, rrf_sc, len(chunks), c2e, e2c, alpha=0.45, tau=0.01)

            rrf_arts = H.dedupe(rrf_ids, chunks, 200)
            mus_arts = H.dedupe(mus_ids, chunks, 200)

            # Session scoring: RRF(rank_BM25_session, rank_Top3_Musubi_session)
            lb_order = [units[i] for i in np.argsort(-bm_u.scores(q["question"]))]
            t3_lists: dict[str, list[float]] = collections.defaultdict(list)
            for rank, ci in enumerate(mus_ids[:400]):
                u = art2unit.get(chunks[int(ci)]["aid"])
                if u is not None and len(t3_lists[u]) < 3:
                    t3_lists[u].append(1.0 / (60.0 + rank))
            t3_scores = {u: sum(vals) for u, vals in t3_lists.items()}
            lm_order = sorted(t3_scores, key=lambda u: -t3_scores[u])

            ufused: dict[str, float] = collections.defaultdict(float)
            for r, u in enumerate(lb_order[:300]):
                ufused[u] += 1.0 / (60.0 + r)
            for r, u in enumerate(lm_order[:300]):
                ufused[u] += 1.0 / (60.0 + r)
            ranked_units = sorted(ufused, key=lambda u: -ufused[u])

            exp_nopin = expand_sessions(ranked_units, unit_members, 200, pin=None)
            exp_pin = expand_sessions(ranked_units, unit_members, 200, pin=genesis_pin)

            arm_arts = {
                "hybrid_rrf": rrf_arts,
                "musubi_ppr": mus_arts,
                "sess_no_pin": exp_nopin,
                "sess_pin": exp_pin,
                "sess_j2_nopin": quota_merge(exp_nopin, mus_arts, art_kind, 20, j=2),
                "sess_j2_pin": quota_merge(exp_pin, mus_arts, art_kind, 20, j=2),
                "sess_j3_pin": quota_merge(exp_pin, mus_arts, art_kind, 20, j=3),
            }
            for a, arts in arm_arts.items():
                m10 = H.score_question(q, arts[:10], art_text_raw)
                m20 = H.score_question(q, arts[:20], art_text_raw)
                m20m = H.score_question(q, arts[:20], art_text_map)
                c10[a][name].append(m10["cite_recall"])
                c20[a][name].append(m20["cite_recall"])
                if "coverage" in m10:
                    v10_raw[a][name].append(m10["coverage"])
                    v20_raw[a][name].append(m20["coverage"])
                    v20_map[a][name].append(m20m["coverage"])

        # M3: Gated Gyo v2 (s(q) = mc - 10 * 1[has_slot & g==0])
        Q_u = unans_embs[name]
        a_qs = [q["question"] for q in raw["answerable_questions"]]
        u_qs = [u if isinstance(u, str) else u["question"] for u in raw["unanswerable_questions"]]
        g_a, hs_a = R3.score_gyo_product(name, raw, employees, roles, a_qs)
        g_u, hs_u = R3.score_gyo_product(name, raw, employees, roles, u_qs)
        mc_a = (D @ Q.T).max(axis=0).astype(np.float64)
        mc_u = (D @ Q_u.T).max(axis=0).astype(np.float64)
        s_a = np.where(hs_a & (g_a < 0.5), mc_a - 10.0, mc_a)
        s_u = np.where(hs_u & (g_u < 0.5), mc_u - 10.0, mc_u)
        gyo_b_by_prod[name] = (s_a, s_u)
        mc_b_by_prod[name] = (mc_a, mc_u)

        other = test_names[(idx + 1) % len(test_names)]
        _, Q_o = embs[other]
        o_qs = [q["question"] for q in raws[other]["answerable_questions"]]
        g_o, hs_o = R3.score_gyo_product(name, raw, employees, roles, o_qs)
        mc_o = (D @ Q_o.T).max(axis=0).astype(np.float64)
        s_o = np.where(hs_o & (g_o < 0.5), mc_o - 10.0, mc_o)
        gyo_a_by_prod[name] = (s_a, s_o)
        mc_a_by_prod[name] = (mc_a, mc_o)

    print(f"=== ROUND 4: 24 HELD-OUT HERB PRODUCTS (648 REAL QUESTIONS, ZERO HELD-OUT TUNING) ===")
    print(f"Theoretical Oracle Ceiling cite@20 = {100*np.mean(oracle_c20):.2f}% | "
          f"M2 True-Name Pin cited by {pin_cited_hits}/{pin_cited_tot} ({100*pin_cited_hits/max(1,pin_cited_tot):.1f}%) held-out questions\n")

    print(f"{'Arm':<15} {'cite@10':>8} {'cite@20':>8} {'Δcite@20 vs Musubi [CI]':>26} {'cov@20(raw)':>12} {'cov@20(map)':>12} {'Δcov@20(map) [CI]':>24}")
    print("-" * 112)
    for a in arms:
        mc10 = 100 * sum(sum(v) for v in c10[a].values()) / sum(len(v) for v in c10[a].values())
        mc20 = 100 * sum(sum(v) for v in c20[a].values()) / sum(len(v) for v in c20[a].values())
        mv20r = 100 * sum(sum(v) for v in v20_raw[a].values()) / sum(len(v) for v in v20_raw[a].values())
        mv20m = 100 * sum(sum(v) for v in v20_map[a].values()) / sum(len(v) for v in v20_map[a].values())
        pc, lc, hc = R2.paired_product_bootstrap(c20[a], c20["musubi_ppr"], test_names)
        pv, lv, hv = R2.paired_product_bootstrap(v20_map[a], v20_map["musubi_ppr"], test_names)
        sc_c = f"{pc:+5.2f} [{lc:+5.2f}, {hc:+5.2f}]" if a != "musubi_ppr" else "       (baseline)       "
        sc_v = f"{pv:+5.2f} [{lv:+5.2f}, {hv:+5.2f}]" if a != "musubi_ppr" else "      (baseline)      "
        print(f"{a:<15} {mc10:8.2f} {mc20:8.2f} {sc_c:>26} {mv20r:12.2f} {mv20m:12.2f} {sc_v:>24}")

    # M2 pin ablation CI
    pp, lp, hp = R2.paired_product_bootstrap(c20["sess_pin"], c20["sess_no_pin"], test_names)
    print(f"\nM2 Pin Ablation (sess_pin vs sess_no_pin) Δcite@20: {pp:+.2f} pp [{lp:+.2f}, {hp:+.2f}]")

    # M3 Gated Gyo v2 OOD-A & OOD-B
    def pooled(prods, dmap):
        return R3.tie_aware_auroc(
            np.concatenate([dmap[x][0] for x in prods]),
            np.concatenate([dmap[x][1] for x in prods]),
        )

    b_gyo = pooled(test_names, gyo_b_by_prod)
    b_mc = pooled(test_names, mc_b_by_prod)
    a_gyo = pooled(test_names, gyo_a_by_prod)
    a_mc = pooled(test_names, mc_a_by_prod)
    print(f"\n=== M3 GATED GYO (s = mc - 10 * 1[has_slot & g==0]) ON 24 HELD-OUT PRODUCTS ===")
    print(f"OOD-B (570 in-product unans): Max-Cosine = {b_mc*100:.2f}% -> Gated Gyo = {b_gyo*100:.2f}% ({(b_gyo-b_mc)*100:+.2f} pp)")
    print(f"OOD-A (648 cross-product):    Max-Cosine = {a_mc*100:.2f}% -> Gated Gyo = {a_gyo*100:.2f}% ({(a_gyo-a_mc)*100:+.2f} pp)")
    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

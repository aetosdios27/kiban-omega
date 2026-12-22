#!/usr/bin/env python3
"""
HERB end-to-end answer evaluation with a LOCAL reader and LOCAL judge (no paid APIs).

Pipeline per question and arm (retrieval identical to run_herb.py, product-scoped):
  retrieve top-N chunks -> qwen2.5:3b answers from that context -> score.

Scoring follows HERB's evaluate.py as closely as a local setup allows:
  * person / url / pr / company: the official extraction prompts (answer_to_employee_ids / urls / prs /
    companies) run on the local model, then the official f1_score_sets with normalize();
    PR scores are also reported under "url" in the official aggregation, we keep them separate.
    A deterministic regex extraction F1 (eids, URLs, company names/CUST ids) is reported alongside,
    because a 3B extractor is itself noisy.
  * content: the official Likert 0-100 judge prompt, judged by the same local model.
  * unanswerable: the official unanswerability_eval prompt; score 1 when the answer is judged
    NOT to answer the question (i.e. the system correctly abstained).

Deviations from the paper (state these with any number from this script):
  * single-shot RAG with one fixed prompt, not the paper's ReAct agent with fallback;
  * qwen2.5:3b reader and judge instead of GPT-4-class models;
  * a stratified sample of held-out questions, not all 815+699;
  * every arm gets the product's customer directory (CUST id -> company) in the prompt, because
    artifacts only ever name customers by id.

Resumable: results append to --out as JSONL; finished (arm, product, qset, qi) keys are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_herb as H  # noqa: E402

MODEL = "qwen2.5:3b"
N_CHUNKS = 6
OPTS = {"temperature": 0, "num_ctx": 6144, "num_thread": 16, "seed": 0}

ANSWER_PROMPT = """You answer questions about the internal workspace of a software company: Slack messages, documents, meeting transcripts, meeting chats, shared URLs and pull requests about the product {product}.
Use only the context below. If the context does not contain the answer, say that you don't know.
Employees are identified by ids like eid_1234abcd; when asked about employees, answer with their ids. Customers are mentioned by ids like CUST-0001; use the customer directory to name their companies. Write links in full.

Customer directory:
{directory}

Context:
{context}

Question: {question}
Answer:"""


def chat(prompt: str, fmt: str | None = None) -> str:
    body = {"model": MODEL, "stream": False, "options": OPTS, "messages": [{"role": "user", "content": prompt}]}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(f"{H.OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())["message"]["content"]


def chat_json(prompt: str) -> dict:
    for _ in range(2):
        try:
            out = json.loads(chat(prompt, "json"))
            if isinstance(out, dict):
                return out
        except (json.JSONDecodeError, ValueError):
            pass
    return {}


# ---- official HERB evaluate.py prompts (verbatim text, local model)
def answer_to_prs(q, a):
    p = ("The following is a question and its answer. The answer may include reasoning and a final answer. Extract only the pull request links that directly answer the question—that is, the links that refer to the specific PRs being asked about."
         "\n#Instructions:\n"
         "- Ignore PR links mentioned in reasoning or intermediate steps."
         "- If the question asks which PRs were reverted, extract the original PRs that were reverted, not the PRs that reverted them."
         "- If no pull request links directly answer the question, {{'links': []}}."
         "\n\nQuestion: {question}\n\nAnswer: {content}\n\nRespond in json format: {{'links': ['list of links']}}").format(question=q, content=a)
    return chat_json(p).get("links") or []


def answer_to_urls(q, a):
    p = ("The following is a question and its answer. The answer may include reasoning and a final answer. Extract only the URLs that directly answer the question—ignore any links mentioned in the reasoning or intermediate steps. If no URLs are part of the final answer, return {{'links': []}}."
         "\n\nQuestion: {question}\n\nAnswer: {content}\n\nRespond in json format: {{'links': ['list of links']}}").format(question=q, content=a)
    return chat_json(p).get("links") or []


def answer_to_companies(q, a):
    p = ("The following is a question and its answer. The answer may include reasoning and a final answer. Extract only the company names that directly answer the question—ignore any names mentioned in the reasoning or intermediate steps. If no company names are part of the final answer, return {{'names': []}}."
         "\n\nQuestion: {question}\n\nAnswer: {content}\n\nRespond in JSON format: {{'names': ['list of company names']}}").format(question=q, content=a)
    return chat_json(p).get("names") or []


def answer_to_employee_ids(q, a):
    p = ("The following is a question and its answer. The answer may include reasoning and a final answer. Extract only the employee IDs that directly answer the question—ignore any IDs mentioned in the reasoning or intermediate steps. If no employee IDs are part of the final answer, return {{'ids': []}}."
         "\n\nQuestion: {question}\n\nAnswer: {content}\n\nRespond in json format: {{'ids': ['list of employee IDs']}}").format(question=q, content=a)
    return chat_json(p).get("ids") or []


def likert(q, ref, cand) -> float:
    p = ("You are an expert evaluator. Given a question, a reference answer, "
         "and a candidate answer, your task is to evaluate how well the candidate "
         "answer aligns with the reference.\n\nFor your evaluation:"
         "\nFocus on accuracy, completeness, and relevance."
         "\nIf the candidate includes extra information, check if it's correct and appropriate."
         "\nIf it omits key points from the reference, mention that."
         "\nQuestion: {question}\nReference Answer: {reference}\nCandidate Answer: {candidate}"
         "\nRespond in json format: {{'score': 'Your overall rating between 0-100', "
         "'reason': 'a brief justification'}}'.").format(question=q, reference=ref, candidate=cand)
    m = re.search(r"\d+(?:\.\d+)?", str(chat_json(p).get("score", "0")))
    return min(100.0, float(m.group())) if m else 0.0


def answered(q, a) -> bool:
    p = """Given a question and its corresponding answer, determine whether the answer provides sufficient information to fully or even partially respond to the question.

- Reply "Yes" if the answer directly addresses the question, either fully or partially, using information relevant to the question.
- Reply "No" if the answer does not address the question due to missing, vague, or insufficient information — even if it explicitly states that the information is not available.

Question: Which products were affected by the bug in March?
Answer:  The context does not provide the specific information required to determine the products.
Output: No

Question: Find all authors and reviewers of the PRD?
Answer: John authored the PRD
Output: Yes

Question: Find all authors and reviewers of the PRD?
Answer: John authored the PRD. Yuan and Jessica reviewed the PRD.
Output: Yes
"""
    p += f'\n\nQuestion: {q}\n\nAnswer: {a}\n\nRespond using the below json format:\n{{"done": "yes/no", "reason": "justification for the decision"}}'
    return str(chat_json(p).get("done", "yes")).lower() != "no"


def normalize(answer: str) -> str:  # official
    import string
    t = answer.lower()
    t = "".join(ch for ch in t if ch not in set(string.punctuation))
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def f1_score_sets(y_true, y_pred) -> float:  # official
    t = {normalize(str(e)) for e in y_true}
    p = {normalize(str(e)) for e in y_pred}
    tp = len(t & p)
    fp, fn = len(p - t), len(t - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def regex_extract(qtype: str, a: str, companies: list[str]) -> list[str]:
    if qtype == "person":
        return H.EID.findall(a)
    if qtype in ("url", "pr"):
        return [u.rstrip(".,;:") for u in H.URL.findall(a)]
    if qtype == "company":
        low = a.lower()
        names = {c for c in companies if re.search(rf"\b{re.escape(c.lower())}\b", low)}
        names |= {H.CUST_COMPANY[c] for c in H.CUST.findall(a) if c in H.CUST_COMPANY}
        return sorted(names)
    return []


ABSTAIN = re.compile(r"\b(i don'?t know|do not know|does not (contain|provide|mention|include|specify)|"
                     r"doesn'?t (contain|provide|mention)|no information|not (enough|sufficient) information|"
                     r"(is|are) not (mentioned|provided|available))\b", re.I)


# ---- sampling
QUOTA = {"person": 20, "pr": 20, "company": 20, "url": 10, "content": 20, "unans": 20}


def sample(products: dict, names: list[str], seed: int, scale: float):
    pool = {t: [] for t in QUOTA}
    for name in names:
        for qi, q in enumerate(products[name]["questions"]):
            pool[q["type"]].append((name, "ans", qi))
        for qi, _ in enumerate(products[name]["unanswerable"]):
            pool["unans"].append((name, "unans", qi))
    rng = random.Random(seed)
    out = []
    for t, n in QUOTA.items():
        items = sorted(pool[t])
        rng.shuffle(items)
        out += items[: max(1, round(n * scale))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="kiban,hybrid")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply per-type quotas")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(H.REPO / "target" / "herb_answers.jsonl"))
    args = ap.parse_args()
    arms = args.arms.split(",")

    products, _employees, companies = H.load()
    names = sorted(products)
    held_out = names[H.DEV_PRODUCTS:]
    picks = sample(products, held_out, args.seed, args.scale)
    embs = H.embeddings(products, build=False)
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done.add((r["arm"], r["product"], r["qset"], r["qi"]))
    print(f"{len(picks)} questions x {len(arms)} arms, {len(done)} already done", flush=True)

    by_prod: dict[str, list] = {}
    for name, qset, qi in picks:
        by_prod.setdefault(name, []).append((qset, qi))

    t0 = time.time()
    n_done = 0
    for name in sorted(by_prod):
        p = products[name]
        D, Q = embs[name]
        todo = [(qs, qi) for qs, qi in by_prod[name] if any((a, name, qs, qi) not in done for a in arms)]
        if not todo:
            continue
        bm25 = H.BM25([c["text"] for c in p["chunks"]])
        kdir = tempfile.TemporaryDirectory(prefix=f"herb_ans_{name}_", dir=str(H.REPO / "target"))
        kdb, mid2chunk = H.build_kiban(p, D, kdir.name) if "kiban" in arms else (None, {})
        unans_q = [q if isinstance(q, str) else q["question"] for q in p["unanswerable"]]
        U = H.embed(unans_q, "search_query: ") if any(qs == "unans" for qs, _ in todo) else None
        directory = "\n".join(f"{c}: {H.CUST_COMPANY.get(c, '?')}" for c in p["customers"]) or "(none)"
        for qset, qi in todo:
            q = p["questions"][qi] if qset == "ans" else {"question": unans_q[qi]}
            qv = Q[qi] if qset == "ans" else U[qi]
            qtype = q.get("type", "unans") if qset == "ans" else "unans"
            cache: dict[tuple, str] = {}
            for arm in arms:
                if (arm, name, qset, qi) in done:
                    continue
                if arm == "kiban":
                    order = H.rank_kiban(kdb, mid2chunk, qv, q["question"], 64)
                elif arm == "hybrid":
                    order = H.rank_hybrid(D, qv, q["question"], bm25)
                else:
                    order = H.rank_vector(D, qv, 64)
                top = [int(c) for c in order[:N_CHUNKS]]
                ctx = "\n\n".join(f"[{i + 1}] {p['chunks'][c]['text']}" for i, c in enumerate(top))
                t1 = time.time()
                key = tuple(top)
                if key in cache:  # identical context at temperature 0 -> identical answer
                    ans = cache[key]
                else:
                    ans = chat(ANSWER_PROMPT.format(product=name, directory=directory, context=ctx, question=q["question"]))
                    cache[key] = ans
                rec = {"arm": arm, "product": name, "qset": qset, "qi": qi, "type": qtype, "split": "test",
                       "question": q["question"], "answer": ans, "chunks": top}
                if qtype == "unans":
                    rec["abstain"] = 0.0 if answered(q["question"], ans) else 1.0
                    rec["abstain_regex"] = 1.0 if ABSTAIN.search(ans) else 0.0
                elif qtype == "content":
                    rec["likert"] = likert(q["question"], q["ground_truth"], ans)
                else:
                    gt = q["ground_truth"]
                    ext = {"person": answer_to_employee_ids, "url": answer_to_urls,
                           "pr": answer_to_prs, "company": answer_to_companies}[qtype]
                    pred = ext(q["question"], ans)
                    rec["extracted"] = pred
                    rec["f1"] = f1_score_sets(gt, pred)
                    rec["f1_regex"] = f1_score_sets(gt, regex_extract(qtype, ans, companies))
                    blob = H.norm("\n".join(p["chunks"][c]["text"] for c in top))
                    rec["ctx_coverage"] = sum(H.item_in(g, qtype, blob) for g in gt) / len(gt)
                rec["secs"] = round(time.time() - t1, 1)
                with out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                n_done += 1
                el = time.time() - t0
                print(f"  {name} {qset}#{qi} {qtype:<8} {arm:<6} {rec['secs']:6.1f}s  "
                      f"{ {k: rec[k] for k in ('f1', 'f1_regex', 'likert', 'abstain') if k in rec} }  "
                      f"[{n_done} in {el / 60:.0f}m]", flush=True)
        if kdb is not None:
            kdb.close()
        kdir.cleanup()
    print("done", flush=True)


if __name__ == "__main__":
    main()

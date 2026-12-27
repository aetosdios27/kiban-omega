"""Evaluate retrieval on the first turn of a fresh stdio MCP client."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import tiktoken

from common import BINDINGS, ROOT, call, connect, host, percentiles, request

# Key, follow-up task, current memory, earlier memory if a decision changed.
# The first six track 62ab875, 3a04184, 28e76e7, b09adf2, 8234e42 and 3a04184.
CASES = [
    (
        "ci.profile",
        "Which cargo test flags reproduce the Linux release checks?",
        "Omega CI runs workspace tests with the ci-release profile and reserves release LTO for benchmarks.",
        "Omega CI runs cargo test --release --workspace with release LTO for Linux checks.",
    ),
    (
        "release.arm",
        "Where should I build the Apple silicon wheel?",
        "Build the release wheel for aarch64-apple-darwin on macos-15.",
        "Build the release wheel for aarch64-apple-darwin on macos-latest.",
    ),
    (
        "ci.docs",
        "Why did my README pull request have no checks?",
        "Omega CI skips a pull request that only touches Markdown, docs or assets.",
        "Omega CI runs on every pull request, including README edits.",
    ),
    (
        "mcp.lock",
        "Can another MCP session read during an Ollama request?",
        "The shared MCP host releases the store lock during Ollama calls. Other sessions can read.",
        "The shared MCP host holds the store lock through the whole request, including Ollama calls.",
    ),
    (
        "omega.context",
        "How do I avoid a session cache rebuild after a write?",
        "Omega indexes a memory together with its context to preserve session and abstention caches.",
        "Omega attaches context after indexing a memory and invalidates the session cache.",
    ),
    (
        "release.cancel",
        "Do we need to cancel a previous manual release build ourselves?",
        "The release workflow cancels older runs on the same ref except tag builds.",
        "The release workflow leaves older manual builds running on the same ref.",
    ),
    (
        "omega.live",
        "Can I compile in the directory the running memory server uses?",
        "Make a fresh worktree before building. The live memory server has the original library loaded.",
    ),
    (
        "omega.timing",
        "My concurrency test sleeps briefly and flakes on Mac. What should change?",
        "Use a channel or a paused backend to order test events. The guard rejects short time limits.",
    ),
    (
        "omega.search",
        "How should I order inputs before measuring vector recall?",
        "Measure vector recall on both mixed and topic sorted inputs before changing a search constant.",
    ),
    (
        "omega.wheel",
        "The Python module imports but cannot find its native library. What do I build?",
        "Build kiban-omega-ffi and point KIBAN_OMEGA_LIB at the shared library for checkout tests.",
    ),
    (
        "pocket.disk",
        "Can we undo the first cold_on_disk migration?",
        "Pocket L0 moves the ordered index to disk on first cold_on_disk open. The conversion is one way.",
    ),
    (
        "pocket.delete",
        "Can a deleted hot key reappear in a cold scan?",
        "A Pocket tombstone hides the cold value on lookups and scans until the deletion drains.",
    ),
    (
        "pocket.platform",
        "Will Pocket run on the ARM Mac builder?",
        "The kiban-pocket engine requires x86-64 Linux with AVX2 and CMPXCHG16B.",
    ),
    (
        "pocket.sync",
        "When may a Pocket session acknowledge a durable write?",
        "Pocket writes become visible immediately. Wait for sync or wait_durable before promising durability.",
    ),
    (
        "pocket.memory",
        "Would putting the hot tier in front speed up cognitive calls?",
        "Pocket L0 handles ordered keys. Cognitive memories bypass the hot tier.",
    ),
    (
        "mcp.isolation",
        "How can a Gemini session see a fact remembered by Claude?",
        "MCP sessions must share the same directory and agent_id. Different agents have isolated memory.",
    ),
    (
        "mcp.model",
        "Can I send a custom embedding if the server already uses Ollama?",
        "Omit the embedding argument when the MCP server has an embedding model configured.",
    ),
    (
        "mcp.retry",
        "Can we resend remember if the connection drops after the host read it?",
        "A lost MCP reply leaves the write uncertain. Only a stopping response guarantees it was skipped.",
    ),
    (
        "eval.offline",
        "How do I run LongMemEval without fetching a model?",
        "Use cargo run --release --manifest-path tools/longmemeval/Cargo.toml for the deterministic offline evaluation.",
    ),
    (
        "eval.live",
        "Which two models do I pull for live LongMemEval QA?",
        "The documented live LongMemEval command uses qwen3:4b for answers and nomic-embed-text for embeddings.",
    ),
]
DOCS = [
    "AGENTS.md",
    "docs/pocket-l0.md",
    "crates/kiban-pocket/README.md",
    "bindings/python/README.md",
    "tools/longmemeval/README.md",
    "docs/release-check.md",
]


def turn(path, query):
    env = dict(
        os.environ,
        PYTHONPATH=str(BINDINGS),
        KIBAN_OMEGA_DIR=str(path),
        KIBAN_OMEGA_EMBED_MODEL="",
    )
    init = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "provider-b", "version": "1"},
        },
    }
    ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    start = time.perf_counter()
    wire = (
        json.dumps(init).encode()
        + b"\n"
        + json.dumps(ready).encode()
        + b"\n"
        + request("search", query=query, k=10)
    )
    output = subprocess.run(
        [sys.executable, "-m", "kiban_omega_mcp"],
        env=env,
        input=wire,
        capture_output=True,
        timeout=60,
        check=True,
    )
    hello, reply = map(json.loads, output.stdout.splitlines())
    if "result" not in hello or reply["result"].get("isError"):
        raise RuntimeError((hello, reply))
    hits = json.loads(reply["result"]["content"][0]["text"])["hits"]
    if len(hits) != 10:
        raise RuntimeError(f"expected ten hits, got {hits}")
    context = "\n".join(h["content"] for h in hits[:5])
    return hits, context, round((time.perf_counter() - start) * 1000, 3)


def run(path, rounds):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    docs = [(ROOT / p).read_text() for p in DOCS]
    # Include the original paragraphs as distractors, even where they give
    # the same advice. Only the provider's exact note earns credit.
    paragraphs = [
        p.strip() for doc in docs for p in doc.split("\n\n") if len(p.strip()) >= 80
    ]
    history = [
        (key, text) for key, _, current, *prior in CASES for text in [*prior, current]
    ]
    transcript = "\n".join(t for _, t in history)
    full = "\n\n".join([*docs, transcript])
    with host(path):
        current_ids, old_ids = {}, {}
        with connect(path) as a:
            for text in paragraphs:
                call(a, "remember", content=text)
            for key, text in history:
                if key in current_ids:
                    old_ids[key] = current_ids[key]
                current_ids[key] = call(a, "remember", content=text, fact_key=key)[
                    "memory_id"
                ]
                if key in old_ids:
                    flags = {
                        row["memory_id"]: row["superseded"]
                        for row in call(a, "recent", k=2)["entries"]
                    }
                    if not flags[old_ids[key]] or flags[current_ids[key]]:
                        raise RuntimeError(f"wrong version flags: {key}")
        for r in range(rounds):
            scores = {}
            for key, query, current, *_ in CASES:
                hits, context, ms = turn(path, query)
                rank = next(
                    (
                        i
                        for i, h in enumerate(hits, 1)
                        if h["memory_id"] == current_ids[key]
                        and h["content"] == current
                        and not h["superseded"]
                    ),
                    None,
                )
                stale = any(h["memory_id"] == old_ids.get(key) for h in hits)
                scores[key] = {
                    "rank": rank,
                    "stale": stale,
                    "tokens": len(tokenizer.encode_ordinary(context)),
                    "ms": ms,
                }
            print(
                json.dumps(
                    {
                        "round": r + 1,
                        "distractors": len(paragraphs),
                        "at5": sum((v["rank"] or 11) <= 5 for v in scores.values()),
                        "at10": sum(bool(v["rank"]) for v in scores.values()),
                        "reversals": sum(
                            bool(scores[k]["rank"]) and not scores[k]["stale"]
                            for k in old_ids
                        ),
                        "decisions": len(old_ids),
                        "tasks": len(scores),
                        "transcript_tokens": len(tokenizer.encode_ordinary(transcript)),
                        "full_tokens": len(tokenizer.encode_ordinary(full)),
                        "top5_tokens": sum(v["tokens"] for v in scores.values()),
                        "turn_ms": percentiles([v["ms"] for v in scores.values()]),
                        "scores": scores,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.home()) as directory:
        run(Path(directory), args.rounds)

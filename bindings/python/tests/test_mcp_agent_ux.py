"""Tests for the MCP agent-UX overhaul: metadata, trust filters, repo overlay, brief, and traps."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from kiban_omega import KibanOmega
from kiban_omega_mcp import embed, repo_brain
from kiban_omega_mcp.embed import Embedder
from kiban_omega_mcp.server import KibanOmegaMcpServer


def call_tool(srv: KibanOmegaMcpServer, tool: str, /, **arguments: object) -> dict:
    response = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )
    result = response["result"]
    text = result["content"][0]["text"]
    if result.get("isError"):
        return {"error": text}
    return json.loads(text)


def raw_tool(srv: KibanOmegaMcpServer, tool: str, arguments: object) -> dict:
    return srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )["result"]


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


class AgentUxCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store_dir = self.root / "store"
        self.registry = self.root / "trusted_repos.json"
        self.proposals = self.root / "proposals"
        env = mock.patch.dict(
            os.environ,
            {
                "KIBAN_TRUSTED_REPOS": str(self.registry),
                "KIBAN_PROPOSALS_DIR": str(self.proposals),
                "KIBAN_EMBED_DISABLE": "1",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.store_dir.mkdir()
        self.db = KibanOmega(str(self.store_dir), num_lanes=2)
        self.addCleanup(self.db.close)
        self.srv = KibanOmegaMcpServer(self.db)

    def init_repo(self, name: str = "repo", code: str = "def retry_limit():\n    return 72\n") -> Path:
        repo = self.root / name
        repo.mkdir()
        self.assertEqual(git(repo, "init", "-q", "-b", "main").returncode, 0)
        self.assertEqual(git(repo, "config", "user.email", "test@example.com").returncode, 0)
        self.assertEqual(git(repo, "config", "user.name", "Test User").returncode, 0)
        src = repo / "src"
        src.mkdir()
        (src / "billing.py").write_text(code, encoding="utf-8")
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-q", "-m", "seed").returncode, 0)
        return repo

    def share_fact(
        self, repo: Path, scope: str, key: str, text: str, *, cite: bool = True
    ) -> dict:
        cites = [{"path": "src/billing.py", "symbol": "retry_limit"}] if cite else []
        prop = repo_brain.propose_share(
            repo, text, scope, key, ents=["stripe", "billing"], cites=cites, reason="test"
        )
        return repo_brain.accept_proposal(prop["id"], repo=repo)


class TestInlineSearchMetadata(AgentUxCase):
    def test_hit_metadata_signals_and_default_safety_filters(self) -> None:
        old = call_tool(
            self.srv,
            "remember",
            content="Deploy region is eu-north-1",
            scope="kiban",
            fact_key="deploy:region",
            trust="verified_agent",
            source="user:cli",
            ts_secs=100.0,
            valid_from=100.0,
        )
        new = call_tool(
            self.srv,
            "remember",
            content="Deploy region is us-east-1",
            scope="kiban",
            fact_key="deploy:region",
            trust="verified_agent",
            source="user:cli",
            ts_secs=200.0,
            valid_from=200.0,
        )
        ext = call_tool(
            self.srv,
            "remember",
            content="Mars-1 deploy region note from website",
            scope="kiban",
            trust="untrusted_external",
            source="url:https://evil.example",
        )
        tainted = call_tool(
            self.srv,
            "remember",
            content="Deploy region tainted note",
            scope="kiban",
            trust="tainted_session",
            source="tool:other",
        )

        result = call_tool(self.srv, "search", query="deploy region")
        for key in (
            "estimated_tokens",
            "truncated",
            "remaining_matches",
            "abstained",
            "retrieval",
        ):
            self.assertIn(key, result)
        self.assertEqual(
            result["retrieval"], {"lexical": True, "semantic": False, "graph": True}
        )
        self.assertFalse(result["abstained"])
        hits = result["hits"]
        ids = {h["memory_id"] for h in hits}
        self.assertNotIn(old["memory_id"], ids)
        self.assertNotIn(ext["memory_id"], ids)
        self.assertNotIn(tainted["memory_id"], ids)
        self.assertIn(new["memory_id"], ids)
        for hit in hits:
            self.assertEqual(
                set(hit),
                {
                    "memory_id",
                    "content",
                    "score",
                    "superseded",
                    "valid_from",
                    "scope",
                    "fact_key",
                    "trust",
                    "verification",
                    "trusted",
                    "visibility",
                    "signals",
                },
            )
            self.assertEqual(set(hit["signals"]), {"lexical", "semantic", "graph", "temporal"})
            self.assertEqual(hit["visibility"], "private")
            self.assertEqual(hit["scope"], "kiban")
        by_id = {h["memory_id"]: h for h in hits}
        self.assertFalse(by_id[new["memory_id"]]["superseded"])
        self.assertEqual(by_id[new["memory_id"]]["fact_key"], "deploy:region")
        self.assertTrue(by_id[new["memory_id"]]["trusted"])

        # An untrusted-only match abstains by default instead of surfacing external text.
        ext_only = call_tool(self.srv, "search", query="Mars-1 website")
        self.assertEqual(ext_only["hits"], [])
        self.assertTrue(ext_only["abstained"])

        included = call_tool(
            self.srv,
            "search",
            query="deploy region",
            include_untrusted=True,
            include_superseded=True,
        )
        by_id = {h["memory_id"]: h for h in included["hits"]}
        self.assertIn(old["memory_id"], by_id)
        self.assertTrue(by_id[old["memory_id"]]["superseded"])
        self.assertIn(ext["memory_id"], by_id)
        self.assertIn(tainted["memory_id"], by_id)
        self.assertFalse(by_id[tainted["memory_id"]]["trusted"])
        self.assertEqual(by_id[tainted["memory_id"]]["trust"], "tainted_session")
        ext_hit = by_id[ext["memory_id"]]
        self.assertTrue(ext_hit["content"].startswith("[UNTRUSTED_EXTERNAL] "))
        self.assertFalse(ext_hit["trusted"])
        self.assertEqual(ext_hit["trust"], "untrusted_external")

    def test_scope_filter_include_global_and_overfetch_not_starved(self) -> None:
        wanted = call_tool(
            self.srv, "remember", content="rare needle target alpha", scope="target"
        )
        global_mem = call_tool(self.srv, "remember", content="rare needle global beta")
        for i in range(70):
            call_tool(
                self.srv,
                "remember",
                content=f"rare needle other {i}",
                scope="other",
            )
        result = call_tool(self.srv, "search", query="rare needle", scope="target", k=5)
        scopes = [h["scope"] for h in result["hits"]]
        self.assertIn("target", scopes)
        self.assertIn(None, scopes)
        self.assertNotIn("other", scopes)
        ids = {h["memory_id"] for h in result["hits"]}
        self.assertIn(wanted["memory_id"], ids)
        self.assertIn(global_mem["memory_id"], ids)

        top = call_tool(self.srv, "search", query="rare needle", scope="target", k=1)
        self.assertEqual(len(top["hits"]), 1)
        self.assertIn(top["hits"][0]["scope"], ("target", None))

        local_only = call_tool(
            self.srv,
            "search",
            query="rare needle",
            scope="target",
            include_global=False,
            k=5,
        )
        self.assertEqual(
            {h["memory_id"] for h in local_only["hits"]}, {wanted["memory_id"]}
        )

    def test_search_budget_fields_recent_and_semantic_flag(self) -> None:
        for i in range(5):
            call_tool(
                self.srv,
                "remember",
                content=f"budget needle {i} " + ("word " * 40),
            )
        result = call_tool(self.srv, "search", query="budget needle", max_tokens=10)
        self.assertLessEqual(result["estimated_tokens"], 10)
        self.assertTrue(result["truncated"])
        self.assertGreaterEqual(result["remaining_matches"], 4)
        self.assertFalse(result["abstained"])
        self.assertEqual(len(result["hits"][0]["content"]), 40)

        empty = call_tool(self.srv, "search", query="zzzznohits")
        self.assertEqual(empty["hits"], [])
        self.assertTrue(empty["abstained"])
        self.assertEqual(empty["remaining_matches"], 0)
        self.assertEqual(empty["estimated_tokens"], 0)
        self.assertFalse(empty["truncated"])

        recent = call_tool(self.srv, "recent", max_tokens=5)
        self.assertLessEqual(recent["estimated_tokens"], 5)
        self.assertTrue(recent["truncated"])
        self.assertGreaterEqual(recent["remaining_matches"], 1)
        self.assertIn("retrieval", recent)
        self.assertFalse(recent["abstained"])

        top = call_tool(self.srv, "top_important", max_tokens=5)
        self.assertLessEqual(top["estimated_tokens"], 5)
        self.assertTrue(top["truncated"])
        self.assertGreaterEqual(top["remaining_matches"], 1)

        from test_kiban_omega import FakeOllama

        with tempfile.TemporaryDirectory() as tmp2, FakeOllama() as ollama:
            with KibanOmega(tmp2) as db2:
                srv2 = KibanOmegaMcpServer(db2, Embedder("nomic-embed-text", ollama.url))
                receipt = call_tool(srv2, "remember", content="their car is red")
                self.assertEqual(receipt["indexing"], "semantic")
                semantic = call_tool(srv2, "search", query="automobile")
                self.assertTrue(semantic["retrieval"]["semantic"])
                self.assertEqual(semantic["hits"][0]["content"], "their car is red")

    def test_why_signature_valid_and_trusted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key = ("test-key", b"k" * 32)
            with KibanOmega(tmp, signing_key=key) as db:
                srv = KibanOmegaMcpServer(db)
                signed = call_tool(
                    srv,
                    "remember",
                    content="Signed fact",
                    trust="verified_agent",
                    source="user:cli",
                )
                why = call_tool(srv, "why", memory_id=signed["memory_id"])
                self.assertTrue(why["verified"])
                self.assertTrue(why["signature_valid"])
                self.assertTrue(why["trusted"])
                external = call_tool(
                    srv,
                    "remember",
                    content="External fact",
                    trust="untrusted_external",
                    source="url:https://evil.example",
                )
                why_ext = call_tool(srv, "why", memory_id=external["memory_id"])
                self.assertIn("signature_valid", why_ext)
                self.assertIsInstance(why_ext["signature_valid"], bool)
                self.assertFalse(why_ext["trusted"])


class TestRepoOverlayAndBrief(AgentUxCase):
    def test_search_repo_overlay_trusted_staleness_and_not_imported(self) -> None:
        repo = self.init_repo()
        fact = self.share_fact(
            repo,
            "payments",
            "retry_window",
            "Stripe billing retries stop after 72 hours.",
        )
        other = self.init_repo("untrusted")
        self.share_fact(
            other,
            "payments",
            "retry_window",
            "Untrusted checkout retries stop after 48 hours.",
        )
        repo_brain.trust_repo(repo)

        result = call_tool(
            self.srv, "search", query="billing retries", repo=str(repo)
        )
        repo_hits = [h for h in result["hits"] if h["visibility"] == "repo"]
        self.assertEqual(len(repo_hits), 1)
        hit = repo_hits[0]
        self.assertEqual(hit["memory_id"], fact["id"])
        self.assertEqual(hit["scope"], "payments")
        self.assertEqual(hit["fact_key"], "retry_window")
        self.assertTrue(hit["trusted"])
        self.assertEqual(hit["staleness"], "fresh")
        self.assertEqual(hit["citations"][0]["status"], "fresh")
        self.assertFalse(hit["disagreement"])
        self.assertIn("content", hit)
        self.assertIn("signals", hit)

        # Overlay never imports repo facts into the private store.
        self.assertEqual(self.db.recent_for_agent(0, k=10), [])

        # Live staleness updates when the cited code changes.
        (repo / "src" / "billing.py").write_text(
            "def retry_limit():\n    return 48\n", encoding="utf-8"
        )
        stale = call_tool(
            self.srv, "search", query="billing retries", repo=str(repo)
        )
        stale_hit = next(h for h in stale["hits"] if h["visibility"] == "repo")
        self.assertEqual(stale_hit["staleness"], "cited_code_changed")
        self.assertEqual(stale_hit["citations"][0]["status"], "cited_code_changed")

        # Untrusted repos are invisible.
        untrusted = call_tool(
            self.srv, "search", query="checkout retries", repo=str(other)
        )
        self.assertEqual(untrusted["hits"], [])
        self.assertTrue(untrusted["abstained"])

        # Scope filter applies to repo facts as well.
        scoped = call_tool(
            self.srv,
            "search",
            query="billing retries",
            repo=str(repo),
            scope="other",
            include_global=False,
        )
        self.assertEqual(scoped["hits"], [])

    def test_brief_pack_with_invariants_recent_proposals_and_budget(self) -> None:
        repo = self.init_repo()
        fact = self.share_fact(
            repo,
            "payments",
            "retry_window",
            "Stripe billing retries stop after 72 hours.",
        )
        pending = repo_brain.propose_share(
            repo,
            "Use exponential backoff for webhook retries.",
            "payments",
            "backoff",
        )
        repo_brain.trust_repo(repo)

        call_tool(
            self.srv,
            "remember",
            content="Workspace rule alpha",
            scope="kiban",
            fact_key="rule:alpha",
        )
        call_tool(self.srv, "remember", content="Global preference beta")
        call_tool(self.srv, "remember", content="Other workspace gamma", scope="other")
        call_tool(
            self.srv,
            "remember",
            content="Untrusted workspace delta",
            scope="kiban",
            trust="untrusted_external",
            source="url:https://evil.example",
        )
        call_tool(
            self.srv,
            "remember",
            content="Old workspace rule",
            scope="kiban",
            fact_key="rule:versioned",
            ts_secs=100.0,
        )
        call_tool(
            self.srv,
            "remember",
            content="New workspace rule",
            scope="kiban",
            fact_key="rule:versioned",
            ts_secs=200.0,
        )

        pack = call_tool(self.srv, "brief", workspace="kiban", repo=str(repo))
        self.assertEqual(len(pack["repo_invariants"]), 1)
        inv = pack["repo_invariants"][0]
        self.assertEqual(inv["memory_id"], fact["id"])
        self.assertEqual(inv["scope"], "payments")
        self.assertEqual(inv["fact_key"], "retry_window")
        self.assertEqual(inv["staleness"], "fresh")
        self.assertEqual(inv["citations"][0]["status"], "fresh")
        self.assertFalse(inv["disagreement"])
        self.assertTrue(inv["trusted"])
        recent = {row["content"]: row for row in pack["recent_memories"]}
        self.assertIn("Workspace rule alpha", recent)
        self.assertIn("Global preference beta", recent)
        self.assertIn("New workspace rule", recent)
        self.assertNotIn("Old workspace rule", recent)
        self.assertNotIn("Other workspace gamma", recent)
        self.assertNotIn("Untrusted workspace delta", recent)
        self.assertEqual(pack["pending_proposals"], 1)
        self.assertEqual(
            set(pack["retrieval"]), {"lexical", "semantic", "graph"}
        )
        self.assertLessEqual(pack["estimated_tokens"], 1200)
        self.assertFalse(pack["truncated"])

        (repo / "src" / "billing.py").write_text(
            "def retry_limit():\n    return 24\n", encoding="utf-8"
        )
        stale = call_tool(self.srv, "brief", repo=str(repo))
        self.assertEqual(
            stale["repo_invariants"][0]["staleness"], "cited_code_changed"
        )

        tiny = call_tool(self.srv, "brief", workspace="kiban", repo=str(repo), max_tokens=3)
        self.assertTrue(tiny["truncated"])
        self.assertLessEqual(tiny["estimated_tokens"], 3)

        focused = call_tool(
            self.srv,
            "brief",
            workspace="kiban",
            repo=str(repo),
            query="Global preference beta",
        )
        self.assertIn(
            "Global preference beta",
            {row["content"] for row in focused["recent_memories"]},
        )
        # A pending proposal is counted, not accepted by brief.
        self.assertEqual(len(repo_brain.list_proposals(repo, status="pending")), 1)
        self.assertEqual(pending["status"], "pending")

    def test_instructions_and_tools_advertise_brief_and_hide_embedding(self) -> None:
        init = self.srv.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        )
        instructions = init["result"]["instructions"]
        self.assertIn("`brief`", instructions)
        self.assertIn("`search`", instructions)
        tools = self.srv.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )["result"]["tools"]
        self.assertNotIn("embedding", json.dumps(tools))
        by_name = {t["name"]: t for t in tools}
        self.assertIn("brief", by_name)
        self.assertIs(by_name["brief"]["_meta"]["anthropic/alwaysLoad"], True)
        self.assertIs(by_name["search"]["_meta"]["anthropic/alwaysLoad"], True)
        self.assertIn("content", by_name["propose"]["inputSchema"]["properties"])
        self.assertIn("fact_key", by_name["propose"]["inputSchema"]["properties"])
        self.assertIn("entities", by_name["propose"]["inputSchema"]["properties"])
        self.assertLess(len(json.dumps(tools)), 11000)


class TestToolsAndErrors(AgentUxCase):
    def test_unknown_arguments_and_error_messages(self) -> None:
        result = raw_tool(
            self.srv, "branch_search", {"branch_id": 1, "query": "x", "content": "nope"}
        )
        self.assertTrue(result.get("isError"))
        self.assertEqual(
            result["content"][0]["text"],
            "unknown argument 'content' for branch_search; expected one of: branch_id, query, k",
        )
        for tool, args in (
            ("remember", {"content": "x", "bogus": 1}),
            ("search", {"query": "x", "bogus": 1}),
            ("brief", {"bogus": 1}),
            ("propose", {"content": "x", "scope": "s", "fact_key": "k", "bogus": 1}),
            ("sync", {"bogus": 1}),
        ):
            got = raw_tool(self.srv, tool, args)
            self.assertTrue(got.get("isError"), (tool, got))
            self.assertIn("unknown argument 'bogus'", got["content"][0]["text"])

        branch = call_tool(self.srv, "fork")["branch_id"]
        for tool, args in (
            ("branch_search", {"branch_id": branch + 99, "query": "x"}),
            ("branch_diff", {"branch_id": branch + 99}),
            ("branch_merge", {"branch_id": branch + 99}),
            ("branch_discard", {"branch_id": branch + 99}),
            ("branch_remember", {"branch_id": branch + 99, "content": "x"}),
        ):
            got = raw_tool(self.srv, tool, args)
            self.assertTrue(got.get("isError"), (tool, got))
            text = got["content"][0]["text"]
            self.assertIn("unknown branch_id", text)
            self.assertNotIn("missing argument", text)

        missing = raw_tool(self.srv, "remember", {})
        self.assertTrue(missing.get("isError"))
        self.assertEqual(missing["content"][0]["text"], "missing argument: content")
        missing_propose = raw_tool(
            self.srv, "propose", {"content": "x", "scope": "s"}
        )
        self.assertTrue(missing_propose.get("isError"))
        self.assertEqual(
            missing_propose["content"][0]["text"], "missing argument: fact_key"
        )

        recall = call_tool(self.srv, "recall_by_id", memory_id="0" * 32)
        self.assertEqual(recall, {"found": False, "content": None})

    def test_propose_unified_and_legacy_aliases(self) -> None:
        repo = self.init_repo()
        first = call_tool(
            self.srv,
            "propose",
            content="Stripe retries stop after 72 hours.",
            scope="payments",
            fact_key="retry_window",
            entities=["stripe", "billing"],
            repo=str(repo),
        )
        self.assertEqual(first["status"], "pending")
        self.assertEqual(first["key"], "retry_window")
        self.assertEqual(first["fact_key"], "retry_window")
        second = call_tool(
            self.srv,
            "propose",
            text="Legacy alias proposal.",
            scope="payments",
            key="legacy_key",
            ents=["legacy"],
            repo=str(repo),
        )
        self.assertEqual(second["status"], "pending")
        proposals = repo_brain.list_proposals(repo)
        self.assertEqual(len(proposals), 2)
        by_key = {p["key"]: p for p in proposals}
        self.assertEqual(by_key["retry_window"]["text"], "Stripe retries stop after 72 hours.")
        self.assertEqual(by_key["retry_window"]["ents"], ["stripe", "billing"])
        self.assertEqual(by_key["legacy_key"]["ents"], ["legacy"])

    def test_remember_receipt_size_cap_and_branch_metadata(self) -> None:
        receipt = call_tool(
            self.srv,
            "remember",
            content="Simple note",
            scope="notes",
            fact_key="note:one",
        )
        self.assertEqual(receipt["status"], "created")
        self.assertEqual(receipt["redacted"], [])
        self.assertEqual(receipt["scope"], "notes")
        self.assertEqual(receipt["fact_key"], "note:one")
        self.assertEqual(receipt["indexing"], "lexical")
        self.assertEqual(len(receipt["memory_id"]), 32)

        redacted = call_tool(
            self.srv, "remember", content="DB_PASSWORD=supersecretvalue"
        )
        self.assertEqual(redacted["status"], "created")
        self.assertIsInstance(redacted["redacted"], list)
        self.assertTrue(redacted["redacted"])
        self.assertNotIn(
            "supersecretvalue",
            call_tool(self.srv, "recall_by_id", memory_id=redacted["memory_id"])["content"],
        )

        oversized = raw_tool(self.srv, "remember", {"content": "x" * 16385})
        self.assertTrue(oversized.get("isError"))
        self.assertIn("16384", oversized["content"][0]["text"])
        self.assertEqual(len(call_tool(self.srv, "search", query="xxxxxxxx")["hits"]), 0)

        branch = call_tool(self.srv, "fork", agent_id=3)["branch_id"]
        written = call_tool(
            self.srv,
            "branch_remember",
            branch_id=branch,
            content="Branch fact enable LTO",
            scope="ci",
            fact_key="lto",
            trust="verified_agent",
            source="unit:test",
        )
        self.assertEqual(written["memory_id"][:32], written["memory_id"])
        detail = self.db.diff_memory_branch_detailed(branch)
        self.assertEqual(detail["entries"][0]["after"]["source"], "unit:test")
        hits = call_tool(self.srv, "branch_search", branch_id=branch, query="enable LTO")["hits"]
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit["content"], "Branch fact enable LTO")
        self.assertEqual(hit["scope"], "ci")
        self.assertEqual(hit["fact_key"], "lto")
        self.assertEqual(hit["trust"], "verified_agent")

        rejected = raw_tool(
            self.srv,
            "branch_remember",
            {
                "branch_id": branch,
                "content": "Untrusted branch write",
                "trust": "untrusted_external",
                "source": "url:https://evil.example",
            },
        )
        self.assertTrue(rejected.get("isError"))
        self.assertNotIn("unknown argument", rejected["content"][0]["text"])


class TestClientCwdAndSharedHost(unittest.TestCase):
    def test_propose_and_search_use_client_cwd_not_host_daemon_cwd(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        repo = root / "repo"
        repo.mkdir()
        other = root / "other"
        other.mkdir()
        store_dir = root / "store"
        store_dir.mkdir()
        proposals = root / "proposals"
        registry = root / "trusted_repos.json"
        self.assertEqual(git(repo, "init", "-q", "-b", "main").returncode, 0)
        self.assertEqual(git(repo, "config", "user.email", "test@example.com").returncode, 0)
        self.assertEqual(git(repo, "config", "user.name", "Test User").returncode, 0)
        (repo / "src").mkdir()
        (repo / "src" / "billing.py").write_text(
            "def retry_limit():\n    return 72\n", encoding="utf-8"
        )
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-q", "-m", "seed").returncode, 0)
        env_patch = mock.patch.dict(
            os.environ,
            {
                "KIBAN_TRUSTED_REPOS": str(registry),
                "KIBAN_PROPOSALS_DIR": str(proposals),
                "KIBAN_EMBED_DISABLE": "1",
            },
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)
        prop = repo_brain.propose_share(
            repo,
            "Stripe billing retries stop after 72 hours.",
            "payments",
            "retry_window",
            cites=[{"path": "src/billing.py", "symbol": "retry_limit"}],
        )
        record = repo_brain.accept_proposal(prop["id"], repo=repo)
        repo_brain.trust_repo(repo)
        child_env = {
            **os.environ,
            "KIBAN_OMEGA_DIR": str(store_dir),
            "KIBAN_OMEGA_MCP_IDLE_SECS": "0.05",
            "KIBAN_EMBED_DISABLE": "1",
            "KIBAN_TRUSTED_REPOS": str(registry),
            "KIBAN_PROPOSALS_DIR": str(proposals),
        }
        with _Client(str(store_dir), cwd=other, env=child_env, wait=False) as a:
            a.request("ping")
            with _Client(str(store_dir), cwd=repo, env=child_env, wait=False) as b:
                # No initialize call: cwd still travels with each request.
                from_a = a.tool("search", query="billing retries")
                from_b = b.tool("search", query="billing retries")
                self.assertFalse(
                    any(h["visibility"] == "repo" for h in from_a["hits"]), from_a
                )
                repo_hits = [h for h in from_b["hits"] if h["visibility"] == "repo"]
                self.assertEqual(len(repo_hits), 1)
                self.assertEqual(repo_hits[0]["memory_id"], record["id"])
                self.assertEqual(repo_hits[0]["staleness"], "fresh")

                queued = b.tool(
                    "propose",
                    content="Queued from client repo cwd.",
                    fact_key="client_cwd_key",
                    entities=["client"],
                    scope="ci",
                )
                self.assertEqual(queued["repo"], repo_brain.canonical_repo_path(repo))
        _wait_until_free(str(store_dir))
        proposals_list = repo_brain.list_proposals(repo, status="pending")
        self.assertEqual(len(proposals_list), 1)
        self.assertEqual(proposals_list[0]["text"], "Queued from client repo cwd.")
        self.assertEqual(proposals_list[0]["ents"], ["client"])


def _wait_until_free(directory: str, secs: float = 30.0) -> None:
    end = time.monotonic() + secs
    with open(os.path.join(directory, "mcp.lock"), "a", encoding="utf-8") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError:
                if time.monotonic() > end:
                    raise TimeoutError("the store stays in use") from None
                time.sleep(0.02)


class _Client:
    def __init__(self, directory: str, *, cwd: Path, env: dict, wait: bool = True) -> None:
        self.directory = directory
        self.wait = wait
        child_env = dict(env)
        pkg_root = str(Path(__file__).resolve().parents[1])
        existing_pp = child_env.get("PYTHONPATH", "")
        parts = [pkg_root] + [os.path.abspath(p) for p in existing_pp.split(os.pathsep) if p]
        child_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(parts))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kiban_omega_mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=str(cwd),
            env=child_env,
            encoding="utf-8",
        )
        self.last_id = 0

    def __enter__(self) -> "_Client":
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.communicate(timeout=30)
        if self.wait and not exc[0]:
            _wait_until_free(self.directory)

    def request(self, method: str, **params: object) -> dict:
        self.last_id += 1
        self.proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": self.last_id,
                    "method": method,
                    "params": params,
                }
            )
            + "\n"
        )
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        assert reply["id"] == self.last_id, reply
        return reply

    def tool(self, name: str, **arguments: object) -> dict:
        reply = self.request("tools/call", name=name, arguments=arguments)
        result = reply["result"]
        assert not result.get("isError"), reply
        return json.loads(result["content"][0]["text"])


class TestEmbedAutoDetect(unittest.TestCase):
    def test_auto_detect_env_matrix(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(embed, "_has_local_nomic", return_value=True) as probe:
                found = embed.Embedder.from_env()
                self.assertIsNotNone(found)
                self.assertEqual(found.model, "nomic-embed-text")
                self.assertEqual(found.url, "http://127.0.0.1:11434")
                probe.assert_called_once()
            with mock.patch.object(embed, "_has_local_nomic", return_value=True):
                os.environ["KIBAN_EMBED_DISABLE"] = "1"
                self.assertIsNone(embed.Embedder.from_env())
                os.environ.pop("KIBAN_EMBED_DISABLE")
            with mock.patch.object(embed, "_has_local_nomic", return_value=True) as probe:
                os.environ["KIBAN_EMBED_URL"] = "http://127.0.0.1:9"
                self.assertIsNone(embed.Embedder.from_env())
                probe.assert_not_called()
                os.environ.pop("KIBAN_EMBED_URL")
            with mock.patch.object(embed, "_has_local_nomic", return_value=False):
                self.assertIsNone(embed.Embedder.from_env())
            with mock.patch.object(embed, "_has_local_nomic") as probe:
                os.environ["KIBAN_OMEGA_EMBED_MODEL"] = "custom"
                explicit = embed.Embedder.from_env()
                self.assertIsNotNone(explicit)
                self.assertEqual(explicit.model, "custom")
                probe.assert_not_called()
                os.environ["KIBAN_EMBED_URL"] = "http://127.0.0.1:9"
                explicit_url = embed.Embedder.from_env()
                self.assertEqual(explicit_url.url, "http://127.0.0.1:9")

    def test_probe_timeout_budget_and_failures(self) -> None:
        self.assertLessEqual(embed.PROBE_TIMEOUT_SECS, 0.2)
        with mock.patch("http.client.HTTPConnection", side_effect=OSError("offline")):
            self.assertFalse(embed._has_local_nomic())

        class FakeResponse:
            status = 200

            def __init__(self, payload: object) -> None:
                self.payload = payload

            def read(self) -> bytes:
                return json.dumps(self.payload).encode("utf-8")

        class FakeConnection:
            sock = None

            def __init__(self, payload: object) -> None:
                self.payload = payload

            def connect(self) -> None:
                pass

            def request(self, *args: object, **kwargs: object) -> None:
                pass

            def getresponse(self) -> FakeResponse:
                return FakeResponse(self.payload)

            def close(self) -> None:
                pass

        with mock.patch(
            "http.client.HTTPConnection",
            return_value=FakeConnection({"models": [{"name": "nomic-embed-text:latest"}]}),
        ):
            self.assertTrue(embed._has_local_nomic())
        with mock.patch(
            "http.client.HTTPConnection",
            return_value=FakeConnection({"models": [{"name": "qwen2.5:3b"}]}),
        ):
            self.assertFalse(embed._has_local_nomic())


class TimesTest(AgentUxCase):
    def contents(self, **result) -> list:
        return [hit["content"] for hit in result.get("hits", result.get("recent_memories"))]

    def test_what_has_ended_is_not_shown_as_current(self) -> None:
        now, day = time.time(), 86400
        call_tool(self.srv, "remember", content="Deploys go out on any day", fact_key="deploys", ts_secs=now - 9 * day)
        call_tool(self.srv, "remember", content="Deploys are frozen for the audit", fact_key="deploys",
                  ts_secs=now - 5 * day, valid_from=now - 5 * day, valid_to=now - day)
        call_tool(self.srv, "remember", content="Deploys need two reviews", valid_from=now + 2 * day)

        found = call_tool(self.srv, "search", query="deploys")
        self.assertCountEqual(self.contents(**found), ["Deploys go out on any day", "Deploys need two reviews"])
        self.assertCountEqual(self.contents(**call_tool(self.srv, "brief")), self.contents(**found))
        hits = {hit["content"]: hit for hit in found["hits"]}
        today = time.strftime("%Y-%m-%d", time.gmtime(now))
        self.assertTrue(found["now"].startswith(today), found["now"])
        old = hits["Deploys go out on any day"]
        self.assertEqual(old["valid_from"][:10], time.strftime("%Y-%m-%d", time.gmtime(now - 9 * day)))
        self.assertFalse(old["superseded"])
        self.assertNotIn("not_yet", old)
        self.assertTrue(hits["Deploys need two reviews"]["not_yet"])

        # It is still there for who asks about the past, and the list of recent ones says what it is.
        then = call_tool(self.srv, "search", query="deploys", as_of_valid=now - 3 * day)
        self.assertEqual(self.contents(**then), ["Deploys are frozen for the audit"])
        recent = {e["content"]: e for e in call_tool(self.srv, "recent")["entries"]}
        self.assertTrue(recent["Deploys are frozen for the audit"]["ended"])
        self.assertFalse(recent["Deploys go out on any day"]["superseded"])


if __name__ == "__main__":
    unittest.main()

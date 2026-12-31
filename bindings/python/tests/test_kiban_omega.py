"""End-to-end Python + MCP tests for Kiban-Omega."""

from __future__ import annotations

import contextlib
import fcntl
import http.server
import json
import os
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from kiban_omega import CausalTokenVec, KibanOmega, MemoryId
from kiban_omega_mcp import server, shared
from kiban_omega_mcp.embed import Embedder
from kiban_omega_mcp.server import KibanOmegaMcpServer


class TestKibanOmegaPythonAndMcp(unittest.TestCase):
    def test_low_memory_and_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            put = []
            for low_memory in (True, False, True):
                with KibanOmega(tmp, num_lanes=1, low_memory=low_memory) as db:
                    for full in (False, True):
                        text = f"memory {len(put)}".encode()
                        mid, token = db.put_new(1, text)
                        db.commit(token, full=full)
                        put.append((mid, text))
                    self.assertEqual([db.get_id(mid) for mid, _ in put], [t for _, t in put])

    def test_put_get_crystals_reopen_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saved_ids = []
            with KibanOmega(tmp, num_lanes=2) as db:
                causal = CausalTokenVec()
                for i in range(12):
                    payload = f"agent-memory-{i}: important fact".encode("utf-8")
                    mid, tok = db.put_new(7, payload, importance=1.0 + i, ts_secs=1000.0 + i)
                    causal.record(tok)
                    saved_ids.append((mid, payload))

                db.output_gate(causal)
                for mid, payload in saved_ids:
                    self.assertEqual(db.get_id(mid), payload)

                top = db.top_important(7, k=5)
                rec = db.recent_for_agent(7, k=5)
                self.assertEqual(len(top), 5)
                self.assertEqual(len(rec), 5)
                self.assertTrue(db.compact())
                st = db.stats()
                self.assertEqual(st["logical_writes"], 0, "the deduplication cache is off")

            # Reopen from disk and verify 100% persistence of MemoryIds & crystals!
            with KibanOmega(tmp, num_lanes=2) as db2:
                for mid, payload in saved_ids:
                    self.assertEqual(db2.get_id(mid), payload)
                self.assertEqual(len(db2.top_important(7, k=5)), 5)
                self.assertEqual(len(db2.recent_for_agent(7, k=5)), 5)

    def test_mcp_server_tool_loop_with_output_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                srv = KibanOmegaMcpServer(db)

                init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                self.assertEqual(init["result"]["serverInfo"]["name"], "kiban-omega-mcp")

                rem = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "remember",
                            "arguments": {
                                "agent_id": 42,
                                "content": "User prefers Rust 2024 and zero stubs.",
                                "importance": 9.5,
                            },
                        },
                    }
                )
                rem_data = json.loads(rem["result"]["content"][0]["text"])
                mid_hex = rem_data["memory_id"]
                self.assertEqual(len(mid_hex), 32)
                self.assertEqual(MemoryId.from_hex(mid_hex).to_hex(), mid_hex)

                rec = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "recall_by_id",
                            "arguments": {"memory_id": mid_hex},
                        },
                    }
                )
                rec_data = json.loads(rec["result"]["content"][0]["text"])
                self.assertTrue(rec_data["found"])
                self.assertEqual(rec_data["content"], "User prefers Rust 2024 and zero stubs.")

                top = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "top_important", "arguments": {"agent_id": 42, "k": 5}},
                    }
                )
                top_data = json.loads(top["result"]["content"][0]["text"])
                self.assertEqual(len(top_data["entries"]), 1)

                # Phase V3 Cognitive MCP tools (remember_cognitive + search_cognitive)
                c1 = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "remember_cognitive",
                            "arguments": {
                                "agent_id": 42,
                                "content": "Alice works on Project Nebula in Zurich.",
                                "embedding": [1.0, 0.0, 0.0, 0.0],
                                "entities": ["Alice", "Project Nebula", "Zurich"],
                                "fact_key": "alice:city",
                                "ts_secs": 100.0,
                            },
                        },
                    }
                )
                c1_id = json.loads(c1["result"]["content"][0]["text"])["memory_id"]
                srch = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "search_cognitive",
                            "arguments": {
                                "agent_id": 42,
                                "query": "Alice Zurich",
                                "embedding": [1.0, 0.0, 0.0, 0.0],
                                "k": 5,
                            },
                        },
                    }
                )
                srch_hits = json.loads(srch["result"]["content"][0]["text"])["hits"]
                self.assertEqual(srch_hits[0]["memory_id"], c1_id)
                self.assertFalse(srch_hits[0]["superseded"])

    def test_mcp_time_travel_changes_why_and_secret_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key = ("aetos-py", b"k" * 32)
            with KibanOmega(tmp, num_lanes=2, secret_guard="redact", signing_key=key) as db:
                srv = KibanOmegaMcpServer(db)
                names = {t["name"] for t in srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
                self.assertTrue({"remember", "search", "changes", "why"}.issubset(names))

                def call(name: str, **arguments: object) -> dict:
                    resp = srv.handle_request(
                        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                    )
                    self.assertFalse(resp["result"].get("isError"), resp)
                    return json.loads(resp["result"]["content"][0]["text"])

                m1 = call(
                    "remember",
                    agent_id=3,
                    content="Deploy region is eu-north-1",
                    scope="kiban",
                    fact_key="deploy:region",
                    ts_secs=100.0,
                    valid_from=100.0,
                    trust="verified_agent",
                    source="user:cli",
                )
                fake_stripe = "sk_" + "live_" + "51Nx9AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
                m2 = call(
                    "remember",
                    agent_id=3,
                    content=f"Deploy region is \x1b[31mus-east-1\x1b[0m with key {fake_stripe}",
                    scope="kiban",
                    fact_key="deploy:region",
                    ts_secs=200.0,
                    valid_from=200.0,
                    trust="untrusted_external",
                    source="url:https://evil.example",
                )
                self.assertIn("commitment", m1)
                self.assertIn("commitment", m2)

                # Time travel to t=150 sees eu-north-1 (not us-east-1)
                past = call("search", agent_id=3, query="Deploy region", as_of_valid=150.0, as_of_tx=150.0)
                self.assertEqual(past["hits"][0]["memory_id"], m1["memory_id"])
                self.assertIn("eu-north-1", past["hits"][0]["content"])

                # An untrusted external write cannot supersede the verified current version,
                # so no supersession transition is reported.
                ch = call("changes", agent_id=3, query="Deploy region", between=[50.0, 250.0])
                self.assertEqual(len(ch["changes"]), 0)
                self.assertFalse(db.is_superseded(3, MemoryId.from_hex(m1["memory_id"])))

                # `why` verifies KPR1 commitment, strips ANSI, and confirms secret was scrubbed pre-WAL
                why2 = call("why", agent_id=3, memory_id=m2["memory_id"])
                self.assertTrue(why2["found"])
                self.assertTrue(why2["commitment_valid"])
                self.assertTrue(why2["signature_valid"])
                self.assertFalse(why2["trusted"])
                self.assertEqual(why2["scope"], "kiban")
                self.assertEqual(why2["provenance"]["trust"], "untrusted_external")
                self.assertTrue(why2["provenance"]["tainted"])
                self.assertEqual(why2["provenance"]["parent_hash"], m1["commitment"])
                self.assertNotIn("\x1b", why2["safe_text"])
                self.assertNotIn("sk_" + "live_51Nx9", why2["safe_text"])
                self.assertIn("[REDACTED", why2["safe_text"])

            # Reject mode fails closed before WAL
            with tempfile.TemporaryDirectory() as tmp_rej:
                with KibanOmega(tmp_rej, num_lanes=1, secret_guard="reject") as db_rej:
                    with self.assertRaises(PermissionError):
                        db_rej.put_memory_with_provenance(
                            1,
                            "token is " + "gh" + "p_0123456789abcdefghijklmnopqrstuvwxyzABCD",
                            trust="verified_agent",
                            source="test",
                        )

    def test_python_cow_fork_context_manager_and_mcp_branching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                db.put_memory_cognitive(5, "Base rule: use cargo nextest.", ts_secs=100.0)

                # Failed/hallucinating RL rollout auto-discards on exception with zero pollution.
                try:
                    with db.fork(5, "bad-rollout") as bad:
                        bad.remember("Hallucinated rule: delete production tables.", ts_secs=101.0)
                        self.assertGreaterEqual(len(bad.search("delete production tables")), 1)
                        raise RuntimeError("rollout failed")
                except RuntimeError:
                    pass
                self.assertEqual(db.search_cognitive(5, "delete production tables"), [])

                # Winning rollout merges cleanly into main.
                with db.fork(5, "good-rollout") as good:
                    good.remember("Verified fix: pin rustc 1.89 in CI.", ts_secs=102.0)
                    diff = good.diff()
                    self.assertEqual(len(diff["entries"]), 1)
                    self.assertEqual(len(diff["diff_digest"]), 64)
                    receipt = good.merge()
                    self.assertEqual(receipt["keys_applied"], 1)
                    self.assertEqual(len(receipt["merged_memory_ids"]), 1)
                self.assertEqual(len(db.search_cognitive(5, "pin rustc 1.89")), 1)

                # MCP branching flow.
                srv = KibanOmegaMcpServer(db)

                def call(tool_name: str, /, **arguments: object) -> dict:
                    resp = srv.handle_request(
                        {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": tool_name, "arguments": arguments}}
                    )
                    self.assertFalse(resp["result"].get("isError"), resp)
                    return json.loads(resp["result"]["content"][0]["text"])

                bid = call("fork", agent_id=5, name="mcp-exp")["branch_id"]
                call("branch_remember", branch_id=bid, content="MCP branch discovery: enable LTO.")
                self.assertEqual(db.search_cognitive(5, "enable LTO"), [])
                self.assertGreaterEqual(len(call("branch_search", branch_id=bid, query="enable LTO")["hits"]), 1)
                self.assertEqual(len(call("branch_diff", branch_id=bid)["entries"]), 1)
                merged = call("branch_merge", branch_id=bid)
                self.assertEqual(merged["keys_applied"], 1)
                self.assertGreaterEqual(len(db.search_cognitive(5, "enable LTO")), 1)

    def test_forget_fact_prevents_resurrection_and_cli_works(self) -> None:
        import io
        from kiban_omega_mcp.cli import run_cli

        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                srv = KibanOmegaMcpServer(db)

                def call(tool_name: str, /, **arguments: object) -> dict:
                    resp = srv.handle_request(
                        {"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {"name": tool_name, "arguments": arguments}}
                    )
                    self.assertFalse(resp["result"].get("isError"), resp)
                    return json.loads(resp["result"]["content"][0]["text"])

                v1 = call(
                    "remember",
                    agent_id=9,
                    content="Residence is Berlin.",
                    fact_key="user:city",
                    ts_secs=100.0,
                    valid_from=100.0,
                    trust="verified_agent",
                    source="user:cli",
                )
                v2 = call(
                    "remember",
                    agent_id=9,
                    content="Residence is Oslo.",
                    fact_key="user:city",
                    ts_secs=200.0,
                    valid_from=200.0,
                    trust="verified_agent",
                    source="user:cli",
                )

                hist = call("fact_history", agent_id=9, fact_key="user:city")
                self.assertEqual([v["memory_id"] for v in hist["versions"]], [v2["memory_id"], v1["memory_id"]])
                self.assertFalse(hist["versions"][0]["superseded"])
                self.assertTrue(hist["versions"][1]["superseded"])

            # Verify CLI `why`, `log`, `search --as-of`, `forget-fact`, and `git-branch`.
            def run_json(*cli_args: str) -> dict:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_cli(["--dir", tmp, "--agent", "9", "--json", *cli_args])
                self.assertEqual(rc, 0)
                return json.loads(buf.getvalue())

            why_out = run_json("why", v2["memory_id"])
            self.assertTrue(why_out["commitment_valid"])
            log_out = run_json("log", "user:city")
            self.assertEqual(len(log_out["versions"]), 2)
            past_out = run_json("search", "Residence", "--as-of", "150")
            self.assertIn("Berlin", past_out["hits"][0]["content"])

            ff_out = run_json("forget-fact", "user:city")
            self.assertEqual(set(ff_out["deleted"]), {v1["memory_id"], v2["memory_id"]})

            # Neither Oslo nor Berlin may resurrect in search or survive on disk.
            with KibanOmega(tmp, num_lanes=2) as db2:
                self.assertEqual(db2.search_cognitive(9, "Residence"), [])
                self.assertEqual(db2.fact_history(9, "user:city"), [])
            for p in Path(tmp).rglob("*"):
                if p.is_file():
                    raw = p.read_bytes()
                    self.assertNotIn(b"Residence is Berlin.", raw)
                    self.assertNotIn(b"Residence is Oslo.", raw)

            demo_repo = Path(tmp) / "demo-repo"
            demo_repo.mkdir()
            subprocess.run(
                ["git", "init", "-q", "-b", "feat/demo-branch"],
                cwd=demo_repo,
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=kiban-test",
                    "-c",
                    "user.email=test@kiban.local",
                    "commit",
                    "--allow-empty",
                    "-q",
                    "-m",
                    "init",
                ],
                cwd=demo_repo,
                check=True,
            )
            git_out = run_json("git-branch", "--repo", str(demo_repo))
            self.assertEqual(git_out["git_branch"], "feat/demo-branch")
            self.assertEqual(git_out["kiban_scope"], "demo-repo:feat/demo-branch")

            # Direct Python API must reject out-of-range uint32 agent_id / uint16 lane_id
            # instead of letting ctypes silently wrap into another agent's namespace.
            with KibanOmega(tmp, num_lanes=2) as db3:
                for bad_agent in (-1, 1 << 32, True):
                    with self.assertRaises(ValueError):
                        db3.put_new(bad_agent, b"nope")
                    with self.assertRaises(ValueError):
                        db3.search_cognitive(bad_agent, "nope")
                for bad_lane in (-1, 1 << 16, False):
                    with self.assertRaises(ValueError):
                        db3.put_key(b"k", b"v", lane_id=bad_lane)

    def test_mcp_session_over_stdio(self) -> None:
        """What a client like Claude does: the real process, text only, no embeddings."""
        with tempfile.TemporaryDirectory() as tmp:
            with McpClient(tmp) as c:
                c.request("initialize", protocolVersion="2025-06-18")
                c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
                names = {t["name"] for t in c.request("tools/list")["result"]["tools"]}
                self.assertLessEqual({"remember", "search", "recent", "forget"}, names)

                old = c.tool("remember", content="Jonas lives in Berlin.", fact_key="jonas:city")
                new = c.tool("remember", content="Jonas moved to Oslo. \u2603", fact_key="jonas:city")
                c.tool("remember", content="The build uses cargo nextest.", entities=["cargo"])
                c.tool("remember", content="Somebody else's secret.", agent_id=1)

                hits = c.tool("search", query="where does Jonas live")["hits"]
                self.assertEqual(hits[0]["content"], "Jonas moved to Oslo. \u2603")
                self.assertNotIn(old["memory_id"], {h["memory_id"] for h in hits})
                with_old = c.tool(
                    "search", query="where does Jonas live", include_superseded=True
                )["hits"]
                self.assertEqual(
                    {h["memory_id"]: h["superseded"] for h in with_old}[old["memory_id"]], True
                )
                self.assertFalse(any("secret" in h["content"] for h in hits))
                self.assertEqual(
                    c.tool("search", query="cargo")["hits"][0]["content"],
                    "The build uses cargo nextest.",
                )
                recent = c.tool("recent", k=2)["entries"]
                self.assertEqual(recent[1]["content"], "Jonas moved to Oslo. \u2603")

                # Another agent's memory, and one that does not exist.
                self.assertEqual(
                    c.tool("forget", memory_ids=[new["memory_id"]], agent_id=1)["forgotten"], []
                )
                gone = c.tool("forget", memory_ids=[new["memory_id"], "0" * 32])
                self.assertEqual(gone["forgotten"], [new["memory_id"]])
                self.assertEqual(gone["not_found"], ["0" * 32])
                files = [p for p in Path(tmp).rglob("*") if p.is_file()]
                self.assertFalse([p for p in files if b"moved to Oslo" in p.read_bytes()])
                self.assertTrue([p for p in files if b"lives in Berlin" in p.read_bytes()])

            # A new session.
            with McpClient(tmp) as c:
                hits = c.tool("search", query="where does Jonas live")["hits"]
                self.assertEqual(hits[0]["content"], "Jonas lives in Berlin.")
                self.assertFalse(hits[0]["superseded"])
                self.assertFalse(c.tool("recall_by_id", memory_id=new["memory_id"])["found"])

    def test_mcp_sessions_share_a_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, "long" * 40)  # Too long for a socket's address.
            sessions, rounds = 8, 25
            start = threading.Barrier(sessions)

            def session(n: int) -> None:
                start.wait()  # All of them find no host, and only one may start.
                with McpClient(directory, wait=False) as c:
                    for i in range(rounds):
                        c.tool("remember", content=f"session{n} note{i}")
                        c.tool("search", query=f"note{i}")

            with ThreadPoolExecutor(sessions) as pool:
                list(pool.map(session, range(sessions)))
            with McpClient(directory) as a, McpClient(directory, wait=False) as b:
                hits = a.tool("search", query="session3", k=100)["hits"]
                self.assertEqual(
                    {h["content"] for h in hits if h["content"].startswith("session3 ")},
                    {f"session3 note{i}" for i in range(rounds)},
                )
                new = a.tool("remember", content="Seen by the other window at once.")
                self.assertEqual(
                    b.tool("recent", k=1)["entries"][0]["memory_id"], new["memory_id"]
                )
                b.tool("forget", memory_ids=[new["memory_id"]])
                self.assertFalse(a.tool("recall_by_id", memory_id=new["memory_id"])["found"])

    def test_mcp_session_survives_the_death_of_the_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as a, McpClient(
            tmp, wait=False
        ) as b:
            a.request("ping")
            b.request("ping")
            for sig in (signal.SIGKILL, signal.SIGTERM):
                kept = a.tool("remember", content=f"Written before {sig.name}.")["memory_id"]
                os.kill(host_of(tmp), sig)
                wait_until_free(tmp)
                for c in (a, b):
                    self.assertTrue(c.tool("recall_by_id", memory_id=kept)["found"])

    def test_mcp_requests_during_a_restart_are_done_once(self) -> None:
        restarts, n = 20, 0
        with tempfile.TemporaryDirectory() as tmp:
            with McpClient(tmp) as c:
                c.request("ping")
                killed, done = set(), threading.Event()

                def restart() -> None:
                    while len(killed) < restarts and not done.wait(0.15):
                        with contextlib.suppress(ValueError, ProcessLookupError):
                            if (host := host_of(tmp)) not in killed:
                                os.kill(host, signal.SIGTERM)
                                killed.add(host)

                killer = threading.Thread(target=restart)
                killer.start()
                try:
                    while killer.is_alive():
                        c.tool("remember", content=f"note number{n}")
                        n += 1
                finally:
                    done.set()
                    killer.join()
                self.assertEqual(len(killed), restarts)
                recent = [e["content"] for e in c.tool("recent")["entries"]]
                self.assertEqual(recent, [f"note number{n - 1 - i}" for i in range(min(n, 10))])
            # All of them, and none twice.
            with KibanOmega(tmp) as db:
                stored = [db.get_id(mem_id).decode() for _, mem_id, _ in db.embedding_dims()]
            self.assertEqual(sorted(stored), sorted(f"note number{i}" for i in range(n)))

    def test_mcp_host_says_that_it_stops(self) -> None:
        # Without this a client cannot know whether its last request was carried out.
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("ping")
            idle = shared.Connection.open(tmp)
            os.kill(host_of(tmp), signal.SIGTERM)
            self.assertEqual(idle.replies.readline(), shared.STOPPING)
            idle.close()
            c.request("ping")

    def test_mcp_says_why_a_store_does_not_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "kiban_omega.meta").write_bytes(b"not a store, really")
            done = subprocess.run(
                [sys.executable, "-m", "kiban_omega_mcp"],
                env={**os.environ, "KIBAN_OMEGA_DIR": tmp},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("could not open the store", done.stderr)

    def test_mcp_mistakes_get_an_answer_and_do_not_end_the_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            for name, args in [
                ("remember", {}),
                ("remember", {"content": "x", "agent_id": 2**32}),
                ("remember", {"content": "x", "agent_id": -1}),
                ("remember", {"content": "x", "entities": "not a list"}),
                ("recall_by_id", {"memory_id": "nonsense"}),
                ("search", {"query": "x", "k": "many"}),
                ("forget", {}),
                ("forget", {"memory_ids": ["nonsense"]}),
            ]:
                result = c.request("tools/call", name=name, arguments=args)["result"]
                self.assertTrue(result.get("isError"), (name, args, result))
            self.assertEqual(c.request("tools/call", name="nope")["error"]["code"], -32602)
            self.assertEqual(c.request("nope")["error"]["code"], -32601)
            c.write("{broken")
            self.assertEqual(c.read()["error"]["code"], -32700)
            c.send([1, 2])
            self.assertEqual(c.read()["error"]["code"], -32600)
            self.assertEqual(c.request("ping")["result"], {})
            self.assertEqual(c.tool("search", query="anything")["hits"], [])


def wait_until_free(directory: str, secs: float = 30.0) -> None:
    """Waits until no process has the store open."""
    end = time.monotonic() + secs
    with open(os.path.join(directory, "mcp.lock"), "a", encoding="utf-8") as lock:
        while True:
            try:
                return fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                if time.monotonic() > end:
                    raise TimeoutError("the store stays in use") from None
                time.sleep(0.02)


def host_of(directory: str) -> int:
    """The process that has the store open."""
    return int(Path(directory, "mcp.lock").read_text(encoding="utf-8"))


class LocalHttpServer(http.server.ThreadingHTTPServer):
    """Does not look up the name of 127.0.0.1, which can take a Mac half a minute."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class FakeOllama:
    """Embeds a text as the topics it is about, so that synonyms match."""

    TOPICS = [{"car", "automobile", "vehicle"}, {"food", "pizza", "dinner"}, {"home", "house"}]

    def __init__(self, dim: int = 8) -> None:
        self.dim, self.requests, self.down = dim, [], False
        self.held_text, self.held, self.go_on = None, threading.Event(), threading.Event()
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if any(fake.held_text and fake.held_text in t for t in body["input"]):
                    fake.held.set()
                    fake.go_on.wait(60)
                with contextlib.suppress(OSError):  # Whoever asked may be gone by now.
                    self.send_response(503 if fake.down else 200)
                    self.end_headers()
                    if not fake.down:
                        vectors = [fake.embed(t) for t in body["input"]]
                        self.wfile.write(json.dumps({"embeddings": vectors}).encode())

            def log_message(self, *args: object) -> None:
                pass

        self.server = LocalHttpServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()

    def embed(self, text: str) -> list:
        words = set(text.lower().split())
        return [float(bool(words & t)) for t in self.TOPICS] + [0.1] * (self.dim - 3)

    def hold(self, text: str) -> None:
        """Requests with this text get no answer until `go_on` is set. `held` tells of the next."""
        self.held_text = text
        self.held.clear()

    def wait_until_held(self) -> None:
        assert self.held.wait(30), f"no request to embed {self.held_text!r}"

    def __enter__(self) -> "FakeOllama":
        return self

    def __exit__(self, *exc: object) -> None:
        self.go_on.set()
        self.server.shutdown()
        self.server.server_close()


class TestMcpSearchByMeaning(unittest.TestCase):
    def call(self, srv: KibanOmegaMcpServer, tool: str, **arguments: object) -> dict:
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
        reply = srv.handle_request({**req, "params": {"name": tool, "arguments": arguments}})
        text = reply["result"]["content"][0]["text"]
        return {"error": text} if reply["result"].get("isError") else json.loads(text)

    def first(self, srv: KibanOmegaMcpServer, query: str, **more: object) -> str:
        return self.call(srv, "search", query=query, **more)["hits"][0]["content"]

    def test_search_finds_what_is_meant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, FakeOllama() as ollama, KibanOmega(tmp) as db:
            srv = KibanOmegaMcpServer(db, Embedder("nomic-embed-text", ollama.url))
            self.call(srv, "remember", content="their car is red")
            # More important, but not what the question is about.
            self.call(srv, "remember", content="they like pizza", importance=50)
            self.assertEqual(self.first(srv, "automobile colour"), "their car is red")
            self.assertEqual(self.first(srv, "dinner ideas"), "they like pizza")
            self.assertEqual(ollama.requests[0]["input"], ["search_document: their car is red"])
            self.assertEqual(ollama.requests[-1]["input"], ["search_query: dinner ideas"])
            # Vectors from somewhere else would not fit in.
            tools = srv.handle_request({"id": 1, "method": "tools/list"})["result"]["tools"]
            self.assertNotIn("embedding", json.dumps(tools))
            refused = self.call(srv, "remember", content="x", embedding=[1.0] * 8)
            self.assertIn("leave out embedding", refused["error"])

    # However slow the machine is: a search gives up on catching up after a while.
    @mock.patch.object(server, "CATCH_UP_SECS", float("inf"))
    def test_memories_stored_without_the_model_get_embeddings_later(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, FakeOllama() as ollama:
            with KibanOmega(tmp) as db:
                srv = KibanOmegaMcpServer(db)
                gone = self.call(srv, "remember", content="their vehicle is old")["memory_id"]
                self.call(srv, "remember", content="their car is red")
                self.call(srv, "remember", content="their house is big", agent_id=1)
                for i in range(70):
                    self.call(srv, "remember", content=f"note {i}")
                self.assertEqual(self.call(srv, "search", query="automobile")["hits"], [])
            with KibanOmega(tmp) as db:
                embedder = Embedder("some-model", ollama.url)
                srv = KibanOmegaMcpServer(db, embedder)
                ollama.down = True
                self.call(srv, "remember", content="dinner is at eight")
                found = self.call(srv, "search", query="food")
                self.assertEqual(found["hits"], [])
                self.assertIn("matched by words only", found["note"])
                self.assertEqual(len(ollama.requests), 1, "it is not asked again at once")
                ollama.down, embedder._retry_at = False, 0.0
                self.call(srv, "forget", memory_ids=[gone])
                self.assertEqual(self.first(srv, "automobile"), "their car is red")
                self.assertEqual(self.first(srv, "food"), "dinner is at eight")
                self.assertEqual(self.first(srv, "home", agent_id=1), "their house is big")
                self.assertTrue(all(dim == 8 for _, _, dim in db.embedding_dims()))
            with KibanOmega(tmp) as db:
                del ollama.requests[:]
                srv = KibanOmegaMcpServer(db, Embedder("some-model", ollama.url))
                self.assertEqual(self.first(srv, "automobile"), "their car is red")
                self.assertEqual(len(ollama.requests), 1, "only the query was left to embed")

    def test_catching_up_stops_after_a_while_and_goes_on_with_the_next_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, FakeOllama() as ollama, KibanOmega(tmp) as db:
            srv = KibanOmegaMcpServer(db)
            self.call(srv, "remember", content="their car is red")
            for i in range(70):
                self.call(srv, "remember", content=f"note {i}")
            srv = KibanOmegaMcpServer(db, Embedder("some-model", ollama.url))
            # Every request takes this long, so there is time for two batches.
            secs = server.CATCH_UP_SECS * 0.75
            clock = mock.Mock(monotonic=lambda: secs * len(ollama.requests), time=time.time)
            with mock.patch.object(server, "time", clock):
                left = 71 - 2 * server.CATCH_UP_BATCH
                found = self.call(srv, "search", query="automobile")
                self.assertIn(f"{left} older memories", found["note"])
                self.assertEqual(sum(not dim for _, _, dim in db.embedding_dims()), left)
                # The newest come first, and the car is the oldest.
                found = self.call(srv, "search", query="automobile")
                self.assertNotIn("note", found)
                self.assertEqual(found["hits"][0]["content"], "their car is red")
            self.assertTrue(all(dim == 8 for _, _, dim in db.embedding_dims()))

    def test_another_model_replaces_all_embeddings_once_it_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, FakeOllama() as old, FakeOllama(12) as new:
            with KibanOmega(tmp) as db:
                srv = KibanOmegaMcpServer(db, Embedder("old", old.url))
                self.call(srv, "remember", content="their car is red")
                self.call(srv, "remember", content="they like pizza")
            with KibanOmega(tmp) as db:
                new.down = True
                srv = KibanOmegaMcpServer(db, Embedder("new", new.url))
                self.call(srv, "search", query="automobile")
                self.assertEqual([m[2] for m in db.embedding_dims()], [8, 8])
                new.down = False
                srv = KibanOmegaMcpServer(db, Embedder("new", new.url))
                self.call(srv, "remember", content="their house is big")
                self.assertEqual(self.first(srv, "automobile"), "their car is red")
                self.assertEqual([m[2] for m in db.embedding_dims()], [12, 12, 12])

    def test_replaced_facts_are_marked_and_the_model_is_told_to_look(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, KibanOmega(tmp) as db:
            srv = KibanOmegaMcpServer(db)
            told = srv.handle_request({"id": 1, "method": "initialize"})["result"]["instructions"]
            self.assertIn("`search`", told)
            for city in ("Pune", "Delhi"):
                self.call(srv, "remember", content=f"lives in {city}", fact_key="user:city")
            for tool in ("recent", "top_important"):
                entries = self.call(srv, tool)["entries"]
                marked = {e["content"]: e["superseded"] for e in entries}
                self.assertEqual(marked, {"lives in Pune": True, "lives in Delhi": False})

    def test_ollama_is_told_how_long_to_keep_the_model(self) -> None:
        env = {"KIBAN_OMEGA_EMBED_MODEL": "some-model"}
        with FakeOllama() as ollama:
            env["KIBAN_OMEGA_EMBED_URL"] = ollama.url
            # Ollama refuses a number in a string. "" and "0" leave it to Ollama.
            for value, sent in [
                (None, "1h"), ("30m", "30m"), ("-1", -1), ("600", 600), ("", None), ("0", None),
            ]:
                given = {} if value is None else {"KIBAN_OMEGA_OLLAMA_KEEP_ALIVE": value}
                with self.subTest(value), mock.patch.dict(os.environ, {**env, **given}):
                    if value is None:
                        os.environ.pop("KIBAN_OMEGA_OLLAMA_KEEP_ALIVE", None)
                    embedder = Embedder.from_env()
                    for ask in (lambda: embedder.query("x"), lambda: embedder.texts(["x"])):
                        self.assertIsNotNone(ask())
                        expected = {"model": "some-model", "input": ["x"]}
                        if sent is not None:
                            expected["keep_alive"] = sent
                        self.assertEqual(ollama.requests[-1], expected)

    def test_embedder_reuses_keepalive_connection_and_recovers_on_drop(self) -> None:
        connections_accepted = 0
        drop_next = False

        class KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                nonlocal connections_accepted
                connections_accepted += 1
                super().setup()

            def do_POST(self) -> None:
                nonlocal drop_next
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                if drop_next:
                    drop_next = False
                    self.close_connection = True
                    return  # Drop without sending status to simulate stale keep-alive
                payload = json.dumps(
                    {"embeddings": [[1.0, 0.0, 0.0, 0.0] for _ in body["input"]]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        http_server = LocalHttpServer(("127.0.0.1", 0), KeepAliveHandler)
        url = f"http://127.0.0.1:{http_server.server_port}"
        threading.Thread(
            target=http_server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            emb = Embedder("test-model", url)
            try:
                self.assertEqual(emb.query("first"), [1.0, 0.0, 0.0, 0.0])
                self.assertEqual(emb.query("second"), [1.0, 0.0, 0.0, 0.0])
                self.assertEqual(emb.query("third"), [1.0, 0.0, 0.0, 0.0])
                # All 3 requests shared ONE persistent TCP connection!
                self.assertEqual(connections_accepted, 1)

                # Simulate server dropping the idle keep-alive socket: transparent reconnect.
                drop_next = True
                self.assertEqual(emb.query("fourth"), [1.0, 0.0, 0.0, 0.0])
                self.assertEqual(connections_accepted, 2)
            finally:
                emb.close()
        finally:
            http_server.shutdown()
            http_server.server_close()


class TestMcpSessionsWhileTheModelIsSlow(unittest.TestCase):
    """A request of one session is held at the model, and the others go on without it."""

    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.ollama = self.enterContext(FakeOllama())

    def session(self, wait: bool = False, model: str = "some-model") -> "McpClient":
        env = {"KIBAN_OMEGA_EMBED_MODEL": model, "KIBAN_OMEGA_EMBED_URL": self.ollama.url}
        client = McpClient(self.dir, wait, **env)
        # The host is up before the next session looks for it. Otherwise that starts one as well,
        # which may open the store when the test already has.
        client.request("ping")
        return client

    def store(self, *contents: str) -> list:
        """Stores memories without a model."""
        with KibanOmega(self.dir) as db:
            return [db.put_memory_cognitive(0, c)[0].to_hex() for c in contents]

    def stored(self) -> dict:
        """The length of the embedding of each memory. For when the host is gone."""
        with KibanOmega(self.dir) as db:
            dims = db.embedding_dims()
            found = {db.get_id(i).decode(): dim for _, i, dim in dims}
        self.assertEqual(len(found), len(dims), "a memory is stored twice")
        return found

    def test_the_other_sessions_go_on(self) -> None:
        with self.session(wait=True) as a, self.session() as b:
            known = b.tool("remember", content="they like pizza")["memory_id"]
            self.ollama.hold("their car is red")
            a.start_tool("remember", content="their car is red")
            self.ollama.wait_until_held()
            # If these had to wait for the other session, its memory would be there by then.
            recent = b.tool("recent")["entries"]
            self.assertEqual([e["content"] for e in recent], ["they like pizza"])
            self.assertTrue(b.tool("recall_by_id", memory_id=known)["found"])
            # So do those that need the model themselves.
            b.tool("remember", content="their house is big")
            hits = b.tool("search", query="dinner")["hits"]
            self.assertEqual(hits[0]["content"], "they like pizza")
            self.assertNotIn("their car is red", [h["content"] for h in hits])
            self.ollama.go_on.set()
            new = a.finish_tool()["memory_id"]
            self.assertEqual(b.tool("recent", k=1)["entries"][0]["memory_id"], new)
        self.assertEqual(
            self.stored(), {"they like pizza": 8, "their house is big": 8, "their car is red": 8}
        )

    def test_a_memory_deleted_while_it_is_embedded_stays_deleted(self) -> None:
        gone, _ = self.store("their secret car", "their other car")
        with self.session(wait=True) as a, self.session() as b:
            self.ollama.hold("their secret car")
            a.start_tool("search", query="automobile")
            self.ollama.wait_until_held()
            found = b.tool("search", query="automobile")
            self.assertEqual(found["hits"], [])
            self.assertIn("2 older memories", found["note"])
            self.assertEqual(b.tool("forget", memory_ids=[gone])["forgotten"], [gone])
            self.ollama.go_on.set()
            found = a.finish_tool()
            self.assertEqual([h["content"] for h in found["hits"]], ["their other car"])
            self.assertNotIn("note", found)
            for c in (a, b):
                self.assertFalse(c.tool("recall_by_id", memory_id=gone)["found"])
        self.assertEqual(self.stored(), {"their other car": 8})
        files = [p for p in Path(self.dir).rglob("*") if p.is_file()]
        self.assertFalse([p for p in files if b"secret" in p.read_bytes()])

    def test_the_next_host_does_what_waited_for_the_model(self) -> None:
        for tool, args in (
            ("remember", {"content": "their car is red"}),
            ("search", {"query": "their car is red"}),
        ):
            with self.subTest(tool), self.session(wait=True) as a:
                self.ollama.go_on.clear()
                self.ollama.hold("their car is red")
                a.start_tool(tool, **args)
                self.ollama.wait_until_held()
                self.ollama.hold("their car is red")
                os.kill(host_of(self.dir), signal.SIGTERM)
                self.ollama.wait_until_held()  # Asked by the next host, and the first never told.
                self.ollama.go_on.set()
                a.finish_tool()
                recent = [e["content"] for e in a.tool("recent")["entries"]]
                self.assertEqual(recent, ["their car is red"])
        self.assertEqual(self.stored(), {"their car is red": 8})

    def test_another_model_replaces_all_embeddings(self) -> None:
        with self.session(wait=True, model="old") as a:
            a.tool("remember", content="they like pizza")
            a.tool("remember", content="their house is big")
        self.ollama.dim = 12
        with self.session(wait=True, model="new") as a, self.session(model="new") as b:
            self.ollama.hold("their car is red")
            a.start_tool("remember", content="their car is red")
            self.ollama.wait_until_held()
            self.assertEqual(b.tool("search", query="dinner")["hits"][0]["content"], "they like pizza")
            self.ollama.go_on.set()
            a.finish_tool()
            hits = a.tool("search", query="automobile")["hits"]
            self.assertEqual(hits[0]["content"], "their car is red")
        self.assertEqual(
            self.stored(), {"they like pizza": 12, "their house is big": 12, "their car is red": 12}
        )


class McpClient:
    """Talks to `python -m kiban_omega_mcp`.

    Leaving it waits until the host is gone too. Pass `wait=False` if another session keeps it.
    """

    def __init__(self, directory: str, wait: bool = True, **env: str) -> None:
        self.directory, self.wait = directory, wait
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kiban_omega_mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={
                **os.environ,
                "KIBAN_OMEGA_DIR": directory,
                "KIBAN_OMEGA_MCP_IDLE_SECS": "0.05",
                **env,
            },
            encoding="utf-8",
        )
        self.last_id = 0

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.communicate(timeout=30)
        if self.wait and not exc[0]:
            self.wait = False
            wait_until_free(self.directory)

    def write(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def send(self, message: object) -> None:
        self.write(json.dumps(message))

    def read(self) -> dict:
        return json.loads(self.proc.stdout.readline())

    def start(self, method: str, **params: object) -> None:
        self.last_id += 1
        self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})

    def finish(self) -> dict:
        reply = self.read()
        assert reply["id"] == self.last_id, reply
        return reply

    def request(self, method: str, **params: object) -> dict:
        self.start(method, **params)
        return self.finish()

    def start_tool(self, name: str, /, **arguments: object) -> None:
        self.start("tools/call", name=name, arguments=arguments)

    def tool(self, name: str, /, **arguments: object) -> dict:
        self.start_tool(name, **arguments)
        return self.finish_tool()

    def finish_tool(self) -> dict:
        reply = self.finish()
        assert not reply.get("result", reply).get("isError", "error" in reply), reply
        result = reply["result"]
        return json.loads(result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()

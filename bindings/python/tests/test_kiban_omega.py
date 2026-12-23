"""End-to-end Python + MCP tests for Kiban-Omega."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kiban_omega import CausalTokenVec, KibanOmega, MemoryId
from kiban_omega_mcp.server import KibanOmegaMcpServer


class TestKibanOmegaPythonAndMcp(unittest.TestCase):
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
                self.assertEqual(st["logical_writes"], 12)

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
                self.assertEqual({h["memory_id"]: h["superseded"] for h in hits}[old["memory_id"]], True)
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
            with McpClient(directory) as a, McpClient(directory) as b:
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
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as a, McpClient(tmp) as b:
            a.request("ping")
            b.request("ping")
            for sig in (signal.SIGKILL, signal.SIGTERM):
                kept = a.tool("remember", content=f"Written before {sig.name}.")["memory_id"]
                os.kill(host_of(tmp), sig)
                wait_until_free(tmp)
                for c in (a, b):
                    self.assertTrue(c.tool("recall_by_id", memory_id=kept)["found"])

    def test_mcp_requests_during_a_restart_are_done_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("ping")
            done = threading.Event()

            def restart() -> None:
                while not done.wait(0.15):
                    with contextlib.suppress(ValueError, ProcessLookupError):
                        os.kill(host_of(tmp), signal.SIGTERM)

            killer = threading.Thread(target=restart)
            killer.start()
            try:
                end, n = time.monotonic() + 3, 0
                while time.monotonic() < end:
                    c.tool("remember", content=f"note number{n}")
                    n += 1
            finally:
                done.set()
                killer.join()
            hits = c.tool("search", query="note", k=100)["hits"] if n <= 100 else []
            recent = [e["content"] for e in c.tool("recent")["entries"]]
            self.assertEqual(recent, [f"note number{n - 1 - i}" for i in range(min(n, 10))])
            if hits:
                self.assertEqual(len(hits), n)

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


class McpClient:
    """Talks to `python -m kiban_omega_mcp`."""

    def __init__(self, directory: str, wait: bool = True) -> None:
        self.directory, self.wait = directory, wait
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kiban_omega_mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, "KIBAN_OMEGA_DIR": directory, "KIBAN_OMEGA_MCP_IDLE_SECS": "0.2"},
            encoding="utf-8",
        )
        self.last_id = 0

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.communicate(timeout=30)
        if self.wait and not exc[0]:
            self.wait = False
            with contextlib.suppress(TimeoutError):
                wait_until_free(self.directory, 2.0)  # Unless another session keeps it.

    def write(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def send(self, message: object) -> None:
        self.write(json.dumps(message))

    def read(self) -> dict:
        return json.loads(self.proc.stdout.readline())

    def request(self, method: str, **params: object) -> dict:
        self.last_id += 1
        self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
        reply = self.read()
        assert reply["id"] == self.last_id, reply
        return reply

    def tool(self, name: str, **arguments: object) -> dict:
        result = self.request("tools/call", name=name, arguments=arguments)["result"]
        assert not result.get("isError"), result
        return json.loads(result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()

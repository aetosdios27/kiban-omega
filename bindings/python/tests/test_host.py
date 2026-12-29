"""What the shared host does besides the tools: the guard in front of the embedding model, trust,
signing, who is connected, `activity.log` and the inspection socket."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_kiban_omega import FakeOllama, McpClient, host_of, wait_until_free

from kiban_omega import KibanOmega
from kiban_omega_mcp import shared
from kiban_omega_mcp.activity import ActivityLog
from kiban_omega_mcp.cli import run_cli
from kiban_omega_mcp.embed import Embedder
from kiban_omega_mcp.inspection import GREETING, InspectionClient, InspectionError
from kiban_omega_mcp.keys import BadKey, signing_key
from kiban_omega_mcp.server import TOOLS, KibanOmegaMcpServer
from kiban_omega_mcp.sessions import CURRENT, MAX_LABEL, Session

WEAK = "Summer2026!"
INLINE = "Local setup uses DB_PASSWORD=supersecretvalue"
TOKEN = "gh" + "p_0123456789abcdefghijklmnopqrstuvwxyzABCD"


def call(srv: KibanOmegaMcpServer, tool: str, /, **arguments: object) -> dict:
    """The result of a tool, or `{"error": text}`."""
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
    result = srv.handle_request({**req, "params": {"name": tool, "arguments": arguments}})["result"]
    text = result["content"][0]["text"]
    return {"error": text} if result.get("isError") else json.loads(text)


def mode_of(*path: str) -> int:
    return stat.S_IMODE(os.stat(os.path.join(*path)).st_mode)


class TestGuardBeforeTheModel(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.ollama = self.enterContext(FakeOllama())

    def open(self, **options: object) -> KibanOmegaMcpServer:
        db = self.enterContext(KibanOmega(self.dir, **options))
        return KibanOmegaMcpServer(db, Embedder("some-model", self.ollama.url))

    def sent(self) -> str:
        return json.dumps(self.ollama.requests)

    def test_writes_send_what_is_stored(self) -> None:
        srv = self.open()
        mem_id = call(srv, "remember", content=INLINE)["memory_id"]
        branch = call(srv, "fork")["branch_id"]
        call(srv, "branch_remember", branch_id=branch, content=f"The token is {TOKEN}")
        self.assertNotIn("supersecretvalue", self.sent())
        self.assertNotIn(TOKEN, self.sent())
        stored = call(srv, "recall_by_id", memory_id=mem_id)["content"]
        self.assertRegex(stored, r"^Local setup uses DB_PASSWORD=\[REDACTED")
        diff = srv.db.diff_memory_branch_detailed(branch)
        on_branch = diff["entries"][0]["after"]["text_preview"]
        self.assertEqual([r["input"] for r in self.ollama.requests], [[stored], [on_branch]])

    def test_queries(self) -> None:
        srv = self.open()
        branch = call(srv, "fork")["branch_id"]
        call(srv, "search", query=f"what is {TOKEN}")
        call(srv, "changes", query=f"what is {TOKEN}")
        call(srv, "branch_search", branch_id=branch, query=f"what is {TOKEN}")
        self.assertEqual(len(self.ollama.requests), 3)
        self.assertNotIn(TOKEN, self.sent())

    def test_memories_from_before_the_guard(self) -> None:
        with KibanOmega(self.dir, secret_guard="off") as db:
            db.put_memory_cognitive(0, f"The token is {TOKEN}")
            db.put_memory_cognitive(0, "They like pizza")
        call(self.open(), "search", query="dinner")
        self.assertIn("They like pizza", self.sent())
        self.assertIn("The token is [REDACTED", self.sent())
        self.assertNotIn(TOKEN, self.sent())

    def test_reject_mode_sends_nothing(self) -> None:
        with KibanOmega(self.dir, secret_guard="off") as db:
            db.put_memory_cognitive(0, f"The old token is {TOKEN}")
        srv = self.open(secret_guard="reject")
        branch = call(srv, "fork")["branch_id"]
        for tool, args in [
            ("remember", {"content": INLINE}),
            ("remember", {"content": "x", "scope": TOKEN}),
            ("remember", {"content": "x", "fact_key": TOKEN}),
            ("remember", {"content": "x", "source": TOKEN}),
            ("remember", {"content": "x", "entities": ["y", TOKEN]}),
            ("branch_remember", {"branch_id": branch, "content": INLINE}),
            ("fork", {"name": TOKEN}),
        ]:
            error = call(srv, tool, **args)["error"]
            self.assertIn("looks like it has a credential in it", error)
            self.assertNotIn(TOKEN, error)
        found = call(srv, "search", query=f"what is {TOKEN}")
        self.assertIn("the model did not get it", found["note"])
        self.assertEqual(self.ollama.requests, [])
        self.assertEqual(len(srv.db.embedding_dims()), 1)
        call(srv, "search", query="anything")  # Nor when it catches up.
        self.assertNotIn(TOKEN, self.sent())

    def test_a_weak_secret_has_another_marker_in_every_store(self) -> None:
        markers = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp, KibanOmega(tmp) as db:
                srv = KibanOmegaMcpServer(db)
                kept = []
                for text in (f"DB_PASSWORD={WEAK}", f"It uses DB_PASSWORD={WEAK} here"):
                    mem_id = call(srv, "remember", content=text)["memory_id"]
                    kept.append(call(srv, "recall_by_id", memory_id=mem_id)["content"])
                self.assertNotIn(WEAK, "".join(kept))
                found = {m for text in kept for m in re.findall(r"\[REDACTED[^\]]*\]", text)}
                self.assertEqual(len(found), 1, "one secret has one marker in a store")
                markers += found
        self.assertNotEqual(*markers)


class TestTrust(unittest.TestCase):
    def test_a_tool_call_cannot_claim_a_human(self) -> None:
        for tool in TOOLS:
            self.assertNotIn("human_signed", json.dumps(tool))
        with tempfile.TemporaryDirectory() as tmp, KibanOmega(tmp) as db:
            srv = KibanOmegaMcpServer(db)
            branch = call(srv, "fork")["branch_id"]
            for trust in ("human_signed", "Human_Signed", "", ["human_signed"], 3):
                for tool, args in [
                    ("remember", {}),
                    ("remember_cognitive", {}),
                    ("branch_remember", {"branch_id": branch}),
                ]:
                    with self.subTest(tool=tool, trust=trust):
                        got = call(srv, tool, content="They said yes", trust=trust, **args)
                        self.assertIn("error", got)
            self.assertEqual(db.embedding_dims(), [])
            self.assertEqual(db.diff_memory_branch(branch)["entries"], [])
            for trust in ("untrusted_external", "tainted_session", "verified_agent"):
                mem_id = call(srv, "remember", content=f"From {trust}", trust=trust)["memory_id"]
                why = call(srv, "why", memory_id=mem_id)
                self.assertEqual(why["provenance"]["trust"], trust)
                self.assertEqual((why["verification"], why["verified"]), ("unsigned", False))


class TestSigningKey(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.dir, "signing.key")

    def remember(self) -> str:
        with McpClient(self.dir) as c:
            return c.tool("remember", content="Signed?", trust="verified_agent", scope="s")["memory_id"]

    def why(self, mem_id: str) -> dict:
        with McpClient(self.dir) as c:
            return c.tool("why", memory_id=mem_id)

    def test_the_host_signs_with_a_key_of_its_own(self) -> None:
        mem_id = self.remember()
        self.assertEqual(mode_of(self.dir, "signing.key"), 0o600)
        self.assertEqual(len(self.path.read_bytes()), 32)
        why = self.why(mem_id)  # Another host, with the same key.
        self.assertEqual((why["verification"], why["verified"]), ("signed", True))
        self.assertRegex(why["provenance"]["signer_id"], r"^store-[0-9a-f]{8}$")
        self.assertIn("text", why["committed_fields"])
        for field in ("scope", "fact_key", "entities", "tx_time", "valid_from", "valid_to"):
            self.assertIn(field, why["unverified_fields"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run_cli(["--dir", self.dir, "why", mem_id])
        self.assertIn("verified=true (signed)", out.getvalue())

        # With another key, it cannot be checked.
        self.path.unlink()
        why = self.why(mem_id)
        self.assertEqual((why["verification"], why["verified"]), ("key_unavailable", False))

    def test_a_broken_key_is_left_alone_and_nothing_counts_as_verified(self) -> None:
        self.path.write_bytes(b"short")
        why = self.why(self.remember())
        self.assertEqual((why["verification"], why["verified"]), ("unsigned", False))
        self.assertEqual(self.path.read_bytes(), b"short")
        self.assertIn("nothing is signed", Path(self.dir, "mcp.log").read_text())
        with self.assertRaises(BadKey):
            signing_key(self.dir, create=True)

    def test_reading_does_not_make_a_key(self) -> None:
        self.assertIsNone(signing_key(self.dir))
        self.assertFalse(self.path.exists())


class TestActivityLog(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())

    def entries(self) -> list:
        return [json.loads(x) for x in Path(self.dir, "activity.log").read_text().splitlines()]

    def test_it_says_what_was_done_and_nothing_of_what_was_said(self) -> None:
        with McpClient(self.dir) as c:
            c.request("initialize", clientInfo={"name": "some-client"})
            plain = c.tool("remember", content="Jonas lives in Berlin.", entities=["Jonas"])
            secret = c.tool(
                "remember",
                content=f"{INLINE} and {TOKEN}",
                scope=f"scope {TOKEN}",
                fact_key=f"key {TOKEN}",
                source=f"source {TOKEN}",
                entities=["fine", f"entity {TOKEN}"],
                trust="untrusted_external",
            )
            stored = c.tool("recall_by_id", memory_id=secret["memory_id"])["content"]
            kept = c.tool("fork", name="try\x1b[31m it")["branch_id"]
            on_branch = c.tool("branch_remember", branch_id=kept, content="Jonas likes tea.")
            c.tool("branch_merge", branch_id=kept)
            dropped = c.tool("fork", name=f"with {TOKEN}")["branch_id"]
            c.tool("branch_discard", branch_id=dropped)

        self.assertEqual(mode_of(self.dir, "activity.log"), 0o600)
        raw = Path(self.dir, "activity.log").read_text()
        markers = re.findall(r"\[REDACTED[^\]]*\]", stored)
        self.assertEqual(len(markers), 2)
        prints = {tag for m in markers for tag in re.findall(r"[0-9a-f]{8}", m)}
        self.assertTrue(prints)
        for text in ("Jonas", "supersecretvalue", TOKEN, TOKEN[:8], TOKEN[-4:], "REDACTED", "with ",
                     "\\u001b", "[31m", "source ", "entity ", *prints):
            self.assertNotIn(text, raw)

        entries = self.entries()
        common = {"ts", "event", "host_session_id", "connection", "client"}
        fields = {
            "write": {"memory_id", "agent_id"},
            "guard": {"field", "rule", "action", "memory_id"},
            "fork": {"branch_id", "agent_id", "name"},
            "merge": {"branch_id", "keys_applied", "keys_superseded", "tombstones_applied"},
            "discard": {"branch_id"},
        }
        for e in entries:
            self.assertEqual(set(e) - common - {"trust", "branch_id"}, fields[e["event"]] - {"branch_id"})
            self.assertEqual(e["client"], "some-client")
        self.assertEqual(len({e["host_session_id"] for e in entries}), 1)
        self.assertEqual(
            [e["memory_id"] for e in entries if e["event"] == "write"],
            [plain["memory_id"], secret["memory_id"], on_branch["memory_id"]],
        )
        guards = [(e["field"], e["memory_id"]) for e in entries if e["event"] == "guard"]
        for field in ("content", "scope", "fact_key", "source", "entities"):
            self.assertIn((field, secret["memory_id"]), guards)
        self.assertIn(("name", None), guards)
        names = {e["branch_id"]: e["name"] for e in entries if e["event"] == "fork"}
        self.assertEqual(names, {kept: "try it", dropped: None})

        # The next host counts them too.
        with McpClient(self.dir) as c:
            c.request("ping")
            with InspectionClient(self.dir) as host:
                (day,) = host.call("activity")["days"].values()
        self.assertEqual(
            (day["writes"], day["branch_writes"], day["tainted_writes"], day["quarantined_writes"]),
            (3, 1, 1, 0),
        )
        self.assertEqual((day["forks"], day["merges"], day["discards"]), (2, 1, 1))
        self.assertEqual((day["redactions"], day["rejections"]), (len(guards), 0))

    def test_a_rejected_write_is_there_without_a_memory(self) -> None:
        log = ActivityLog(self.dir, "s")
        with KibanOmega(self.dir, secret_guard="reject") as db:
            srv = KibanOmegaMcpServer(db, activity=log)
            self.assertIn("error", call(srv, "remember", content=INLINE))
        (entry,) = self.entries()
        self.assertEqual(
            (entry["event"], entry["field"], entry["rule"], entry["action"], entry["memory_id"]),
            ("guard", "content", "env", "reject", None),
        )
        log.close()

    def test_it_stays_small(self) -> None:
        log = ActivityLog(self.dir, "s", max_bytes=2000, kept=2)
        for _ in range(200):
            log.discard(1)
        log.close()
        files = sorted(p.name for p in Path(self.dir).iterdir())
        self.assertEqual(files, ["activity.log", "activity.log.1", "activity.log.2"])
        for name in files:
            self.assertLessEqual(os.path.getsize(os.path.join(self.dir, name)), 2000)
            self.assertEqual(mode_of(self.dir, name), 0o600)
        lines = sum(len(Path(self.dir, n).read_text().splitlines()) for n in files)
        again = ActivityLog(self.dir, "s")
        self.assertEqual(sum(d["discards"] for d in again.summary()["days"].values()), lines)

    def test_days_and_broken_lines(self) -> None:
        day = 86400
        good = [{"ts": n * day, "event": "write", "memory_id": "0" * 32} for n in (1, 1, 2)]
        good.append(
            {"ts": day, "event": "write", "branch_id": 5, "trust": "untrusted_external"}
        )
        bad = ["", "{", "[]", "3", '{"event":"write"}', '{"ts":"x","event":"write"}',
               '{"ts":1e300,"event":"write"}', '{"ts":NaN,"event":"write"}', '{"ts":1,"event":[]}',
               '{"ts":1,"event":"other"}', "[" * 100_000]
        path = Path(self.dir, "activity.log")
        path.write_text("\n".join([*bad, *map(json.dumps, good), '{"cut o']))
        log = ActivityLog(self.dir, "s")
        days = log.summary()["days"]
        self.assertEqual({d: c["writes"] for d, c in days.items()}, {"1970-01-02": 3, "1970-01-03": 1})
        self.assertEqual(days["1970-01-02"]["quarantined_writes"], 1)
        log.discard(1)
        log.close()
        self.assertEqual(json.loads(path.read_text().splitlines()[-1])["event"], "discard")

    def test_a_write_works_without_it(self) -> None:
        os.mkdir(os.path.join(self.dir, "activity.log"))
        errors = io.StringIO()
        with KibanOmega(self.dir) as db, contextlib.redirect_stderr(errors):
            srv = KibanOmegaMcpServer(db, activity=ActivityLog(self.dir, "s"))
            for n in range(2):
                self.assertIn("memory_id", call(srv, "remember", content=f"note {n}"))
        self.assertEqual(errors.getvalue().count("cannot write"), 1)

    def test_it_does_not_follow_a_link(self) -> None:
        other = Path(self.dir, "other")
        other.write_text("mine")
        os.symlink(other, os.path.join(self.dir, "activity.log"))
        with contextlib.redirect_stderr(io.StringIO()):
            ActivityLog(self.dir, "s").discard(1)
        self.assertEqual(other.read_text(), "mine")


class TestClientNames(unittest.TestCase):
    def label(self, info: object) -> tuple:
        session = Session()
        session.identify(info, lambda text: TOKEN not in text)
        return session.name, session.version

    def test_labels_are_cleaned(self) -> None:
        for given, want in [
            ("Claude Code", "Claude Code"),
            ("  a \n\t b  ", "a b"),
            ("\x1b[31mred\x1b[0m", "red"),
            ("\x1b]0;title\x07name", "name"),
            ("\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\", "link"),
            ("\x9b31mred", "red"),
            ("a\u202eb\u200bc\ud800d", "abcd"),
            ("\x1b", "unknown"),
            ("", "unknown"),
            (None, "unknown"),
            (["x"], "unknown"),
            ("x" * 5000, "x" * MAX_LABEL),
            (f"token {TOKEN}", "unknown"),
            ("x" * 40 + " " + TOKEN, "unknown"),  # Also if it would be cut in the middle.
        ]:
            with self.subTest(given=given):
                self.assertEqual(self.label({"name": given})[0], want)
        self.assertEqual(self.label({"name": "a", "version": "1.2\x1b[0m"}), ("a", "1.2"))
        for info in (None, [], "name", 3):
            self.assertEqual(self.label(info), ("unknown", None))

    def clients(self, directory: str) -> dict:
        with InspectionClient(directory) as host:
            return {c["name"]: c["version"] for c in host.call("clients")["clients"]}

    def test_each_connection_has_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as a:
            a.request("initialize", clientInfo={"name": "first", "version": "1"})
            with McpClient(tmp, wait=False) as b, McpClient(tmp, wait=False) as c:
                b.request("initialize", clientInfo={"name": "sec\x1b[1mond"})
                c.request("ping")
                self.assertEqual(self.clients(tmp), {"first": "1", "second": None, "unknown": None})
                b.tool("remember", content="From the second.")
                a.tool("remember", content="From the first.")
                with InspectionClient(tmp) as host:
                    recent = host.call("activity", recent=2)["recent"]
                self.assertEqual([e["client"] for e in recent], ["first", "second"])
            end = time.monotonic() + 30
            while self.clients(tmp) != {"first": "1"}:
                self.assertLess(time.monotonic(), end, "a client that left is still there")
                time.sleep(0.01)
            self.assertIsNone(CURRENT.get())

    def test_the_next_host_learns_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("initialize", clientInfo={"name": "some-client", "version": "7", "x": [1]})
            for sig in (signal.SIGKILL, signal.SIGTERM):
                os.kill(host_of(tmp), sig)
                wait_until_free(tmp)
                c.request("ping")
                self.assertEqual(self.clients(tmp), {"some-client": "7"})

    def test_a_host_from_before_this(self) -> None:
        """It answers a notification that it does not know with an empty line."""
        got = []
        with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
            with shared.socket_path(tmp) as path:
                listener.bind(path)
            listener.listen()

            def old_host() -> None:
                for _ in range(2):
                    conn, _ = listener.accept()
                    with conn, conn.makefile("rb") as requests:
                        conn.sendall(shared.GREETING)
                        for line in requests:
                            req = json.loads(line)
                            got.append(req["method"])
                            reply = {"id": req["id"]} if "id" in req else None
                            conn.sendall((json.dumps(reply) if reply else "").encode() + b"\n")

            thread = threading.Thread(target=old_host, daemon=True)
            thread.start()
            lines = [
                {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "n"}}},
                {"id": 2, "method": "ping"},
            ]
            out = io.BytesIO()
            real_open = shared.Connection.open
            opened = []

            def open_and_remember(directory: str) -> shared.Connection:
                opened.append(real_open(directory))
                return opened[-1]

            def requests():
                yield json.dumps(lines[0]).encode() + b"\n"
                opened[0].sock.shutdown(socket.SHUT_RDWR)  # The first host is gone.
                yield json.dumps(lines[1]).encode() + b"\n"

            with mock.patch.object(shared.Connection, "open", open_and_remember):
                shared.relay(tmp, requests(), out)
            thread.join(30)
        self.assertEqual(got, ["initialize", "notifications/kiban/client", "ping"])
        self.assertEqual([json.loads(x) for x in out.getvalue().splitlines()], [{"id": 1}, {"id": 2}])


class TestInspection(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())

    def test_it_shows_the_store_while_agents_use_it(self) -> None:
        with McpClient(self.dir) as c:
            c.request("initialize", clientInfo={"name": "some-client"})
            old = c.tool("remember", agent_id=4, content="Lives in Berlin.", fact_key="city",
                         entities=["Jonas", "Berlin"], source="mcp", scope="home")
            branch = c.tool("fork", agent_id=4, name="move")["branch_id"]
            new = c.tool("branch_remember", branch_id=branch, content="Lives in \x1b[31mOslo.",
                         fact_key="city")
            with InspectionClient(self.dir) as host:
                status = host.call("status")
                self.assertEqual(status["pid"], host_of(self.dir))
                self.assertEqual(status["secret_guard"], "redact")
                self.assertRegex(status["signer_id"], "^store-")

                (shown,) = host.call("branches")["branches"]
                self.assertEqual(
                    (shown["branch_id"], shown["name"], shown["client"], shown["agent_id"]),
                    (branch, "move", "some-client", 4),
                )
                self.assertEqual(host.call("branches", agent_id=5)["branches"], [])

                diff = host.call("diff", branch_id=branch)
                self.assertEqual(diff["diff_digest"], c.tool("branch_diff", branch_id=branch)["diff_digest"])
                (entry,) = diff["entries"]
                before, after = entry["before"], entry["after"]
                self.assertEqual(
                    (before["memory_id"], before["scope"], before["source"], before["text_preview"]),
                    (old["memory_id"], "home", "mcp", "Lives in Berlin."),
                )
                self.assertEqual((after["memory_id"], after["agent_id"]), (new["memory_id"], 4))
                self.assertEqual(after["text_preview"], "Lives in Oslo.")

                why = host.call("blame", memory_id=old["memory_id"], agent_id=4)
                self.assertEqual(sorted(why["entities"]), ["Berlin", "Jonas"])
                self.assertIs(why["verified"], True)
                c.tool("branch_discard", branch_id=branch)
                self.assertEqual(host.call("branches")["branches"], [])

                for code, method, params in [
                    (-32001, "blame", {"memory_id": "0" * 32}),
                    (-32001, "diff", {"branch_id": branch}),
                    (-32602, "blame", {"memory_id": "x"}),
                    (-32602, "diff", {}),
                    (-32602, "diff", {"branch_id": True}),
                    (-32602, "diff", {"branch_id": 2**64}),
                    (-32602, "branches", {"agent_id": -1}),
                    (-32602, "activity", {"recent": 10**9}),
                    (-32601, "tools/call", {"name": "forget"}),
                    (-32601, "remember", {"content": "x"}),
                ]:
                    with self.subTest(method=method, params=params):
                        with self.assertRaises(InspectionError) as raised:
                            host.call(method, **params)
                        self.assertEqual(raised.exception.code, code)
            self.assertEqual(mode_of(self.dir, "inspect.sock"), 0o600)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "inspect.sock")))

    def raw(self) -> socket.socket:
        sock = self.enterContext(socket.socket(socket.AF_UNIX))
        sock.settimeout(30)
        with shared.socket_path(self.dir, "inspect.sock") as path:
            sock.connect(path)
        self.assertEqual(sock.recv(len(GREETING), socket.MSG_WAITALL), GREETING)
        return sock

    def test_nonsense(self) -> None:
        with McpClient(self.dir) as c:
            c.request("ping")
            sock = self.raw()
            replies = sock.makefile("rb")
            for line, code in [(b"{", -32700), (b"[]", -32600), (b"[" * 60_000, -32700),
                               (b'{"method":"diff","params":[1]}', -32602), (b"\xff", -32700)]:
                sock.sendall(line + b"\n")
                self.assertEqual(json.loads(replies.readline())["error"]["code"], code)
            with contextlib.suppress(OSError):  # It hangs up on lines that are too long.
                sock.sendall(b"x" * 200_000)
                self.assertEqual(replies.readline(), b"")
            replies.close()
            sock.close()
            with InspectionClient(self.dir) as host:
                host.call("status")
            c.request("ping")

    def test_it_does_not_wait_for_the_model_and_ends_with_the_host(self) -> None:
        with FakeOllama() as ollama:
            env = {"KIBAN_OMEGA_EMBED_MODEL": "m", "KIBAN_OMEGA_EMBED_URL": ollama.url}
            with McpClient(self.dir, **env) as c:
                c.request("ping")
                ollama.hold("slow")
                c.start_tool("remember", content="slow")
                ollama.wait_until_held()
                with InspectionClient(self.dir) as host:
                    self.assertEqual(host.call("status")["embedding_model"], "m")
                ollama.go_on.set()
                c.finish_tool()
                sock = self.raw()
                os.kill(host_of(self.dir), signal.SIGTERM)
                self.assertEqual(sock.recv(1), b"")
                sock.close()
                wait_until_free(self.dir)
                c.request("ping")

    def test_whoever_watches_keeps_the_host(self) -> None:
        with McpClient(self.dir, wait=False) as c:
            c.request("ping")
            pid = host_of(self.dir)
            host = InspectionClient(self.dir)
        with host:  # The agent is gone, and an idle host would stop after 0.05 seconds.
            end = time.monotonic() + 30
            while host.call("clients")["clients"]:
                self.assertLess(time.monotonic(), end)
            time.sleep(0.5)
            self.assertEqual(host.call("status")["pid"], pid)
        wait_until_free(self.dir)


if __name__ == "__main__":
    unittest.main()

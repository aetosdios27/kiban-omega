"""Abuse hardening, canonical store resolution, and live host routing for the unified CLI."""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_kiban_omega import McpClient, host_of

from kiban_omega import KibanOmega
from kiban_omega_mcp import __main__ as entry
from kiban_omega_mcp import shared
from kiban_omega_mcp.cli import run_cli
from kiban_omega_mcp.inspection import GREETING, InspectionClient


@contextlib.contextmanager
def isolated_env(**overrides: object):
    keys = ("HOME", "KIBAN_OMEGA_DIR", "KIBAN_OMEGA_SECRET_GUARD")
    saved = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_cli_capture(
    argv: list,
    *,
    stdin: object = None,
    env: dict | None = None,
) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        if env is not None:
            stack.enter_context(isolated_env(**env))
        if stdin is not None:
            stack.enter_context(mock.patch.object(sys, "stdin", stdin))
        try:
            code = run_cli(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def make_store(directory: str, *, text: str = "Residence is Berlin.", fact_key: str | None = None) -> str:
    os.makedirs(directory, exist_ok=True)
    with KibanOmega(directory, num_lanes=2) as db:
        mid, _ = db.put_memory_cognitive(
            0,
            text,
            fact_key=fact_key,
            ts_secs=100.0,
            valid_from=100.0 if fact_key else None,
        )
    return mid.to_hex()


class TestCanonicalStoreResolver(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name

    def legacy_paths(self) -> tuple:
        base = Path(self.home)
        return base / ".kiban-memory", base / ".local" / "share" / "kiban-omega"

    def test_both_legacy_defaults_is_ambiguous_exit_78(self) -> None:
        mcp, cli = self.legacy_paths()
        make_store(str(mcp), text="MCP legacy memory.")
        make_store(str(cli), text="CLI legacy memory.")
        with isolated_env(HOME=self.home):
            for argv in (
                ["search", "legacy"],
                ["show", "--fact", "user:city"],
                ["forget", "--fact", "user:city"],
                ["doctor"],
            ):
                with self.subTest(argv=argv):
                    code, out, err = run_cli_capture(argv)
                    self.assertEqual(code, 78)
                    self.assertEqual(out, "")
                    self.assertIn(str(mcp), err)
                    self.assertIn(str(cli), err)
        with self.assertRaises(shared.StoreError) as raised:
            shared.resolve_store(create=True, environ={"HOME": self.home})
        self.assertEqual(raised.exception.code, 78)

    def test_missing_store_does_not_create_anything_for_read_commands(self) -> None:
        missing = os.path.join(self.home, "does-not-exist")
        commands = [
            ["search", "anything"],
            ["show", "0" * 32],
            ["show", "--fact", "user:city"],
            ["forget", "0" * 32],
            ["forget", "--fact", "user:city"],
            ["doctor"],
        ]
        for command in commands:
            with self.subTest(command=command):
                code, out, err = run_cli_capture(
                    ["--dir", missing, *command], env={"HOME": self.home}
                )
                self.assertEqual(code, 3)
                self.assertEqual(out, "")
                self.assertTrue(err.strip())
                self.assertFalse(os.path.exists(missing))
        self.assertEqual(os.listdir(self.home), [])

    def test_missing_default_does_not_create_legacy_store(self) -> None:
        with isolated_env(HOME=self.home):
            code, out, err = run_cli_capture(["search", "anything"])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertIn(".kiban-memory", err)
        self.assertFalse(os.path.exists(os.path.join(self.home, ".kiban-memory")))
        self.assertFalse(os.path.exists(os.path.join(self.home, ".local")))

    def test_empty_existing_directory_is_not_a_store(self) -> None:
        empty = os.path.join(self.home, "empty")
        os.mkdir(empty)
        for command in (["search", "x"], ["show", "--fact", "user:city"], ["doctor"]):
            with self.subTest(command=command):
                code, _, _ = run_cli_capture(["--dir", empty, *command])
                self.assertEqual(code, 3)
                self.assertEqual(os.listdir(empty), [])

    def test_single_legacy_default_and_config_priority(self) -> None:
        mcp, cli = self.legacy_paths()
        make_store(str(cli), text="Only the old CLI store exists.")
        with isolated_env(HOME=self.home):
            self.assertEqual(shared.resolve_store(require_store=True), str(cli))
            code, out, err = run_cli_capture(["search", "old CLI", "--json"])
            self.assertEqual(code, 0, err)
            self.assertEqual(
                [h["content"] for h in json.loads(out)["hits"]],
                ["Only the old CLI store exists."],
            )

        configured = os.path.join(self.home, "configured-store")
        make_store(configured, text="Configured store memory.")
        config_path = Path(self.home, ".config", "kiban", "config.toml")
        config_path.parent.mkdir(parents=True)
        config_path.write_text(f'store = "{configured}"\n', encoding="utf-8")
        with isolated_env(HOME=self.home):
            self.assertEqual(shared.resolve_store(require_store=True), configured)
            code, out, _ = run_cli_capture(["search", "Configured", "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(
                [h["content"] for h in json.loads(out)["hits"]],
                ["Configured store memory."],
            )
            # Environment beats config; explicit --dir beats environment.
            env_store = os.path.join(self.home, "env-store")
            make_store(env_store, text="Environment store memory.")
            with isolated_env(HOME=self.home, KIBAN_OMEGA_DIR=env_store):
                self.assertEqual(shared.resolve_store(require_store=True), env_store)
                explicit = os.path.join(self.home, "explicit-store")
                make_store(explicit, text="Explicit store memory.")
                self.assertEqual(
                    shared.resolve_store(explicit, require_store=True), explicit
                )


class TestCliValidationAndOutput(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.memory_id = make_store(
            self.dir, text="Residence is Berlin.", fact_key="user:city"
        )

    def run_cli(self, args: list, *, stdin: object = None) -> tuple:
        return run_cli_capture(["--dir", self.dir, *args], stdin=stdin)

    def test_global_flags_after_subcommand(self) -> None:
        code, out, err = self.run_cli(["search", "Residence", "--json"])
        self.assertEqual(code, 0, err)
        hits = json.loads(out)["hits"]
        self.assertEqual(hits[0]["content"], "Residence is Berlin.")
        code, out, err = self.run_cli(["search", "Residence", "--agent", "0", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["hits"][0]["memory_id"], self.memory_id)

    def test_search_dash_reads_query_from_stdin(self) -> None:
        for stdin in (io.StringIO("Residence\n"), io.BytesIO(b"Residence\n")):
            with self.subTest(stdin=type(stdin).__name__):
                if isinstance(stdin, io.BytesIO):
                    wrapper = type("Stdin", (), {"buffer": stdin})()
                else:
                    wrapper = stdin
                code, out, err = self.run_cli(["search", "-", "--json"], stdin=wrapper)
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)["hits"][0]["content"], "Residence is Berlin.")

    def test_invalid_arguments_exit_2(self) -> None:
        bad_argv = [
            ["search", "x", "--k", "0"],
            ["search", "x", "--k", "-1"],
            ["search", "x", "--k", "1001"],
            ["search", "x", "--k", "100001"],
            ["search", "x", "--as-of", "nan"],
            ["search", "x", "--as-of", "inf"],
            ["search", "x", "--as-of-tx", "-inf"],
            ["search", "x\0y"],
            ["search", "--k", "0", "-"],
            ["show", "--fact", ""],
            ["show", "--fact", "   "],
            ["show", "--fact", "user\0city"],
            ["show", "0" * 32, "--fact", "user:city"],
            ["forget", "--fact", ""],
            ["forget", "--fact", "user\0city"],
            ["show", "not-a-memory-id"],
        ]
        for argv in bad_argv:
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(argv, stdin=io.StringIO("x"))
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertTrue(err.strip())

    def test_terminal_escapes_are_stripped_from_human_output(self) -> None:
        evil = (
            "Safe \x1b]0;HACKED_TITLE\x07\x1b[2J title "
            "\u202e reversed \u200b hidden\nsecond line\x07"
        )
        with KibanOmega(self.dir, num_lanes=2) as db:
            mid, _ = db.put_memory_cognitive(
                0, evil, fact_key="evil:key", ts_secs=200.0, valid_from=200.0
            )
        mid_hex = mid.to_hex()
        for argv in (
            ["search", "Safe"],
            ["show", mid_hex],
            ["show", "--fact", "evil:key"],
            ["log", "evil:key"],
        ):
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(argv)
                self.assertEqual(code, 0, err)
                self.assertNotIn("\x1b", out)
                self.assertNotIn("\x07", out)
                self.assertNotIn("\u202e", out)
                self.assertNotIn("\u200b", out)
                self.assertNotIn("HACKED_TITLE", out)
                self.assertIn("Safe", out)
        # JSON is clean and parseable with no raw terminal escapes.
        code, out, err = self.run_cli(["search", "Safe", "--json"])
        self.assertEqual(code, 0, err)
        self.assertNotIn("\x1b", out)
        parsed = json.loads(out)
        self.assertEqual(len(parsed["hits"]), 1)

    def test_not_found_exit_1_and_aliases_still_work(self) -> None:
        code, out, _ = self.run_cli(["show", "0" * 32])
        self.assertEqual(code, 1)
        self.assertEqual(out.strip(), "not found")
        code, out, _ = self.run_cli(["show", "0" * 32, "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out), {"found": False, "memory_id": "0" * 32})

        code, out, err = self.run_cli(["why", self.memory_id, "--json"])
        self.assertEqual(code, 0, err)
        self.assertIn("commitment_valid", json.loads(out))
        code, out, err = self.run_cli(["log", "user:city", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(len(json.loads(out)["versions"]), 1)

        code, out, err = self.run_cli(["forget-fact", "user:city", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["deleted"], [self.memory_id])
        code, _, _ = self.run_cli(["forget-fact", "user:city"])
        self.assertEqual(code, 1)

    def test_doctor_reports_healthy_store_offline(self) -> None:
        code, out, err = self.run_cli(["doctor", "--json"])
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertTrue(report["store"]["ok"])
        self.assertFalse(report["host"]["running"])
        self.assertEqual(report["lock"]["state"], "free")
        self.assertTrue(report["disk"]["ok"])
        self.assertIn("configured", report["embedder"])


class TestLiveHostRouting(unittest.TestCase):
    def test_cli_uses_running_host_and_never_breaks_its_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("initialize", clientInfo={"name": "cli-abuse"})
            old = c.tool("remember", content="Residence is Berlin.", fact_key="user:city")
            other = c.tool("remember", content="Lives in Lisbon.")
            pid = host_of(tmp)

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "search", "Berlin"]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["hits"][0]["memory_id"], old["memory_id"])

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "show", old["memory_id"]]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["memory_id"], old["memory_id"])

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "show", "--fact", "user:city"]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(
                json.loads(out)["versions"][0]["memory_id"], old["memory_id"]
            )

            code, out, err = run_cli_capture(["--dir", tmp, "--json", "doctor"])
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertTrue(report["host"]["running"])
            self.assertEqual(report["host"]["pid"], pid)
            self.assertEqual(report["host"]["secret_guard"], "redact")

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "forget", "--fact", "user:city"]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["deleted"], [old["memory_id"]])
            self.assertEqual(host_of(tmp), pid)

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "forget", other["memory_id"]]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["forgotten"], [other["memory_id"]])
            self.assertEqual(host_of(tmp), pid)

            self.assertFalse(c.tool("recall_by_id", memory_id=old["memory_id"])["found"])
            self.assertEqual(c.tool("search", query="Berlin")["hits"], [])
            self.assertEqual(c.tool("search", query="Lisbon")["hits"], [])

    def test_concurrent_writes_and_cli_calls_have_no_lock_errors_or_lost_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("ping")
            doomed = c.tool("remember", content="doomed memory", fact_key="doomed")
            written = []
            errors = []

            def writer() -> None:
                try:
                    for i in range(20):
                        written.append(
                            c.tool("remember", content=f"concurrent note {i}")["memory_id"]
                        )
                except Exception as e:  # pragma: no cover - reported below
                    errors.append(e)

            thread = threading.Thread(target=writer)
            thread.start()
            try:
                for _ in range(8):
                    code, out, err = run_cli_capture(
                        ["--dir", tmp, "--json", "search", "concurrent"]
                    )
                    self.assertEqual(code, 0, err)
                    self.assertIn("hits", json.loads(out))
                    code, _, err = run_cli_capture(
                        ["--dir", tmp, "show", doomed["memory_id"]]
                    )
                    self.assertEqual(code, 0, err)
            finally:
                thread.join(60)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(len(written), 20)

            code, out, err = run_cli_capture(
                ["--dir", tmp, "--json", "forget", doomed["memory_id"]]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["forgotten"], [doomed["memory_id"]])
            self.assertFalse(c.tool("recall_by_id", memory_id=doomed["memory_id"])["found"])
            for mem_id in written:
                self.assertTrue(c.tool("recall_by_id", memory_id=mem_id)["found"])
            # The host is still the same process and still healthy.
            self.assertNotEqual(host_of(tmp), os.getpid())
            self.assertEqual(c.request("ping")["result"], {})

    def test_host_reports_configured_secret_guard_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with McpClient(tmp, KIBAN_OMEGA_SECRET_GUARD="reject") as c:
                c.request("ping")
                with InspectionClient(tmp) as host:
                    self.assertEqual(host.call("status")["secret_guard"], "reject")
                code, out, err = run_cli_capture(["--dir", tmp, "--json", "doctor"])
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)["host"]["secret_guard"], "reject")


class TestInspectionHardening(unittest.TestCase):
    def test_concurrent_connections_are_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, McpClient(tmp) as c:
            c.request("ping")
            sockets = []
            try:
                for _ in range(16):
                    sock = socket.socket(socket.AF_UNIX)
                    sock.settimeout(10)
                    with shared.socket_path(tmp, "inspect.sock") as path:
                        sock.connect(path)
                    self.assertEqual(sock.recv(len(GREETING), socket.MSG_WAITALL), GREETING)
                    sockets.append(sock)
                extra = socket.socket(socket.AF_UNIX)
                extra.settimeout(10)
                with shared.socket_path(tmp, "inspect.sock") as path:
                    extra.connect(path)
                self.assertEqual(extra.recv(1), b"")
                extra.close()
            finally:
                for sock in sockets:
                    sock.close()
            deadline = time.monotonic() + 5
            while True:
                try:
                    with InspectionClient(tmp) as host:
                        self.assertIn("pid", host.call("status"))
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.02)

    def test_inspection_call_has_a_read_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            listener = socket.socket(socket.AF_UNIX)
            path = os.path.join(tmp, "inspect.sock")
            listener.bind(path)
            listener.listen(1)

            def fake_host() -> None:
                conn, _ = listener.accept()
                with conn:
                    conn.sendall(GREETING)
                    conn.makefile("rb").readline()
                    time.sleep(0.5)

            thread = threading.Thread(target=fake_host)
            thread.start()
            try:
                with InspectionClient(tmp, timeout=0.1) as client:
                    with self.assertRaises(TimeoutError):
                        client.call("status")
            finally:
                thread.join(5)
                listener.close()
            self.assertFalse(thread.is_alive())


class TestUnifiedEntrypoint(unittest.TestCase):
    def test_bare_tty_prints_help_without_creating_a_store(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            out = io.StringIO()
            fake_stdin = type("TtyStdin", (), {"isatty": lambda self: True})()
            with isolated_env(HOME=home), contextlib.redirect_stdout(out), mock.patch.object(
                sys, "argv", ["kiban"]
            ), mock.patch.object(sys, "stdin", fake_stdin):
                with self.assertRaises(SystemExit) as raised:
                    entry.main()
            self.assertEqual(raised.exception.code, 0)
            self.assertIn("usage:", out.getvalue())
            self.assertEqual(os.listdir(home), [])

    def test_ambiguous_store_exits_78_from_mcp_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            make_store(os.path.join(home, ".kiban-memory"))
            make_store(os.path.join(home, ".local", "share", "kiban-omega"))
            err = io.StringIO()
            with isolated_env(HOME=home), contextlib.redirect_stderr(err), mock.patch.object(
                sys, "argv", ["kiban"]
            ), mock.patch.object(
                sys, "stdin", type("Pipe", (), {"isatty": lambda self: False})()
            ):
                with self.assertRaises(SystemExit) as raised:
                    entry.main()
            self.assertEqual(raised.exception.code, 78)
            self.assertIn(".kiban-memory", err.getvalue())
            self.assertIn("kiban-omega", err.getvalue())


if __name__ == "__main__":
    unittest.main()

"""End-to-end integration tests for the unified CLI + Git-native shared brain + MCP propose."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from kiban_omega import KibanOmega
from kiban_omega_mcp import cli, repo_brain
from kiban_omega_mcp.server import KibanOmegaMcpServer


def _run_cli(argv: list[str], env_override: dict[str, str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    old_env = {k: os.environ.get(k) for k in env_override}
    os.environ.update(env_override)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.run_cli(argv)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return code, stdout.getvalue(), stderr.getvalue()


class UnifiedCliGitBrainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.name", "Dev"], cwd=self.repo, check=True)

        self.src = self.repo / "src"
        self.src.mkdir()
        self.target_file = self.src / "billing.py"
        self.target_file.write_text(
            "def retry_limit():\n"
            "    # 3 days max retry window\n"
            "    return 72\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=self.repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=self.repo, check=True)

        self.store_dir = self.root / "private_store"
        self.store_dir.mkdir()
        self.trusted_file = self.root / "trusted_repos.json"
        self.proposals_dir = self.root / "proposals"
        self.env = {
            "KIBAN_TRUSTED_REPOS": str(self.trusted_file),
            "KIBAN_PROPOSALS_DIR": str(self.proposals_dir),
            "KIBAN_OMEGA_DIR": str(self.store_dir),
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_end_to_end_lifecycle(self) -> None:
        # 1. Seed a private memory and propose a shared memory through MCP.
        with KibanOmega(str(self.store_dir), num_lanes=2) as db:
            srv = KibanOmegaMcpServer(db)
            rem_resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "tools/call",
                    "params": {
                        "name": "remember",
                        "arguments": {
                            "content": "Personal note: retry billing locally with mock clock",
                            "scope": "private",
                            "fact_key": "dev:note",
                        },
                    },
                }
            )
            assert rem_resp is not None and not rem_resp["result"].get("isError")
            db.sync_all()

            old_prop = os.environ.get("KIBAN_PROPOSALS_DIR")
            os.environ["KIBAN_PROPOSALS_DIR"] = str(self.proposals_dir)
            try:
                resp = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "propose",
                            "arguments": {
                                "repo": str(self.repo),
                                "scope": "payments",
                                "key": "retry_window",
                                "text": "Stripe billing retries stop after 72 hours.",
                                "ents": ["stripe", "billing"],
                                "cites": [{"path": "src/billing.py", "symbol": "retry_limit"}],
                                "reason": "Avoid duplicate retry loops",
                            },
                        },
                    }
                )
            finally:
                if old_prop is None:
                    os.environ.pop("KIBAN_PROPOSALS_DIR", None)
                else:
                    os.environ["KIBAN_PROPOSALS_DIR"] = old_prop

            assert resp is not None
            payload = json.loads(resp["result"]["content"][0]["text"])
            proposal_id = payload["proposal_id"]
            self.assertEqual(payload["status"], "pending")

        # MCP propose must NEVER touch .kiban/mem directly.
        self.assertFalse((self.repo / ".kiban" / "mem").exists())

        # 2. kiban init creates .kiban/mem + .gitattributes and trusts the repo.
        code, out, err = _run_cli(["init", "--repo", str(self.repo), "--json"], self.env)
        self.assertEqual(code, 0, err)
        init_data = json.loads(out)
        self.assertTrue(init_data["trusted"])
        self.assertTrue((self.repo / ".kiban" / ".gitattributes").is_file())

        # 3. kiban share lists pending proposals and accepts the staged proposal.
        code, out, err = _run_cli(["share", "--repo", str(self.repo), "--json"], self.env)
        self.assertEqual(code, 0, err)
        listed = json.loads(out)["proposals"]
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], proposal_id)

        code, out, err = _run_cli(["share", proposal_id, "--repo", str(self.repo), "--json"], self.env)
        self.assertEqual(code, 0, err)
        shared_rec = json.loads(out)
        record_id = shared_rec["id"]
        self.assertTrue(Path(shared_rec["path"]).is_file())

        # 4. kiban search returns both private and repo hits with clear visibility labels and fresh citation.
        code, out, err = _run_cli(
            ["search", "billing", "--repo", str(self.repo), "--dir", str(self.store_dir), "--json"],
            self.env,
        )
        self.assertEqual(code, 0, err)
        hits = json.loads(out)["hits"]
        visibilities = {h["visibility"] for h in hits}
        self.assertIn("private", visibilities)
        self.assertIn("repo", visibilities)
        repo_hit = next(h for h in hits if h["visibility"] == "repo")
        self.assertEqual(repo_hit["memory_id"], record_id)
        self.assertEqual(repo_hit["staleness"], "fresh")

        # 5. Whitespace/comment reformat keeps citation fresh; logic change marks it cited_code_changed.
        self.target_file.write_text(
            "def retry_limit():\n"
            "    # updated comment only\n"
            "    return    72\n",
            encoding="utf-8",
        )
        code, out, err = _run_cli(
            ["search", "billing", "--repo", str(self.repo), "--dir", str(self.store_dir), "--json"],
            self.env,
        )
        self.assertEqual(code, 0, err)
        repo_hit = next(h for h in json.loads(out)["hits"] if h["visibility"] == "repo")
        self.assertEqual(repo_hit["staleness"], "fresh")

        self.target_file.write_text(
            "def retry_limit():\n"
            "    return 48\n",
            encoding="utf-8",
        )
        code, out, err = _run_cli(
            ["search", "billing", "--repo", str(self.repo), "--dir", str(self.store_dir), "--json"],
            self.env,
        )
        self.assertEqual(code, 0, err)
        repo_hit = next(h for h in json.loads(out)["hits"] if h["visibility"] == "repo")
        self.assertEqual(repo_hit["staleness"], "cited_code_changed")

        # 6. kiban check exits 0 with a staleness warning (never fails CI on staleness alone).
        code, out, err = _run_cli(["check", "--repo", str(self.repo), "--json"], self.env)
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertTrue(any("cited_code_changed" in w for w in report["warnings"]))

        # 7. kiban forget refuses a shared repo ID and points to kiban unshare.
        code, out, err = _run_cli(
            ["forget", record_id, "--repo", str(self.repo), "--dir", str(self.store_dir)],
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("kiban unshare", err)

        # 8. kiban unshare writes an add-only del record and retracts it from search.
        code, out, err = _run_cli(
            ["unshare", record_id, "--scope", "payments", "--repo", str(self.repo), "--json"],
            self.env,
        )
        self.assertEqual(code, 0, err)
        retracted = json.loads(out)
        self.assertEqual(retracted["op"], "del")
        self.assertIn("Git history", retracted["notice"])

        code, out, err = _run_cli(
            ["search", "billing", "--repo", str(self.repo), "--dir", str(self.store_dir), "--json"],
            self.env,
        )
        self.assertEqual(code, 0, err)
        repo_hits = [h for h in json.loads(out)["hits"] if h["visibility"] == "repo"]
        self.assertEqual(repo_hits, [])

    def test_share_rejects_inline_env_secret(self) -> None:
        code, _, err = _run_cli(["init", "--repo", str(self.repo)], self.env)
        self.assertEqual(code, 0, err)

        prop = repo_brain.propose_share(
            self.repo,
            text="Local dev uses DB_PASSWORD=supersecretvalue123",
            scope="dev",
            key="db_pass",
            queue_dir=self.proposals_dir,
        )
        code, _, err = _run_cli(["share", prop["id"], "--repo", str(self.repo)], self.env)
        self.assertEqual(code, 4)
        self.assertIn("secret", err.lower())
        self.assertEqual(list((self.repo / ".kiban" / "mem").rglob("*.json")), [])


if __name__ == "__main__":
    unittest.main()

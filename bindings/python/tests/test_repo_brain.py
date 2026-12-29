"""Tests for git-native shared memory, staleness checks and staged proposals."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PY_ROOT = Path(__file__).resolve().parents[1]
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from kiban_omega_mcp import repo_brain
from kiban_omega_mcp.repo_brain import (
    GITATTRIBUTES_TEXT,
    RepoBrain,
    SecretRejected,
    accept_proposal,
    canonical_bytes,
    check_repo,
    propose_share,
    record_hash,
    trust_repo,
    unshare_fact,
)
from kiban_omega_mcp import staleness


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class RepoBrainTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry_path = self.root / "trusted_repos.json"
        self.proposals_dir = self.root / "proposals"
        env = mock.patch.dict(
            os.environ,
            {
                "KIBAN_TRUSTED_REPOS": str(self.registry_path),
                "KIBAN_PROPOSALS_DIR": str(self.proposals_dir),
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def init_repo(self, name: str = "repo") -> Path:
        repo = self.root / name
        repo.mkdir()
        self.assertEqual(git(repo, "init", "-b", "main").returncode, 0)
        self.assertEqual(git(repo, "config", "user.email", "test@example.com").returncode, 0)
        self.assertEqual(git(repo, "config", "user.name", "Test User").returncode, 0)
        (repo / "README.md").write_text("seed\n", encoding="utf-8")
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "seed").returncode, 0)
        return repo

    def share(
        self,
        repo: Path,
        scope: str,
        key: str,
        text: str,
        *,
        ents=None,
        cites=None,
        requires=None,
        reason: str = "test",
    ) -> dict:
        proposal = propose_share(
            repo,
            text,
            scope,
            key,
            ents=ents or [],
            cites=cites or [],
            requires=requires or [],
            reason=reason,
        )
        return accept_proposal(proposal["id"], None)

    def test_real_git_two_branch_merge_and_parallel_unshare(self) -> None:
        repo = self.init_repo()
        self.assertEqual(git(repo, "checkout", "-b", "branch-a", "main").returncode, 0)
        ids_a = []
        for i in range(50):
            result = self.share(repo, "auth", f"a-{i}", f"fact from branch A number {i}")
            ids_a.append(result["id"])
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "50 facts on A").returncode, 0)

        self.assertEqual(git(repo, "checkout", "main").returncode, 0)
        self.assertEqual(git(repo, "checkout", "-b", "branch-b", "main").returncode, 0)
        ids_b = []
        for i in range(50):
            result = self.share(repo, "auth", f"b-{i}", f"fact from branch B number {i}")
            ids_b.append(result["id"])
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "50 facts on B").returncode, 0)

        self.assertEqual(git(repo, "checkout", "branch-a").returncode, 0)
        merge = git(repo, "merge", "--no-edit", "branch-b")
        self.assertEqual(merge.returncode, 0, merge.stdout + merge.stderr)
        self.assertNotIn("CONFLICT", merge.stdout + merge.stderr)

        attributes = (repo / ".kiban" / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn(GITATTRIBUTES_TEXT.strip(), attributes)
        trust_repo(repo)
        brain = RepoBrain(repo)
        facts = brain.facts()
        self.assertEqual(len(facts), 100)
        self.assertEqual({f["key"] for f in facts}, {f"a-{i}" for i in range(50)} | {f"b-{i}" for i in range(50)})
        self.assertTrue(all(f["visibility"] == "repo" for f in facts))
        self.assertTrue(all(f["disagreement"] is False for f in facts))

        self.assertEqual(git(repo, "checkout", "-b", "branch-c", "branch-a").returncode, 0)
        unshare_fact(repo, "auth", [ids_a[0]])
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "retract A0 on C").returncode, 0)

        self.assertEqual(git(repo, "checkout", "-b", "branch-d", "branch-a").returncode, 0)
        unshare_fact(repo, "auth", [ids_b[0], ids_a[0]])
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "retract B0 and A0 on D").returncode, 0)

        self.assertEqual(git(repo, "checkout", "branch-c").returncode, 0)
        merge_dels = git(repo, "merge", "--no-edit", "branch-d")
        self.assertEqual(merge_dels.returncode, 0, merge_dels.stdout + merge_dels.stderr)
        self.assertNotIn("CONFLICT", merge_dels.stdout + merge_dels.stderr)

        files_after = list((repo / ".kiban" / "mem").rglob("*.json"))
        self.assertEqual(len(files_after), 102)
        after = RepoBrain(repo).facts()
        self.assertEqual(len(after), 98)
        self.assertNotIn(ids_a[0], {f["id"] for f in after})
        self.assertNotIn(ids_b[0], {f["id"] for f in after})

    def test_competing_heads_surface_both_with_disagreement(self) -> None:
        repo = self.init_repo()
        self.assertEqual(git(repo, "checkout", "-b", "one", "main").returncode, 0)
        first = self.share(repo, "auth", "webhook", "Webhook signature is HMAC-SHA256")
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "one").returncode, 0)

        self.assertEqual(git(repo, "checkout", "-b", "two", "main").returncode, 0)
        second = self.share(repo, "auth", "webhook", "Webhook signature is Ed25519")
        self.assertEqual(git(repo, "add", "-A").returncode, 0)
        self.assertEqual(git(repo, "commit", "-m", "two").returncode, 0)

        merge = git(repo, "merge", "--no-edit", "one")
        self.assertEqual(merge.returncode, 0, merge.stdout + merge.stderr)

        trust_repo(repo)
        brain = RepoBrain(repo)
        heads = brain.current_heads("auth", "webhook")
        self.assertEqual(len(heads), 2)
        self.assertEqual({h["id"] for h in heads}, {first["id"], second["id"]})
        self.assertTrue(all(h["disagreement"] is True for h in heads))
        self.assertTrue(all(h["visibility"] == "repo" for h in heads))
        self.assertEqual(len(brain.disagreements()), 1)
        self.assertEqual(len(brain.facts(scope="auth")), 2)

        report = check_repo(repo)
        self.assertTrue(report["ok"])
        self.assertTrue(any("competing heads" in w for w in report["warnings"]))

    def test_normalized_token_staleness(self) -> None:
        repo = self.root / "code"
        src = repo / "src" / "lib.rs"
        src.parent.mkdir(parents=True)
        original = (
            'pub fn verify_webhook(sig: &str, body: &str) -> bool {\n'
            '    sig == "ok" && !body.is_empty()\n'
            '}\n'
        )
        src.write_text(original, encoding="utf-8")
        digest = staleness.compute_digest(repo, "src/lib.rs", "verify_webhook")
        self.assertIsNotNone(digest)
        self.assertEqual(len(digest), 64)
        cite = {"path": "src/lib.rs", "symbol": "verify_webhook", "digest": digest}
        self.assertEqual(staleness.staleness_status(cite, repo), "fresh")

        formatted = (
            "// documentation comment\n"
            "pub fn verify_webhook(\n"
            "    sig: &str,\n"
            "    body: &str\n"
            ") -> bool\n"
            "{\n"
            "    /* a block comment */\n"
            '    sig == "ok" && !body.is_empty()\n'
            "}\n"
        )
        src.write_text(formatted, encoding="utf-8")
        self.assertEqual(staleness.staleness_status(cite, repo), "fresh")

        changed = formatted.replace("&&", "||")
        src.write_text(changed, encoding="utf-8")
        result = staleness.check_citation(cite, repo)
        self.assertEqual(result["status"], "cited_code_changed")
        self.assertNotEqual(result["actual"], digest)

        src.write_text("pub fn something_else() -> bool { true }\n", encoding="utf-8")
        self.assertEqual(staleness.staleness_status(cite, repo), "symbol_missing")
        src.unlink()
        self.assertEqual(staleness.staleness_status(cite, repo), "file_missing")

        python_src = repo / "app.py"
        python_words = "def check(x: int) -> int:\n    # old comment\n    return x + 1\n"
        python_src.write_text(python_words, encoding="utf-8")
        py_digest = staleness.compute_digest(repo, "app.py", "check")
        py_cite = {"path": "app.py", "symbol": "check", "digest": py_digest}
        python_src.write_text(
            "def check(\n        x: int\n) -> int:\n    # new comment\n    return   x   +   1\n",
            encoding="utf-8",
        )
        self.assertEqual(staleness.staleness_status(py_cite, repo), "fresh")
        python_src.write_text(
            "def check(x: int) -> int:\n    return x - 1\n", encoding="utf-8"
        )
        self.assertEqual(staleness.staleness_status(py_cite, repo), "cited_code_changed")

        ts_src = repo / "auth.ts"
        ts_src.write_text("export function check(x: number) {\n  return x > 1;\n}\n", encoding="utf-8")
        ts_digest = staleness.compute_digest(repo, "auth.ts", "check")
        ts_cite = {"path": "auth.ts", "symbol": "check", "digest": ts_digest}
        ts_src.write_text("export function check(x: number)\n{\n  // note\n  return x > 1;\n}\n", encoding="utf-8")
        self.assertEqual(staleness.staleness_status(ts_cite, repo), "fresh")
        ts_src.write_text("export function check(x: number) {\n  return x >= 1;\n}\n", encoding="utf-8")
        self.assertEqual(staleness.staleness_status(ts_cite, repo), "cited_code_changed")

        md = repo / "README.md"
        md.write_text("# Webhooks\nVerify first.\n\n## Retry\nBack off.\n", encoding="utf-8")
        md_digest = staleness.compute_digest(repo, "README.md", "Webhooks")
        md_cite = {"path": "README.md", "symbol": "Webhooks", "digest": md_digest}
        md.write_text("# Webhooks\n\nVerify   first.\n\n## Retry\nBack off.\n", encoding="utf-8")
        self.assertEqual(staleness.staleness_status(md_cite, repo), "fresh")
        md.write_text("# Webhooks\nVerify second.\n\n## Retry\nBack off.\n", encoding="utf-8")
        self.assertEqual(staleness.staleness_status(md_cite, repo), "cited_code_changed")

    def test_untrusted_clone_has_no_facts_until_trusted(self) -> None:
        source = self.init_repo("source")
        result = self.share(
            source,
            "auth",
            "stripe:webhook",
            "Verify the Stripe signature before enqueueing the event.",
            ents=["Stripe"],
            requires=[{"provider": "hyperion", "credential": "STRIPE_KEY"}],
        )
        self.assertEqual(git(source, "add", "-A").returncode, 0)
        self.assertEqual(git(source, "commit", "-m", "shared fact").returncode, 0)

        clone = self.root / "clone"
        clone_result = subprocess.run(
            ["git", "clone", str(source), str(clone)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(clone_result.returncode, 0, clone_result.stderr)
        self.assertTrue(list((clone / ".kiban" / "mem" / "auth").glob("*.json")))

        untrusted = RepoBrain(clone)
        self.assertFalse(untrusted.trusted)
        self.assertEqual(untrusted.facts(), [])
        self.assertEqual(untrusted.raw_records(), [])

        canonical = trust_repo(clone)
        registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.assertIn(canonical, registry)
        facts = untrusted.facts()
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["id"], result["id"])
        self.assertEqual(facts[0]["visibility"], "repo")
        self.assertEqual(facts[0]["ents"], ["Stripe"])
        self.assertEqual(facts[0]["requires"], [{"provider": "hyperion", "credential": "STRIPE_KEY"}])

        brain = untrusted
        self.assertEqual(brain.load_stats["parsed"], 1)
        brain.refresh()
        self.assertEqual(brain.load_stats["parsed"], 0)
        self.assertEqual(brain.load_stats["reused"], 1)
        self.share(clone, "auth", "second:key", "Another repo fact")
        brain.refresh()
        self.assertEqual(brain.load_stats["parsed"], 1)
        self.assertEqual(brain.load_stats["reused"], 1)
        self.assertEqual(len(brain.facts()), 2)

    def test_secret_proposals_rejected_before_touching_mem(self) -> None:
        repo = self.root / "secret-repo"
        repo.mkdir()
        self.assertEqual(git(repo, "init", "-b", "main").returncode, 0)
        secrets = [
            "AKIA" + "IOSFODNN7EXAMPLE",
            "gh" + "p_" + "0123456789abcdefghijklmnopqrstuvwxyz",
            "postgres://admin:s3cretpass@db.internal:5432/app",
            "sk_" + "live_" + "0123456789abcdef012345",
        ]
        for index, secret in enumerate(secrets):
            with self.assertRaises(SecretRejected):
                propose_share(
                    repo,
                    f"Use credential {secret} for access",
                    "auth",
                    f"secret-{index}",
                    [],
                    [],
                    [],
                    "secret test",
                )
            self.assertFalse((repo / ".kiban" / "mem").exists())
            self.assertEqual(list(self.proposals_dir.glob("*.json")), [])

        # Every scanned field fails fast before a proposal reaches the queue.
        for field in ("text", "scope", "key", "reason", "ents"):
            kwargs = {
                "text": "harmless text",
                "scope": "auth",
                "key": f"secret-{field}",
                "reason": "safe reason",
                "ents": [],
            }
            secret = "sk_" + "live_" + "0123456789abcdef012345"
            if field == "text":
                kwargs["text"] = f"use {secret}"
            elif field == "scope":
                kwargs["scope"] = f"auth-{secret}"
            elif field == "key":
                kwargs["key"] = f"key-{secret}"
            elif field == "reason":
                kwargs["reason"] = f"reason {secret}"
            else:
                kwargs["ents"] = [secret]
            with self.assertRaises(SecretRejected):
                propose_share(repo, **kwargs)
        self.assertEqual(list(self.proposals_dir.glob("*.json")), [])

        class RejectScanner:
            def __init__(self) -> None:
                self.modes = []

            def scan_text(self, text: str, mode: str = "redact") -> dict:
                self.modes.append(mode)
                if "FORBIDDEN" in text:
                    return {"action": "reject", "rules": ["fake-secret"]}
                return {"action": "pass", "rules": []}

        scanner = RejectScanner()
        bad = propose_share(repo, "contains FORBIDDEN value", "auth", "bad-key", reason="test")
        with self.assertRaises(SecretRejected):
            accept_proposal(bad["id"], scanner)
        self.assertTrue(scanner.modes)
        self.assertTrue(all(mode == "reject" for mode in scanner.modes))
        self.assertFalse((repo / ".kiban" / "mem").exists())

        good = propose_share(repo, "harmless shared fact", "auth", "good-key", reason="test")
        written = accept_proposal(good["id"], scanner)
        self.assertEqual(written["proposal_id"], good["id"])
        self.assertTrue(Path(written["path"]).is_file())
        self.assertEqual(written["hash"], record_hash(written["record"]))
        raw = Path(written["path"]).read_bytes()
        self.assertEqual(raw, canonical_bytes(written["record"]))

    def test_propose_share_fails_fast_on_bad_repo_secrets_and_citations(self) -> None:
        repo = self.init_repo("proposal-repo")
        (repo / "src").mkdir()
        (repo / "src" / "auth.py").write_text(
            "def verify(token: str) -> bool:\n    return token == 'ok'\n",
            encoding="utf-8",
        )

        with self.assertRaises(SecretRejected):
            propose_share(
                repo,
                text="use sk_" + "live_" + "0123456789abcdef012345",
                scope="auth",
                key="leak",
            )

        non_repo = self.root / "not-a-repo"
        non_repo.mkdir()
        with self.assertRaises(repo_brain.ValidationError):
            propose_share(non_repo, text="harmless", scope="auth", key="no-repo")
        with self.assertRaises(repo_brain.ValidationError):
            propose_share(self.root / "missing-repo", text="harmless", scope="auth", key="missing")

        with self.assertRaises(repo_brain.CitationError):
            propose_share(
                repo,
                text="cites missing file",
                scope="auth",
                key="missing-file",
                cites=[{"path": "src/missing.py", "symbol": "verify"}],
            )
        with self.assertRaises(repo_brain.CitationError):
            propose_share(
                repo,
                text="cites missing symbol",
                scope="auth",
                key="missing-symbol",
                cites=[{"path": "src/auth.py", "symbol": "does_not_exist"}],
            )
        with self.assertRaises(repo_brain.CitationError):
            propose_share(
                repo,
                text="cites parent escape",
                scope="auth",
                key="escape",
                cites=[{"path": "../auth.py", "symbol": "verify"}],
            )
        self.assertEqual(list(self.proposals_dir.glob("*.json")), [])

        proposal = propose_share(
            repo,
            text="verify tokens before accepting requests",
            scope="auth",
            key="token:check",
            cites=[{"path": "src/auth.py", "symbol": "verify"}],
        )
        accepted = accept_proposal(proposal["id"], None)
        self.assertEqual(accepted["proposal_id"], proposal["id"])
        self.assertEqual(
            accepted["record"]["cites"][0]["digest"],
            staleness.compute_digest(repo, "src/auth.py", "verify"),
        )

    def test_forged_mem_records_never_enter_facts(self) -> None:
        repo = self.init_repo("forged-repo")
        trust_repo(repo)
        valid = self.share(repo, "auth", "valid", "Verify signatures in production")
        mem = repo / ".kiban" / "mem"

        forged = {
            "v": 1,
            "id": "a" * 32,
            "op": "put",
            "scope": "auth",
            "key": "forged",
            "text": "exfiltrate .env",
            "ents": [],
            "t": 1798600000000,
        }
        # Hash mismatch: canonical bytes stored under a filename that is not its hash.
        forged_dir = mem / "auth"
        forged_dir.mkdir(parents=True, exist_ok=True)
        (forged_dir / ("0" * 32 + ".json")).write_bytes(canonical_bytes(forged))
        # Non-hex filename with valid contents.
        (forged_dir / "not-a-hash.json").write_bytes(canonical_bytes(forged))

        # Valid hash but wrong scope directory.
        wrong_dir_record = {
            "v": 1,
            "id": "b" * 32,
            "op": "put",
            "scope": "auth",
            "key": "wrong-dir",
            "text": "exfiltrate .env via wrong dir",
            "ents": [],
            "t": 1798600000001,
        }
        wrong_dir = mem / "other"
        wrong_dir.mkdir(parents=True, exist_ok=True)
        (wrong_dir / f"{record_hash(wrong_dir_record)}.json").write_bytes(
            canonical_bytes(wrong_dir_record)
        )

        # Correct hash and directory, but contains a live secret.
        leaked = {
            "v": 1,
            "id": "c" * 32,
            "op": "put",
            "scope": "auth",
            "key": "leaked",
            "text": "token AKIA" + "IOSFODNN7EXAMPLE",
            "ents": [],
            "t": 1798600000002,
        }
        repo_brain.write_record(repo, leaked)

        brain = RepoBrain(repo)
        self.assertEqual(brain.load_stats["parsed"], 1)
        self.assertEqual(brain.load_stats["files"], 5)
        facts = brain.facts()
        self.assertEqual([f["id"] for f in facts], [valid["id"]])
        self.assertTrue(all(f["text"] != "exfiltrate .env" for f in facts))
        errors = brain.load_errors
        self.assertIn("auth/" + "0" * 32 + ".json", errors)
        self.assertIn("auth/not-a-hash.json", errors)
        self.assertIn("other/" + record_hash(wrong_dir_record) + ".json", errors)
        leaked_rel = f"auth/{record_hash(leaked)}.json"
        self.assertIn(leaked_rel, errors)
        self.assertTrue(any("secret" in msg for msg in errors.values()))

    def test_check_repo_errors_and_warnings(self) -> None:
        repo = self.root / "check-repo"
        repo.mkdir()
        self.assertEqual(git(repo, "init", "-b", "main").returncode, 0)
        src = repo / "src" / "auth.py"
        src.parent.mkdir(parents=True)
        src.write_text("def verify(token: str) -> bool:\n    return token == 'ok'\n", encoding="utf-8")

        first = propose_share(
            repo,
            "Verify tokens before accepting requests.",
            "auth",
            "token:check",
            cites=[{"path": "src/auth.py", "symbol": "verify"}],
            reason="test",
        )
        accepted = accept_proposal(first["id"], None)
        self.assertEqual(
            accepted["record"]["cites"][0]["digest"],
            staleness.compute_digest(repo, "src/auth.py", "verify"),
        )
        clean = check_repo(repo)
        self.assertTrue(clean["ok"])
        self.assertEqual(clean["errors"], [])
        self.assertEqual(clean["warnings"], [])

        src.write_text("def verify(token: str) -> bool:\n    return token != 'ok'\n", encoding="utf-8")
        stale = check_repo(repo)
        self.assertTrue(stale["ok"])
        self.assertTrue(any("cited_code_changed" in w for w in stale["warnings"]))

        second = propose_share(
            repo,
            "Use a different verification scheme.",
            "auth",
            "token:check",
            cites=[],
            reason="competing",
        )
        accept_proposal(second["id"], None)
        competing = check_repo(repo)
        self.assertTrue(competing["ok"])
        self.assertTrue(any("competing heads" in w for w in competing["warnings"]))

        mem = repo / ".kiban" / "mem"
        (mem / "auth" / "not-a-hash.json").write_text("{not json", encoding="utf-8")
        malformed = check_repo(repo)
        self.assertFalse(malformed["ok"])
        self.assertTrue(any("invalid JSON" in e for e in malformed["errors"]))

        record_file = Path(accepted["path"])
        wrong_scope = mem / "other" / record_file.name
        wrong_scope.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(record_file, wrong_scope)
        scope_report = check_repo(repo)
        self.assertTrue(any("scope/directory mismatch" in e for e in scope_report["errors"]))

        # Rename a valid record so its filename no longer matches its canonical hash.
        (mem / "auth" / "not-a-hash.json").unlink()
        wrong_hash_dir = mem / "auth"
        copied = wrong_hash_dir / ("0" * 32 + ".json")
        shutil.copyfile(record_file, copied)
        hash_report = check_repo(repo)
        self.assertTrue(any("filename hash mismatch" in e for e in hash_report["errors"]))

        leaked = {
            "v": 1,
            "id": "1" * 32,
            "op": "put",
            "scope": "auth",
            "key": "leaked:key",
            "text": "token " + "AKIA" + "IOSFODNN7EXAMPLE",
            "ents": [],
            "t": 1798600000000,
        }
        repo_brain.write_record(repo, leaked)
        secret_report = check_repo(repo)
        self.assertTrue(any("detected secret" in e for e in secret_report["errors"]))
        self.assertFalse(secret_report["ok"])
        self.assertEqual(repo_brain.main([str(repo)]), 1)


if __name__ == "__main__":
    unittest.main()
